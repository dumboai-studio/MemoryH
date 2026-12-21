//! Shared model selection for embedded SDKs and the server.
use super::{
    EmbeddingAdapter, EngineModels, HttpEmbeddingAdapter, HttpRerankAdapter, RerankAdapter,
    RerankDialect,
};
use crate::{Error, Result};
use serde::Deserialize;
use std::{
    env,
    path::{Path, PathBuf},
    sync::Arc,
};

const QWEN: &str = "Qwen/Qwen3-Embedding-0.6B";
const YUANBAO: &str = "Yuanbao-Search/Yuanbao-Reranker-0.6B";
const MINILM: &str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1";

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Roles {
    embedding: Option<Role>,
    rerank: Option<Role>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Role {
    backend: Backend,
    model: String,
    dir: Option<PathBuf>,
    base_url: Option<String>,
    dialect: Option<RerankDialect>,
}

#[derive(Deserialize, PartialEq, Debug)]
#[serde(rename_all = "lowercase")]
enum Backend {
    Mlx,
    Onnx,
    Http,
}

impl Roles {
    fn read(path: &Path) -> std::result::Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut config: Self =
            toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        for (name, role) in [
            ("embedding", &mut config.embedding),
            ("rerank", &mut config.rerank),
        ] {
            let Some(role) = role else { continue };
            if let Some(dir) = &mut role.dir {
                if dir.as_os_str().is_empty() {
                    return Err(format!("{name}.dir must not be empty"));
                }
                *dir = path.parent().unwrap().join(&*dir);
            }
            let embed = name == "embedding";
            if role.backend == Backend::Http {
                if role.base_url.is_none() || (embed && role.dialect.is_some()) {
                    return Err(format!(
                        "{name}: HTTP requires base_url, dialect is only valid for rerank"
                    ));
                }
            } else {
                if role.base_url.is_some() || role.dialect.is_some() {
                    return Err(format!(
                        "{name}: base_url and dialect require the HTTP backend"
                    ));
                }
                if !(matches!(
                    (embed, role.model.as_str()),
                    (true, QWEN) | (false, YUANBAO)
                ) || (!embed && role.backend == Backend::Onnx && role.model == MINILM))
                {
                    return Err(format!(
                        "{name}: unsupported {:?} model {}",
                        role.backend, role.model
                    ));
                }
                if role.backend == Backend::Mlx
                    && !cfg!(all(target_os = "macos", target_arch = "aarch64"))
                {
                    return Err("MLX requires an Apple Silicon Mac".into());
                }
            }
        }
        if config.embedding.is_none() && config.rerank.is_none() {
            return Err("expected [embedding] or [rerank] in inference config".into());
        }
        Ok(config)
    }
}

/// Model paths and per-role selections, validated before opening a store.
pub struct ModelConfig {
    roles: Roles,
    encoder: PathBuf,
    reranker: PathBuf,
    runtime: PathBuf,
}

impl EngineModels {
    /// Load the same models as the server from an explicit file, MEMORYH_CONFIG,
    /// ~/.memoryh/models.toml, or the existing model directory environment variables.
    /// Explicit files must exist. For store-only access use [crate::Store] instead.
    pub fn from_config(path: Option<&Path>, threads: usize) -> Result<Self> {
        ModelConfig::resolve(path, None, None, None)?
            .ok_or_else(|| {
                Error::Embedding("no model configuration or model directories found".into())
            })?
            .load(threads)
    }
}

impl ModelConfig {
    /// Resolve model configuration with optional directory and ONNX runtime overrides.
    /// Returns None only when neither a config file nor model directories are set.
    pub fn resolve(
        path: Option<&Path>,
        encoder: Option<PathBuf>,
        reranker: Option<PathBuf>,
        runtime: Option<PathBuf>,
    ) -> Result<Option<Self>> {
        let path = config_path(path)?;
        let roles = path
            .as_deref()
            .map(Roles::read)
            .transpose()
            .map_err(Error::Embedding)?
            .unwrap_or_default();
        let root = path.as_ref().and_then(|_| model_root());
        let resolve = |explicit: Option<PathBuf>, role: &Option<Role>, env_name, subdir| {
            let setting = match role {
                Some(role) => role.dir.clone(),
                None => env::var_os(env_name).map(PathBuf::from),
            };
            explicit
                .or(setting)
                .or_else(|| root.as_ref().map(|p| p.join(subdir)))
        };
        let encoder = resolve(encoder, &roles.embedding, "MEMORYH_ENCODER_DIR", "qwen");
        let rank_dir = if roles
            .rerank
            .as_ref()
            .is_some_and(|r| r.model == YUANBAO || r.backend == Backend::Http)
        {
            "yuanbao"
        } else {
            "reranker"
        };
        let reranker = resolve(reranker, &roles.rerank, "MEMORYH_RERANKER_DIR", rank_dir);
        let runtime = runtime
            .or_else(|| env::var_os("ONNX_RUNTIME_LIB").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("libonnxruntime.so"));
        if runtime.as_os_str().is_empty() {
            return Err(Error::Embedding(
                "ONNX runtime path must not be empty".into(),
            ));
        }
        match (encoder, reranker) {
            (None, None) if path.is_none() => Ok(None),
            (Some(encoder), Some(reranker))
                if !encoder.as_os_str().is_empty() && !reranker.as_os_str().is_empty() =>
            {
                Ok(Some(Self {
                    roles,
                    encoder,
                    reranker,
                    runtime,
                }))
            }
            _ => Err(Error::Embedding(
                "Engine mode requires both encoder and reranker directories".into(),
            )),
        }
    }

    /// Load both roles once. Clone the returned models to share them across stores.
    pub fn load(&self, threads: usize) -> Result<EngineModels> {
        let roles = &self.roles;
        let enc = self.encoder.as_path();
        let rank = self.reranker.as_path();
        for (role, vars) in [
            (
                &roles.embedding,
                &[
                    "MEMORYH_EMBED_BASE_URL",
                    "MEMORYH_EMBED_MODEL",
                    "MEMORYH_EMBED_SPACE",
                    "MEMORYH_EMBED_DIMENSION",
                    "MEMORYH_ENCODER_GGML_DIR",
                    "MEMORYH_ENCODER_MPS_DIR",
                ][..],
            ),
            (
                &roles.rerank,
                &[
                    "MEMORYH_RERANK_BASE_URL",
                    "MEMORYH_RERANK_MODEL",
                    "MEMORYH_RERANK_DIALECT",
                    "MEMORYH_RERANKER_GGML_DIR",
                    "MEMORYH_YUANBAO_MPS_DIR",
                ][..],
            ),
        ] {
            if role.is_some()
                && let Some(name) = vars.iter().find(|n| env::var_os(n).is_some())
            {
                return Err(Error::Embedding(format!(
                    "{name} conflicts with explicit model configuration"
                )));
            }
        }
        if let Some(role) = &roles.rerank
            && role.backend == Backend::Onnx
            && rank.join("yuanbao.onnx").try_exists()? != (role.model == YUANBAO)
        {
            return Err(Error::Embedding(format!(
                "rerank directory does not match {}",
                role.model
            )));
        }

        let mut embedding: Option<Arc<dyn EmbeddingAdapter>> = None;
        let mut rerank: Option<Arc<dyn RerankAdapter>> = None;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mlx =
                |role: &Option<Role>| role.as_ref().is_some_and(|r| r.backend == Backend::Mlx);
            let e = mlx(&roles.embedding).then_some(enc);
            let r = mlx(&roles.rerank).then_some(rank);
            if e.is_some() || r.is_some() {
                let lib = env::var_os("MEMORYH_MLX_LIB")
                    .map(PathBuf::from)
                    .or_else(|| model_root().map(|p| p.join("mlx-native/libmemoryh-mlx-ffi.dylib")))
                    .filter(|path| path.is_file())
                    .ok_or_else(|| {
                        Error::Embedding(
                            "run scripts/prepare-mlx.sh or memoryh-server setup mlx, or set MEMORYH_MLX_LIB".into(),
                        )
                    })?;
                let local = super::mlx::load(&lib, e, r)?;
                embedding = local.embedding;
                rerank = local.rerank;
            }
        }
        if let Some(role) = &roles.embedding
            && let Some(url) = &role.base_url
        {
            embedding = Some(Arc::new(HttpEmbeddingAdapter::new(
                url,
                &role.model,
                env::var("MEMORYH_EMBED_API_KEY").ok().as_deref(),
            )?));
        }
        if let Some(role) = &roles.rerank
            && let Some(url) = &role.base_url
        {
            rerank = Some(Arc::new(HttpRerankAdapter::new(
                url,
                &role.model,
                env::var("MEMORYH_RERANK_API_KEY").ok().as_deref(),
                role.dialect.unwrap_or(RerankDialect::VllmCompletions),
                rank,
            )?));
        }
        EngineModels::load_with_adapters(enc, rank, &self.runtime, threads, None, embedding, rerank)
    }
}

fn config_path(explicit: Option<&Path>) -> Result<Option<PathBuf>> {
    if let Some(path) = explicit
        .map(Path::to_owned)
        .or_else(|| env::var_os("MEMORYH_CONFIG").map(PathBuf::from))
    {
        return Ok(Some(path));
    }
    let Some(home) = env::home_dir().filter(|dir| dir.is_absolute()) else {
        return Ok(None);
    };
    let path = home.join(".memoryh/models.toml");
    let exists = path
        .try_exists()
        .map_err(|e| Error::Embedding(format!("{}: {e}", path.display())))?;
    Ok(exists.then_some(path))
}

fn model_root() -> Option<PathBuf> {
    env::var_os("MEMORYH_MODEL_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|home| home.join(".cache/memoryh/models")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_roles_and_relative_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("models.toml");
        std::fs::write(
            &path,
            format!(
                r#"
            [embedding]
            backend = "onnx"
            model = "{QWEN}"
            dir = "weights"
            [rerank]
            backend = "http"
            model = "external"
            base_url = "http://127.0.0.1:8080"
            dialect = "rerank_score"
        "#
            ),
        )
        .unwrap();
        let override_dir = tmp.path().join("override");
        let config = ModelConfig::resolve(Some(&path), None, Some(override_dir.clone()), None)
            .unwrap()
            .unwrap();
        assert_eq!(config.encoder, tmp.path().join("weights"));
        assert_eq!(config.reranker, override_dir);
        assert!(matches!(
            config.roles.rerank.unwrap().dialect,
            Some(RerankDialect::RerankScore)
        ));
    }

    #[test]
    fn reject_invalid_selections_before_loading_weights() {
        for body in [
            format!(
                r#"[embedding]
backend = "mlx"
model = "{YUANBAO}""#
            ),
            format!(
                r#"[rerank]
backend = "onnx"
model = "{MINILM}"
base_url = "http://127.0.0.1""#
            ),
            r#"[rerank]
backend = "http"
model = "missing endpoint""#
                .to_owned(),
            "[typo]".to_owned(),
        ] {
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), body).unwrap();
            assert!(Roles::read(file.path()).is_err());
        }
    }

    #[test]
    fn mlx_requires_apple_silicon() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            file.path(),
            format!(
                r#"[embedding]
backend = "mlx"
model = "{QWEN}"
[rerank]
backend = "mlx"
model = "{YUANBAO}""#
            ),
        )
        .unwrap();
        let selected = Roles::read(file.path());
        assert_eq!(
            selected.is_ok(),
            cfg!(all(target_os = "macos", target_arch = "aarch64"))
        );
    }
}
