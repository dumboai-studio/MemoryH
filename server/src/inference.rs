//! Optional per-role overrides for the Engine. Omitted roles keep the native
//! environment-based resolution used by EngineModels::load_with_adapters.
use memoryh::{
    Error, Result,
    engine::{EngineModels, HttpEmbeddingAdapter, HttpRerankAdapter, RerankDialect},
};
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
pub(crate) struct Inference {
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

impl Inference {
    pub fn read(path: &Path) -> std::result::Result<Self, String> {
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

    pub fn dirs(
        &self,
        encoder: Option<PathBuf>,
        ranker: Option<PathBuf>,
    ) -> (Option<PathBuf>, Option<PathBuf>) {
        let root = model_root();
        let configured = self.embedding.is_some() || self.rerank.is_some();
        let resolve = |cli: Option<PathBuf>, role: &Option<Role>, env_name, subdir| {
            let setting = match role {
                Some(role) => role.dir.clone(),
                None => env::var_os(env_name).map(PathBuf::from),
            };
            cli.or(setting)
                .or_else(|| root.as_ref().filter(|_| configured).map(|p| p.join(subdir)))
        };
        (
            resolve(encoder, &self.embedding, "MEMORYH_ENCODER_DIR", "qwen"),
            resolve(
                ranker,
                &self.rerank,
                "MEMORYH_RERANKER_DIR",
                if self
                    .rerank
                    .as_ref()
                    .is_some_and(|r| r.model == YUANBAO || r.backend == Backend::Http)
                {
                    "yuanbao"
                } else {
                    "reranker"
                },
            ),
        )
    }

    pub fn load(
        &self,
        enc: &Path,
        rank: &Path,
        ort: &Path,
        threads: usize,
    ) -> Result<EngineModels> {
        for (role, vars) in [
            (
                &self.embedding,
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
                &self.rerank,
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
        if let Some(role) = &self.rerank
            && role.backend == Backend::Onnx
            && rank.join("yuanbao.onnx").try_exists()? != (role.model == YUANBAO)
        {
            return Err(Error::Embedding(format!(
                "rerank directory does not match {}",
                role.model
            )));
        }

        let mut embedding: Option<Arc<dyn memoryh::engine::EmbeddingAdapter>> = None;
        let mut rerank: Option<Arc<dyn memoryh::engine::RerankAdapter>> = None;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mlx =
                |role: &Option<Role>| role.as_ref().is_some_and(|r| r.backend == Backend::Mlx);
            let e = mlx(&self.embedding).then_some(enc);
            let r = mlx(&self.rerank).then_some(rank);
            if e.is_some() || r.is_some() {
                let lib = env::var_os("MEMORYH_MLX_LIB")
                    .map(PathBuf::from)
                    .or_else(|| model_root().map(|p| p.join("mlx-native/libmemoryh-mlx-ffi.dylib")))
                    .filter(|path| path.is_file())
                    .ok_or_else(|| {
                        Error::Embedding(
                            "run memoryh-server setup mlx or set MEMORYH_MLX_LIB".into(),
                        )
                    })?;
                let local = memoryh::engine::mlx::load(&lib, e, r)?;
                embedding = local.embedding;
                rerank = local.rerank;
            }
        }
        if let Some(role) = &self.embedding
            && let Some(url) = &role.base_url
        {
            embedding = Some(Arc::new(HttpEmbeddingAdapter::new(
                url,
                &role.model,
                env::var("MEMORYH_EMBED_API_KEY").ok().as_deref(),
            )?));
        }
        if let Some(role) = &self.rerank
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
        EngineModels::load_with_adapters(enc, rank, ort, threads, None, embedding, rerank)
    }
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
        let config = Inference::read(&path).unwrap();
        let override_dir = tmp.path().join("override");
        assert_eq!(
            config.dirs(None, Some(override_dir.clone())),
            (Some(tmp.path().join("weights")), Some(override_dir))
        );
        assert!(matches!(
            config.rerank.unwrap().dialect,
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
            assert!(Inference::read(file.path()).is_err());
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
        let selected = Inference::read(file.path());
        assert_eq!(
            selected.is_ok(),
            cfg!(all(target_os = "macos", target_arch = "aarch64"))
        );
    }
}
