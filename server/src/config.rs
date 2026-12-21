use crate::{SERVER_NAME, SERVER_VERSION, http};
use memoryh::{Options, VectorStorage};
use std::{env, path::PathBuf};

pub(crate) struct Config {
    pub(crate) http: Option<http::Config>,
    pub(crate) dir: PathBuf,
    pub(crate) options: Options,
    pub(crate) default_namespace: Option<String>,
    #[cfg(feature = "engine")]
    pub(crate) inference: crate::inference::Inference,
    #[cfg(feature = "engine")]
    pub(crate) encoder_dir: Option<PathBuf>,
    #[cfg(feature = "engine")]
    pub(crate) reranker_dir: Option<PathBuf>,
    #[cfg(feature = "engine")]
    pub(crate) ort_lib: Option<PathBuf>,
    #[cfg(feature = "engine")]
    pub(crate) threads: usize,
}

pub(crate) fn parse_namespace_env(
    value: Result<String, env::VarError>,
) -> Result<Option<String>, String> {
    match value {
        Err(env::VarError::NotPresent) => Ok(None),
        Ok(ns) if !ns.is_empty() => Ok(Some(ns)),
        Ok(_) => Err("MEMORYH_NAMESPACE must be non-empty".into()),
        Err(env::VarError::NotUnicode(_)) => Err("MEMORYH_NAMESPACE must be valid UTF-8".into()),
    }
}

pub(crate) fn parse_vector_storage_env(
    value: Result<String, env::VarError>,
) -> Result<Option<VectorStorage>, String> {
    match value {
        Err(env::VarError::NotPresent) => Ok(None),
        Ok(mode) => parse_vector_storage(&mode).map(Some),
        Err(env::VarError::NotUnicode(_)) => {
            Err("MEMORYH_VECTOR_STORAGE must be valid UTF-8".into())
        }
    }
}

impl Config {
    pub(crate) fn from_args<I: IntoIterator<Item = String>>(
        args: I,
    ) -> Result<Option<Self>, String> {
        let mut http_addr = None;
        let mut dir = None;
        let mut options = Options::default();
        let mut vector_storage = None;
        let mut default_namespace = None;

        #[cfg(feature = "engine")]
        let mut config = None;
        #[cfg(feature = "engine")]
        let mut encoder_dir = None;
        #[cfg(feature = "engine")]
        let mut reranker_dir = None;
        #[cfg(feature = "engine")]
        let mut ort_lib = None;
        #[cfg(feature = "engine")]
        let mut threads: usize = 4;

        let mut iter = args.into_iter().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    print_help();
                    return Ok(None);
                }
                "-V" | "--version" => {
                    eprintln!("{SERVER_NAME} {SERVER_VERSION}");
                    return Ok(None);
                }
                "--http" => {
                    http_addr = Some(next_value(&mut iter, "--http")?);
                }
                "--dir" => {
                    dir = Some(PathBuf::from(next_value(&mut iter, "--dir")?));
                }
                "--compact-vectors" => {
                    vector_storage = Some(VectorStorage::CompactSq8);
                }
                "--segment-mb" => {
                    let mb: u64 = next_value(&mut iter, "--segment-mb")?
                        .parse()
                        .map_err(|_| "--segment-mb must be a positive integer".to_owned())?;
                    if mb == 0 {
                        return Err("--segment-mb must be positive".into());
                    }
                    options.segment_bytes = mb
                        .checked_mul(1024 * 1024)
                        .ok_or("--segment-mb is too large")?;
                }
                "--cache-mb" => {
                    let mb: usize = next_value(&mut iter, "--cache-mb")?
                        .parse()
                        .map_err(|_| "--cache-mb must be a non-negative integer".to_owned())?;
                    options.cache_bytes = mb
                        .checked_mul(1024 * 1024)
                        .ok_or("--cache-mb is too large")?;
                }
                "--namespace" => {
                    let ns = next_value(&mut iter, "--namespace")?;
                    if ns.is_empty() {
                        return Err("--namespace must be non-empty".into());
                    }
                    default_namespace = Some(ns);
                }
                #[cfg(feature = "engine")]
                "--config" => {
                    config = Some(PathBuf::from(next_value(&mut iter, "--config")?));
                }
                #[cfg(feature = "engine")]
                "--encoder-dir" => {
                    encoder_dir = Some(PathBuf::from(next_value(&mut iter, "--encoder-dir")?));
                }
                #[cfg(feature = "engine")]
                "--reranker-dir" => {
                    reranker_dir = Some(PathBuf::from(next_value(&mut iter, "--reranker-dir")?));
                }
                #[cfg(feature = "engine")]
                "--ort-lib" => {
                    ort_lib = Some(PathBuf::from(next_value(&mut iter, "--ort-lib")?));
                }
                #[cfg(feature = "engine")]
                "--threads" => {
                    threads = next_value(&mut iter, "--threads")?
                        .parse()
                        .map_err(|_| "--threads must be a positive integer".to_owned())?;
                    if threads == 0 {
                        return Err("--threads must be positive".into());
                    }
                }
                other => {
                    return Err(format!("unknown argument: {other} (run with --help)"));
                }
            }
        }

        let http = http_addr.as_deref().map(http::Config::new).transpose()?;
        let dir = match dir {
            Some(path) => {
                if path.as_os_str().is_empty() {
                    return Err("--dir must not be empty".into());
                }
                path
            }
            None => match env::var_os("MEMORYH_DIR") {
                Some(val) if val.is_empty() => return Err("MEMORYH_DIR must not be empty".into()),
                Some(val) => PathBuf::from(val),
                None => PathBuf::from("memoryh-data"),
            },
        };
        if let Some(mode) = match vector_storage {
            Some(mode) => Some(mode),
            None => parse_vector_storage_env(env::var("MEMORYH_VECTOR_STORAGE"))?,
        } {
            options.vector_storage = mode;
        }
        let default_namespace = match default_namespace {
            Some(ns) => Some(ns),
            None => parse_namespace_env(env::var("MEMORYH_NAMESPACE"))?,
        };

        #[cfg(feature = "engine")]
        let config = inference_config_path(config)?;
        #[cfg(feature = "engine")]
        let inference = config
            .as_deref()
            .map(crate::inference::Inference::read)
            .transpose()?
            .unwrap_or_default();
        #[cfg(feature = "engine")]
        let (encoder_dir, reranker_dir) = inference.dirs(encoder_dir, reranker_dir);
        #[cfg(feature = "engine")]
        let ort_lib = match ort_lib {
            Some(path) => {
                if path.as_os_str().is_empty() {
                    return Err("--ort-lib must not be empty".into());
                }
                Some(path)
            }
            None => match env::var_os("ONNX_RUNTIME_LIB") {
                Some(val) if val.is_empty() => {
                    return Err("ONNX_RUNTIME_LIB must not be empty".into());
                }
                Some(val) => Some(PathBuf::from(val)),
                None => None,
            },
        };

        #[cfg(feature = "engine")]
        match (&encoder_dir, &reranker_dir) {
            (None, None) if config.is_none() => {}
            (Some(enc), Some(rank))
                if !enc.as_os_str().is_empty() && !rank.as_os_str().is_empty() => {}
            _ => return Err("Engine mode requires both --encoder-dir and --reranker-dir".into()),
        }
        #[cfg(not(feature = "engine"))]
        if env::var_os("MEMORYH_CONFIG").is_some()
            || env::var_os("MEMORYH_ENCODER_DIR").is_some()
            || env::var_os("MEMORYH_RERANKER_DIR").is_some()
        {
            return Err("model paths require a binary built with --features mcp,engine".into());
        }

        Ok(Some(Self {
            http,
            dir,
            options,
            default_namespace,
            #[cfg(feature = "engine")]
            inference,
            #[cfg(feature = "engine")]
            encoder_dir,
            #[cfg(feature = "engine")]
            reranker_dir,
            #[cfg(feature = "engine")]
            ort_lib,
            #[cfg(feature = "engine")]
            threads,
        }))
    }
}

#[cfg(feature = "engine")]
fn inference_config_path(cli: Option<PathBuf>) -> Result<Option<PathBuf>, String> {
    if let Some(path) = cli.or_else(|| env::var_os("MEMORYH_CONFIG").map(PathBuf::from)) {
        return Ok(Some(path));
    }
    let Some(home) = env::home_dir().filter(|dir| dir.is_absolute()) else {
        return Ok(None);
    };
    let path = home.join(".memoryh/models.toml");
    let exists = path
        .try_exists()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(exists.then_some(path))
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_vector_storage(raw: &str) -> Result<VectorStorage, String> {
    if raw.trim().is_empty() {
        return Ok(VectorStorage::Fp32);
    }
    raw.parse()
        .map_err(|e| format!("MEMORYH_VECTOR_STORAGE: {e}"))
}

fn print_help() {
    eprintln!(
        "\
{SERVER_NAME} {SERVER_VERSION} — Model Context Protocol (MCP) stdio and Streamable HTTP server for MemoryH

Usage:
  {SERVER_NAME} [OPTIONS]

Options:
  --http <IP:PORT>       Serve /mcp and /memories on one loopback listener
                         (e.g. 127.0.0.1:8787). Default transport is stdio.
                         Set MEMORYH_MCP_TOKEN to require a bearer token.
  --dir <PATH>           MemoryH directory (env: MEMORYH_DIR, default: ./memoryh-data)
  --compact-vectors      Persist dense vectors in CompactSq8 format (~4x smaller)
                         (env: MEMORYH_VECTOR_STORAGE=compact_sq8)
  --segment-mb <N>       Target WAL segment size in MiB (default: 64)
  --cache-mb <N>         RAM record cache budget in MiB (default: 16)
  --namespace <NS>       Default namespace when omitted by tool calls (env: MEMORYH_NAMESPACE)"
    );
    #[cfg(feature = "engine")]
    eprintln!(
        "\
  --config <FILE>        TOML inference settings (env: MEMORYH_CONFIG)
                         Defaults to ~/.memoryh/models.toml if present.
  --encoder-dir <DIR>    Qwen embedding model directory (env: MEMORYH_ENCODER_DIR)
  --reranker-dir <DIR>   Yuanbao/MiniLM reranker directory (env: MEMORYH_RERANKER_DIR)
  --ort-lib <PATH>       ONNX Runtime shared library path (env: ONNX_RUNTIME_LIB)
  --threads <N>          Inference threads (default: 4)"
    );
    eprintln!(
        "\
  -h, --help             Print this help message
  -V, --version          Print version

Store mode is read-only for a model-bound directory or existing vectors.
Use both model directories with an Engine build to enable semantic writes."
    );
}
