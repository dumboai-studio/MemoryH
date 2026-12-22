//! One MemoryH server for stdio MCP, Streamable HTTP and REST.
mod config;
mod http;
mod protocol;
mod schema;

use config::Config;
use memoryh::Store;
use memoryh::agent::MemoryService;
use std::{
    env,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
};

const SERVER_NAME: &str = "memoryh-mcp";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

fn serve_stdio(server: &Server, reader: impl BufRead, mut writer: impl Write) -> io::Result<()> {
    for line in reader.lines() {
        let line = line?;
        if let Some(reply) = server.handle_line(&line) {
            serde_json::to_writer(&mut writer, &reply)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
    }
    Ok(())
}

struct Server {
    memory: MemoryService,
    configured_dir: PathBuf,
}

fn open_memory(config: &Config) -> memoryh::Result<MemoryService> {
    #[cfg(feature = "engine")]
    if let Some(configured) = &config.models {
        let models = configured.load(config.threads)?;
        let engine =
            memoryh::engine::MemoryEngine::open(&config.dir, config.options.clone(), models)?;
        return MemoryService::from_engine(engine);
    }
    Ok(MemoryService::from_store(Store::open(
        &config.dir,
        config.options.clone(),
    )?))
}

fn run_with_config(config: Config) -> Result<(), String> {
    let memory = open_memory(&config).map_err(|e| format!("failed to open MemoryH: {e}"))?;
    eprintln!(
        "{SERVER_NAME} {SERVER_VERSION} opened (mode={}, read_only={}, dir={}, vector_storage={:?})",
        memory.mode_name(),
        memory.read_only(),
        config.dir.display(),
        config.options.vector_storage
    );
    let server = Server {
        memory: memory.with_namespace(config.default_namespace),
        configured_dir: config.dir,
    };
    if let Some(http) = config.http {
        return http.serve(server).map_err(|e| format!("HTTP server: {e}"));
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_stdio(
        &server,
        BufReader::new(stdin.lock()),
        BufWriter::new(stdout.lock()),
    )
    .map_err(|e| format!("stdio I/O error: {e}"))
}

fn main() {
    match Config::from_args(env::args()) {
        Ok(None) => {}
        Ok(Some(config)) => {
            if let Err(err) = run_with_config(config) {
                eprintln!("{SERVER_NAME} error: {err}");
                std::process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("{SERVER_NAME} error: {err}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod agent_tests;
#[cfg(test)]
mod tests;
