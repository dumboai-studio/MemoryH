//! One MemoryH server for stdio MCP, Streamable HTTP and REST.
mod agent;
mod backend;
mod config;
mod http;
#[cfg(feature = "engine")]
mod inference;
mod protocol;
mod retry;
mod schema;
mod service;

use backend::Backend;
use config::Config;
use service::Server;
use std::{
    env,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::Path,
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

fn run_with_config(config: Config) -> Result<(), String> {
    let backend = Backend::open(&config).map_err(|e| format!("failed to open MemoryH: {e}"))?;
    eprintln!(
        "{SERVER_NAME} {SERVER_VERSION} opened (mode={}, read_only={}, dir={}, vector_storage={:?})",
        backend.mode_name(),
        backend.read_only(),
        Path::new(&config.dir).display(),
        config.options.vector_storage
    );
    let server = Server::new(
        backend,
        config.dir,
        config.options.vector_storage,
        config.default_namespace,
    );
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
