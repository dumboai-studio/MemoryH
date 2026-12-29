//! Application HTTP API. The service owns validation, metadata and version checks.
use crate::Server;
use axum::{
    extract::Query,
    http::{Method, StatusCode as Status, Uri},
};
use memoryh::Error;
use memoryh::agent::{Operation, ServiceError};
use percent_encoding::percent_decode_str;
use serde::Deserialize;
use serde_json::{Map, Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Page {
    namespace: Option<String>,
    after: Option<String>,
    limit: Option<usize>,
}

fn list(server: &Server, uri: &Uri) -> Result<Value, ServiceError> {
    let Query(page) =
        Query::<Page>::try_from_uri(uri).map_err(|e| ServiceError::Invalid(e.to_string()))?;
    server.memory.list_memories(
        page.namespace,
        page.after.as_deref().unwrap_or(""),
        page.limit.unwrap_or(50),
    )
}

pub(super) fn matches(path: &str) -> bool {
    path == "/memories" || path.starts_with("/memories/")
}

pub(super) fn dispatch(
    server: &Server,
    method: &Method,
    uri: &Uri,
    bytes: &[u8],
) -> (Status, Option<Value>) {
    let error = |status, message: &str| (status, Some(json!({"error": message})));
    match execute(server, method, uri, bytes) {
        Ok(None) => error(Status::NOT_FOUND, "unknown operation"),
        Ok(Some(value))
            if value["found"] == false
                || value["versions"].as_array().is_some_and(Vec::is_empty) =>
        {
            error(Status::NOT_FOUND, "memory not found")
        }
        Ok(Some(value)) if uri.path() == "/memories" && method == Method::POST => {
            (Status::CREATED, Some(value))
        }
        Ok(Some(value)) => (Status::OK, Some(value)),
        Err(e) => {
            let status = match e {
                ServiceError::ReadOnly => Status::FORBIDDEN,
                ServiceError::Invalid(_) | ServiceError::Engine(Error::InvalidQuery(_)) => {
                    Status::BAD_REQUEST
                }
                ServiceError::Engine(Error::Conflict(_)) => Status::CONFLICT,
                ServiceError::Engine(_) | ServiceError::Journal(_) => Status::INTERNAL_SERVER_ERROR,
            };
            error(status, &e.to_string())
        }
    }
}

fn execute(
    server: &Server,
    method: &Method,
    uri: &Uri,
    bytes: &[u8],
) -> Result<Option<Value>, ServiceError> {
    let path = uri.path();
    if path == "/memories" && method == Method::GET {
        return list(server, uri).map(Some);
    }
    if uri.query().is_some() {
        return Err(ServiceError::Invalid("unexpected query parameters".into()));
    }
    let mut args: Map<String, Value> = if method == Method::GET {
        Map::new()
    } else {
        serde_json::from_slice(bytes).map_err(|e| ServiceError::Invalid(e.to_string()))?
    };
    let operation = match (method, path) {
        (&Method::POST, "/memories") => Operation::Put,
        (&Method::POST, "/memories/apply") => Operation::Apply,
        (&Method::POST, "/memories/list") => Operation::List,
        (&Method::POST, "/memories/search") => Operation::Search,
        _ => {
            let Some(segment) = path.strip_prefix("/memories/") else {
                return Ok(None);
            };
            let history = segment.strip_suffix("/history");
            let raw = history.unwrap_or(segment);
            if raw.is_empty() || raw.contains('/') {
                return Ok(None);
            }
            let key = percent_decode_str(raw)
                .decode_utf8()
                .map_err(|_| ServiceError::Invalid("key must be UTF-8".into()))?;
            if args.insert("key".into(), json!(key)).is_some() {
                return Err(ServiceError::Invalid("supply key in the path only".into()));
            }
            match (method, history.is_some()) {
                (&Method::GET, true) => {
                    args.insert("include_records".into(), Value::Bool(true));
                    Operation::Audit
                }
                (&Method::GET, false) => Operation::Get,
                (&Method::PUT, false) => Operation::Replace,
                (&Method::DELETE, false) => Operation::Retract,
                _ => return Ok(None),
            }
        }
    };
    server.memory.execute(operation, &args).map(Some)
}
