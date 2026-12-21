//! Streamable HTTP headers, JSON-RPC version negotiation and response codes.
use super::{Server, single};
use crate::protocol::{self, jsonrpc_error};
use axum::http::{HeaderMap, StatusCode as Status};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::Value;

fn name_matches(value: &str, name: &str) -> bool {
    match value
        .strip_prefix("=?base64?")
        .and_then(|s| s.strip_suffix("?="))
    {
        Some(encoded) => STANDARD
            .decode(encoded)
            .is_ok_and(|bytes| bytes == name.as_bytes()),
        None => value == name,
    }
}

pub(super) fn dispatch(
    server: &Server,
    headers: &HeaderMap,
    bytes: &[u8],
) -> (Status, Option<Value>) {
    let Ok(req) = serde_json::from_slice::<Value>(bytes) else {
        return (
            Status::BAD_REQUEST,
            Some(jsonrpc_error(Value::Null, -32700, "parse error")),
        );
    };
    let version = single(headers, "mcp-protocol-version");
    let body_version = protocol::version(&req);
    let method = req.get("method").and_then(Value::as_str);
    let is_rpc_2 = req.get("jsonrpc").and_then(Value::as_str) == Some("2.0");
    let id_field = req.get("id");
    let is_response = is_rpc_2
        && method.is_none()
        && id_field.is_some_and(protocol::valid_id)
        && (req.get("result").is_some() ^ req.get("error").is_some());
    let is_notification = is_rpc_2 && method.is_some() && id_field.is_none();
    let no_reply = is_response || is_notification;
    let id = protocol::response_id(&req);

    if headers.contains_key("mcp-protocol-version") && version.is_none() {
        return (
            Status::BAD_REQUEST,
            (!no_reply).then(|| jsonrpc_error(id, -32020, "MCP header mismatch")),
        );
    }
    if let Some(v) = [version, body_version]
        .into_iter()
        .flatten()
        .find(|v| !protocol::VERSIONS.contains(v))
    {
        return (
            Status::BAD_REQUEST,
            (!no_reply).then(|| protocol::unsupported(id, v)),
        );
    }

    let modern = version == Some(protocol::CURRENT)
        || body_version.is_some()
        || method == Some("server/discover");
    let name = match method {
        Some("tools/call" | "prompts/get") => req["params"]["name"].as_str(),
        Some("resources/read") => req["params"]["uri"].as_str(),
        _ => None,
    };
    let version_ok = if no_reply {
        body_version.is_none() || version == body_version
    } else {
        !modern || (version.is_some() && version == body_version)
    };
    let method_ok = if is_response {
        !headers.contains_key("mcp-method")
    } else {
        (!headers.contains_key("mcp-method") && (!modern || is_notification))
            || (method.is_some() && single(headers, "mcp-method") == method)
    };
    let name_ok = (!headers.contains_key("mcp-name") && (!modern || no_reply || name.is_none()))
        || single(headers, "mcp-name")
            .zip(name)
            .is_some_and(|(v, n)| name_matches(v, n));
    if !version_ok || !method_ok || !name_ok {
        return (
            Status::BAD_REQUEST,
            (!no_reply).then(|| jsonrpc_error(id, -32020, "MCP header mismatch")),
        );
    }
    let Some(reply) = server.handle_request(&req) else {
        return (Status::ACCEPTED, None);
    };
    let status = match reply["error"]["code"].as_i64() {
        Some(-32600 | -32700 | -32022) => Status::BAD_REQUEST,
        Some(-32601) if modern => Status::NOT_FOUND,
        Some(-32602) if modern => Status::BAD_REQUEST,
        _ => Status::OK,
    };
    (status, Some(reply))
}
