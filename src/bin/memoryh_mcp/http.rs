//! Stateless Streamable HTTP. A single shared backend owns the directory lock.
//! MCP permits one JSON reply per POST. We offer no unsolicited SSE stream.
use std::{
    borrow::Cow,
    env,
    future::IntoFuture,
    io,
    net::{IpAddr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use axum::{
    Router,
    body::{Bytes, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode as Status, header},
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::Value;
use subtle::ConstantTimeEq;
use tokio::{
    net::TcpListener,
    sync::{OwnedSemaphorePermit, Semaphore},
};

#[path = "transport.rs"]
mod transport;

use super::{SERVER_NAME, Server, jsonrpc_error, protocol};

const MAX_BODY: usize = 2 * 1024 * 1024;
const MAX_IN_FLIGHT: usize = 16;
const DRAIN_TIMEOUT: Duration = Duration::from_secs(3);

pub(super) struct Config {
    bind: SocketAddr,
    token: Option<String>,
}

impl Config {
    pub(super) fn new(addr: &str) -> Result<Self, String> {
        let normalized = addr
            .get(.."localhost:".len())
            .filter(|prefix| prefix.eq_ignore_ascii_case("localhost:"))
            .map_or(Cow::Borrowed(addr), |_| {
                Cow::Owned(format!("127.0.0.1:{}", &addr["localhost:".len()..]))
            });
        let bind = normalized
            .parse::<SocketAddr>()
            .map_err(|_| "--http requires a loopback IP and port, e.g. 127.0.0.1:8787")?;
        if !bind.ip().is_loopback() {
            return Err("--http only accepts loopback addresses".into());
        }
        let token = match env::var("MEMORYH_MCP_TOKEN") {
            Err(env::VarError::NotPresent) => None,
            Ok(t) if !t.is_empty() && t.bytes().all(|b| b.is_ascii_graphic()) => Some(t),
            _ => {
                return Err(
                    "MEMORYH_MCP_TOKEN must be nonempty visible ASCII without spaces".into(),
                );
            }
        };
        Ok(Self { bind, token })
    }

    pub(super) fn serve(self, server: Server) -> io::Result<()> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(async {
                let listener = TcpListener::bind(self.bind).await?;
                let local = listener.local_addr()?;
                let auth = if self.token.is_some() {
                    "bearer"
                } else {
                    "off, local processes can access all tools"
                };
                let state = Arc::new(Service {
                    server,
                    token: self.token,
                    hosts: allowed_hosts(local),
                    port_80: local.port() == 80,
                    capacity: Arc::new(Semaphore::new(MAX_IN_FLIGHT)),
                });
                let app = Router::new().fallback(endpoint).with_state(state);
                eprintln!("{SERVER_NAME} listening on http://{local}/mcp (auth={auth})");
                let (stop, signal) = tokio::sync::oneshot::channel();
                let serving = axum::serve(
                    transport::Listener {
                        socket: listener,
                        write_timeout: Duration::from_secs(15),
                    },
                    app,
                )
                .with_graceful_shutdown(async {
                    let _ = signal.await;
                })
                .into_future();
                tokio::pin!(serving);
                tokio::select! {
                    result = &mut serving => return result,
                    () = shutdown() => {}
                }
                let _ = stop.send(());
                // Bound socket draining only. Dropping this dedicated runtime
                // cancels stalled HTTP tasks and waits for spawn_blocking
                // workers, including commits that still need to sync the WAL.
                tokio::time::timeout(DRAIN_TIMEOUT, serving)
                    .await
                    .unwrap_or(Ok(()))
            })
    }
}

async fn shutdown() {
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        tokio::select! {
            _ = term.recv() => (),
            _ = tokio::signal::ctrl_c() => (),
        }
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}

struct Service {
    server: Server,
    hosts: Vec<String>,
    port_80: bool,
    token: Option<String>,
    capacity: Arc<Semaphore>,
}

// Treat repeated or non-ASCII routing/auth headers as invalid, never as absent.
fn single<'a>(headers: &'a HeaderMap, key: &str) -> Option<&'a str> {
    let mut values = headers.get_all(key).iter();
    let value = values.next()?.to_str().ok()?;
    values.next().is_none().then_some(value)
}

fn allowed_hosts(local: SocketAddr) -> Vec<String> {
    let mut hosts = vec![local.to_string(), format!("localhost:{}", local.port())];
    if local.port() == 80 {
        hosts.push(match local.ip() {
            IpAddr::V4(ip) => ip.to_string(),
            IpAddr::V6(ip) => format!("[{ip}]"),
        });
        hosts.push("localhost".into());
    }
    hosts
}

fn same_http_origin(origin: &str, host: &str, port_80: bool) -> bool {
    let Some((scheme, authority)) = origin.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") {
        return false;
    }
    if authority.eq_ignore_ascii_case(host) {
        return true;
    }
    if !port_80 {
        return false;
    }
    let stripped = authority.strip_suffix(":80").unwrap_or(authority);
    let expected = host.strip_suffix(":80").unwrap_or(host);
    !stripped.ends_with(":80") && stripped.eq_ignore_ascii_case(expected)
}

impl Service {
    fn local(&self, headers: &HeaderMap) -> bool {
        let Some(host) = single(headers, "host") else {
            return false;
        };
        if !self.hosts.iter().any(|h| host.eq_ignore_ascii_case(h)) {
            return false;
        }
        !headers.contains_key(header::ORIGIN)
            || single(headers, "origin").is_some_and(|o| same_http_origin(o, host, self.port_80))
    }

    fn authorized(&self, headers: &HeaderMap) -> bool {
        self.token.as_ref().is_none_or(|token| {
            single(headers, "authorization")
                .and_then(|v| v.split_once(' '))
                .is_some_and(|(scheme, value)| {
                    scheme.eq_ignore_ascii_case("bearer")
                        && bool::from(token.as_bytes().ct_eq(value.as_bytes()))
                })
        })
    }
}

fn accept_quality<'a>(params: impl Iterator<Item = &'a str>) -> Option<f32> {
    let mut q = 1.0f32;
    for param in params {
        let Some((k, v)) = param.split_once('=') else {
            continue;
        };
        if k.trim().eq_ignore_ascii_case("q") {
            let value: f32 = v.trim().parse().ok()?;
            if !(0.0..=1.0).contains(&value) {
                return None;
            }
            q = value;
        }
    }
    Some(q)
}

fn accepts_json(headers: &HeaderMap) -> bool {
    if !headers.contains_key(header::ACCEPT) {
        return true;
    }
    let mut exact: Option<f32> = None;
    let mut subtype: Option<f32> = None;
    let mut any: Option<f32> = None;
    for item in headers
        .get_all(header::ACCEPT)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
    {
        let mut parts = item.split(';');
        let mime = parts.next().unwrap().trim();
        let Some(q) = accept_quality(parts) else {
            continue;
        };
        let slot = if mime.eq_ignore_ascii_case("application/json") {
            &mut exact
        } else if mime.eq_ignore_ascii_case("application/*") {
            &mut subtype
        } else if mime == "*/*" {
            &mut any
        } else {
            continue;
        };
        *slot = Some(slot.map_or(q, |prev| prev.max(q)));
    }
    exact.or(subtype).or(any).is_some_and(|q| q > 0.0)
}

fn is_length_limit(err: &axum::Error) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(source) = current {
        if source.to_string().contains("length limit") {
            return true;
        }
        current = source.source();
    }
    false
}

// A response can be handed to HTTP long before its bytes reach the socket.
// The permit follows the shared byte buffer through partial writes, and
// is also released if the client disconnects with bytes still queued.
struct PendingResponse {
    bytes: Vec<u8>,
    _permit: OwnedSemaphorePermit,
}

impl AsRef<[u8]> for PendingResponse {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

async fn endpoint(State(service): State<Arc<Service>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let headers = &parts.headers;
    if !service.local(headers) {
        return Status::FORBIDDEN.into_response();
    }
    if parts.uri.path() != "/mcp" {
        return Status::NOT_FOUND.into_response();
    }
    if !service.authorized(headers) {
        return (Status::UNAUTHORIZED, [(header::WWW_AUTHENTICATE, "Bearer")]).into_response();
    }
    if parts.method != Method::POST {
        return (Status::METHOD_NOT_ALLOWED, [(header::ALLOW, "POST")]).into_response();
    }
    if !single(headers, "content-type").is_some_and(|v| {
        v.split(';')
            .next()
            .unwrap()
            .trim()
            .eq_ignore_ascii_case("application/json")
    }) {
        return Status::UNSUPPORTED_MEDIA_TYPE.into_response();
    }
    if !accepts_json(headers) {
        return Status::NOT_ACCEPTABLE.into_response();
    }
    let Ok(permit) = service.capacity.clone().try_acquire_owned() else {
        return (Status::SERVICE_UNAVAILABLE, [(header::RETRY_AFTER, "1")]).into_response();
    };
    let bytes = match tokio::time::timeout(Duration::from_secs(15), to_bytes(body, MAX_BODY)).await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(err)) if is_length_limit(&err) => return Status::PAYLOAD_TOO_LARGE.into_response(),
        Ok(Err(_)) => return Status::BAD_REQUEST.into_response(),
        Err(_) => return Status::REQUEST_TIMEOUT.into_response(),
    };
    // WAL synchronization, inference, and JSON serialization can all block.
    // Keep the permit in the worker even if its client disconnects while
    // writing the WAL, then transfer it to the pending response.
    tokio::task::spawn_blocking(move || {
        let (status, reply) = dispatch(&service.server, &parts.headers, &bytes);
        match reply {
            Some(reply) => {
                let Ok(bytes) = serde_json::to_vec(&reply) else {
                    return Status::INTERNAL_SERVER_ERROR.into_response();
                };
                let body = Bytes::from_owner(PendingResponse {
                    bytes,
                    _permit: permit,
                });
                (
                    status,
                    [
                        (header::CACHE_CONTROL, "no-store"),
                        (header::CONTENT_TYPE, "application/json"),
                    ],
                    body,
                )
                    .into_response()
            }
            None => status.into_response(),
        }
    })
    .await
    .unwrap_or_else(|_| Status::INTERNAL_SERVER_ERROR.into_response())
}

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

fn dispatch(server: &Server, headers: &HeaderMap, bytes: &[u8]) -> (Status, Option<Value>) {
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

#[cfg(test)]
#[tokio::test]
async fn stalled_bodies_keep_capacity_until_disconnect_or_write_timeout() {
    use memoryh::{Memory, Mutation};
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpStream;

    let (_dir, server) = super::tests::test_server(None);
    server
        .backend
        .apply(&[Mutation::Put(Memory {
            key: "large".into(),
            id: "large".into(),
            body: " ".repeat(4 * 1024 * 1024),
            ..Default::default()
        })])
        .unwrap();
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = socket.local_addr().unwrap();
    let capacity = Arc::new(Semaphore::new(1));
    let app = Router::new()
        .fallback(endpoint)
        .with_state(Arc::new(Service {
            server,
            token: None,
            hosts: vec![addr.to_string(), format!("localhost:{}", addr.port())],
            port_80: addr.port() == 80,
            capacity: capacity.clone(),
        }));
    let listener = transport::Listener {
        socket,
        write_timeout: Duration::from_secs(1),
    };
    let task = tokio::spawn(axum::serve(listener, app).into_future());
    let request = |big: bool, expected: u16| {
        tokio::task::spawn_blocking(move || {
            let mut socket = TcpStream::connect(addr).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(8)))
                .unwrap();
            let body = if big {
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"memory_get","arguments":{"key":"large"}}}"#
            } else {
                r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#
            };
            write!(socket, "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
            let mut reader = BufReader::new(socket);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with(&format!("HTTP/1.1 {expected} ")), "{line}");
            reader
        })
    };
    for disconnect in [true, false] {
        let mut reader = Some(request(true, 200).await.unwrap());
        assert_eq!(capacity.available_permits(), 0);
        drop(request(false, 503).await.unwrap());
        if disconnect {
            drop(reader.take());
        }
        let ready = tokio::time::timeout(Duration::from_secs(5), capacity.acquire())
            .await
            .unwrap()
            .unwrap();
        drop(ready);
        drop(request(false, 200).await.unwrap());
        drop(reader);
    }
    task.abort();
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use serde_json::json;

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for &(k, v) in pairs {
            map.append(
                header::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                header::HeaderValue::from_str(v).unwrap(),
            );
        }
        map
    }

    #[test]
    fn dispatch_handles_modern_notifications_responses_versions_and_invalid_ids() {
        let (_dir, server) = super::super::tests::test_server(None);
        let send = |hdrs: &[(&str, &str)], body: Value| {
            dispatch(&server, &headers(hdrs), body.to_string().as_bytes())
        };

        // 2026-07-28 notifications without params._meta return 202 with empty body.
        let notif =
            json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}});
        assert_eq!(
            send(
                &[
                    ("mcp-protocol-version", protocol::CURRENT),
                    ("mcp-method", "notifications/cancelled")
                ],
                notif.clone()
            ),
            (Status::ACCEPTED, None)
        );
        assert_eq!(
            send(
                &[("mcp-protocol-version", protocol::CURRENT)],
                notif.clone()
            ),
            (Status::ACCEPTED, None)
        );
        // Header mismatch on notification returns 400 with NO JSON-RPC error body.
        assert_eq!(
            send(
                &[
                    ("mcp-protocol-version", protocol::CURRENT),
                    ("mcp-method", "ping")
                ],
                notif
            ),
            (Status::BAD_REQUEST, None)
        );

        // JSON-RPC responses with 2026-07-28 version header return 202 and never receive a reply.
        let response = json!({"jsonrpc":"2.0","id":1,"result":{}});
        assert_eq!(
            send(
                &[("mcp-protocol-version", protocol::CURRENT)],
                response.clone()
            ),
            (Status::ACCEPTED, None)
        );
        assert_eq!(
            send(
                &[
                    ("mcp-protocol-version", protocol::CURRENT),
                    ("mcp-method", "ping")
                ],
                response
            ),
            (Status::BAD_REQUEST, None)
        );

        // Unsupported protocol version returns -32022 even on server/discover without Mcp-Method.
        let discover = json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "server/discover",
            "params": {
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2099-01-01",
                    "io.modelcontextprotocol/clientCapabilities": {}
                }
            }
        });
        let (status, err) = send(&[("mcp-protocol-version", "2099-01-01")], discover.clone());
        assert_eq!(status, Status::BAD_REQUEST);
        let err = err.unwrap();
        assert_eq!(err["id"], 7);
        assert_eq!(err["error"]["code"], -32022);
        assert!(err["error"]["data"]["supported"].is_array());

        // Valid header + unsupported body _meta version also returns -32022 (symmetric).
        for header_version in [protocol::CURRENT, "2025-11-25"] {
            let (status, err) = send(
                &[
                    ("mcp-protocol-version", header_version),
                    ("mcp-method", "server/discover"),
                ],
                discover.clone(),
            );
            assert_eq!(status, Status::BAD_REQUEST);
            let err = err.unwrap();
            assert_eq!(err["id"], 7);
            assert_eq!(err["error"]["code"], -32022);
            assert_eq!(err["error"]["data"]["requested"], "2099-01-01");
        }

        // Malformed JSON-RPC id is sanitized to null in header/version error responses.
        let bad_id = json!({"jsonrpc":"2.0","id":[1,2],"method":"ping"});
        let (status, err) = send(&[("mcp-protocol-version", protocol::CURRENT)], bad_id);
        assert_eq!(status, Status::BAD_REQUEST);
        let err = err.unwrap();
        assert_eq!(err["id"], Value::Null);
        assert_eq!(err["error"]["code"], -32020);
    }

    #[test]
    fn accept_header_and_localhost_config_edge_cases() {
        assert!(accepts_json(&headers(&[])));
        assert!(accepts_json(&headers(&[(
            "accept",
            "application/json, text/event-stream"
        )])));
        assert!(!accepts_json(&headers(&[(
            "accept",
            "application/json; Q=0"
        )])));
        assert!(!accepts_json(&headers(&[(
            "accept",
            "application/json; q=0, */*"
        )])));
        assert!(accepts_json(&headers(&[(
            "accept",
            "*/*; q=0, application/json"
        )])));
        assert!(accepts_json(&headers(&[(
            "accept",
            "application/*; q=0.5"
        )])));

        let cfg = Config::new("LOCALHOST:8787").unwrap();
        assert_eq!(cfg.bind.to_string(), "127.0.0.1:8787");
    }

    #[test]
    fn local_origin_normalizes_default_http_port_80() {
        let make = |addr: &str| {
            let parsed: SocketAddr = addr.parse().unwrap();
            let (_dir, server) = super::super::tests::test_server(None);
            (
                _dir,
                Service {
                    server,
                    token: None,
                    hosts: allowed_hosts(parsed),
                    port_80: parsed.port() == 80,
                    capacity: Arc::new(Semaphore::new(1)),
                },
            )
        };

        let (_d4, v4) = make("127.0.0.1:80");
        assert!(v4.local(&headers(&[
            ("host", "localhost:80"),
            ("origin", "http://localhost")
        ])));
        assert!(v4.local(&headers(&[
            ("host", "localhost"),
            ("origin", "http://localhost:80")
        ])));
        assert!(v4.local(&headers(&[
            ("host", "127.0.0.1:80"),
            ("origin", "http://127.0.0.1")
        ])));
        assert!(!v4.local(&headers(&[
            ("host", "localhost:80"),
            ("origin", "http://127.0.0.1")
        ])));
        assert!(!v4.local(&headers(&[
            ("host", "localhost:80"),
            ("origin", "https://localhost")
        ])));
        assert!(!v4.local(&headers(&[
            ("host", "localhost:80"),
            ("origin", "http://localhost:8080")
        ])));
        assert!(!v4.local(&headers(&[
            ("host", "localhost:80"),
            ("origin", "http://localhost/path")
        ])));

        let (_d6, v6) = make("[::1]:80");
        assert!(v6.local(&headers(&[
            ("host", "[::1]:80"),
            ("origin", "http://[::1]")
        ])));
        assert!(v6.local(&headers(&[
            ("host", "[::1]"),
            ("origin", "http://[::1]:80")
        ])));

        let (_d8787, non80) = make("127.0.0.1:8787");
        assert!(non80.local(&headers(&[
            ("host", "localhost:8787"),
            ("origin", "http://localhost:8787")
        ])));
        assert!(!non80.local(&headers(&[
            ("host", "localhost:8787"),
            ("origin", "http://localhost")
        ])));
        assert!(!non80.local(&headers(&[
            ("host", "localhost:8787"),
            ("origin", "http://localhost:80")
        ])));
        assert!(!non80.local(&headers(&[
            ("host", "127.0.0.1:8787"),
            ("origin", "http://127.0.0.1:8787:80")
        ])));
        assert!(!v4.local(&headers(&[
            ("host", "localhost:80"),
            ("origin", "http://localhost:80:80")
        ])));
    }

    #[tokio::test]
    async fn length_limit_error_maps_distinctly() {
        let err = to_bytes(axum::body::Body::from(vec![0u8; 8]), 4)
            .await
            .unwrap_err();
        assert!(is_length_limit(&err), "{err}");
    }
}
