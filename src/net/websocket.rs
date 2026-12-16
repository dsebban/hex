//! One blocking WebSocket over the platform's TLS and the proxy the computer
//! uses, for services that only speak WebSocket (Labs › English dictation
//! with Speechify).
//!
//! Like [`super::agent`], it trusts the platform's roots and goes through
//! [`super::proxy_for`]'s proxy, tunnelling with HTTP `CONNECT`. A SOCKS proxy
//! or one that needs a sign-in is refused with a reason a person can read.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use tungstenite::client::IntoClientRequest;
use tungstenite::http::HeaderValue;

/// A connected WebSocket.
pub type Socket = tungstenite::WebSocket<native_tls::TlsStream<TcpStream>>;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Opens `url` (`wss://` only) with `headers` added to the handshake, waiting
/// at most `io_timeout` for each read or write afterwards.
pub fn connect(
    url: &str,
    headers: &[(&str, &str)],
    io_timeout: Duration,
) -> Result<Socket, String> {
    let parsed = url::Url::parse(url).map_err(|error| format!("bad address ({error})"))?;
    let host = parsed
        .host_str()
        .filter(|_| parsed.scheme() == "wss")
        .ok_or("only wss:// addresses are supported")?
        .to_owned();
    let port = parsed.port().unwrap_or(443);
    let tcp = match super::proxy_for(url) {
        Some(proxy) => through(&proxy, &host, port)?,
        None => dial(&host, port)?,
    };
    tcp.set_read_timeout(Some(io_timeout))
        .and_then(|()| tcp.set_write_timeout(Some(io_timeout)))
        .map_err(|error| format!("the connection failed ({error})"))?;
    let tls = native_tls::TlsConnector::new()
        .map(|connector| connector.connect(&host, tcp))
        .map_err(|error| format!("the secure connection failed ({error})"))?
        .map_err(|error| {
            format!("the certificate isn't trusted or the secure connection failed ({error})")
        })?;
    let mut request = url
        .into_client_request()
        .map_err(|error| format!("bad address ({error})"))?;
    for (name, value) in headers {
        let header = tungstenite::http::HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| format!("bad {name} header"))?;
        let value = HeaderValue::from_str(value).map_err(|_| format!("bad {name} header"))?;
        request.headers_mut().insert(header, value);
    }
    let (socket, _) = tungstenite::client::client(request, tls).map_err(|error| match error {
        tungstenite::HandshakeError::Failure(tungstenite::Error::Http(response)) => {
            format!("the server answered HTTP {}", response.status().as_u16())
        }
        error => format!("the WebSocket handshake failed ({error})"),
    })?;
    Ok(socket)
}

/// A direct connection to the first of `host`'s addresses that answers.
fn dial(host: &str, port: u16) -> Result<TcpStream, String> {
    let addresses = (host, port)
        .to_socket_addrs()
        .map_err(|_| "the name couldn't be looked up (DNS)".to_string())?;
    let mut last = "the name has no addresses".to_string();
    for address in addresses {
        match TcpStream::connect_timeout(&address, CONNECT_TIMEOUT) {
            Ok(stream) => return Ok(stream),
            Err(error) => last = format!("the connection failed ({error})"),
        }
    }
    Err(last)
}

/// A tunnel to `host:port` through an HTTP proxy.
fn through(proxy: &ureq::Proxy, host: &str, port: u16) -> Result<TcpStream, String> {
    if !matches!(proxy.protocol(), ureq::ProxyProtocol::Http) {
        return Err("only an HTTP proxy can carry this connection".into());
    }
    if proxy.username().is_some() {
        return Err("the proxy needs a sign-in Hex can't give".into());
    }
    let mut stream = dial(proxy.host(), proxy.port())?;
    stream
        .set_read_timeout(Some(CONNECT_TIMEOUT))
        .map_err(|error| format!("the proxy connection failed ({error})"))?;
    write!(
        stream,
        "CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n"
    )
    .map_err(|error| format!("the proxy connection failed ({error})"))?;
    let mut reader = BufReader::new(&stream);
    let mut status = String::new();
    reader
        .read_line(&mut status)
        .map_err(|error| format!("the proxy didn't answer ({error})"))?;
    if status.split_whitespace().nth(1) != Some("200") {
        return Err(format!("the proxy refused ({})", status.trim()));
    }
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => return Err("the proxy closed the connection".into()),
            Ok(_) if line == "\r\n" || line == "\n" => break,
            Ok(_) => {}
            Err(error) => return Err(format!("the proxy didn't answer ({error})")),
        }
    }
    // The proxy sends nothing after its headers until the TLS handshake, so
    // the reader has buffered nothing past them.
    drop(reader);
    Ok(stream)
}
