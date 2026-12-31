use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::source::TileError;

/// Pluggable HTTP transport interface for tile fetching.
pub trait HttpTransport: Send + Sync + 'static {
    fn fetch(&self, url: &str) -> Result<Vec<u8>, TileError>;
}

/// Standard production HTTP/HTTPS transport using pure-Rust `ureq` + `rustls` when the
/// `network` feature is enabled (gracefully returns an offline transport error when disabled).
#[derive(Debug, Clone)]
pub struct StandardHttpTransport {
    user_agent: String,
    timeout_ms: u64,
    headers: Vec<(String, String)>,
    #[cfg(feature = "network")]
    agent: ureq::Agent,
}

impl Default for StandardHttpTransport {
    fn default() -> Self {
        let timeout_ms = 10_000;
        let user_agent =
            "StrataEarth/0.1 (SlippyTileStreaming; https://github.com/strataui)".to_string();
        #[cfg(feature = "network")]
        let agent = Self::build_http_agent(timeout_ms, &user_agent);
        Self {
            user_agent,
            timeout_ms,
            headers: Vec::new(),
            #[cfg(feature = "network")]
            agent,
        }
    }
}

impl StandardHttpTransport {
    #[cfg(feature = "network")]
    fn build_http_agent(timeout_ms: u64, user_agent: &str) -> ureq::Agent {
        let total = std::time::Duration::from_millis(timeout_ms);
        let connect = std::time::Duration::from_millis(timeout_ms.min(5_000));
        ureq::AgentBuilder::new()
            .timeout_connect(connect)
            .timeout_read(total)
            .timeout(total)
            .max_idle_connections(64)
            .max_idle_connections_per_host(16)
            .user_agent(user_agent)
            .build()
    }

    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_user_agent(mut self, ua: impl Into<String>) -> Self {
        self.user_agent = ua.into();
        #[cfg(feature = "network")]
        {
            self.agent = Self::build_http_agent(self.timeout_ms, &self.user_agent);
        }
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        #[cfg(feature = "network")]
        {
            self.agent = Self::build_http_agent(self.timeout_ms, &self.user_agent);
        }
        self
    }

    /// Adds a custom HTTP header sent on every tile request (e.g., `Authorization`, `x-api-key`, `Referer`).
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Replaces or sets custom HTTP headers sent on every tile request.
    pub fn with_headers<K, V>(mut self, headers: impl IntoIterator<Item = (K, V)>) -> Self
    where
        K: Into<String>,
        V: Into<String>,
    {
        self.headers = headers
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect();
        self
    }
}

impl HttpTransport for StandardHttpTransport {
    fn fetch(&self, url: &str) -> Result<Vec<u8>, TileError> {
        #[cfg(feature = "network")]
        {
            let mut req = self.agent.get(url).set(
                "Accept",
                "image/png,image/jpeg,image/webp,application/json,*/*",
            );
            for (name, val) in &self.headers {
                req = req.set(name, val);
            }
            let resp = req.call().map_err(|e| {
                TileError::Transport(format!("HTTP/HTTPS fetch failed for {url}: {e}"))
            })?;

            use std::io::Read;
            let mut bytes = Vec::with_capacity(32 * 1024);
            resp.into_reader()
                .take(32 * 1024 * 1024)
                .read_to_end(&mut bytes)
                .map_err(|e| {
                    TileError::Transport(format!("HTTP read body failed for {url}: {e}"))
                })?;
            Ok(bytes)
        }
        #[cfg(not(feature = "network"))]
        {
            let _ = (&self.user_agent, self.timeout_ms, &self.headers);
            Err(TileError::Transport(format!(
                "HTTP/HTTPS transport disabled for {url} (compile strata-earth with the `network` feature or supply a custom HttpTransport)"
            )))
        }
    }
}

/// Memory-backed mock HTTP transport for fast, deterministic unit testing.
#[allow(clippy::type_complexity)]
#[derive(Debug, Clone, Default)]
pub struct MockHttpTransport {
    responses: Arc<Mutex<HashMap<String, Result<Vec<u8>, String>>>>,
    requests: Arc<Mutex<Vec<String>>>,
}

impl MockHttpTransport {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_response(&self, url: impl Into<String>, bytes: Vec<u8>) {
        self.responses.lock().unwrap().insert(url.into(), Ok(bytes));
    }

    pub fn set_error(&self, url: impl Into<String>, error: impl Into<String>) {
        self.responses
            .lock()
            .unwrap()
            .insert(url.into(), Err(error.into()));
    }

    pub fn requested_urls(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

impl HttpTransport for MockHttpTransport {
    fn fetch(&self, url: &str) -> Result<Vec<u8>, TileError> {
        self.requests.lock().unwrap().push(url.to_string());
        let map = self.responses.lock().unwrap();
        match map.get(url) {
            Some(Ok(bytes)) => Ok(bytes.clone()),
            Some(Err(err)) => Err(TileError::Transport(err.clone())),
            None => Err(TileError::Transport(format!("404 Not Found: {url}"))),
        }
    }
}

/// Statistics for network tile streaming operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NetworkTileStats {
    pub network_requests: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub disk_cache_hits: u64,
    pub decode_errors: u64,
    pub cancelled_requests: u64,
}

