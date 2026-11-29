//! Scoped credentials shared by native requests and their Python callers.
use pyo3::{exceptions::PyValueError, prelude::*};
use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{LazyLock, Mutex},
};
use url::{Origin, Url};

const PREFIX: &str = "webshart-pool:";
static POOLS: LazyLock<Mutex<HashMap<String, Seats>>> = LazyLock::new(Default::default);

struct Seats {
    origin: Origin,
    tokens: Vec<String>,
    next: usize,
}

#[pyclass(frozen)]
pub struct HubTokenPool {
    #[pyo3(get)]
    handle: String,
}

#[pymethods]
impl HubTokenPool {
    #[new]
    #[pyo3(signature = (tokens, *, endpoint="https://huggingface.co", start_index=0))]
    fn new(tokens: Vec<String>, endpoint: &str, start_index: usize) -> PyResult<Self> {
        if tokens.is_empty() || tokens.iter().any(|s| s.trim().is_empty()) {
            return Err(PyValueError::new_err("Expected nonempty Hub tokens"));
        }
        let url =
            Url::parse(endpoint).map_err(|_| PyValueError::new_err("Invalid Hub endpoint"))?;
        if !matches!(url.scheme(), "http" | "https") || url.host().is_none() {
            return Err(PyValueError::new_err("Expected an HTTP(S) Hub endpoint"));
        }
        let handle = format!("{PREFIX}{:032x}", rand::random::<u128>());
        let seats = Seats {
            origin: url.origin(),
            next: start_index % tokens.len(),
            tokens,
        };
        POOLS.lock().unwrap().insert(handle.clone(), seats);
        Ok(Self { handle })
    }

    fn token_for(&self, url: &str) -> Option<String> {
        resolve(Some(&self.handle), url).map(Cow::into_owned)
    }
}

impl Drop for HubTokenPool {
    fn drop(&mut self) {
        POOLS.lock().unwrap().remove(&self.handle);
    }
}

pub(crate) fn resolve<'a>(token: Option<&'a str>, url: &str) -> Option<Cow<'a, str>> {
    let token = token?;
    if !token.starts_with(PREFIX) {
        return Some(Cow::Borrowed(token));
    }
    let origin = Url::parse(url).ok()?.origin();
    let mut pools = POOLS.lock().unwrap();
    let seats = pools.get_mut(token)?;
    if origin != seats.origin {
        return None;
    }
    let selected = seats.tokens[seats.next].clone();
    seats.next = (seats.next + 1) % seats.tokens.len();
    Some(Cow::Owned(selected))
}

#[pyfunction]
pub(crate) fn _hub_request_token(token: Option<&str>, url: &str) -> Option<String> {
    resolve(token, url).map(Cow::into_owned)
}
