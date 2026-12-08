use super::shard_cache::ShardCache;
use super::shard_retrieval_stats::RetrievalReason;
use crate::{
    error::{Result, WebshartError},
    FileInfo,
};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;
use tokio::runtime::Runtime;

pub(crate) fn file_http_client() -> Result<reqwest::Client> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

    if let Some(client) = CLIENT.get() {
        return Ok(client.clone());
    }

    let client = reqwest::Client::builder()
        .pool_idle_timeout(Duration::from_secs(30))
        .pool_max_idle_per_host(8)
        .build()
        .map_err(WebshartError::from)?;

    let _ = CLIENT.set(client);
    Ok(CLIENT.get().expect("HTTP client initialized").clone())
}

fn read_local_member(path: &Path, file_info: &FileInfo) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    file.seek(SeekFrom::Start(file_info.offset))?;
    let mut data = vec![0u8; file_info.length as usize];
    file.read_exact(&mut data)?;
    Ok(data)
}

pub(super) fn read_indexed_member(
    tar_path: &str,
    file_info: &FileInfo,
    is_remote: bool,
    token: Option<&str>,
    cache: Option<&ShardCache>,
    runtime: &Runtime,
) -> Result<Vec<u8>> {
    if !is_remote {
        return read_local_member(Path::new(tar_path), file_info);
    }
    if let Some(cache) = cache {
        let name = tar_path.rsplit('/').next().unwrap_or(tar_path);
        match runtime.block_on(cache.lock_shard_for_reading(name)) {
            Ok(_lease) => {
                cache.retrieval.lookup(RetrievalReason::Read, true);
                runtime.block_on(cache.touch_shard(name));
                return read_local_member(&cache.get_cached_shard_path(name), file_info);
            }
            Err(WebshartError::CacheMiss(_)) => {
                cache.retrieval.lookup(RetrievalReason::Read, false)
            }
            Err(error) => return Err(error),
        }
    }
    runtime.block_on(read_remote_range(
        tar_path,
        token,
        file_info.offset,
        file_info.length,
    ))
}

pub(crate) async fn read_remote_range(
    url: &str,
    token: Option<&str>,
    offset: u64,
    length: u64,
) -> Result<Vec<u8>> {
    if length == 0 {
        return Ok(Vec::new());
    }
    let seat = crate::hub_tokens::resolve(token, url);
    if let Some(file) = crate::xet::resolve(url, seat.as_deref()).await? {
        return crate::xet::client()?
            .read_range(&file, offset, length)
            .await;
    }
    let end = offset
        .checked_add(length - 1)
        .ok_or_else(|| WebshartError::InvalidShardFormat("Byte range overflow".into()))?;
    let mut request = file_http_client()?
        .get(url)
        .header("Range", format!("bytes={offset}-{end}"))
        .timeout(Duration::from_secs(60));
    if let Some(token) = seat.as_deref() {
        request = request.bearer_auth(token);
    }
    let response = request.send().await?;
    if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
        return Err(WebshartError::RateLimited);
    }
    let mut response = response.error_for_status()?;
    let expected_range = format!("bytes {offset}-{end}/");
    if response.status() != reqwest::StatusCode::PARTIAL_CONTENT
        || !response
            .headers()
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.starts_with(&expected_range))
    {
        return Err(WebshartError::InvalidShardFormat(
            "Remote server did not honor the requested byte range".into(),
        ));
    }
    let mut data = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if data.len() as u64 + chunk.len() as u64 > length {
            return Err(WebshartError::InvalidShardFormat(
                "Remote byte range exceeds requested length".into(),
            ));
        }
        data.extend_from_slice(&chunk);
    }
    if data.len() as u64 != length {
        return Err(WebshartError::InvalidShardFormat(
            "Remote byte range was truncated".into(),
        ));
    }
    Ok(data)
}
