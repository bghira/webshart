use crate::dataloader::shard_cache::ShardCache;
use crate::dataloader::shard_retrieval_stats::RetrievalReason;
use crate::error::{Result, WebshartError};
use crate::metadata::ShardMetadata;
use crate::metadata_resolver::MetadataResolver;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::runtime::Runtime;

const RESIDENT_SHARD_METADATA_LIMIT: usize = 8;

/// Shard statistics retained after eviction for listing and seeking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShardSummary {
    pub num_files: usize,
    num_samples: usize,
    size: u64,
}

/// Represents a discovered shard pair (tar + json)
#[derive(Debug, Clone)]
pub struct ShardPair {
    /// Base name without extension (e.g., "data-0000")
    pub name: String,
    /// Path/URL to the tar file
    pub tar_path: String,
    /// Path/URL to the json file
    pub json_path: String,
    /// Loaded metadata (lazy loaded)
    pub metadata: Option<Arc<ShardMetadata>>,
    pub(crate) metadata_summary: Option<ShardSummary>,
    exported_metadata_path: Option<PathBuf>,
}

/// Represents a discovered dataset with all its shards
#[derive(Debug, Clone)]
pub struct DiscoveredDataset {
    pub name: String,
    pub subfolder: Option<String>,
    pub is_remote: bool,
    pub shards: Vec<ShardPair>,
    discovery_token: Option<String>,
    cached_total_size: Option<u64>,
    cached_total_files: Option<usize>,
    pub metadata_source: Option<String>,
    pub(crate) catalogue_digest: Option<String>,
    runtime: Arc<Runtime>,
    /// Optional cache directory for metadata
    cache_dir: Option<PathBuf>,
    metadata_recency: VecDeque<usize>,
    /// Track if we've hit rate limits
    rate_limit_delay: Option<Duration>,
    pub shard_cache: Option<Arc<ShardCache>>,
}

impl DiscoveredDataset {
    fn field_rename(
        &mut self,
        old_name: &str,
        new_name: &str,
        overwrite: bool,
        destination: Option<PathBuf>,
    ) -> PyResult<usize> {
        crate::field_rename::validate_field_names(old_name, new_name)?;
        if old_name == new_name {
            return Ok(0);
        }
        if destination.is_none()
            && self
                .shards
                .iter()
                .any(|shard| shard.json_path.starts_with("http"))
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Remote metadata cannot be rewritten in place; provide a local destination directory and upload the rewritten indexes separately",
            ));
        }
        let destination = destination.map(std::path::absolute).transpose()?;
        let resolver = MetadataResolver::new(
            self.metadata_source.clone(),
            self.discovery_token.clone(),
            self.runtime.clone(),
        );
        let mut staged = Vec::new();
        let mut updated = 0;
        for (shard_index, shard) in self.shards.iter().enumerate() {
            let output_path = if let Some(destination) = &destination {
                if Path::new(&shard.name)
                    .components()
                    .any(|component| !matches!(component, std::path::Component::Normal(_)))
                {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Unsafe shard name for metadata export: {}",
                        shard.name
                    )));
                }
                destination.join(format!("{}.json", shard.name))
            } else {
                fs::canonicalize(&shard.json_path)?
            };
            let mut metadata = self
                .runtime
                .block_on(resolver.load_metadata_value(&shard.json_path))?;
            let count = crate::field_rename::rename_fields(
                &mut metadata,
                old_name,
                new_name,
                overwrite,
                &shard.name,
            )?;
            if count == 0 && destination.is_none() {
                continue;
            }
            let parent = output_path.parent().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "Metadata path must have a parent directory",
                )
            })?;
            fs::create_dir_all(parent)?;
            let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
            if output_path.exists() {
                temporary
                    .as_file()
                    .set_permissions(fs::metadata(&output_path)?.permissions())?;
            }
            {
                let mut writer = BufWriter::new(temporary.as_file_mut());
                serde_json::to_writer(&mut writer, &metadata).map_err(WebshartError::from)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
            serde_json::from_value::<crate::metadata::ShardMetadataFormat>(metadata)
                .map_err(WebshartError::from)?;
            temporary.as_file().sync_all()?;
            staged.push((shard_index, temporary.into_temp_path(), output_path));
            updated += count;
        }
        for (shard_index, temporary, output_path) in staged {
            if destination.is_none() {
                if let Some(cache_path) =
                    self.get_cached_metadata_path(&self.shards[shard_index].name)
                {
                    if cache_path != output_path {
                        match fs::remove_file(cache_path) {
                            Ok(()) => {}
                            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                            Err(error) => return Err(error.into()),
                        }
                    }
                }
            }
            temporary
                .persist(&output_path)
                .map_err(|error| error.error)?;
            if self.catalogue_digest.is_some() {
                continue;
            }
            let shard = &mut self.shards[shard_index];
            shard.metadata = None;
            shard.metadata_summary = None;
            shard.exported_metadata_path = None;
            shard.json_path = output_path.to_string_lossy().into_owned();
            self.metadata_recency.retain(|&index| index != shard_index);
        }
        if let Some(destination) = destination.filter(|_| self.catalogue_digest.is_none()) {
            self.metadata_source = Some(destination.to_string_lossy().into_owned());
            self.cache_dir = None;
        }
        Ok(updated)
    }

    /// Get total number of shards
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Get the HuggingFace token if available
    pub fn get_hf_token(&self) -> Option<String> {
        self.discovery_token.clone()
    }

    pub(crate) fn metadata_cache_dir(&self) -> Option<PathBuf> {
        self.cache_dir.clone()
    }

    pub(crate) fn replace_shard_metadata(
        &mut self,
        shard_index: usize,
        metadata: ShardMetadata,
        exported_metadata_path: Option<PathBuf>,
    ) -> Result<()> {
        if exported_metadata_path.is_none() {
            self.save_metadata_to_cache(&self.shards[shard_index].name, &metadata)?;
        }
        self.shards[shard_index].exported_metadata_path = exported_metadata_path;
        self.cache_shard_metadata(shard_index, metadata)?;
        Ok(())
    }

    fn cache_shard_metadata(&mut self, shard_index: usize, metadata: ShardMetadata) -> Result<()> {
        let shard = &mut self.shards[shard_index];
        let summary = ShardSummary {
            num_files: metadata.num_files(),
            num_samples: metadata.num_samples(),
            size: metadata.filesize,
        };
        if self.catalogue_digest.is_some() && shard.metadata_summary != Some(summary) {
            return Err(WebshartError::InvalidShardFormat(format!(
                "Index does not match the published TAR catalogue for {}",
                shard.name
            )));
        }
        shard.metadata_summary = Some(summary);
        shard.metadata = Some(Arc::new(metadata));
        self.touch_shard_metadata(shard_index);
        Ok(())
    }

    fn touch_shard_metadata(&mut self, shard_index: usize) {
        self.metadata_recency.retain(|&index| index != shard_index);
        if self.metadata_recency.len() == RESIDENT_SHARD_METADATA_LIMIT {
            let evicted = self.metadata_recency.pop_front().unwrap();
            self.shards[evicted].metadata = None;
        }
        self.metadata_recency.push_back(shard_index);
    }

    pub async fn enable_shard_cache(
        &mut self,
        location: PathBuf,
        cache_limit_gb: f64,
        parallel_downloads: usize,
    ) -> Result<()> {
        let location = match &self.catalogue_digest {
            Some(digest) => location.join(digest),
            None => location,
        };
        let mut cache = ShardCache::new(location, cache_limit_gb, parallel_downloads);
        cache.ensure_cache_dir().await?;
        cache.initialize_from_disk().await?;
        self.shard_cache = Some(Arc::new(cache));
        Ok(())
    }

    /// Enable metadata caching and optionally pre-load some shards
    pub fn enable_metadata_cache(
        &mut self,
        cache_location: &str,
        init_shard_count: usize,
    ) -> Result<()> {
        let cache_path = PathBuf::from(cache_location);

        // Create cache directory if it doesn't exist
        if !cache_path.exists() {
            fs::create_dir_all(&cache_path)?;
        }

        // Create a subdirectory for this dataset
        let dataset_cache = cache_path.join(self.get_cache_key()?);
        if !dataset_cache.exists() {
            fs::create_dir_all(&dataset_cache)?;
        }

        self.cache_dir = Some(dataset_cache);

        // Pre-load initial shards
        if init_shard_count > 0 {
            log::debug!(
                "Pre-loading {} shard metadata...",
                init_shard_count.min(self.shards.len())
            );
            let count = init_shard_count.min(self.shards.len());

            for i in 0..count {
                match self.ensure_shard_metadata(i) {
                    Ok(_) => {
                        log::debug!("Loaded metadata for shard {}/{}", i + 1, count);
                    }
                    Err(e) => {
                        eprintln!(
                            "[webshart] Warning: Failed to load metadata for shard {}: {}",
                            i, e
                        );
                        // Check if it's a rate limit error
                        if let WebshartError::RateLimited = e {
                            // Stop pre-loading if we hit rate limit
                            println!("[webshart] Rate limited, stopping pre-load");
                            break;
                        }
                    }
                }

                // Add small delay between requests to be nice to the server
                if i < count - 1 && self.is_remote {
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }

        Ok(())
    }

    /// An index can select different members of the very same TAR. Never read
    /// legacy cache directories whose provenance cannot be determined.
    fn get_cache_key(&self) -> Result<String> {
        use sha2::{Digest, Sha256};

        // Relative local paths in different working directories may share a
        // cache root. Preserve remote repository names and URL prefixes verbatim.
        let local_identity = |path: &str| {
            fs::canonicalize(path)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| path.to_owned())
        };
        let source = if self.is_remote {
            self.name.clone()
        } else {
            local_identity(&self.name)
        };
        let metadata = self.metadata_source.as_deref().map(|value| {
            if value.starts_with("http") {
                value.to_owned()
            } else {
                local_identity(value)
            }
        });
        let identity = serde_json::to_vec(&(
            self.is_remote,
            &source,
            &self.subfolder,
            metadata,
            &self.catalogue_digest,
        ))?;
        let digest = crate::digest_to_hex(Sha256::digest(identity));
        let label: String = Path::new(&source)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("dataset")
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
            .take(48)
            .collect();
        Ok(format!("metadata-v2-{label}-{digest}"))
    }

    /// Get cached metadata path for a shard
    fn get_cached_metadata_path(&self, shard_name: &str) -> Option<PathBuf> {
        self.cache_dir
            .as_ref()
            .map(|dir| dir.join(format!("{}.json", shard_name)))
    }

    /// Load metadata from cache if available
    fn load_cached_metadata(&self, shard_name: &str) -> Option<ShardMetadata> {
        let cache_path = self.get_cached_metadata_path(shard_name)?;

        if cache_path.exists() {
            match fs::read_to_string(&cache_path) {
                Ok(content) => {
                    match crate::metadata::parse_index_json(&content) {
                        Ok(metadata) => {
                            log::debug!("Loaded metadata for {} from cache", shard_name);
                            Some(metadata)
                        }
                        Err(e) => {
                            eprintln!(
                                "[webshart] Failed to parse cached metadata for {}: {}",
                                shard_name, e
                            );
                            // Remove corrupted cache file
                            let _ = fs::remove_file(&cache_path);
                            None
                        }
                    }
                }
                Err(e) => {
                    eprintln!(
                        "[webshart] Failed to read cached metadata for {}: {}",
                        shard_name, e
                    );
                    None
                }
            }
        } else {
            None
        }
    }

    /// Save metadata to cache
    fn save_metadata_to_cache(&self, shard_name: &str, metadata: &ShardMetadata) -> Result<()> {
        if let Some(cache_path) = self.get_cached_metadata_path(shard_name) {
            if let Some(parent) = cache_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let json = serde_json::to_string_pretty(metadata)?;
            fs::write(&cache_path, json)?;
            log::debug!("Cached metadata for {}", shard_name);
        }
        Ok(())
    }

    /// Get total number of files (requires loading all metadata)
    pub fn total_files(&mut self) -> Result<usize> {
        (0..self.num_shards()).try_fold(0, |total, index| {
            Ok(total + self.shard_metadata_summary(index)?.num_files)
        })
    }

    /// Get total size (requires loading all metadata)
    pub fn total_size(&mut self) -> Result<u64> {
        (0..self.num_shards()).try_fold(0, |total, index| {
            Ok(total + self.shard_metadata_summary(index)?.size)
        })
    }

    fn shard_metadata_summary(&mut self, shard_index: usize) -> Result<ShardSummary> {
        if let Some(summary) = self
            .shards
            .get(shard_index)
            .and_then(|shard| shard.metadata_summary)
        {
            return Ok(summary);
        }
        self.ensure_shard_metadata(shard_index)?;
        Ok(self.shards[shard_index].metadata_summary.unwrap())
    }

    /// Get quick stats from cached values (instant, no metadata loading)
    pub fn quick_stats(&self) -> (Option<u64>, Option<usize>) {
        (self.cached_total_size, self.cached_total_files)
    }

    /// Ensure metadata is loaded for a specific shard
    pub fn ensure_shard_metadata(&mut self, shard_index: usize) -> Result<()> {
        let shard = self.shards.get(shard_index).ok_or_else(|| {
            WebshartError::InvalidShardFormat(format!(
                "File index {} out of range for shard {}",
                shard_index, self.name
            ))
        })?;
        if shard.metadata.is_some() {
            self.touch_shard_metadata(shard_index);
            return Ok(());
        }

        if let Some(path) = &shard.exported_metadata_path {
            let metadata = crate::metadata::parse_index_json(&fs::read_to_string(path)?)?;
            self.cache_shard_metadata(shard_index, metadata)?;
            return Ok(());
        }

        if let Some(cached) = self.load_cached_metadata(&shard.name) {
            self.cache_shard_metadata(shard_index, cached)?;
            return Ok(());
        }

        // Apply rate limit delay if needed
        if let Some(delay) = self.rate_limit_delay {
            println!("[webshart] Rate limit delay: {:?}", delay);
            std::thread::sleep(delay);
            // Reset delay after using it
            self.rate_limit_delay = None;
        }

        let discovery = DatasetDiscovery::with_runtime(self.runtime.clone())
            .with_optional_token(self.discovery_token.clone());

        // Use block_in_place to avoid blocking the async runtime
        let result = tokio::task::block_in_place(|| {
            if shard.json_path.starts_with("http") {
                self.runtime
                    .block_on(discovery.load_remote_metadata(&shard.json_path))
            } else {
                self.runtime
                    .block_on(discovery.load_local_metadata(&shard.json_path))
            }
        });

        match result {
            Ok(metadata) => {
                self.cache_shard_metadata(shard_index, metadata)?;
                let shard = &self.shards[shard_index];
                let _ = self.save_metadata_to_cache(&shard.name, shard.metadata.as_ref().unwrap());
                Ok(())
            }
            Err(e) => {
                // Check if it's a rate limit error
                if let WebshartError::RateLimited = e {
                    // Set exponential backoff delay
                    let current_delay = self.rate_limit_delay.unwrap_or(Duration::from_secs(1));
                    self.rate_limit_delay = Some(current_delay * 2);
                    println!(
                        "[webshart] Rate limited, next delay will be {:?}",
                        self.rate_limit_delay
                    );
                }
                Err(e)
            }
        }
    }

    /// Clear the metadata cache for this dataset
    pub fn clear_cache(&self) -> Result<()> {
        if let Some(cache_dir) = &self.cache_dir {
            if cache_dir.exists() {
                fs::remove_dir_all(cache_dir)?;
                println!("[webshart] Cleared metadata cache for {}", self.name);
            }
        }
        Ok(())
    }

    /// Get cache statistics
    pub fn cache_stats(&self) -> Result<(usize, u64)> {
        if let Some(cache_dir) = &self.cache_dir {
            let mut count = 0;
            let mut total_size = 0u64;

            if cache_dir.exists() {
                for entry in fs::read_dir(cache_dir)? {
                    let entry = entry?;
                    if entry.path().extension().and_then(|s| s.to_str()) == Some("json") {
                        count += 1;
                        total_size += entry.metadata()?.len();
                    }
                }
            }

            Ok((count, total_size))
        } else {
            Ok((0, 0))
        }
    }

    /// Find which shard contains a file by global index (loads metadata as needed)
    pub fn find_shard_for_file(&mut self, file_index: usize) -> Result<Option<(usize, usize)>> {
        let mut current_offset = 0;

        for shard_idx in 0..self.shards.len() {
            let num_files = self.shard_metadata_summary(shard_idx)?.num_files;
            if file_index < current_offset + num_files {
                return Ok(Some((shard_idx, file_index - current_offset)));
            }
            current_offset += num_files;
        }

        Ok(None)
    }

    /// Open a shard for reading
    pub fn open_shard(&mut self, shard_index: usize) -> Result<ShardReader> {
        // Ensure metadata is loaded
        self.ensure_shard_metadata(shard_index)?;

        if let Some(shard) = self.shards.get(shard_index) {
            if let Some(metadata) = &shard.metadata {
                ShardReader::new(
                    &shard.tar_path,
                    self.is_remote,
                    metadata.clone(),
                    self.discovery_token.clone(),
                    self.runtime.clone(),
                )
            } else {
                Err(WebshartError::InvalidShardFormat(
                    "Metadata not loaded".to_string(),
                ))
            }
        } else {
            Err(WebshartError::InvalidShardFormat(format!(
                "Shard index {} out of range",
                shard_index
            )))
        }
    }
}

/// Reader for accessing files within a shard
pub struct ShardReader {
    /// Path or URL to the tar file
    tar_location: String,

    /// Whether this is a remote shard
    is_remote: bool,

    /// Shard metadata
    metadata: Arc<ShardMetadata>,

    /// Optional HuggingFace token for remote access
    hf_token: Option<String>,

    /// Runtime for async operations
    runtime: Arc<Runtime>,
}

impl ShardReader {
    /// Create a new shard reader
    pub fn new(
        tar_location: &str,
        is_remote: bool,
        metadata: Arc<ShardMetadata>,
        hf_token: Option<String>,
        runtime: Arc<Runtime>,
    ) -> Result<Self> {
        Ok(Self {
            tar_location: tar_location.to_string(),
            is_remote,
            metadata,
            hf_token,
            runtime,
        })
    }

    /// Read a file by index within this shard
    pub fn read_file(&self, file_index: usize) -> Result<Vec<u8>> {
        if file_index >= self.metadata.num_files() {
            return Err(WebshartError::InvalidShardFormat(format!(
                "File index {} out of range for shard",
                file_index
            )));
        }

        // Use get_file_by_index to access files by numeric index
        let (filename, file_info) =
            self.metadata.get_file_by_index(file_index).ok_or_else(|| {
                WebshartError::InvalidShardFormat(format!(
                    "File index {} not found in metadata",
                    file_index
                ))
            })?;

        if self.is_remote {
            self.runtime.block_on(self.read_file_remote(
                &filename,
                file_info.offset,
                file_info.length,
            ))
        } else {
            self.read_file_local(&filename, file_info.offset, file_info.length)
        }
    }

    /// Read a logical sample by index within this shard, excluding paired JSON sidecars.
    pub fn read_sample(&self, sample_index: usize) -> Result<Vec<u8>> {
        let (filename, file_info) =
            self.metadata
                .get_sample_by_index(sample_index)
                .ok_or_else(|| {
                    WebshartError::InvalidShardFormat(format!(
                        "Sample index {} not found in metadata",
                        sample_index
                    ))
                })?;

        if self.is_remote {
            self.runtime.block_on(self.read_file_remote(
                &filename,
                file_info.offset,
                file_info.length,
            ))
        } else {
            self.read_file_local(&filename, file_info.offset, file_info.length)
        }
    }

    /// Read the paired JSON metadata sidecar for a logical sample, if present.
    pub fn read_sample_json(&self, sample_index: usize) -> Result<Option<Vec<u8>>> {
        let (_filename, file_info) =
            self.metadata
                .get_sample_by_index(sample_index)
                .ok_or_else(|| {
                    WebshartError::InvalidShardFormat(format!(
                        "Sample index {} not found in metadata",
                        sample_index
                    ))
                })?;

        if let (Some(json_path), Some(offset), Some(length)) = (
            file_info.json_path.as_deref(),
            file_info.json_offset,
            file_info.json_length,
        ) {
            if self.is_remote {
                self.runtime
                    .block_on(self.read_file_remote(json_path, offset, length))
                    .map(Some)
            } else {
                self.read_file_local(json_path, offset, length).map(Some)
            }
        } else {
            Ok(None)
        }
    }

    /// Read a file from remote tar archive using HTTP range requests
    async fn read_file_remote(&self, _filename: &str, offset: u64, length: u64) -> Result<Vec<u8>> {
        crate::dataloader::file_loading::read_remote_range(
            &self.tar_location,
            self.hf_token.as_deref(),
            offset,
            length,
        )
        .await
    }

    /// Read a file from local tar archive
    fn read_file_local(&self, filename: &str, offset: u64, length: u64) -> Result<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};

        let mut file = fs::File::open(&self.tar_location)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut buffer = vec![0u8; length as usize];
        file.read_exact(&mut buffer)?;

        // Debug: verify WEBP files
        if filename.ends_with(".webp") && buffer.len() >= 12 {
            let riff = &buffer[0..4];
            let webp = &buffer[8..12];
            if riff != b"RIFF" || webp != b"WEBP" {
                eprintln!(
                    "[webshart] Warning: {} doesn't look like a valid WEBP file",
                    filename
                );
            }
        }

        Ok(buffer)
    }

    /// Get list of filenames in this shard
    pub fn filenames(&self) -> Vec<String> {
        self.metadata.filenames()
    }

    /// Get list of logical sample filenames in this shard.
    pub fn sample_filenames(&self) -> Vec<String> {
        self.metadata.sample_filenames()
    }

    /// Get number of files in this shard
    pub fn num_files(&self) -> usize {
        self.metadata.num_files()
    }

    /// Get number of logical samples in this shard.
    pub fn num_samples(&self) -> usize {
        self.metadata.num_samples()
    }
}

/// Discovery service for finding dataset shards
#[derive(Clone)]
pub struct DatasetDiscovery {
    hf_token: Option<String>,
    shard_pattern: Regex,
    client: reqwest::Client,
    runtime: Arc<Runtime>,
    metadata_resolver: MetadataResolver,
}

impl Default for DatasetDiscovery {
    fn default() -> Self {
        Self::new()
    }
}

impl DatasetDiscovery {
    /// Create a new discovery service
    pub fn new() -> Self {
        Self {
            hf_token: None,
            // Match patterns like: data-0000.tar, shard_001.tar, etc.
            shard_pattern: Regex::new(r"^(.+?)\.tar$").unwrap(),
            client: reqwest::Client::new(),
            runtime: Arc::new(Runtime::new().expect("Failed to create Tokio runtime")),
            metadata_resolver: MetadataResolver::new(
                None,
                None,
                Arc::new(Runtime::new().expect("Failed to create Tokio runtime")),
            ),
        }
    }

    /// Create with existing runtime
    pub fn with_runtime(runtime: Arc<Runtime>) -> Self {
        Self {
            hf_token: None,
            shard_pattern: Regex::new(r"^(.+?)\.tar$").unwrap(),
            client: reqwest::Client::new(),
            runtime: runtime.clone(),
            metadata_resolver: MetadataResolver::new(None, None, runtime.clone()),
        }
    }

    /// Set HuggingFace token
    pub fn with_hf_token(mut self, token: String) -> Self {
        self.hf_token = Some(token);
        self.metadata_resolver = MetadataResolver::new(
            self.metadata_resolver.get_source(),
            self.hf_token.clone(),
            self.runtime.clone(),
        );
        self
    }

    /// Set optional token
    pub fn with_optional_token(mut self, token: Option<String>) -> Self {
        self.hf_token = token;
        self.metadata_resolver = MetadataResolver::new(
            self.metadata_resolver.get_source(),
            self.hf_token.clone(),
            self.runtime.clone(),
        );
        self
    }

    /// Set custom shard pattern
    pub fn with_pattern(mut self, pattern: &str) -> Result<Self> {
        self.shard_pattern =
            Regex::new(pattern).map_err(|e| WebshartError::InvalidShardFormat(e.to_string()))?;
        Ok(self)
    }

    pub fn with_metadata_source(mut self, metadata_source: Option<String>) -> Self {
        if let Some(source) = metadata_source {
            self.metadata_resolver =
                MetadataResolver::new(Some(source), self.hf_token.clone(), self.runtime.clone());
        }
        self
    }

    fn collect_local_tar_paths(&self, directory: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                self.collect_local_tar_paths(&entry.path(), paths)?;
            } else if file_type.is_file()
                && self
                    .shard_pattern
                    .is_match(&entry.file_name().to_string_lossy())
            {
                paths.push(entry.path());
            }
        }
        Ok(())
    }

    /// Discover shards in a local directory
    pub fn discover_local(&self, path: &Path) -> Result<DiscoveredDataset> {
        let mut shards = Vec::new();
        let mut tar_paths = Vec::new();
        self.collect_local_tar_paths(path, &mut tar_paths)?;
        tar_paths.sort();

        for tar_path_buf in tar_paths {
            let file_name = tar_path_buf
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default();

            if let Some(captures) = self.shard_pattern.captures(&file_name) {
                let leaf_name = captures.get(1).unwrap().as_str();
                let relative_parent = tar_path_buf
                    .parent()
                    .and_then(|parent| parent.strip_prefix(path).ok())
                    .filter(|parent| !parent.as_os_str().is_empty());
                let relative_name = relative_parent
                    .map(|parent| parent.join(leaf_name))
                    .unwrap_or_else(|| PathBuf::from(leaf_name));
                let relative_name = relative_name.to_string_lossy().replace('\\', "/");
                let tar_path = tar_path_buf.to_string_lossy().to_string();

                // Use resolver to find metadata path
                let json_path =
                    self.metadata_resolver
                        .resolve_metadata_path(&tar_path, &relative_name, false);

                // Check if metadata exists
                if self.metadata_resolver.metadata_exists(&json_path, false) {
                    shards.push(ShardPair {
                        name: relative_name,
                        tar_path,
                        json_path,
                        metadata: None,
                        metadata_summary: None,
                        exported_metadata_path: None,
                    });
                }
            }
        }

        if shards.is_empty() {
            return Err(WebshartError::NoShardsFound);
        }

        // Sort shards by name
        shards.sort_by(|a, b| a.name.cmp(&b.name));

        // Create dataset - no cached values for local datasets
        Ok(DiscoveredDataset {
            name: path.to_string_lossy().to_string(),
            subfolder: None,
            cache_dir: None,
            metadata_recency: VecDeque::new(),
            rate_limit_delay: None,
            is_remote: false,
            shards,
            shard_cache: None,
            discovery_token: self.hf_token.clone(),
            cached_total_size: None,
            cached_total_files: None,
            metadata_source: self.metadata_resolver.get_source(),
            catalogue_digest: None,
            runtime: self.runtime.clone(),
        })
    }

    /// Discover shards from HuggingFace Hub with pagination support
    pub async fn discover_huggingface(
        &self,
        repo_id: &str,
        subfolder: Option<&str>,
    ) -> Result<DiscoveredDataset> {
        let source = match subfolder {
            Some(folder) => format!("{repo_id}/{folder}"),
            None => repo_id.to_string(),
        };
        log::debug!("Discovering TAR shards for {source}");

        let mut all_shards = match self
            .discover_shards_from_dataset_info(repo_id, subfolder)
            .await
        {
            Ok(shards) => shards,
            Err(error) => {
                log::debug!(
                    "Dataset info lookup for {source} failed: {error}; trying the tree API"
                );
                if subfolder.is_some() {
                    self.discover_shards_in_folder(repo_id, subfolder).await?
                } else {
                    // Fall back to tree API with subdirectory discovery
                    // First, get the root directory listing
                    let root_url =
                        format!("https://huggingface.co/api/datasets/{}/tree/main", repo_id);
                    let mut request = self.client.get(&root_url);

                    if let Some(token) =
                        crate::hub_tokens::resolve(self.hf_token.as_deref(), &root_url)
                    {
                        request = request.bearer_auth(token);
                    }

                    let response = request.send().await?;
                    if !response.status().is_success() {
                        return Err(WebshartError::DiscoveryFailed(format!(
                            "Failed to list root directory: {}",
                            response.status()
                        )));
                    }

                    #[derive(Deserialize)]
                    struct FileInfo {
                        path: String,
                        #[serde(rename = "type")]
                        file_type: String,
                    }

                    let items: Vec<FileInfo> = response.json().await?;
                    let mut subdirs = Vec::new();
                    let mut has_root_tars = false;

                    // Check for subdirectories and root tar files
                    for item in items {
                        if item.file_type == "directory" {
                            subdirs.push(item.path);
                        } else if item.file_type == "file" && item.path.ends_with(".tar") {
                            has_root_tars = true;
                        }
                    }

                    let mut shards = Vec::new();
                    for subdir in subdirs {
                        if let Ok(pairs) =
                            self.discover_shards_in_folder(repo_id, Some(&subdir)).await
                        {
                            shards.extend(pairs);
                        }
                    }
                    if has_root_tars {
                        if let Ok(pairs) = self.discover_shards_in_folder(repo_id, None).await {
                            shards.extend(pairs);
                        }
                    }
                    shards
                }
            }
        };

        if all_shards.is_empty() {
            return Err(WebshartError::NoShardsFound);
        }

        // Sort shards by name
        all_shards.sort_by(|a, b| a.name.cmp(&b.name));

        // Fetch dataset size information from HF API
        let (cached_size, cached_files) = self
            .fetch_dataset_size(repo_id)
            .await
            .unwrap_or((None, None));

        // If we used the dataset info API and got a lot of shards, that's likely the real count
        let final_cached_files = if !all_shards.is_empty() {
            // We got actual shard count
            Some(all_shards.len())
        } else {
            cached_files
        };

        log::info!(
            "Webshart discovered {} TAR shards in {source}",
            all_shards.len()
        );

        Ok(DiscoveredDataset {
            name: repo_id.to_string(),
            subfolder: subfolder.map(|s| s.to_string()),
            cache_dir: None,
            metadata_recency: VecDeque::new(),
            rate_limit_delay: None,
            is_remote: true,
            shards: all_shards,
            shard_cache: None,
            discovery_token: self.hf_token.clone(),
            cached_total_size: cached_size,
            cached_total_files: final_cached_files,
            metadata_source: self.metadata_resolver.get_source(),
            catalogue_digest: None,
            runtime: self.runtime.clone(),
        })
    }

    /// Discover shards in a specific folder
    async fn discover_shards_in_folder(
        &self,
        repo_id: &str,
        subfolder: Option<&str>,
    ) -> Result<Vec<ShardPair>> {
        let mut all_files = Vec::new();
        let mut cursor: Option<String> = None;
        let mut page_count = 0;

        // Paginate through all files in this folder
        loop {
            let api_url = match (subfolder, &cursor) {
                (Some(folder), Some(cur)) => {
                    // URL encode the cursor to handle special characters
                    let encoded_cursor = cur
                        .replace("+", "%2B")
                        .replace("/", "%2F")
                        .replace("=", "%3D");
                    format!(
                        "https://huggingface.co/api/datasets/{}/tree/main/{}?cursor={}",
                        repo_id, folder, encoded_cursor
                    )
                }
                (Some(folder), None) => format!(
                    "https://huggingface.co/api/datasets/{}/tree/main/{}",
                    repo_id, folder
                ),
                (None, Some(cur)) => {
                    // URL encode the cursor to handle special characters
                    let encoded_cursor = cur
                        .replace("+", "%2B")
                        .replace("/", "%2F")
                        .replace("=", "%3D");
                    format!(
                        "https://huggingface.co/api/datasets/{}/tree/main?cursor={}",
                        repo_id, encoded_cursor
                    )
                }
                (None, None) => {
                    format!("https://huggingface.co/api/datasets/{}/tree/main", repo_id)
                }
            };

            let mut request = self.client.get(&api_url);

            if let Some(token) = crate::hub_tokens::resolve(self.hf_token.as_deref(), &api_url) {
                request = request.bearer_auth(token);
            }

            let response = request.send().await?;

            if !response.status().is_success() {
                return Err(WebshartError::DiscoveryFailed(format!(
                    "Failed to list files: {}",
                    response.status()
                )));
            }

            // Check for pagination headers BEFORE consuming the response body
            let headers = response.headers();

            let has_more = headers
                .get("x-has-more")
                .and_then(|v| v.to_str().ok())
                .map(|v| v == "true")
                .unwrap_or(false);

            let next_cursor = headers
                .get("x-cursor")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_string());

            #[derive(Deserialize)]
            struct FileInfo {
                path: String,
                #[serde(rename = "type")]
                file_type: String,
            }

            let files: Vec<FileInfo> = response.json().await?;
            let files_in_page = files.len();
            all_files.extend(files);

            page_count += 1;

            log::debug!(
                "Fetched {files_in_page} files in Hub tree page {page_count} for {repo_id}/{} ({} total)",
                subfolder.unwrap_or(""),
                all_files.len()
            );

            if !has_more || next_cursor.is_none() {
                break;
            }

            cursor = next_cursor;
        }

        // Process files to find tar/json pairs
        let mut tar_files = HashMap::new();
        let mut json_files = HashMap::new();

        for file in all_files {
            if file.file_type != "file" {
                continue;
            }

            let file_name = Path::new(&file.path)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();

            if let Some(captures) = self.shard_pattern.captures(&file_name) {
                let base_name = captures.get(1).unwrap().as_str();
                tar_files.insert(base_name.to_string(), file.path);
            } else if file_name.ends_with(".json") {
                let base_name = file_name.trim_end_matches(".json");
                json_files.insert(base_name.to_string(), file.path);
            }
        }

        let mut shards = Vec::new();
        for (base_name, tar_path) in tar_files {
            let base_url = format!("https://huggingface.co/datasets/{}/resolve/main", repo_id);
            let full_tar_path = format!("{}/{}", base_url, tar_path);

            // Use resolver to get metadata path
            let json_path =
                self.metadata_resolver
                    .resolve_metadata_path(&full_tar_path, &base_name, true);

            // Try to check if metadata exists
            if self.metadata_resolver.metadata_exists(&json_path, true) {
                shards.push(ShardPair {
                    name: base_name,
                    tar_path: full_tar_path,
                    json_path,
                    metadata: None,
                    metadata_summary: None,
                    exported_metadata_path: None,
                });
            } else {
                // Fallback to co-located metadata if custom location doesn't have it
                let default_json_path =
                    format!("{}/{}", base_url, tar_path.replace(".tar", ".json"));
                if json_files.contains_key(&base_name) {
                    shards.push(ShardPair {
                        name: base_name,
                        tar_path: full_tar_path,
                        json_path: default_json_path,
                        metadata: None,
                        metadata_summary: None,
                        exported_metadata_path: None,
                    });
                }
            }
        }

        log::debug!(
            "Matched {} TAR shard pairs in the Hub tree for {repo_id}/{}",
            shards.len(),
            subfolder.unwrap_or("")
        );

        Ok(shards)
    }

    /// Discover shards using the dataset info API (avoids pagination)
    async fn discover_shards_from_dataset_info(
        &self,
        repo_id: &str,
        subfolder: Option<&str>,
    ) -> Result<Vec<ShardPair>> {
        let api_url = format!("https://huggingface.co/api/datasets/{}", repo_id);

        let mut request = self.client.get(&api_url);
        if let Some(token) = crate::hub_tokens::resolve(self.hf_token.as_deref(), &api_url) {
            request = request.bearer_auth(token);
        }

        let response = request.send().await?;
        if !response.status().is_success() {
            return Err(WebshartError::DiscoveryFailed(format!(
                "Failed to get dataset info: {}",
                response.status()
            )));
        }

        let json: Value = response.json().await?;
        let siblings = json["siblings"].as_array().ok_or_else(|| {
            WebshartError::DiscoveryFailed("No siblings array in dataset info".to_string())
        })?;

        // Process siblings to find tar files
        let mut tar_files = HashMap::new();

        for sibling in siblings {
            let path = sibling["rfilename"].as_str().ok_or_else(|| {
                WebshartError::DiscoveryFailed("Invalid sibling entry".to_string())
            })?;

            // Filter by subfolder if specified
            let in_target_folder = if let Some(folder) = subfolder {
                path.starts_with(&format!("{}/", folder))
            } else {
                path.ends_with(".tar") // Only look for tar files if no subfolder
            };

            if !in_target_folder {
                continue;
            }

            let file_name = Path::new(path)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();

            if let Some(captures) = self.shard_pattern.captures(&file_name) {
                let base_name = captures.get(1).unwrap().as_str();
                tar_files.insert(base_name.to_string(), path.to_string());
            }
        }

        // Build shards with metadata resolver
        let mut shards = Vec::new();
        let base_url = format!("https://huggingface.co/datasets/{}/resolve/main", repo_id);

        for (base_name, tar_path) in tar_files {
            let full_tar_path = format!("{}/{}", base_url, tar_path);

            // Use resolver to get metadata path
            let json_path =
                self.metadata_resolver
                    .resolve_metadata_path(&full_tar_path, &base_name, true);

            shards.push(ShardPair {
                name: base_name,
                tar_path: full_tar_path,
                json_path,
                metadata: None,
                metadata_summary: None,
                exported_metadata_path: None,
            });
        }

        Ok(shards)
    }

    /// Fetch dataset size information from HuggingFace API
    async fn fetch_dataset_size(&self, repo_id: &str) -> Result<(Option<u64>, Option<usize>)> {
        // Try the dataset info endpoint first
        let api_url = format!("https://huggingface.co/api/datasets/{}", repo_id);

        let mut request = self.client.get(&api_url);

        if let Some(token) = crate::hub_tokens::resolve(self.hf_token.as_deref(), &api_url) {
            request = request.bearer_auth(token);
        }

        let response = request.send().await?;

        if !response.status().is_success() {
            log::debug!(
                "Could not fetch Hub dataset size for {repo_id}: {}",
                response.status()
            );
            return Ok((None, None));
        }

        let json: Value = response.json().await?;

        // Try different places where size info might be stored
        // First check top-level size field
        if let Some(size) = json["size"].as_u64() {
            return Ok((Some(size), None));
        }

        // Check siblings for total size calculation
        if let Some(siblings) = json["siblings"].as_array() {
            let mut total_size = 0u64;
            let mut file_count = 0usize;

            for sibling in siblings {
                if let Some(size) = sibling["size"].as_u64() {
                    // Only count .tar files
                    if let Some(filename) = sibling["rfilename"].as_str() {
                        if filename.ends_with(".tar") {
                            total_size += size;
                            file_count += 1;
                        }
                    }
                }
            }

            if total_size > 0 {
                return Ok((Some(total_size), Some(file_count)));
            }
        }

        Ok((None, None))
    }

    pub async fn load_local_metadata(&self, path: &str) -> Result<ShardMetadata> {
        self.metadata_resolver.load_metadata(path, false).await
    }

    pub async fn load_remote_metadata(&self, url: &str) -> Result<ShardMetadata> {
        match self.metadata_resolver.load_metadata(url, true).await {
            Ok(metadata) => Ok(metadata),
            Err(e) => {
                // Check if it's a 429 error and convert to RateLimited
                if let WebshartError::Http(ref err) = e {
                    if let Some(status) = err.status() {
                        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                            return Err(WebshartError::RateLimited);
                        }
                    }
                }
                Err(e)
            }
        }
    }
}

/// Python wrapper for DatasetDiscovery
#[pyclass(name = "DatasetDiscovery")]
pub struct PyDatasetDiscovery {
    inner: DatasetDiscovery,
}

#[pymethods]
impl PyDatasetDiscovery {
    #[new]
    #[pyo3(signature = (hf_token=None, metadata_source=None))]
    fn new(hf_token: Option<String>, metadata_source: Option<String>) -> Self {
        let mut discovery = DatasetDiscovery::new();
        if let Some(token) = hf_token {
            discovery = discovery.with_hf_token(token);
        }
        if let Some(metadata) = metadata_source {
            discovery = discovery.with_metadata_source(Some(metadata));
        }
        Self { inner: discovery }
    }

    #[staticmethod]
    fn _index_summary(json: &str) -> PyResult<(usize, usize, u64)> {
        let meta: ShardMetadata =
            crate::metadata::parse_index_json(json).map_err(WebshartError::from)?;
        Ok((meta.num_files(), meta.num_samples(), meta.filesize))
    }

    #[pyo3(signature = (source, rows, subfolder=None))]
    fn _from_tar_catalogue(
        &self,
        source: String,
        rows: Vec<(String, String, String, usize, usize, u64)>,
        subfolder: Option<String>,
    ) -> PyResult<PyDiscoveredDataset> {
        use sha2::{Digest, Sha256};
        let digest = crate::digest_to_hex(Sha256::digest(
            serde_json::to_vec(&rows).map_err(WebshartError::from)?,
        ));
        let shards = rows
            .into_iter()
            .map(
                |(name, tar_path, json_path, num_files, num_samples, size)| ShardPair {
                    name,
                    tar_path,
                    json_path,
                    metadata: None,
                    metadata_summary: Some(ShardSummary {
                        num_files,
                        num_samples,
                        size,
                    }),
                    exported_metadata_path: None,
                },
            )
            .collect();
        Ok(PyDiscoveredDataset {
            inner: DiscoveredDataset {
                name: source,
                subfolder,
                is_remote: true,
                shards,
                discovery_token: self.inner.hf_token.clone(),
                cached_total_size: None,
                cached_total_files: None,
                metadata_source: self.inner.metadata_resolver.get_source(),
                catalogue_digest: Some(digest),
                runtime: self.inner.runtime.clone(),
                cache_dir: None,
                metadata_recency: VecDeque::new(),
                rate_limit_delay: None,
                shard_cache: None,
            },
        })
    }

    fn discover_local(&self, path: &str) -> PyResult<PyDiscoveredDataset> {
        let dataset = self.inner.discover_local(Path::new(path))?;
        Ok(PyDiscoveredDataset { inner: dataset })
    }

    #[pyo3(signature = (repo_id, subfolder=None))]
    fn discover_huggingface(
        &self,
        repo_id: &str,
        subfolder: Option<&str>,
    ) -> PyResult<PyDiscoveredDataset> {
        let dataset = self
            .inner
            .runtime
            .block_on(self.inner.discover_huggingface(repo_id, subfolder))?;
        Ok(PyDiscoveredDataset { inner: dataset })
    }
}

/// Python wrapper for DiscoveredDataset
#[pyclass(name = "DiscoveredDataset")]
pub struct PyDiscoveredDataset {
    pub inner: DiscoveredDataset,
}

#[pyclass]
struct TarShardLease {
    _guard: crate::dataloader::shard_cache::ShardLockGuard,
}

impl PyDiscoveredDataset {
    fn shard_prefill(
        &self,
        py: Python,
        order: Option<(usize, Option<u64>, usize, usize)>,
        max_bytes: Option<u64>,
        lookahead_windows: Option<usize>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let Some(cache) = &self.inner.shard_cache else {
            return Ok(None);
        };
        if !self.inner.is_remote {
            return Ok(None);
        }
        // Sizing loads metadata mutably; downloads can run concurrently on another handle.
        let sizes = Py::new(
            py,
            Self {
                inner: self.inner.clone(),
            },
        )?;
        let reads = Py::new(
            py,
            Self {
                inner: self.inner.clone(),
            },
        )?;
        let module = py.import("webshart.parquet_prefill")?;
        let count = self.inner.num_shards();
        let size = sizes.getattr(py, "_prefill_size")?;
        let acquire = reads.getattr(py, "_prefill_acquire")?;
        let cursor = match order {
            Some((active, seed, group, prefix)) => module.getattr("tar_shard_prefill")?.call1((
                count,
                &cache.cache_dir,
                cache.cache_limit_bytes,
                cache.parallel_downloads,
                size,
                acquire,
                active,
                seed,
                group,
                prefix,
                max_bytes,
                lookahead_windows,
            ))?,
            None => module.getattr("BatchShardPrefill")?.call1((
                count,
                cache.cache_limit_bytes,
                cache.parallel_downloads,
                size,
                acquire,
                max_bytes,
            ))?,
        };
        Ok(Some(cursor.unbind()))
    }
}

#[pymethods]
impl PyDiscoveredDataset {
    /// Permanently rename a top-level field in every file entry in the shard indexes.
    ///
    /// Missing fields are skipped. Existing destinations raise ValueError unless
    /// overwrite=True. Validation finishes before any index is replaced; each
    /// replacement is atomic. Returns the number of entries renamed.
    ///
    /// Local indexes are updated in place. For remote indexes, destination must
    /// be a local export directory; upload those files separately. The dataset
    /// then uses the exported indexes. Recreate existing loaders after a rename.
    #[pyo3(signature = (old_name, new_name, *, overwrite=false, destination=None))]
    fn field_rename(
        &mut self,
        py: Python<'_>,
        old_name: String,
        new_name: String,
        overwrite: bool,
        destination: Option<PathBuf>,
    ) -> PyResult<usize> {
        py.detach(|| {
            self.inner
                .field_rename(&old_name, &new_name, overwrite, destination)
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// Number of published samples, available without opening any shard index.
    #[getter]
    fn physical_row_count(&self) -> Option<usize> {
        self.inner.catalogue_digest.as_ref()?;
        self.inner.shards.iter().try_fold(0usize, |count, shard| {
            count.checked_add(shard.metadata_summary?.num_samples)
        })
    }

    #[getter]
    fn is_remote(&self) -> bool {
        self.inner.is_remote
    }

    #[getter]
    fn num_shards(&self) -> usize {
        self.inner.num_shards()
    }

    #[getter]
    fn total_files(&mut self) -> PyResult<usize> {
        Ok(self.inner.total_files()?)
    }

    #[getter]
    fn total_size(&mut self) -> PyResult<u64> {
        Ok(self.inner.total_size()?)
    }

    fn quick_stats(&self) -> (Option<u64>, Option<usize>) {
        self.inner.quick_stats()
    }

    fn get_shard_info(&mut self, index: usize) -> PyResult<Py<PyDict>> {
        let summary = self.inner.shard_metadata_summary(index)?;
        let shard = &self.inner.shards[index];

        Python::attach(|py| {
            let dict = PyDict::new(py);
            dict.set_item("name", &shard.name)?;
            dict.set_item("tar_path", &shard.tar_path)?;
            dict.set_item("json_path", &shard.json_path)?;
            dict.set_item("num_files", summary.num_files)?;
            dict.set_item("num_samples", summary.num_samples)?;
            dict.set_item("size", summary.size)?;
            Ok(dict.into())
        })
    }

    fn list_files_in_shard(&mut self, shard_index: usize) -> PyResult<Py<PyList>> {
        // Ensure metadata is loaded for this shard
        self.inner.ensure_shard_metadata(shard_index)?;

        Python::attach(|py| {
            if let Some(shard) = self.inner.shards.get(shard_index) {
                if let Some(metadata) = &shard.metadata {
                    let filenames = metadata.filenames();
                    Ok(PyList::new(py, filenames)?.unbind())
                } else {
                    Err(pyo3::exceptions::PyValueError::new_err(
                        "Failed to load shard metadata",
                    ))
                }
            } else {
                Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "Shard index {} out of range",
                    shard_index
                )))
            }
        })
    }

    fn list_samples_in_shard(&mut self, shard_index: usize) -> PyResult<Py<PyList>> {
        // Ensure metadata is loaded for this shard
        self.inner.ensure_shard_metadata(shard_index)?;

        Python::attach(|py| {
            if let Some(shard) = self.inner.shards.get(shard_index) {
                if let Some(metadata) = &shard.metadata {
                    let filenames = metadata.sample_filenames();
                    Ok(PyList::new(py, filenames)?.unbind())
                } else {
                    Err(pyo3::exceptions::PyValueError::new_err(
                        "Failed to load shard metadata",
                    ))
                }
            } else {
                Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "Shard index {} out of range",
                    shard_index
                )))
            }
        })
    }

    /// Inspect shard indexes to determine how captions are represented.
    #[pyo3(signature = (max_shards=None))]
    fn probe_caption_layout(
        &mut self,
        py: Python,
        max_shards: Option<usize>,
    ) -> PyResult<Py<PyDict>> {
        if max_shards == Some(0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "max_shards must be greater than zero",
            ));
        }

        let total_shards = self.inner.num_shards();
        let shards_scanned = max_shards.unwrap_or(total_shards).min(total_shards);
        let mut samples = 0;
        let mut captioned_samples = 0;
        let mut embedded_samples = 0;
        let mut json_sidecar_samples = 0;
        let mut txt_sidecar_samples = 0;

        for shard_index in 0..shards_scanned {
            self.inner.ensure_shard_metadata(shard_index)?;
            if let Some(metadata) = self.inner.shards[shard_index].metadata.as_ref() {
                let counts = metadata.caption_layout_counts();
                samples += counts.samples;
                captioned_samples += counts.captioned_samples;
                embedded_samples += counts.embedded_samples;
                json_sidecar_samples += counts.json_sidecar_samples;
                txt_sidecar_samples += counts.txt_sidecar_samples;
            }
        }

        let source_count = usize::from(embedded_samples > 0)
            + usize::from(json_sidecar_samples > 0)
            + usize::from(txt_sidecar_samples > 0);
        let layout = match source_count {
            0 => "none",
            1 if embedded_samples > 0 => "embedded",
            1 if json_sidecar_samples > 0 => "json_sidecar",
            1 => "txt_sidecar",
            _ => "mixed",
        };

        let result = PyDict::new(py);
        result.set_item("layout", layout)?;
        result.set_item("shards_scanned", shards_scanned)?;
        result.set_item("total_shards", total_shards)?;
        result.set_item("complete", shards_scanned == total_shards)?;
        result.set_item("samples", samples)?;
        result.set_item("captioned_samples", captioned_samples)?;
        result.set_item(
            "uncaptioned_samples",
            samples.saturating_sub(captioned_samples),
        )?;
        result.set_item("embedded_samples", embedded_samples)?;
        result.set_item("json_sidecar_samples", json_sidecar_samples)?;
        result.set_item("txt_sidecar_samples", txt_sidecar_samples)?;
        Ok(result.unbind())
    }

    fn find_file_location(&mut self, file_index: usize) -> PyResult<(usize, usize)> {
        match self.inner.find_shard_for_file(file_index)? {
            Some(location) => Ok(location),
            None => Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "File index {} out of range",
                file_index
            ))),
        }
    }

    fn open_shard(&mut self, shard_index: usize) -> PyResult<PyShardReader> {
        let reader = self.inner.open_shard(shard_index)?;
        Ok(PyShardReader { inner: reader })
    }

    /// Ordered source and metadata locations without opening any shard.
    fn shard_locations(&self) -> Vec<(&str, &str)> {
        self.inner
            .shards
            .iter()
            .map(|shard| (shard.tar_path.as_str(), shard.json_path.as_str()))
            .collect()
    }

    fn _prefill_size(&mut self, py: Python, index: usize) -> PyResult<u64> {
        Ok(py.detach(|| self.inner.shard_metadata_summary(index))?.size)
    }

    #[pyo3(signature = (index, *, reason="prefill"))]
    fn _prefill_acquire(&self, py: Python, index: usize, reason: &str) -> PyResult<TarShardLease> {
        let reason = RetrievalReason::parse(reason)?;
        let cache =
            self.inner.shard_cache.as_ref().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("Enable a shard cache first")
            })?;
        let shard = self
            .inner
            .shards
            .get(index)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("Invalid shard index"))?;
        let path = &shard.tar_path;
        let name = path.rsplit('/').next().unwrap_or(path);
        let (_, guard) = py.detach(|| {
            self.inner
                .runtime
                .block_on(cache.cache_shard_for_reading_with_reason(
                    name,
                    name,
                    path,
                    self.inner.get_hf_token(),
                    reason,
                ))
        })?;
        Ok(TarShardLease { _guard: guard })
    }

    #[pyo3(signature = (*, active_shards=1, shuffle_seed=None, group_size=1, prefix_groups=0, max_bytes=None, lookahead_windows=1))]
    #[allow(clippy::too_many_arguments)]
    fn sequential_prefill(
        &self,
        py: Python,
        active_shards: usize,
        shuffle_seed: Option<u64>,
        group_size: usize,
        prefix_groups: usize,
        max_bytes: Option<u64>,
        lookahead_windows: Option<usize>,
    ) -> PyResult<Option<Py<PyAny>>> {
        self.shard_prefill(
            py,
            Some((active_shards, shuffle_seed, group_size, prefix_groups)),
            max_bytes,
            lookahead_windows,
        )
    }

    /// Prefetch physical shards referenced by upcoming batches.
    #[pyo3(signature = (*, max_bytes=None))]
    fn batch_prefill(&self, py: Python, max_bytes: Option<u64>) -> PyResult<Option<Py<PyAny>>> {
        self.shard_prefill(py, None, max_bytes, None)
    }

    #[pyo3(signature = (location, cache_limit_gb=25.0, parallel_downloads=4))]
    fn enable_shard_cache(
        &mut self,
        location: &str,
        cache_limit_gb: f64,
        parallel_downloads: usize,
    ) -> PyResult<()> {
        let runtime = Runtime::new()?;
        runtime.block_on(async {
            self.inner
                .enable_shard_cache(PathBuf::from(location), cache_limit_gb, parallel_downloads)
                .await
        })?;
        Ok(())
    }

    #[pyo3(signature = (location, init_shard_count=4))]
    fn enable_metadata_cache(
        &mut self,
        location: &str,
        init_shard_count: Option<usize>,
    ) -> PyResult<()> {
        let init_count = init_shard_count.unwrap_or(4);
        self.inner.enable_metadata_cache(location, init_count)?;
        Ok(())
    }

    fn clear_metadata_cache(&self) -> PyResult<()> {
        self.inner.clear_cache()?;
        Ok(())
    }

    fn get_cache_stats(&self) -> PyResult<Py<PyDict>> {
        let (count, size) = self.inner.cache_stats()?;

        Python::attach(|py| {
            let dict = PyDict::new(py);
            dict.set_item("cached_shards", count)?;
            dict.set_item("cache_size_bytes", size)?;
            dict.set_item("cache_size_mb", size as f64 / (1024.0 * 1024.0))?;
            dict.set_item("cache_enabled", self.inner.cache_dir.is_some())?;
            if let Some(ref cache_dir) = self.inner.cache_dir {
                dict.set_item("cache_location", cache_dir.to_string_lossy().to_string())?;
            }
            Ok(dict.into())
        })
    }

    fn get_shard_retrieval_stats(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .shard_cache
            .as_ref()
            .map(|cache| {
                let snapshot = py.detach(|| cache.retrieval.snapshot());
                Ok(pythonize::pythonize(py, &snapshot)?.unbind())
            })
            .transpose()
    }

    fn share_shard_retrieval_stats(&mut self, source: &Self) -> PyResult<()> {
        let missing = || pyo3::exceptions::PyValueError::new_err("Enable both shard caches first");
        let source = source.inner.shard_cache.as_ref().ok_or_else(missing)?;
        let target = self.inner.shard_cache.as_mut().ok_or_else(missing)?;
        Arc::make_mut(target).retrieval = source.retrieval.clone();
        Ok(())
    }

    fn get_shard_file_count(&mut self, shard_index: usize) -> PyResult<usize> {
        if shard_index >= self.inner.shards.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "Shard index {} out of range. Dataset has {} shards.",
                shard_index,
                self.inner.shards.len()
            )));
        }
        Ok(self.inner.shard_metadata_summary(shard_index)?.num_files)
    }

    fn get_shard_sample_count(&mut self, shard_index: usize) -> PyResult<usize> {
        if shard_index >= self.inner.shards.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "Shard index {} out of range. Dataset has {} shards.",
                shard_index,
                self.inner.shards.len()
            )));
        }
        Ok(self.inner.shard_metadata_summary(shard_index)?.num_samples)
    }

    fn get_stats(&mut self) -> PyResult<Py<PyDict>> {
        Python::attach(|py| {
            let dict = PyDict::new(py);
            dict.set_item("total_shards", self.inner.num_shards())?;
            let (cached_size, cached_files) = self.inner.quick_stats();
            if let Some(size) = cached_size {
                dict.set_item("total_size", size)?;
                dict.set_item("total_size_gb", size as f64 / (1024.0_f64).powi(3))?;
            }
            if let Some(files) = cached_files {
                dict.set_item("total_files", files)?;
                dict.set_item(
                    "average_files_per_shard",
                    files as f64 / self.inner.num_shards() as f64,
                )?;
            }
            // Add a flag indicating if these are cached or computed values
            dict.set_item(
                "from_cache",
                cached_size.is_some() || cached_files.is_some(),
            )?;
            let shard_details = PyList::empty(py);
            for (i, shard) in self.inner.shards.iter().enumerate() {
                let shard_dict = PyDict::new(py);
                shard_dict.set_item("index", i)?;
                shard_dict.set_item("name", &shard.name)?;
                if let Some(summary) = shard.metadata_summary {
                    shard_dict.set_item("num_files", summary.num_files)?;
                    shard_dict.set_item("size", summary.size)?;
                }
                shard_dict.set_item("metadata_loaded", shard.metadata.is_some())?;
                shard_details.append(shard_dict)?;
            }
            dict.set_item("shard_details", shard_details)?;

            Ok(dict.into())
        })
    }

    fn get_detailed_stats(&mut self) -> PyResult<Py<PyDict>> {
        Python::attach(|py| {
            let dict = PyDict::new(py);
            let mut total_files = 0usize;
            let mut total_size = 0u64;
            let mut min_files = usize::MAX;
            let mut max_files = 0usize;
            let shard_details = PyList::empty(py);
            let num_shards = self.inner.num_shards();
            for i in 0..num_shards {
                let ShardSummary {
                    num_files, size, ..
                } = self.inner.shard_metadata_summary(i)?;
                total_files += num_files;
                total_size += size;
                min_files = min_files.min(num_files);
                max_files = max_files.max(num_files);
                let shard_dict = PyDict::new(py);
                shard_dict.set_item("index", i)?;
                shard_dict.set_item("name", &self.inner.shards[i].name)?;
                shard_dict.set_item("num_files", num_files)?;
                shard_dict.set_item("size", size)?;
                shard_dict.set_item("size_mb", size as f64 / (1024.0_f64).powi(2))?;
                shard_details.append(shard_dict)?;
            }
            let avg_files = if num_shards > 0 {
                total_files as f64 / num_shards as f64
            } else {
                0.0
            };
            let avg_size = if num_shards > 0 {
                total_size as f64 / num_shards as f64
            } else {
                0.0
            };
            // Set all statistics
            dict.set_item("total_shards", num_shards)?;
            dict.set_item("total_files", total_files)?;
            dict.set_item("total_size", total_size)?;
            dict.set_item("total_size_gb", total_size as f64 / (1024.0_f64).powi(3))?;
            dict.set_item("average_files_per_shard", avg_files)?;
            dict.set_item("average_size_per_shard", avg_size)?;
            dict.set_item("average_size_per_shard_mb", avg_size / (1024.0_f64).powi(2))?;
            dict.set_item(
                "min_files_in_shard",
                if min_files == usize::MAX {
                    0
                } else {
                    min_files
                },
            )?;
            dict.set_item("max_files_in_shard", max_files)?;
            dict.set_item("shard_details", shard_details)?;
            dict.set_item("from_cache", false)?;
            Ok(dict.into())
        })
    }

    fn get_shard_by_name(&mut self, shard_name: &str) -> PyResult<Py<PyDict>> {
        for (i, shard) in self.inner.shards.iter().enumerate() {
            if shard.name == shard_name {
                return self.get_shard_info(i);
            }
        }

        Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Shard '{}' not found in dataset",
            shard_name
        )))
    }

    fn get_hf_token(&self) -> Option<String> {
        self.inner.discovery_token.clone()
    }

    fn print_summary(&mut self, detailed: Option<bool>) -> PyResult<()> {
        let detailed = detailed.unwrap_or(false);

        println!("\nDataset Summary: {}", self.inner.name);
        println!("{}", "=".repeat(50));
        println!("Total shards: {}", self.inner.num_shards());

        // Try to use cached values first
        let (cached_size, cached_files) = self.inner.quick_stats();

        if let Some(files) = cached_files {
            println!("Total files: {} (estimated)", files);
        }
        if let Some(size) = cached_size {
            let size_gb = size as f64 / (1024.0_f64).powi(3);
            println!("Total size: {:.2} GB", size_gb);
        }
        if detailed {
            println!("\nShard Details:");
            println!("{}", "-".repeat(50));
            println!("{:<30} {:<12} {:<10}", "Shard Name", "Size (MB)", "Files");
            println!("{}", "-".repeat(50));

            let num_shards = self.inner.shards.len();
            let max_display = if detailed {
                num_shards
            } else {
                10.min(num_shards)
            };

            for i in 0..max_display {
                let shard_name = self.inner.shards[i].name.clone();
                let has_metadata = self.inner.shards[i].metadata.is_some();

                if has_metadata {
                    let metadata = self.inner.shards[i].metadata.as_ref().unwrap();
                    let size_mb = metadata.filesize as f64 / (1024.0_f64).powi(2);
                    println!(
                        "{:<30} {:<12.2} {:<10}",
                        shard_name,
                        size_mb,
                        metadata.num_files()
                    );
                } else if detailed {
                    if self.inner.ensure_shard_metadata(i).is_ok() {
                        if let Some(metadata) = &self.inner.shards[i].metadata {
                            let size_mb = metadata.filesize as f64 / (1024.0_f64).powi(2);
                            println!(
                                "{:<30} {:<12.2} {:<10}",
                                shard_name,
                                size_mb,
                                metadata.num_files()
                            );
                        } else {
                            println!("{:<30} {:<12} {:<10}", shard_name, "error", "error");
                        }
                    } else {
                        println!("{:<30} {:<12} {:<10}", shard_name, "error", "error");
                    }
                } else {
                    println!("{:<30} {:<12} {:<10}", shard_name, "?", "?");
                }
            }

            if num_shards > max_display {
                println!("... and {} more shards", num_shards - max_display);
            }
        }

        Ok(())
    }

    fn __repr__(&self) -> String {
        // Don't call total_files/total_size to avoid loading all metadata
        format!(
            "DiscoveredDataset(name='{}', shards={}, remote={})",
            self.inner.name,
            self.inner.num_shards(),
            self.inner.is_remote
        )
    }
}

#[pyclass(name = "ShardReader")]
pub struct PyShardReader {
    inner: ShardReader,
}

#[pymethods]
impl PyShardReader {
    #[getter]
    fn num_files(&self) -> usize {
        self.inner.num_files()
    }

    #[getter]
    fn num_samples(&self) -> usize {
        self.inner.num_samples()
    }

    fn filenames(&self) -> Vec<String> {
        self.inner.filenames()
    }

    fn sample_filenames(&self) -> Vec<String> {
        self.inner.sample_filenames()
    }

    fn read_file(&self, file_index: usize) -> PyResult<Py<PyBytes>> {
        let data = self.inner.read_file(file_index)?;
        Python::attach(|py| Ok(PyBytes::new(py, &data).unbind()))
    }

    fn read_sample(&self, sample_index: usize) -> PyResult<Py<PyBytes>> {
        let data = self.inner.read_sample(sample_index)?;
        Python::attach(|py| Ok(PyBytes::new(py, &data).unbind()))
    }

    fn read_sample_json(&self, sample_index: usize) -> PyResult<Option<Py<PyBytes>>> {
        match self.inner.read_sample_json(sample_index)? {
            Some(data) => Python::attach(|py| Ok(Some(PyBytes::new(py, &data).unbind()))),
            None => Ok(None),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "ShardReader(num_files={}, num_samples={})",
            self.inner.num_files(),
            self.inner.num_samples()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::DatasetDiscovery;

    #[test]
    fn hub_token_propagates_to_metadata_resolver_in_either_builder_order() {
        let token_then_source = DatasetDiscovery::new()
            .with_optional_token(Some("token-one".to_string()))
            .with_metadata_source(Some("owner/index".to_string()));
        assert_eq!(
            token_then_source.metadata_resolver.get_hf_token(),
            Some("token-one")
        );

        let source_then_token = DatasetDiscovery::new()
            .with_metadata_source(Some("owner/index".to_string()))
            .with_optional_token(Some("token-two".to_string()));
        assert_eq!(
            source_then_token.metadata_resolver.get_hf_token(),
            Some("token-two")
        );
        assert_eq!(
            source_then_token.metadata_resolver.get_source().as_deref(),
            Some("owner/index")
        );
    }
}
