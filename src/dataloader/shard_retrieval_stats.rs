use serde::Serialize;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Duration;

const RECENT_LIMIT: usize = 16;

#[derive(Clone, Copy, Debug)]
pub(crate) enum RetrievalReason {
    Read,
    Prefill,
    CarryOver,
    Repack,
}

impl RetrievalReason {
    const ALL: [Self; 4] = [Self::Read, Self::Prefill, Self::CarryOver, Self::Repack];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Prefill => "prefill",
            Self::CarryOver => "carry_over",
            Self::Repack => "repack",
        }
    }

    pub(crate) fn parse(name: &str) -> pyo3::PyResult<Self> {
        Self::ALL
            .into_iter()
            .find(|reason| reason.name() == name)
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("Unknown shard retrieval reason")
            })
    }
}

#[derive(Debug, Default)]
struct Lookups {
    hits: AtomicU64,
    misses: AtomicU64,
    failures: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct Retrievals {
    count: u64,
    bytes: u64,
    seconds: f64,
}

#[derive(Debug, Default)]
struct Downloads {
    by_reason: [Retrievals; RetrievalReason::ALL.len()],
    by_shard: HashMap<String, [u64; RetrievalReason::ALL.len()]>,
    recent: VecDeque<RecentShard>,
}

#[derive(Debug)]
struct RecentShard {
    identity: String,
    name: String,
    reason: RetrievalReason,
    bytes: u64,
    seconds: f64,
}

#[derive(Serialize)]
struct RecentRetrieval<'a> {
    name: &'a str,
    reason: &'static str,
    bytes: u64,
    seconds: f64,
    count: u64,
    by_reason: BTreeMap<&'static str, u64>,
}

#[derive(Serialize)]
struct ReasonStats {
    hits: u64,
    misses: u64,
    failures: u64,
    downloads: Retrievals,
}

#[derive(Serialize)]
struct CacheStats<'a> {
    by_reason: BTreeMap<&'static str, ReasonStats>,
    evictions: u64,
    evicted_bytes: u64,
    recent: Vec<RecentRetrieval<'a>>,
}

#[derive(Debug, Default)]
pub(crate) struct ShardRetrievalStats {
    lookups: [Lookups; RetrievalReason::ALL.len()],
    evictions: AtomicU64,
    evicted_bytes: AtomicU64,
    downloads: Mutex<Downloads>,
}

impl ShardRetrievalStats {
    pub(crate) fn lookup(&self, reason: RetrievalReason, hit: bool) {
        let lookups = &self.lookups[reason as usize];
        if hit { &lookups.hits } else { &lookups.misses }.fetch_add(1, Relaxed);
    }

    pub(crate) fn failure(&self, reason: RetrievalReason) {
        self.lookups[reason as usize].failures.fetch_add(1, Relaxed);
    }

    pub(crate) fn eviction(&self, bytes: u64) {
        self.evictions.fetch_add(1, Relaxed);
        self.evicted_bytes.fetch_add(bytes, Relaxed);
    }

    pub(crate) fn download(
        &self,
        identity: &str,
        name: &str,
        reason: RetrievalReason,
        bytes: u64,
        elapsed: Duration,
    ) {
        // Report a leaf name, never a cache path, object URL or its query string.
        let name = name
            .split(['?', '#'])
            .next()
            .unwrap()
            .rsplit(['/', '\\'])
            .next()
            .unwrap();
        let seconds = elapsed.as_secs_f64();
        let mut downloads = self.downloads.lock().unwrap();
        let totals = &mut downloads.by_reason[reason as usize];
        totals.count += 1;
        totals.bytes += bytes;
        totals.seconds += seconds;
        downloads.by_shard.entry(identity.into()).or_default()[reason as usize] += 1;
        downloads.recent.retain(|shard| shard.identity != identity);
        if downloads.recent.len() == RECENT_LIMIT {
            downloads.recent.pop_back();
        }
        downloads.recent.push_front(RecentShard {
            identity: identity.into(),
            name: name.chars().take(256).collect(),
            reason,
            bytes,
            seconds,
        });
    }

    pub(crate) fn snapshot(&self) -> serde_json::Value {
        let downloads = self.downloads.lock().unwrap();
        let by_reason = RetrievalReason::ALL
            .into_iter()
            .map(|reason| {
                let counts = &self.lookups[reason as usize];
                (
                    reason.name(),
                    ReasonStats {
                        hits: counts.hits.load(Relaxed),
                        misses: counts.misses.load(Relaxed),
                        failures: counts.failures.load(Relaxed),
                        downloads: downloads.by_reason[reason as usize],
                    },
                )
            })
            .collect();
        let recent = downloads
            .recent
            .iter()
            .map(|shard| {
                let counts = &downloads.by_shard[&shard.identity];
                RecentRetrieval {
                    name: &shard.name,
                    reason: shard.reason.name(),
                    bytes: shard.bytes,
                    seconds: shard.seconds,
                    count: counts.iter().sum(),
                    by_reason: RetrievalReason::ALL
                        .into_iter()
                        .filter_map(|reason| {
                            let count = counts[reason as usize];
                            (count > 0).then_some((reason.name(), count))
                        })
                        .collect(),
                }
            })
            .collect();
        serde_json::to_value(CacheStats {
            by_reason,
            recent,
            evictions: self.evictions.load(Relaxed),
            evicted_bytes: self.evicted_bytes.load(Relaxed),
        })
        .expect("cache statistics are serializable")
    }
}
