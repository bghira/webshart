"""Plan local caches from catalogue metadata without reading media payloads."""

from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from .parquet import _Repository, _integer, _relative_path


@dataclass(frozen=True)
class CachePlan:
    window_shards: int
    parallel_downloads: int
    shard_cache_bytes: int
    transform_cache_bytes: int
    index_bytes: int
    download_bytes: int

    @property
    def peak_bytes(self) -> int:
        """Index includes transforms. Downloads can coexist with a full cache."""
        return self.shard_cache_bytes + self.index_bytes + self.download_bytes


@dataclass(frozen=True)
class DiskInventory:
    """Physical rows and shard sizes, before filtering or sampling repeats."""

    shards: int
    rows: int
    largest_shard_bytes: int
    largest_shard_rows: int
    path_bytes: int
    catalogue_bytes: int = 0
    companion_bytes: int = 0

    def __post_init__(self):
        for key, value in vars(self).items():
            _integer(
                value,
                key,
                0 if key in ("catalogue_bytes", "companion_bytes", "path_bytes") else 1,
            )

    @classmethod
    def from_shards(
        cls, records: Iterable[dict], *, subfolder: str = "", catalogue_bytes: int = 0
    ):
        """Accept published Parquet/TAR shards or a stream of normalized capture records."""
        prefix = subfolder.rstrip("/") + "/" if subfolder else ""
        count = rows = largest = most_rows = paths = companion = 0
        for shard in records:
            if not isinstance(shard, dict) or not isinstance(shard.get("path"), str):
                raise ValueError("Expected a published shard path")
            path = shard["path"]
            if not path.startswith(prefix):
                continue
            n = _integer(shard.get("num_rows"), "num_rows")
            count += 1
            rows += n
            largest = max(largest, _integer(shard.get("size"), "size", 1))
            most_rows = max(most_rows, n)
            paths += len(path.encode()) * n
            companion += _integer(shard.get("index_bytes", 0), "index_bytes")
        if not rows:
            raise ValueError("No published rows in the selected shards")
        return cls(
            count,
            rows,
            largest,
            most_rows,
            math.ceil(paths / rows),
            catalogue_bytes,
            companion,
        )

    @classmethod
    def from_capture_manifest(cls, source, manifest, *, subfolder="", s3_options=None):
        """Stream local or S3 capture records without probing individual payloads."""
        if not (str(source).startswith("s3://") or Path(source).is_dir()):
            raise ValueError("Capture manifests require a local directory or S3 source")
        repo = _Repository(str(source), None, s3_options=s3_options)
        path = repo.capture_manifest_path(_relative_path(manifest))
        summary = cls.from_shards(repo.iter_capture_records(path), subfolder=subfolder)
        # The catalogue stores paths in the table and in the primary-key index.
        return replace(
            summary,
            catalogue_bytes=16384 + summary.shards * (160 + 2 * summary.path_bytes),
        )

    @classmethod
    def from_capture_catalogue(cls, path: Path):
        """Summarize an already published, immutable capture catalogue in place."""
        path = Path(path).resolve(strict=True)
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            return cls._from_connection(db)

    @classmethod
    def _from_connection(cls, db):
        count, rows, largest, most_rows, paths = db.execute(
            "SELECT count(*),sum(num_rows),max(size),max(num_rows),"
            "sum(length(cast(path AS BLOB))*num_rows) FROM shards WHERE position IS NOT NULL"
        ).fetchone()
        if not rows:
            raise ValueError("Empty capture catalogue")
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
        return cls(
            count, rows, largest, most_rows, math.ceil(paths / rows), pages * page_size
        )

    def plan_disk_use(
        self,
        batch_size: int,
        *,
        ranks: int = 1,
        buckets: int = 1,
        window_shards: int | None = None,
        full_index: bool = False,
        membership_bytes_per_row: int = 0,
        transform_bytes_per_row: int = 0,
        transform_limit_bytes: int | None = None,
        remote: bool = True,
        parallel_downloads: int | None = None,
    ) -> CachePlan:
        """Size a working set or all rows, preserving a fixed sampler window when supplied.

        Aim for one global microbatch per bucket using the average physical
        shard. Reserve the largest shard for every active and look-ahead slot.
        Row sizes are supplied by the consumer that serializes these records.
        """
        for key, value in (
            ("batch_size", batch_size),
            ("ranks", ranks),
            ("buckets", buckets),
        ):
            _integer(value, key, 1)
        _integer(membership_bytes_per_row, "membership_bytes_per_row")
        _integer(transform_bytes_per_row, "transform_bytes_per_row")
        if window_shards is None:
            window_shards = math.ceil(
                batch_size * ranks * buckets * self.shards / self.rows
            )
        window = min(self.shards, _integer(window_shards, "window_shards", 1))
        slots = min(self.shards, window * (4 if full_index else 2))
        downloads = (
            min(slots, 4 if full_index else 2)
            if parallel_downloads is None
            else _integer(parallel_downloads, "parallel_downloads", 1)
        )
        rows = (
            self.rows if full_index else min(self.rows, slots * self.largest_shard_rows)
        )
        transforms = rows * transform_bytes_per_row
        if transform_bytes_per_row:
            transforms += (self.shards if full_index else slots) * 8192
        if transform_limit_bytes is not None:
            transforms = min(
                transforms, _integer(transform_limit_bytes, "transform_limit_bytes", 1)
            )
        index = (
            self.catalogue_bytes
            + self.companion_bytes
            + self.rows * membership_bytes_per_row
            + transforms
        )
        return CachePlan(
            window,
            downloads,
            slots * self.largest_shard_bytes if remote else 0,
            transforms,
            index,
            min(self.shards, downloads) * self.largest_shard_bytes if remote else 0,
        )
