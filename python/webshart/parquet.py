"""Page-streamed Parquet datasets with separately hosted, row-keyed metadata."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
from http.client import IncompleteRead
from itertools import accumulate, batched
import hashlib
import json
import shutil
import sqlite3
import os
import pickle
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any, Iterator
from weakref import finalize
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from filelock import FileLock

from ._webshart import (
    DecodedJxlImage,
    JxlDecodeError,
    ParquetRowFilter,
    _ParquetFile,
    _hub_request_token,
    _ParquetCache,
    _PrefetchIterator,
    _S3Store,
    _parquet_bucket_keys,
    _shuffled_shard_order,
)
from .hub import retry_hub_read
from .url_images import URLImageError, URLImageOptions, URLImageClient

MANIFEST = "webshart-parquet.json"
PROJECTED_SCAN_CACHE_BYTES = 8 * 1024 * 1024


def _synchronized(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return locked


def _relative_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Manifest paths must be nonempty relative POSIX paths")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or ":" in value or str(path) != value:
        raise ValueError(f"Unsafe manifest path: {value!r}")
    return value


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


class _SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        redirected = super().redirect_request(
            request, response, code, message, headers, new_url
        )
        if (
            redirected is not None
            and urlparse(request.full_url).netloc != urlparse(new_url).netloc
        ):
            redirected.remove_header("Authorization")
        return redirected


class _Repository:
    def __init__(
        self,
        source: str,
        token: str | None,
        revision: str | None = None,
        *,
        endpoint: str | None = None,
        repo_type: str = "dataset",
        s3_options: dict | None = None,
    ):
        self.source = (
            str(source).removeprefix("https://huggingface.co/datasets/").rstrip("/")
        )
        self.token = token
        self.endpoint = endpoint
        self.repo_type = repo_type
        self.local = Path(source).is_dir()
        self.revision = revision
        self.files: dict[str, int] = {}
        self.s3 = None
        self.prefix = ""
        if self.source.startswith("s3://"):
            uri = urlparse(self.source)
            if not uri.netloc or uri.query or uri.fragment or "@" in uri.netloc:
                raise ValueError("S3 source must be s3://bucket or s3://bucket/prefix")
            self.s3 = _S3Store(uri.netloc, **(s3_options or {}))
            self.bucket = uri.netloc
            self.prefix = (
                _relative_path(uri.path.strip("/")) + "/" if uri.path.strip("/") else ""
            )
        elif self.local:
            self.root = Path(source).resolve()
        else:
            try:
                from huggingface_hub import HfApi
            except ImportError as error:
                raise ImportError(
                    "Hub Parquet discovery requires webshart[hub]"
                ) from error
            api = HfApi(token=token, **({"endpoint": endpoint} if endpoint else {}))
            if token and token.startswith("webshart-pool:"):
                # False disables implicit login when the endpoint is outside the pool.
                api.token = _hub_request_token(token, api.endpoint) or False
            if repo_type == "dataset":
                info = retry_hub_read(
                    api.dataset_info, self.source, revision=revision, files_metadata=True
                )
            else:
                info = retry_hub_read(
                    api.repo_info,
                    self.source,
                    repo_type=repo_type,
                    revision=revision,
                    files_metadata=True,
                )
            self.revision = info.sha
            self.files = {entry.rfilename: entry.size for entry in info.siblings}

    def exists(self, path: str) -> bool:
        if self.s3 is not None:
            if path in self.files:
                return True
            try:
                self.files[path] = self.s3.head(self.prefix + _relative_path(path))[
                    "size"
                ]
                return True
            except FileNotFoundError:
                return False
        return Path(self.location(path)).is_file() if self.local else path in self.files

    def location(self, path: str) -> str:
        path = _relative_path(path)
        if self.s3 is not None:
            return f"s3://{self.bucket}/{self.prefix}{path}"
        if self.local:
            target = (self.root / path).resolve()
            if not target.is_relative_to(self.root):
                raise ValueError("Metadata path escapes its root")
            return str(target)
        from huggingface_hub import hf_hub_url

        return hf_hub_url(
            self.source,
            path,
            repo_type=self.repo_type,
            revision=self.revision,
            endpoint=self.endpoint,
        )

    def size(self, path: str) -> int:
        if self.s3 is not None and path not in self.files:
            self.files[path] = self.s3.head(self.prefix + _relative_path(path))["size"]
        return (
            Path(self.location(path)).stat().st_size if self.local else self.files[path]
        )

    def _open_hub_file(self, path: str):
        url = self.location(path)
        token = _hub_request_token(self.token, url)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        request = Request(url, headers=headers)
        return build_opener(_SafeRedirect()).open(request, timeout=60)

    def _read_hub_json(self, path: str) -> bytes:
        with self._open_hub_file(path) as response:
            content = response.read(16 * 1024 * 1024 + 1)
            if len(content) > 16 * 1024 * 1024:
                raise ValueError("JSON metadata exceeds 16 MiB")
            # A bounded HTTPResponse.read can return early on a broken connection.
            if response.length:
                raise IncompleteRead(content, response.length)
        return content

    def copy_file(self, path, destination):
        if self.local:
            shutil.copyfile(self.location(path), destination)
        elif self.s3 is not None:
            self.s3.download_manifest(self.prefix + path, destination, max_bytes=self.size(path))
        else:
            def download():
                remaining = self.size(path)
                with self._open_hub_file(path) as response, destination.open("wb") as output:
                    while remaining:
                        chunk = response.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise IncompleteRead(b"", remaining)
                        output.write(chunk)
                        remaining -= len(chunk)
                    if response.read(1):
                        raise ValueError("Companion Parquet file exceeds its published size")

            retry_hub_read(download)

    def _json_bytes(self, path: str, expected_hash: str | None = None) -> bytes:
        if self.size(path) > 16 * 1024 * 1024:
            raise ValueError(
                "JSON metadata exceeds 16 MiB; use Parquet metadata instead"
            )
        if self.s3 is not None:
            content = self.s3.read(self.prefix + _relative_path(path))
        elif self.local:
            content = Path(self.location(path)).read_bytes()
        else:
            content = retry_hub_read(self._read_hub_json, path)
        if expected_hash and hashlib.sha256(content).hexdigest() != expected_hash:
            raise ValueError("Metadata SHA-256 mismatch")
        return content

    def read_json(self, path: str, expected_hash: str | None = None) -> Any:
        return json.loads(self._json_bytes(path, expected_hash))

    def iter_json_rows(self, path, expected_hash):
        text = self._json_bytes(path, expected_hash).decode("utf-8-sig")
        whitespace = re.compile(r"[ \t\n\r]*")
        pos = whitespace.match(text).end()
        if text[pos : pos + 1] != "[":
            raise ValueError("JSON metadata must be a list of row objects")
        decoder = json.JSONDecoder()
        pos = whitespace.match(text, pos + 1).end()
        if text[pos : pos + 1] != "]":
            while True:
                row, pos = decoder.raw_decode(text, pos)
                yield row
                pos = whitespace.match(text, pos).end()
                if text[pos : pos + 1] == "]":
                    break
                if text[pos : pos + 1] != ",":
                    raise ValueError("Invalid JSON metadata array separator")
                pos = whitespace.match(text, pos + 1).end()
        if whitespace.match(text, pos + 1).end() != len(text):
            raise ValueError("Unexpected data after JSON metadata array")

    def capture_manifest_path(self, manifest: str):
        descriptor = self.read_json(manifest)
        if descriptor.get("format") != "parquet-image-capture" or descriptor.get(
            "version"
        ) not in (1, 2):
            raise ValueError("Unsupported image capture manifest")
        path = _relative_path(descriptor["files_manifest"])
        self.capture_digest = descriptor.get("manifest_sha256")
        if self.capture_digest is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.capture_digest
        ):
            raise ValueError("Invalid manifest SHA-256")
        return path

    def capture_manifest_version(self, path):
        if self.s3 is not None:
            head = self.s3.head(self.prefix + path)
            etag = head.get("etag")
            if etag is None:
                raise ValueError("An S3 ETag is required to cache a capture manifest.")
            return (etag, head["size"])
        stat = Path(self.location(path)).stat()
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    def iter_capture_records(self, path):
        with TemporaryDirectory() as directory:
            if self.s3 is not None:
                local = Path(directory) / "manifest.jsonl"
                self.s3.download_manifest(self.prefix + path, local)
            elif self.local:
                local = Path(self.location(path))
            else:
                raise ValueError(
                    "Capture manifests currently require a local directory or S3 source"
                )
            digest = hashlib.sha256()
            with local.open("rb") as stream:
                while line := stream.readline(1024 * 1024 + 1):
                    if len(line) > 1024 * 1024:
                        raise ValueError("Manifest line exceeds 1 MiB")
                    digest.update(line)
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    checksum = entry.get("sha256")
                    if checksum is not None and (
                        not isinstance(checksum, str)
                        or not re.fullmatch(r"[0-9a-f]{64}", checksum)
                    ):
                        raise ValueError("Invalid capture shard SHA-256")
                    yield {
                        **({"sha256": checksum} if checksum is not None else {}),
                        "path": _relative_path(entry["key"]),
                        "size": _integer(entry["size_bytes"], "size_bytes", 1),
                        "num_rows": _integer(entry["num_rows"], "num_rows"),
                    }
            if self.capture_digest and digest.hexdigest() != self.capture_digest:
                raise ValueError("Manifest SHA-256 mismatch")

    def parquet_paths(self) -> list[str]:
        if self.local:
            return [
                path.relative_to(self.root).as_posix()
                for path in sorted(self.root.rglob("*.parquet"))
            ]
        if self.s3 is not None:
            self.files = {
                entry["key"][len(self.prefix) :]: entry["size"]
                for entry in self.s3.list(self.prefix)
                if entry["key"].endswith(".parquet")
            }
        return sorted(path for path in self.files if path.endswith(".parquet"))


class _CaptureCatalogue:
    """Immutable manifest rows with a private index of ETags observed by this reader."""

    def __init__(self, path=None, *, readonly=False):
        location = (
            path.resolve().as_uri() + "?mode=ro&immutable=1"
            if readonly
            else str(path or "")
        )
        self.connection = sqlite3.connect(
            location, uri=readonly, check_same_thread=False
        )
        finalize(self, self.connection.close)
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute(
            "CREATE TEMP TABLE observed_etags(position INTEGER PRIMARY KEY, etag TEXT NOT NULL)"
        )
        if readonly:
            self.count, self.rows, self.fingerprint = self.connection.execute(
                "SELECT shards, rows, fingerprint FROM catalogue"
            ).fetchone()
        else:
            self.connection.execute("PRAGMA journal_mode=OFF")
            self.connection.execute(
                "CREATE TABLE shards (path TEXT PRIMARY KEY, position INTEGER UNIQUE, size INTEGER, num_rows INTEGER, sha256 TEXT)"
            )
            self.count = self.rows = 0

    def finish(self, fingerprint):
        self.connection.execute(
            "CREATE TABLE catalogue(shards INTEGER, rows INTEGER, fingerprint TEXT)"
        )
        self.connection.execute(
            "INSERT INTO catalogue VALUES (?, ?, ?)",
            (self.count, self.rows, fingerprint),
        )
        self.connection.commit()
        self.fingerprint = fingerprint

    def add(self, record, included):
        position = self.count if included else None
        try:
            self.connection.execute(
                "INSERT INTO shards(path, position, size, num_rows, sha256) VALUES (?, ?, ?, ?, ?)",
                (
                    record["path"],
                    position,
                    record["size"],
                    record["num_rows"],
                    record.get("sha256"),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Duplicate source shard: {record['path']}") from exc
        if included:
            self.count += 1
            self.rows += record["num_rows"]

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        path, size, rows, checksum, etag = self.connection.execute(
            "SELECT path, size, num_rows, sha256, etag FROM shards LEFT JOIN observed_etags USING(position) WHERE position = ?",
            (index,),
        ).fetchone()
        shard = {"path": path, "size": size, "num_rows": rows}
        if checksum is not None:
            shard["sha256"] = checksum
        if etag is not None:
            shard["etag"] = etag
        return shard

    def set_etag(self, index, etag):
        self.connection.execute(
            "INSERT INTO observed_etags VALUES (?, ?)", (index, etag)
        )

    def position(self, path):
        row = self.connection.execute(
            "SELECT position FROM shards WHERE path = ?", (path,)
        ).fetchone()
        return row[0] if row is not None else None


@dataclass
class _OverlayIndex:
    db: sqlite3.Connection
    snapshot: TemporaryDirectory | None = None
    reader: _ParquetFile | None = None
    info: dict | None = None

    def close(self):
        self.db.close()
        if self.snapshot is not None:
            self.snapshot.cleanup()


class ParquetDataset:
    """Discover local/Hub Parquet shards, optionally paired with a metadata manifest.

    Custom metadata is keyed by physical ``source_row``, never by a potentially
    duplicated dataset ID. Manifest source revisions are pinned before discovery.
    Image bytes and external image URLs are not read during metadata discovery.
    """

    supports_parallel_metadata_reads = True
    supports_catalogue_cache = True

    def __init__(
        self,
        source: str,
        *,
        metadata: str | None = None,
        manifest: str | None = None,
        s3_options: dict | None = None,
        endpoint: str | None = None,
        repo_type: str = "dataset",
        hf_token: str | None = None,
        revision: str | None = None,
        metadata_revision: str | None = None,
        subfolder: str | None = None,
        image_column: str | None = None,
        image_url_column: str | None = None,
        caption_column: str | None = None,
        width_column: str | None = None,
        height_column: str | None = None,
        json_columns: list[str] | None = None,
        metadata_cache_size: int = 1,
        url_metadata_cache_bytes: int = 128 * 1024 * 1024,
        max_page_bytes: int = 512 * 1024 * 1024,
        catalogue_cache_dir: str | Path | None = None,
    ):
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        if self.hf_token is None:
            try:
                from huggingface_hub import get_token
            except ImportError:
                pass
            else:
                self.hf_token = get_token()
        self._lock = RLock()
        self.metadata_cache_size = _integer(
            metadata_cache_size, "metadata_cache_size", 1
        )
        self.max_page_bytes = _integer(max_page_bytes, "max_page_bytes", 1)
        self.parallel_reads = _integer(
            (s3_options or {}).get("max_connections", 4), "max_connections", 1
        )
        self.url_metadata_cache_bytes = _integer(
            url_metadata_cache_bytes, "url_metadata_cache_bytes"
        )
        self._metadata_cache: OrderedDict[int, dict[int, dict]] = OrderedDict()
        self._files: OrderedDict[int, _ParquetFile] = OrderedDict()
        self._verified_s3_etags: dict[int, str] = {}
        self._metadata_repo = None
        self._repacked_cache = None
        self._shard_cache = None
        self._expected_source_revision = None
        self._local_digests = OrderedDict()
        self._overlays = OrderedDict()
        self._metadata_cache_dir = None
        capture_manifest = manifest
        manifest: dict = {}
        if metadata is not None:
            self._metadata_repo = _Repository(
                metadata, self.hf_token, metadata_revision, s3_options=s3_options
            )
            manifest = self._metadata_repo.read_json(MANIFEST)
            if (
                manifest.get("format") != "webshart-parquet"
                or manifest.get("version") != 1
            ):
                raise ValueError("Unsupported webshart Parquet metadata manifest")
            pinned = manifest.get("source", {})
            if str(source).startswith("s3://"):
                if pinned.get("uri") != str(source).rstrip("/"):
                    raise ValueError(
                        "Metadata manifest belongs to a different S3 source"
                    )
            elif not Path(source).is_dir():
                normalized = (
                    str(source)
                    .removeprefix("https://huggingface.co/datasets/")
                    .rstrip("/")
                )
                if pinned.get("repo_id") != normalized:
                    raise ValueError(
                        "Metadata manifest belongs to a different source repository"
                    )
                if not re.fullmatch(r"[0-9a-f]{40}", pinned.get("revision", "")):
                    raise ValueError("Remote metadata must pin a source commit SHA")
                if revision is not None and revision != pinned["revision"]:
                    raise ValueError("Source revision conflicts with metadata manifest")
                revision = pinned["revision"]
        self._source_repo = _Repository(
            source,
            self.hf_token,
            revision,
            endpoint=endpoint,
            repo_type=repo_type,
            s3_options=s3_options,
        )
        self.name = str(source)
        self.source_revision = self._source_repo.revision
        self.metadata_revision = (
            self._metadata_repo.revision if self._metadata_repo else None
        )
        columns = manifest.get("columns", {})
        self.image_column = image_column or columns.get("image", "image")
        self.image_url_column = image_url_column or columns.get("image_url")
        if self.image_url_column is not None and (
            not isinstance(self.image_url_column, str) or not self.image_url_column
        ):
            raise ValueError("image_url_column must be a nonempty column name")
        self.caption_column = caption_column or columns.get("captions", "captions")
        self.width_column = width_column or columns.get("width", "width")
        self.height_column = height_column or columns.get("height", "height")
        self.json_columns = list(
            json_columns
            if json_columns is not None
            else manifest.get("json_columns", [])
        )
        self.metadata_mode = manifest.get("metadata_mode", "overlay")
        if self.metadata_mode not in ("overlay", "replace"):
            raise ValueError("metadata_mode must be 'overlay' or 'replace'")
        prefix = _relative_path(subfolder.rstrip("/")) + "/" if subfolder else ""
        capture_path = None
        if capture_manifest is not None:
            if metadata is not None:
                raise ValueError("Select either a capture manifest or custom metadata")
            capture_path = self._source_repo.capture_manifest_path(
                _relative_path(capture_manifest)
            )
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "source": self._source_repo.source,
                    "revision": self.source_revision,
                    "endpoint": (s3_options or {}).get("endpoint_url")
                    or os.environ.get("AWS_ENDPOINT_URL_S3")
                    or os.environ.get("AWS_ENDPOINT_URL")
                    or os.environ.get("AWS_ENDPOINT"),
                    "capture": getattr(self._source_repo, "capture_digest", None),
                    "metadata": metadata,
                    "metadata_revision": self.metadata_revision,
                    "columns": [
                        self.image_column,
                        self.image_url_column,
                        self.caption_column,
                        self.width_column,
                        self.height_column,
                        self.json_columns,
                    ],
                },
                sort_keys=True,
            ).encode()
        )
        if capture_path is not None:
            self._shards = self._open_capture_catalogue(
                capture_path, prefix, fingerprint, catalogue_cache_dir
            )
            self.fingerprint = self._shards.fingerprint
            self._published_rows = self._shards.rows
        else:
            if metadata is not None:
                records = manifest.get("shards")
                if not isinstance(records, list):
                    raise ValueError("Manifest shards must be a list")
            else:
                records = ({"path": path} for path in self._source_repo.parquet_paths())
            self._shards = []
            self._scan_shards(records, prefix, fingerprint, self._shards)
            self.fingerprint = fingerprint.hexdigest()
            self._published_rows = (
                sum(shard["num_rows"] for shard in self._shards)
                if metadata is not None
                and all("num_rows" in shard for shard in self._shards)
                else None
            )
        if not self._shards:
            raise ValueError("No Parquet shards found")

    def _open_capture_catalogue(self, path, prefix, fingerprint, cache_dir):
        repository = self._source_repo

        def build(catalogue):
            records = repository.iter_capture_records(path)
            self._scan_shards(records, prefix, fingerprint, catalogue)
            if not catalogue:
                raise ValueError("No Parquet shards found")
            catalogue.finish(fingerprint.hexdigest())

        if cache_dir is None:
            catalogue = _CaptureCatalogue()
            build(catalogue)
            return catalogue

        directory = Path(cache_dir)
        directory.mkdir(parents=True, exist_ok=True)
        version = repository.capture_manifest_version(path)
        identity = [fingerprint.hexdigest(), path, prefix, version]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        publication = directory / f"capture-catalogue-v1-{key}.sqlite3"
        if not publication.is_file():
            with FileLock(str(publication) + ".lock"):
                if not publication.is_file():
                    with TemporaryDirectory(dir=directory) as staging:
                        temporary = Path(staging) / "catalogue.sqlite3"
                        catalogue = _CaptureCatalogue(temporary)
                        try:
                            build(catalogue)
                            if repository.capture_manifest_version(path) != version:
                                raise ValueError(
                                    "Capture manifest changed while indexing it."
                                )
                        finally:
                            catalogue.connection.close()
                        temporary.replace(publication)
        return _CaptureCatalogue(publication, readonly=True)

    def _scan_shards(self, records, prefix, fingerprint, shards):
        capture = isinstance(shards, _CaptureCatalogue)
        paths = set()
        for record in records:
            record = dict(record)
            path = _relative_path(record["path"])
            included = path.startswith(prefix)
            if capture:
                shards.add(record, included)
            else:
                if path in paths:
                    raise ValueError(f"Duplicate source shard: {path}")
                paths.add(path)
            if not path.endswith(".parquet"):
                raise ValueError("Source shards must be Parquet files")
            if not included:
                continue
            if capture and self._source_repo.s3 is not None:
                actual_size = record["size"]
            else:
                if not self._source_repo.exists(path):
                    raise ValueError(f"Missing source shard: {path}")
                actual_size = self._source_repo.size(path)
            if (
                "size" in record
                and _integer(record["size"], "shard size", 1) != actual_size
            ):
                raise ValueError(f"Source size mismatch: {path}")
            record["size"] = actual_size
            if "num_rows" in record:
                _integer(record["num_rows"], "num_rows")
            if "metadata_path" in record:
                metadata_path = _relative_path(record["metadata_path"])
                if not self._metadata_repo or not self._metadata_repo.exists(
                    metadata_path
                ):
                    raise ValueError(f"Missing metadata file: {metadata_path}")
                if not metadata_path.endswith((".parquet", ".json")):
                    raise ValueError("Custom metadata must be JSON or Parquet")
            if "metadata_sha256" in record and not re.fullmatch(
                r"[0-9a-f]{64}", record["metadata_sha256"]
            ):
                raise ValueError("Invalid metadata SHA-256")
            if not capture:
                shards.append(record)
            # The manifest digest already covers the per-object hashes. Keep the existing catalogue ID.
            if capture and self._source_repo.capture_digest:
                record.pop("sha256", None)
            fingerprint.update(json.dumps(record, sort_keys=True).encode())

    def disk_inventory(self):
        """Use published sizes and row counts only, never open a payload shard."""
        from .disk import DiskInventory

        if isinstance(self._shards, _CaptureCatalogue):
            return DiskInventory._from_connection(self._shards.connection)
        return DiskInventory.from_shards(self._shards)

    def enable_shard_cache(
        self, location: str, cache_limit_gb: float = 25.0, parallel_downloads: int = 4
    ):
        self._shard_cache = _ParquetCache(
            str(location), cache_limit_gb, parallel_downloads
        )
        self._prefill_settings = (
            Path(location),
            int(cache_limit_gb * 1024**3),
            parallel_downloads,
        )

    def enable_repacked_cache(self, location, cache_limit_gb, image_columns=None):
        """Keep verified, small-page copies of pinned Hub shards for batched image reads."""
        if self._shard_cache is None or self._source_repo.local or self._source_repo.s3 is not None:
            raise ValueError("Repacked caching requires a Hub dataset with a source shard cache")
        if image_columns is not None and (not image_columns or isinstance(image_columns, str)):
            raise ValueError("Provide a sequence of image column names")
        if Path(location).resolve() == self._prefill_settings[0].resolve():
            raise ValueError("Use separate directories for source and repacked shards")
        self._repack_columns = None if image_columns is None else tuple(sorted(set(image_columns)))
        self._repacked_cache = _ParquetCache(str(location), cache_limit_gb, 1)
        self._repacked_budget = int(cache_limit_gb * 1024**3)

    def _repack_key(self, index):
        url = self._source_repo.location(self._shard(index)["path"])
        return json.dumps(["parquet-pages-v1", url, self._repack_columns], separators=(",", ":"))

    def _prefill_shard(self, index, *, reason="prefill"):
        if self._repacked_cache is None:
            return self._file(index, payload=True).cache_shard(self._shard_cache, reason=reason)
        key = self._repack_key(index)
        ready = self._repacked_cache.repacked_shard(key)
        if ready is not None:
            return ready
        from .repack import _write_verified_shard

        original = self._file(index, payload=True).cache_shard(self._shard_cache, reason=reason)
        return self._repacked_cache.repacked_shard(
            key, lambda destination: _write_verified_shard(original.path, destination, self._repack_columns)
        )

    def batch_prefill(self, *, max_bytes=None):
        """Prefetch and lease physical shards in a batch consumer's next-use order."""
        if self._shard_cache is None or self._source_repo.local:
            return None
        from .parquet_prefill import BatchShardPrefill

        _, budget, parallelism = self._prefill_settings
        if self._repacked_cache is not None:
            budget = min(budget, self._repacked_budget)
        return BatchShardPrefill(
            self.num_shards, budget, parallelism, lambda idx: self._shard(idx)["size"],
            self._prefill_shard, max_bytes,
        )

    def sequential_prefill(
        self, *, active_shards=1, shuffle_seed=None, group_size=1, prefix_groups=0, max_bytes=None, lookahead_windows=1
    ):
        """Read whole shards into the remote cache in physical or seeded order."""
        if self._shard_cache is None or self._source_repo.local:
            return None
        from .parquet_prefill import SequentialShardPrefill, shard_order

        directory, budget, parallelism = self._prefill_settings
        order = shard_order(self.num_shards, shuffle_seed, group_size, prefix_groups)
        return SequentialShardPrefill(
            directory,
            budget,
            parallelism,
            order,
            lambda index: self._shard(index)["size"],
            self._prefill_shard,
            active_shards,
            max_bytes,
            lookahead_windows,
        )

    def io_stats(self):
        """Logical S3 transport operations and transferred bytes. SDK retries are internal."""
        return (
            self._source_repo.s3.io_stats() if self._source_repo.s3 is not None else {}
        )

    def get_shard_retrieval_stats(self):
        """Return counters for this session's physical source shard cache."""
        return self._shard_cache.retrieval_stats() if self._shard_cache is not None else None

    def share_shard_retrieval_stats(self, source):
        """Share counters with another reader, without sharing its cache scheduling."""
        if self._shard_cache is None or source._shard_cache is None:
            raise ValueError("Enable both shard caches first")
        self._shard_cache.share_retrieval_stats(source._shard_cache)

    @property
    def num_shards(self) -> int:
        return len(self._shards)

    @property
    def physical_row_count(self):
        """A published row count, available without opening any shard."""
        return self._published_rows

    @_synchronized
    def _shard(self, index: int) -> dict:
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < self.num_shards
        ):
            raise IndexError("Parquet shard index out of bounds")
        return self._shards[index]

    def _reader_revision(self, shard, reader):
        repository = self._source_repo
        if repository.local:
            with Path(repository.location(shard["path"])).open("rb") as stream:
                stat = os.fstat(stream.fileno())
                stamp = (
                    stat.st_dev,
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                )
                if stamp not in self._local_digests:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if os.fstat(stream.fileno()).st_ctime_ns != stat.st_ctime_ns:
                        raise ValueError(
                            "Parquet object changed while computing its content revision."
                        )
                    self._local_digests[stamp] = digest
                    if len(self._local_digests) > self.metadata_cache_size:
                        self._local_digests.popitem(last=False)
                self._local_digests.move_to_end(stamp)
                return f"sha256:{self._local_digests[stamp]}"
        if repository.s3 is None:
            return f"hub:{repository.revision}"
        etag = reader.info().get("etag")
        if etag is None:
            raise ValueError("An S3 ETag is required to pin a prepared Parquet source.")
        return f"s3:{etag}"

    @_synchronized
    def bind_source_revisions(self, lookup):
        """Look up prepared content pins by shard index on subsequent reader opens."""
        self._expected_source_revision = lookup
        self._files.clear()
        self._metadata_cache.clear()
        for overlay in self._overlays.values():
            overlay.close()
        self._overlays.clear()

    def _pinned_hub_revision(self, index, shard):
        repo = self._source_repo
        if (
            repo.local
            or repo.s3 is not None
            or not (
                shard.get("metadata_path")
                and shard.get("metadata_sha256")
                and "num_rows" in shard
            )
        ):
            return None
        revision = f"hub:{repo.revision}"
        lookup = self._expected_source_revision
        if lookup is not None:
            expected = lookup(index)
            if expected is not None and expected != revision:
                raise ValueError(
                    "Parquet object changed since the accepted dataset view was prepared."
                )
        return revision

    def source_revision_for_shard(self, index):
        shard = self._shard(index)
        if revision := self._pinned_hub_revision(index, shard):
            return revision
        reader = self._file(index)
        with self._lock:
            return self._view_revision(index, self._shard(index), reader)

    def _view_revision(self, index, shard, reader):
        physical = self._reader_revision(shard, reader)
        if "metadata_path" in shard and "metadata_sha256" not in shard:
            overlay = self._overlay_index(index, shard, reader.info())
            (digest,) = overlay.db.execute("SELECT digest FROM revision").fetchone()
            return json.dumps([physical, digest], separators=(",", ":"))
        return physical

    def _file(self, index: int, *, payload: bool = False) -> _ParquetFile:
        with self._lock:
            shard = self._shard(index)
            if index in self._files:
                self._files.move_to_end(index)
                return self._files[index]
            verified_etag = (
                shard.get("etag")
                if isinstance(self._shards, _CaptureCatalogue)
                else self._verified_s3_etags.get(index)
            )

        reader = _ParquetFile(
            self._source_repo.location(shard["path"]),
            size=shard["size"],
            hf_token=self.hf_token,
            max_page_bytes=self.max_page_bytes,
            s3=self._source_repo.s3,
            cache=self._shard_cache,
            expected_sha256=shard.get("sha256"),
            verified_s3_etag=verified_etag,
            cache_payload=payload,
        )
        info = reader.info()
        with self._lock:
            shard = self._shard(index)
            if self._expected_source_revision is not None:
                expected = self._expected_source_revision(index)
                if (
                    expected is not None
                    and self._view_revision(index, shard, reader) != expected
                ):
                    raise ValueError(
                        "Parquet object changed since the accepted dataset view was prepared."
                    )
            etag = info.get("etag")
            if etag is not None:
                if "etag" in shard and shard["etag"] != etag:
                    raise OSError(
                        "S3 object changed since its first read; reopen the dataset"
                    )
            count = info["num_rows"]
            if "num_rows" in shard and count != shard["num_rows"]:
                raise ValueError("Source row count does not match metadata manifest")
            shard["num_rows"] = count
            if etag is not None:
                if isinstance(self._shards, _CaptureCatalogue):
                    if "etag" not in shard:
                        self._shards.set_etag(index, etag)
                else:
                    self._verified_s3_etags[index] = etag
                    shard["etag"] = etag
            if index in self._files:
                self._files.move_to_end(index)
                return self._files[index]
            self._files[index] = reader
            if len(self._files) > self.metadata_cache_size:
                self._files.popitem(last=False)
            return reader

    def get_shard_info(self, index: int) -> dict:
        shard = self._shard(index)
        if "num_rows" not in shard:
            self._file(index)
        return {**shard, "num_samples": shard["num_rows"], "format": "parquet"}

    @_synchronized
    def get_shard_position(self, path: str) -> int | None:
        """Resolve a repository-relative shard path within this dataset selection."""
        path = _relative_path(path)
        if isinstance(self._shards, _CaptureCatalogue):
            return self._shards.position(path)
        return next(
            (
                index
                for index, shard in enumerate(self._shards)
                if shard["path"] == path
            ),
            None,
        )

    def __len__(self) -> int:
        return self.count_rows()

    def count_rows(self, *, exclude_null_images=False, shard_index=None) -> int:
        """Count physical rows, optionally requiring embedded non-null image bytes.

        Null counts use Parquet footer statistics when available. Missing
        statistics require reading the affected image column. An empty byte
        string counts as present. Physical row indices are unchanged.
        """
        indices = range(self.num_shards) if shard_index is None else (shard_index,)
        if not exclude_null_images:
            published = self.physical_row_count if shard_index is None else None
            if published is not None:
                return published
            return sum(self.get_shard_info(index)["num_rows"] for index in indices)
        if self.image_url_column:
            raise ValueError("Excluding null images requires an embedded image column")
        return sum(
            self._file(index).count_present_images(self.image_column)
            for index in indices
        )

    def list_samples_in_shard(self, index: int) -> list[str]:
        shard = self.get_shard_info(index)
        return [f"{shard['path']}/{row:012d}" for row in range(shard["num_rows"])]

    def _decode(self, row: dict) -> dict:
        for column in self.json_columns:
            if column in row and isinstance(row[column], str):
                row[column] = json.loads(row[column])
        return row

    @_synchronized
    def _metadata(self, index: int) -> dict[int, dict]:
        if index in self._metadata_cache:
            self._metadata_cache.move_to_end(index)
            return self._metadata_cache[index]
        reader = self._file(index)
        if self.image_url_column and self.metadata_mode == "overlay":
            reader.cache_source(self.url_metadata_cache_bytes)
        shard = self._shard(index)
        info = reader.info()
        binary_columns = set(info["binary_columns"])
        columns = [
            column
            for column in info["columns"]
            if column not in binary_columns and column != self.image_column
        ]
        records = {}
        if self.metadata_mode == "overlay" and columns:
            cached = reader.prefetch_columns(
                columns, parallel_reads=self.parallel_reads, shard_cache=self._shard_cache
            )
            records = {
                row_index: self._decode(row)
                for row_index, row in enumerate(
                    reader.rows_at(
                        list(range(info["num_rows"])),
                        columns=columns,
                        parallel_reads=self.parallel_reads,
                        shard_cache=None if cached else self._shard_cache,
                    )
                )
            }
        if "metadata_path" in shard or self.metadata_mode == "replace":
            overlay = self._overlay_index(index, shard, info)
            for batch in batched(overlay.db.execute("SELECT position, value FROM overlay"), 256):
                positions, stored = zip(*batch, strict=True)
                values = self._overlay_values(overlay, stored, None, self.parallel_reads)
                for row_index, value in zip(positions, values, strict=True):
                    records.setdefault(row_index, {}).update(value)
        self._metadata_cache[index] = records
        if len(self._metadata_cache) > self.metadata_cache_size:
            self._metadata_cache.popitem(last=False)
        return records

    def _overlay_index(self, index, shard, info):
        if index in self._overlays:
            self._overlays.move_to_end(index)
            return self._overlays[index]
        if "metadata_path" not in shard:
            raise ValueError(
                "Replacement metadata requires a metadata file for every shard"
            )
        if info is None:
            info = self._file(index).info()
        path = shard["metadata_path"]
        expected_hash = shard.get("metadata_sha256")
        repository = self._metadata_repo
        forbidden = set(info["binary_columns"]) | {self.image_column, self.image_url_column}
        db = sqlite3.connect("", check_same_thread=False)
        overlay = _OverlayIndex(db)
        try:
            if path.endswith(".json"):
                rows = repository.iter_json_rows(path, expected_hash)
            else:
                if expected_hash:
                    overlay.snapshot = TemporaryDirectory()
                    local = Path(overlay.snapshot.name) / "companion.parquet"
                    repository.copy_file(path, local)
                    with local.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
                            raise ValueError("Metadata SHA-256 mismatch")
                    reader = _ParquetFile(str(local), max_page_bytes=self.max_page_bytes)
                else:
                    reader = _ParquetFile(
                        repository.location(path), size=repository.size(path), hf_token=self.hf_token,
                        max_page_bytes=self.max_page_bytes, s3=repository.s3,
                    )
                schema = reader.info()
                if schema["binary_columns"]:
                    raise ValueError("Custom metadata must not contain binary payload columns")
                if forbidden.intersection(schema["columns"]):
                    raise ValueError("Custom metadata cannot override payload columns")
                if expected_hash:
                    overlay.reader, overlay.info = reader, schema
                    if "source_row" not in schema["columns"]:
                        raise ValueError("Custom metadata requires source_row")
                    identity = [key for key in ("source_row", "source_path") if key in schema["columns"]]
                    rows = reader.rows(columns=identity)
                else:
                    rows = reader.rows()
            db.execute(
                "CREATE TABLE overlay(position INTEGER PRIMARY KEY, value BLOB NOT NULL)"
            )
            digest = hashlib.sha256() if expected_hash is None else None
            for offset, row in enumerate(rows):
                if not isinstance(row, dict):
                    raise ValueError("Custom metadata rows must be objects")
                i = _integer(row.get("source_row"), "source_row")
                if i >= info["num_rows"]:
                    raise ValueError("Invalid out-of-bounds metadata source_row")
                if "source_path" in row and row["source_path"] != shard["path"]:
                    raise ValueError("Metadata source_path does not match its shard")
                if forbidden.intersection(row):
                    raise ValueError("Custom metadata cannot override payload columns")
                try:
                    stored = offset if overlay.reader is not None else pickle.dumps(self._decode(row), protocol=5)
                    db.execute("INSERT INTO overlay VALUES (?,?)", (i, stored))
                    if digest is not None:
                        digest.update(stored)
                except sqlite3.IntegrityError as exc:
                    raise ValueError("Duplicate metadata source_row") from exc
            if self.metadata_mode == "replace" and db.total_changes != info["num_rows"]:
                raise ValueError("Replacement metadata must cover every source row")
            if digest is not None:
                db.execute("CREATE TABLE revision(digest TEXT)")
                db.execute("INSERT INTO revision VALUES (?)", (digest.hexdigest(),))
            db.commit()
        except BaseException:
            overlay.close()
            raise
        self._overlays[index] = overlay
        if len(self._overlays) > self.metadata_cache_size:
            self._overlays.popitem(last=False)[1].close()
        return overlay

    def _overlay_values(self, overlay, stored, fields, parallel_reads):
        if overlay.reader is None:
            return [pickle.loads(value) if value is not None else {} for value in stored]
        offsets = [value for value in stored if value is not None]
        columns = self._metadata_columns(overlay.info, fields)
        if not offsets or not columns:
            return [{} for _ in stored]
        projected = iter(overlay.reader.rows_at(offsets, columns=columns, parallel_reads=parallel_reads))
        return [self._decode(next(projected)) if value is not None else {} for value in stored]

    @staticmethod
    def _check_row(shard, index):
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < shard["num_rows"]
        ):
            raise IndexError("Parquet sample index out of bounds")

    def _row_metadata(self, shard, index, record, fields=None):
        metadata = deepcopy(
            record
            if fields is None
            else {name: record[name] for name in fields if name in record}
        )
        for output, column in (
            ("captions", self.caption_column),
            ("width", self.width_column),
            ("height", self.height_column),
        ):
            if (
                (fields is None or output in fields)
                and column in record
                and output not in metadata
            ):
                metadata[output] = deepcopy(record[column])
        metadata["source_path"] = shard["path"]
        metadata["source_row"] = index
        return metadata

    def get_metadata(self, shard_index: int, sample_index: int) -> dict:
        shard = self.get_shard_info(shard_index)
        self._check_row(shard, sample_index)
        record = self._metadata(shard_index).get(sample_index, {})
        return self._row_metadata(shard, sample_index, record)

    def read_metadata_rows(
        self, shard_index, indices, *, fields=None, parallel_reads=4
    ):
        """Read selected physical rows in order. Identity is always returned.

        Source columns are projected at the reader, using a cached S3 shard when
        available. A disk-backed index validates custom metadata coverage and
        uniqueness independently of the requested rows.
        """
        shard = self.get_shard_info(shard_index)
        indices = list(indices)
        for index in indices:
            self._check_row(shard, index)
        if isinstance(fields, str):
            raise TypeError("fields must be a collection of column names")
        fields = None if fields is None else frozenset(fields)
        if not indices or fields == frozenset():
            return [
                {"source_path": shard["path"], "source_row": index} for index in indices
            ]
        if self.metadata_mode == "replace":
            info = (
                None
                if self._pinned_hub_revision(shard_index, shard)
                else self._file(shard_index).info()
            )
            rows = ({} for _ in indices)
        else:
            reader = self._file(shard_index)
            info = reader.info()
            columns = self._metadata_columns(info, fields)
            rows = (
                (
                    self._decode(row)
                    for row in reader.rows_at(
                        indices,
                        columns=columns,
                        parallel_reads=parallel_reads,
                        shard_cache=self._shard_cache,
                    )
                )
                if columns
                else ({} for _ in indices)
            )
        if "metadata_path" in shard or self.metadata_mode == "replace":
            with self._lock:
                overlay = self._overlay_index(shard_index, shard, info)
                output = []
                stored = []
                for index in indices:
                    record = overlay.db.execute("SELECT value FROM overlay WHERE position=?", (index,)).fetchone()
                    stored.append(record[0] if record is not None else None)
                values = self._overlay_values(overlay, stored, fields, parallel_reads)
                for index, row, value in zip(indices, rows, values, strict=True):
                    row.update(value)
                    output.append(self._row_metadata(shard, index, row, fields))
                return output
        return [
            self._row_metadata(shard, index, row, fields)
            for index, row in zip(indices, rows, strict=True)
        ]

    def _metadata_columns(self, info, fields):
        excluded = set(info["binary_columns"]) | {self.image_column}
        columns = [name for name in info["columns"] if name not in excluded]
        if fields is None:
            return columns
        aliases = {
            "captions": self.caption_column,
            "width": self.width_column,
            "height": self.height_column,
        }
        requested = fields.union(aliases[name] for name in fields if name in aliases)
        return [name for name in columns if name in requested]

    def _iter_projected_rows(self, reader, info, columns):
        if self._source_repo.local:
            yield from reader.rows(columns=columns)
            return

        starts = tuple(accumulate(info["row_groups"], initial=0))

        def read_groups(start, stop):
            cached = reader.prefetch_columns(
                columns,
                max_bytes=PROJECTED_SCAN_CACHE_BYTES,
                parallel_reads=self.parallel_reads,
                start_group=start,
                stop_group=stop,
                shard_cache=self._shard_cache,
            )
            if cached or stop - start <= 1:
                yield from reader.rows(
                    columns=columns,
                    start=starts[start],
                    stop=starts[stop],
                    shard_cache=None if cached else self._shard_cache,
                    cache_payload=False,
                )
            else:
                mid = (start + stop) // 2
                yield from read_groups(start, mid)
                yield from read_groups(mid, stop)

        if len(starts) > 1:
            yield from read_groups(0, len(starts) - 1)

    def _iter_source_metadata(self, shard_index, shard, fields):
        reader = self._file(shard_index)
        info = reader.info()
        columns = self._metadata_columns(info, fields)
        rows = (
            self._iter_projected_rows(reader, info, columns)
            if columns
            else ({} for _ in range(shard["num_rows"]))
        )
        for index, row in enumerate(rows):
            yield self._row_metadata(shard, index, self._decode(row), fields)


@dataclass
class ParquetSample:
    """Image payload, optional decoded pixels, and metadata for a physical Parquet row.

    ``data`` is None for missing images or disabled/failed URL reads. ``payloads`` retains every
    requested source value. URL fetching requires explicit loader opt-in.
    """

    path: str
    data: bytes | None
    metadata: dict[str, Any]
    payloads: dict[str, Any]
    error: str | None = None
    decoded_jxl: DecodedJxlImage | JxlDecodeError | None = None

    @property
    def size(self) -> int:
        return len(self.data) if self.data is not None else 0

    @property
    def captions(self):
        return self.metadata.get("captions")

    @property
    def caption(self):
        value = self.captions
        return (value[0] if value else None) if isinstance(value, list) else value

    @property
    def width(self):
        return self.metadata.get("width")

    @property
    def height(self):
        return self.metadata.get("height")

    @property
    def aspect_ratio(self):
        return self.width / self.height if self.width and self.height else None


def _sample_payload_bytes(sample: ParquetSample) -> int:
    pending = [sample.data, sample.payloads]
    seen = set()
    total = 0
    while pending:
        value = pending.pop()
        if isinstance(value, bytes):
            identity = id(value)
            if identity not in seen:
                seen.add(identity)
                total += len(value)
        elif isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return total


class ParquetDataLoader:
    """Stream selected payload columns page by page, not whole column chunks.

    Random access scans preceding rows within the selected row group. Prefer
    ``iter_shard`` for large row groups to reuse decoded dictionaries/pages.
    """

    supports_sparse_payload_reads = True

    def __init__(
        self,
        dataset: ParquetDataset,
        *,
        image_columns: list[str] | None = None,
        fetch_external_urls: bool = False,
        url_options: URLImageOptions | None = None,
        on_url_error: str = "raise",
    ):
        if not isinstance(dataset, ParquetDataset):
            raise TypeError("ParquetDataLoader requires a ParquetDataset")
        self.dataset = dataset
        if on_url_error not in {"raise", "return"}:
            raise ValueError("on_url_error must be 'raise' or 'return'")
        if fetch_external_urls and not dataset.image_url_column:
            raise ValueError("URL fetching requires image_url_column")
        self.fetch_external_urls = fetch_external_urls
        self.url_options = url_options or URLImageOptions()
        self.on_url_error = on_url_error
        self._url_client = (
            URLImageClient(self.url_options) if fetch_external_urls else None
        )
        self.image_columns = list(
            dict.fromkeys(
                [
                    dataset.image_url_column or dataset.image_column,
                    *(image_columns or []),
                ]
            )
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def get_metadata(self, shard_index: int, sample_index: int | None = None) -> dict:
        if sample_index is not None:
            return self.dataset.get_metadata(shard_index, sample_index)
        return {
            entry["filename"]: entry
            for entry in self.list_samples_in_shard(shard_index)
        }

    def iter_samples_in_shard(
        self, shard_index: int, *, metadata_fields=None, batch_size=256, row_filter: ParquetRowFilter | None = None
    ):
        """Yield valid physical rows in capture order, with bounded batches for custom overlays."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        shard = self.dataset.get_shard_info(shard_index)
        filter_only = set()
        if metadata_fields is None:
            records = self.dataset._metadata(shard_index)
            rows = (
                self.dataset._row_metadata(shard, index, records.get(index, {}))
                for index in range(shard["num_rows"])
            )
        else:
            fields = {*metadata_fields, "url_status", "stored_bytes", "stored_format"}
            if row_filter is not None:
                filter_only = set(row_filter.fields) - fields
                fields.update(filter_only)
            if "metadata_path" not in shard and self.dataset.metadata_mode != "replace":
                rows = self.dataset._iter_source_metadata(shard_index, shard, fields)
            else:
                rows = (
                    row
                    for start in range(0, shard["num_rows"], batch_size)
                    for row in self.dataset.read_metadata_rows(
                        shard_index,
                        range(start, min(start + batch_size, shard["num_rows"])),
                        fields=fields,
                        parallel_reads=self.dataset.parallel_reads,
                    )
                )
        for metadata in rows:
            row_index = metadata["source_row"]
            if metadata.get("url_status", "ok") != "ok" or (
                "stored_bytes" in metadata and not metadata["stored_bytes"]
            ):
                continue
            if row_filter is not None:
                if not row_filter.accepts(metadata):
                    continue
                for field in filter_only:
                    metadata.pop(field, None)
            extension = "jxl" if metadata.get("stored_format") == "jxl" else "jpg"
            yield {
                **metadata,
                "sample_idx": row_index,
                "shard_idx": shard_index,
                "filename": f"{metadata['source_path']}/{row_index:012d}.{extension}",
            }

    def list_samples_in_shard(
        self, shard_index: int, *, metadata_fields=None, row_filter=None
    ) -> list[dict]:
        return list(
            self.iter_samples_in_shard(shard_index, metadata_fields=metadata_fields, row_filter=row_filter)
        )

    def list_shard_sample_aspect_buckets(
        self,
        shard_indices: list[int],
        *,
        key="aspect",
        target_pixel_area=None,
        target_resolution_multiple=64,
        round_to=2,
        metadata_fields=None,
        row_filter=None,
    ) -> list[dict]:
        if metadata_fields is not None:
            metadata_fields = {*metadata_fields, "width", "height"}
        output = []
        for shard in shard_indices:
            entries = [
                entry
                for entry in self.list_samples_in_shard(
                    shard, metadata_fields=metadata_fields, row_filter=row_filter
                )
                if entry.get("width", 0)
                and entry.get("height", 0)
                and entry["width"] > 0
                and entry["height"] > 0
            ]
            keys = _parquet_bucket_keys(
                [(entry["width"], entry["height"]) for entry in entries],
                key,
                target_pixel_area,
                target_resolution_multiple,
                round_to,
            )
            buckets = {}
            for bucket, entry in zip(keys, entries):
                buckets.setdefault(bucket, []).append(entry)
            output.append(
                {
                    "shard_idx": shard,
                    "shard_name": self.dataset._shard(shard)["path"],
                    "buckets": buckets,
                }
            )
        return output

    def _sample(
        self, shard_index: int, sample_index: int, payloads: dict, metadata=None,
        *, decoded_jxl=None, url_jxl_max_pixels=None,
    ) -> ParquetSample:
        error = None
        if self.dataset.image_url_column:
            data = None
            if self.fetch_external_urls:
                try:
                    url = payloads[self.dataset.image_url_column]
                    if url_jxl_max_pixels is None:
                        data = self._url_client.fetch(url)
                    else:
                        data, decoded_jxl = self._url_client._fetch_jxl(url, url_jxl_max_pixels)
                except URLImageError as failure:
                    if self.on_url_error == "raise":
                        raise
                    error = str(failure)
        else:
            value = payloads[self.dataset.image_column]
            data = value.get("bytes") if isinstance(value, dict) else value
        if data is not None and not isinstance(data, bytes):
            raise TypeError(
                "Image column must contain binary bytes or an image struct with bytes/path"
            )
        if metadata is None:
            metadata = self.get_metadata(shard_index, sample_index)
        return ParquetSample(
            path=f"{metadata['source_path']}/{sample_index:012d}",
            data=data,
            metadata=metadata,
            payloads=payloads,
            error=error,
            decoded_jxl=decoded_jxl,
        )

    def load_sample(self, shard_index: int, sample_index: int) -> ParquetSample:
        self.get_metadata(shard_index, sample_index)
        rows = self.dataset._file(shard_index, payload=True).rows(
            columns=self.image_columns,
            start=sample_index,
            stop=sample_index + 1,
            shard_cache=self.dataset._shard_cache,
        )
        return self._sample(shard_index, sample_index, next(rows))

    def load_samples(
        self,
        requests: list[tuple[int, int]],
        *,
        parallel_reads: int = 4,
        metadata_fields=None,
        cache_payload: bool | None = None,
        decode_jxl: bool = False,
        jxl_max_pixels: int = 40_000_000,
    ) -> list[ParquetSample]:
        """Batch physical rows, sharing row-group reads and preserving duplicates/order.

        Set ``cache_payload=False`` to read cold rows by range without filling the
        whole-shard cache. The default uses whole-shard caching for single-shard
        batches and lets the native reader choose for scattered batches.

        With ``decode_jxl=True``, ``decoded_jxl`` holds 8-bit pixels or a
        per-row decode error for JPEG XL payloads. Other rows have ``decoded_jxl=None``.
        """
        parallel_reads = _integer(parallel_reads, "parallel_reads", 1)
        decode_columns = {}
        url_jxl_max_pixels = None
        if decode_jxl:
            limit = _integer(jxl_max_pixels, "JPEG XL pixel limit", 1)
            if self.dataset.image_url_column:
                url_jxl_max_pixels = limit
            else:
                decode_columns["decode_jxl"] = (self.dataset.image_column, limit)
        groups = {}
        for position, (shard, row) in enumerate(requests):
            groups.setdefault(shard, []).append((position, row))
        output = [None] * len(requests)
        populate = len(groups) == 1 if cache_payload is None else cache_payload
        shard_workers = min(parallel_reads, len(groups))
        # There is one concurrency budget across shards and native row groups.
        row_workers = parallel_reads // max(1, shard_workers)

        def read_group(item):
            shard, selected = item
            indices = [row for _, row in selected]
            metadata = self.dataset.read_metadata_rows(
                shard, indices, fields=metadata_fields, parallel_reads=row_workers
            )
            lease = None
            if self.dataset._repacked_cache is not None:
                lease = (
                    self.dataset._prefill_shard(shard) if populate
                    else self.dataset._repacked_cache.repacked_shard(self.dataset._repack_key(shard))
                )
            if lease is None:
                reader = self.dataset._file(shard, payload=populate)
            else:
                if self.dataset._expected_source_revision is not None:
                    self.dataset._file(shard)
                reader = _ParquetFile(str(lease.path), max_page_bytes=self.dataset.max_page_bytes)
            rows = reader.rows_at(
                indices,
                columns=self.image_columns,
                parallel_reads=row_workers,
                shard_cache=self.dataset._shard_cache,
                cache_payload=True if populate else cache_payload,
                **decode_columns,
            )
            del lease
            for (position, row), result, sample_metadata in zip(
                selected, rows, metadata, strict=True
            ):
                payloads, decoded_jxl = result if decode_columns else (result, None)
                output[position] = self._sample(
                    shard, row, payloads, sample_metadata,
                    decoded_jxl=decoded_jxl, url_jxl_max_pixels=url_jxl_max_pixels,
                )
        if shard_workers > 1:
            with ThreadPoolExecutor(max_workers=shard_workers) as pool:
                for _ in pool.map(read_group, groups.items()):
                    pass
        else:
            for item in groups.items():
                read_group(item)
        return output

    def iter_shard(
        self, shard_index: int, start: int = 0, stop: int | None = None
    ) -> Iterator[ParquetSample]:
        self.dataset._metadata(shard_index)
        rows = self.dataset._file(shard_index, payload=True).rows(
            columns=self.image_columns,
            start=start,
            stop=stop,
            shard_cache=self.dataset._shard_cache,
        )
        for sample_index, payloads in enumerate(rows, start=start):
            yield self._sample(shard_index, sample_index, payloads)

    def __iter__(self) -> Iterator[ParquetSample]:
        for shard_index in range(self.dataset.num_shards):
            yield from self.iter_shard(shard_index)

    def _iter_shard_order(self, order, start_shard_position):
        for position in range(start_shard_position, len(order)):
            yield from self.iter_shard(order[position])

    def iter_prefetched(
        self,
        max_bytes: int,
        *,
        max_items: int = 128,
        shard_index: int | None = None,
        start: int = 0,
        stop: int | None = None,
        shuffle_seed: int | None = None,
        start_shard_position: int = 0,
    ) -> _PrefetchIterator:
        """Read ahead in source or seeded shard order on one background thread."""
        start_shard_position = _integer(start_shard_position, "start_shard_position")
        if shuffle_seed is not None:
            if shard_index is not None or start != 0 or stop is not None:
                raise ValueError("shuffle_seed cannot be combined with a single-shard range")
            count = self.dataset.num_shards
            if start_shard_position > count:
                raise ValueError("start_shard_position is outside the dataset")
            order = _shuffled_shard_order(count, shuffle_seed)
            source = self._iter_shard_order(order, start_shard_position)
        elif start_shard_position != 0:
            raise ValueError("start_shard_position requires a shuffle seed")
        elif shard_index is None:
            if start != 0 or stop is not None:
                raise ValueError("start and stop require shard_index")
            source = iter(self)
        else:
            source = self.iter_shard(shard_index, start, stop)
        return _PrefetchIterator._from_python(
            source, _sample_payload_bytes, max_bytes, max_items
        )


def discover_parquet_dataset(source: str, **kwargs) -> ParquetDataset:
    return ParquetDataset(source, **kwargs)
