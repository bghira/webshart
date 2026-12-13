"""Publish TAR shard statistics and reopen the exact Hub source and index revisions."""

import json
import os
import re
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import quote

from ._webshart import DatasetDiscovery, _hub_request_token
from .hub import retry_hub_read
from .parquet import _integer, _relative_path


def _commit(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("TAR catalogue revisions must be full Hub commit hashes")
    return value


def _hub_token(token, endpoint):
    return (_hub_request_token(token, endpoint) or False) if token else None


def write_tar_catalogue(
    destination,
    source,
    *,
    metadata=None,
    subfolder=None,
    revision="main",
    metadata_revision=None,
    hf_token=None,
):
    """Write a catalogue from immutable Hub snapshots, reading indexes without downloading TAR payloads."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    token = _hub_token(hf_token, api.endpoint)
    source_info = retry_hub_read(
        api.dataset_info, source, revision=revision, files_metadata=True, token=token
    )
    metadata = metadata or source
    index_revision = metadata_revision or (
        source_info.sha if metadata == source else "main"
    )
    if metadata == source and index_revision == source_info.sha:
        index_sha = source_info.sha
    else:
        index_sha = retry_hub_read(
            api.dataset_info, metadata, revision=index_revision, token=token
        ).sha
    catalogue = {
        "format": "webshart-tar",
        "version": 1,
        "source": {"repo_id": source, "revision": _commit(source_info.sha)},
        "metadata": {"repo_id": metadata, "revision": _commit(index_sha)},
        "subfolder": subfolder,
        "shards": [],
    }
    prefix = _relative_path(subfolder).rstrip("/") + "/" if subfolder else ""
    names = set()
    for entry in sorted(source_info.siblings, key=lambda row: row.rfilename):
        path = entry.rfilename
        if not path.startswith(prefix) or not path.endswith(".tar"):
            continue
        if path in names:
            raise ValueError(f"Duplicate TAR path in catalogue: {path}")
        names.add(path)
        index = str(PurePosixPath(path).with_suffix(".json"))
        cached = retry_hub_read(
            hf_hub_download,
            metadata,
            index,
            repo_type="dataset",
            revision=index_sha,
            token=token,
        )
        files, rows, size = DatasetDiscovery._index_summary(
            Path(cached).read_text(encoding="utf-8")
        )
        if size != entry.size:
            raise ValueError(f"TAR size disagrees with its index for {path}")
        catalogue["shards"].append(
            {
                "path": path,
                "index": index,
                "index_bytes": Path(cached).stat().st_size,
                "num_files": files,
                "num_rows": rows,
                "size": size,
            }
        )
    if not names:
        raise ValueError("No TAR shards found in the selected source")
    destination = Path(destination)
    with TemporaryDirectory(dir=destination.parent) as staging:
        draft = Path(staging) / "catalogue.json"
        draft.write_text(json.dumps(catalogue, indent=2) + "\n", encoding="utf-8")
        draft.replace(destination)


def discover_tar_catalogue(source, metadata, *, subfolder=None, hf_token=None):
    """Return the dataset and ordered source paths for a catalogue, or None for ordinary TAR metadata."""
    if not metadata:
        return None
    location = str(metadata)
    if not location.endswith(".json") or not (
        location.startswith("hf://") or Path(location).is_file()
    ):
        return None
    token = hf_token or os.environ.get("HF_TOKEN")
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
    from huggingface_hub.utils import validate_repo_id

    if location.startswith("hf://"):
        match = re.fullmatch(
            r"hf://datasets/([^/@]+/[^/@]+)@([0-9a-f]{40})/(.+)", location
        )
        if not match:
            raise ValueError("Use a revision-pinned hf://datasets catalogue URI")
        repo, revision, filename = match.groups()
        path = retry_hub_read(
            hf_hub_download,
            repo,
            _relative_path(filename),
            repo_type="dataset",
            revision=revision,
            token=_hub_token(token, HfApi().endpoint),
        )
    else:
        path = Path(location).resolve()
        location = str(path)
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("format") != "webshart-tar" or _integer(doc.get("version"), "version") != 1:
        raise ValueError("Unsupported Webshart TAR catalogue format or version")
    if doc["source"]["repo_id"] != source or (
        subfolder and doc.get("subfolder") != subfolder
    ):
        raise ValueError(
            "TAR catalogue does not describe the requested source and subfolder"
        )
    source_revision = _commit(doc["source"]["revision"])
    metadata = doc["metadata"]["repo_id"]
    metadata_revision = _commit(doc["metadata"]["revision"])
    validate_repo_id(source)
    validate_repo_id(metadata)
    folder = doc.get("subfolder")
    prefix = _relative_path(folder).rstrip("/") + "/" if folder else ""
    rows = []
    paths = [_relative_path(shard["path"]) for shard in doc["shards"]]
    nested_names = len({PurePosixPath(path).stem for path in paths}) != len(paths)
    names = set()
    for shard in doc["shards"]:
        tar = _relative_path(shard["path"])
        index = _relative_path(shard["index"])
        name = PurePosixPath(tar).stem
        tar_url = hf_hub_url(source, tar, repo_type="dataset", revision=source_revision)
        if nested_names:
            # The payload cache uses the last URL component. Encode folder separators
            # in the Hub filename so metadata and payload leases share a unique key.
            encoded = quote(tar, safe="")
            base = tar_url.removesuffix(quote(tar, safe="/"))
            tar_url = base + encoded
            name = encoded[:-4]
        if (
            not name
            or name in names
            or not tar.startswith(prefix)
            or not tar.endswith(".tar")
            or not index.endswith(".json")
        ):
            raise ValueError("Invalid or duplicate TAR shard in catalogue")
        names.add(name)
        files = _integer(shard["num_files"], "num_files")
        count = _integer(shard["num_rows"], "num_rows")
        if count > files:
            raise ValueError("TAR sample count exceeds the file count")
        rows.append(
            (
                name,
                tar_url,
                hf_hub_url(
                    metadata, index, repo_type="dataset", revision=metadata_revision
                ),
                files,
                count,
                _integer(shard["size"], "size"),
            )
        )
    if not rows:
        raise ValueError("TAR catalogue has no shards")
    dataset = DatasetDiscovery(
        hf_token=token, metadata_source=location
    )._from_tar_catalogue(source, rows, folder)
    return dataset, [shard["path"] for shard in doc["shards"]]
