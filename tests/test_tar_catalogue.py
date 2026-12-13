import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub as hub
import pytest
import webshart

SOURCE = "fixtures/images"
INDEX = "fixtures/indexes"
SREV = "1" * 40
IREV = "2" * 40


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    root = tmp_path / INDEX / IREV / "train"
    root.mkdir(parents=True)
    sidecar = root / "part.json"
    sidecar.write_text(
        json.dumps(
            {
                "path": "part.tar",
                "filesize": 6,
                "files": {
                    "sample.jpg": {"offset": 0, "length": 3},
                    "sample.txt": {"offset": 3, "length": 3},
                },
            }
        )
    )

    def info(self, repo, revision, token, **kwargs):
        if repo == SOURCE:
            assert revision == "images-tag"
            return SimpleNamespace(
                sha=SREV, siblings=[SimpleNamespace(rfilename="train/part.tar", size=6)]
            )
        assert repo == INDEX and revision == "index-tag"
        return SimpleNamespace(sha=IREV)

    monkeypatch.setattr(hub.HfApi, "dataset_info", info)

    def download(repo, filename, *, revision, repo_type, token):
        assert (repo, revision, repo_type) == (INDEX, IREV, "dataset")
        return str(tmp_path / repo / revision / filename)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    path = tmp_path / INDEX / IREV / "catalogue.json"
    webshart.write_tar_catalogue(
        path,
        SOURCE,
        metadata=INDEX,
        revision="images-tag",
        metadata_revision="index-tag",
        subfolder="train",
    )
    return path


@pytest.fixture
def index_server(tmp_path, monkeypatch):
    script = """from http.server import HTTPServer, SimpleHTTPRequestHandler
server = HTTPServer(('127.0.0.1', 0), SimpleHTTPRequestHandler)
print(server.server_port, flush=True)
server.serve_forever()
"""
    server = subprocess.Popen(
        [sys.executable, "-c", script], cwd=tmp_path, stdout=subprocess.PIPE, text=True
    )
    try:
        port = int(server.stdout.readline())
        monkeypatch.setattr(
            hub,
            "hf_hub_url",
            lambda repo, path, **kw: f"http://127.0.0.1:{port}/{repo}/{kw['revision']}/{path}",
        )
        yield
    finally:
        server.terminate()
        server.wait()


def test_catalogue_counts_before_reading_and_reopens_checkpoint(
    catalogue, index_server
):
    location = f"hf://datasets/{INDEX}@{IREV}/catalogue.json"
    ds = webshart.discover_dataset(SOURCE, metadata=location, subfolder="train")
    assert webshart.discover_tar_catalogue(SOURCE, location)[1] == ["train/part.tar"]
    assert webshart.discover_tar_catalogue(SOURCE, INDEX) is None
    assert ds.physical_row_count == 1
    assert ds.get_shard_info(0)["num_files"] == 2
    assert ds.get_stats()["shard_details"][0]["metadata_loaded"] is False
    tar, index = ds.shard_locations()[0]
    assert tar.endswith(f"/{SOURCE}/{SREV}/train/part.tar")
    assert index.endswith(f"/{INDEX}/{IREV}/train/part.json")
    assert ds.list_samples_in_shard(0) == ["sample.jpg"]
    loader = webshart.TarDataLoader(ds, load_file_data=False)
    saved = loader.state_dict()
    assert webshart.TarDataLoader.from_state_dict(saved).state_dict() == saved
    doc = json.loads(catalogue.read_text())
    doc["source"]["revision"] = "3" * 40
    catalogue.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="catalogue changed"):
        webshart.TarDataLoader.from_state_dict(saved)


def test_catalogue_rejects_stale_counts_and_mutable_pins(catalogue, index_server):
    doc = json.loads(catalogue.read_text())
    doc["shards"][0]["num_rows"] = 2
    catalogue.write_text(json.dumps(doc))
    ds = webshart.discover_dataset(SOURCE, metadata=str(catalogue))
    with pytest.raises(Exception, match="Index does not match"):
        ds.list_samples_in_shard(0)
    doc["source"]["revision"] = "main"
    catalogue.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="commit hashes"):
        webshart.discover_dataset(SOURCE, metadata=str(catalogue))
    with pytest.raises(ValueError, match="requested source"):
        webshart.discover_dataset("fixtures/other", metadata=str(catalogue))
    with pytest.raises(ValueError, match="revision-pinned"):
        webshart.discover_dataset(
            SOURCE, metadata=f"hf://datasets/{INDEX}@main/catalogue.json"
        )


def test_catalogue_payload_cache_uses_the_checkpoint_revision(
    catalogue, index_server, tmp_path
):
    cache = tmp_path / "cache"
    doc = json.loads(catalogue.read_text())
    for rev, payload in ((SREV, b"redone"), ("3" * 40, b"blutwo")):
        doc["source"]["revision"] = rev
        catalogue.write_text(json.dumps(doc))
        ds = webshart.discover_dataset(SOURCE, metadata=str(catalogue))
        ds.enable_shard_cache(str(cache), 1, 1)
        loader = webshart.TarDataLoader(ds, load_file_data=True)
        digest = loader.state_dict()["catalogue_digest"]
        (cache / digest / "part.tar").write_bytes(payload)
        assert bytes(loader.load_sample(0, 0, load_sidecars=False).data) == payload[:3]
    assert len(list(cache.glob("*/part.tar"))) == 2


def test_metadata_exports_preserve_catalogue_pins(catalogue, index_server, tmp_path):
    ds = webshart.discover_dataset(SOURCE, metadata=str(catalogue))
    urls = ds.shard_locations()
    result = ds.field_rename("width", "image_width", destination=str(tmp_path / "export"))
    assert result == 0
    assert ds.shard_locations() == urls
    assert ds.physical_row_count == 1
    assert ds.list_samples_in_shard(0) == ["sample.jpg"]
    loader = webshart.TarDataLoader(ds)
    with pytest.raises(ValueError, match="separate export"):
        loader.coalesce_caption_metadata()


def test_nested_catalogue_keeps_identically_named_shards_separate(catalogue, index_server, tmp_path):
    doc = json.loads(catalogue.read_bytes())
    doc["subfolder"] = None
    other = dict(doc["shards"][0], path="other/part.tar", index="other/part.json")
    doc["shards"].append(other)
    root = tmp_path / INDEX / IREV
    (root / "other").mkdir()
    (root / other["index"]).write_bytes((root / "train/part.json").read_bytes())
    catalogue.write_text(json.dumps(doc))
    for folder, data in (("train", b"redone"), ("other", b"blutwo")):
        path = tmp_path / SOURCE / SREV / folder / "part.tar"
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
    ds = webshart.discover_dataset(SOURCE, metadata=str(catalogue))
    ds.enable_shard_cache(str(tmp_path / "cache"), 1, 1)
    loader = webshart.TarDataLoader(ds)
    for i in (0, 1, 0):
        lease = ds._prefill_acquire(i)
        try:
            assert bytes(loader.load_sample(i, 0, load_sidecars=False).data) == (b"red", b"blu")[i]
        finally:
            del lease
    doc["shards"].append(other)
    catalogue.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="duplicate"):
        webshart.discover_dataset(SOURCE, metadata=str(catalogue))


def test_disk_inventory_includes_the_published_sidecar(catalogue):
    doc = json.loads(catalogue.read_text())
    inventory = webshart.DiskInventory.from_shards(doc["shards"])
    assert inventory.rows == 1
    assert inventory.companion_bytes == (catalogue.parent / "train/part.json").stat().st_size
