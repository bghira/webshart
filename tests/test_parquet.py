from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import sys

import pyarrow as arrow
import pyarrow.parquet as parquet
import pytest

import webshart
from webshart._webshart import _ParquetFile


@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize("dictionary", [False, True])
def test_sparse_binary_rows_preserve_nulls_order_and_duplicates(tmp_path, nullable, dictionary):
    values = [None if nullable and i % 11 == 0 else bytes([i % 31]) * 300 for i in range(10000)]
    schema = arrow.schema([arrow.field("image", arrow.binary(), nullable=nullable)])
    table = arrow.Table.from_arrays([arrow.array(values, type=arrow.binary())], schema=schema)
    path = tmp_path / "images.parquet"
    parquet.write_table(table, path, row_group_size=1727, data_page_size=512, write_batch_size=8, use_dictionary=dictionary)
    reader = _ParquetFile(str(path))
    indices = [9999, 0, 22, 1727, 1726, 0, 22, 9999]
    assert reader.rows_at(indices, columns=["image"]) == [{"image": values[i]} for i in indices]


@pytest.mark.parametrize("nullable", [False, True])
def test_sparse_image_struct_preserves_parent_and_leaf_nullability(tmp_path, nullable):
    image_type = arrow.struct([("path", arrow.string()), ("bytes", arrow.binary())])
    values = [
        {"path": "first", "bytes": b"payload"},
        {"path": None, "bytes": None},
        {"path": "external", "bytes": None},
        None if nullable else {"path": None, "bytes": b"last"},
    ]
    schema = arrow.schema([arrow.field("image", image_type, nullable=nullable)])
    path = tmp_path / "images.parquet"
    parquet.write_table(arrow.Table.from_arrays([arrow.array(values, type=image_type)], schema=schema), path)
    reader = _ParquetFile(str(path))
    assert reader.rows_at([3, 1, 1, 2, 0], columns=["image"]) == [
        {"image": values[i]} for i in (3, 1, 1, 2, 0)
    ]


def write_source(root, rows=None, *, row_group_size=2, **kwargs):
    path = root / "task" / "part.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = (
        rows
        if rows is not None
        else [
            {
                "id": 0,
                "image": b"first",
                "source_image": b"original",
                "captions": {"text": "one", "tags": ["a", "b"]},
                "width": 4,
                "height": 2,
            },
            {
                "id": 0,
                "image": b"second",
                "source_image": None,
                "captions": {"text": "two", "tags": []},
                "width": 8,
                "height": 4,
            },
            {
                "id": 1,
                "image": b"third",
                "source_image": b"other",
                "captions": {"text": "three", "tags": None},
                "width": 2,
                "height": 2,
            },
        ]
    )
    parquet.write_table(
        arrow.Table.from_pylist(rows), path, row_group_size=row_group_size, **kwargs
    )
    return path


def write_metadata(
    root, source_path, rows, *, mode="overlay", kind="json", **manifest_options
):
    root.mkdir(parents=True, exist_ok=True)
    metadata_path = root / f"custom.{kind}"
    if kind == "json":
        metadata_path.write_text(json.dumps(rows))
    else:
        parquet.write_table(
            arrow.Table.from_pylist(rows),
            metadata_path,
            compression="zstd",
            row_group_size=1,
        )
    manifest = {
        "format": "webshart-parquet",
        "version": 1,
        "metadata_mode": mode,
        "shards": [
            {
                "path": "task/part.parquet",
                "size": source_path.stat().st_size,
                "num_rows": parquet.read_metadata(source_path).num_rows,
                "metadata_path": metadata_path.name,
                "metadata_sha256": hashlib.sha256(
                    metadata_path.read_bytes()
                ).hexdigest(),
            }
        ],
        **manifest_options,
    }
    (root / "webshart-parquet.json").write_text(json.dumps(manifest))
    return manifest


def test_native_nested_captions_pair_payloads_and_row_identity(tmp_path):
    write_source(tmp_path)
    dataset = webshart.discover_dataset(str(tmp_path), format="parquet")
    assert isinstance(dataset, webshart.ParquetDataset)
    assert len(dataset) == 3
    assert dataset.num_shards == 1
    assert len(set(dataset.list_samples_in_shard(0))) == 3
    loader = webshart.ParquetDataLoader(dataset, image_columns=["source_image"])
    entries = list(loader)
    assert [entry.data for entry in entries] == [b"first", b"second", b"third"]
    assert entries[0].caption == {"text": "one", "tags": ["a", "b"]}
    assert entries[0].payloads["source_image"] == b"original"
    assert entries[1].payloads["source_image"] is None
    assert entries[0].aspect_ratio == 2
    assert entries[0].size == 5
    assert "image" not in entries[0].metadata
    assert "source_image" not in entries[0].metadata
    assert loader.load_sample(0, 2).data == b"third"
    assert [entry.data for entry in loader.iter_shard(0, 1, 3)] == [b"second", b"third"]
    assert list(loader.iter_shard(0, 3, 3)) == []
    assert entries[0].path == "task/part.parquet/000000000000"


def test_parquet_prefetch_counts_secondary_payloads_and_preserves_rows(
    tmp_path, monkeypatch
):
    write_source(tmp_path)
    dataset = webshart.discover_parquet_dataset(str(tmp_path))
    loader = webshart.ParquetDataLoader(dataset, image_columns=["source_image"])
    expected = list(loader)
    materialized = [threading.Event() for _ in expected]
    read_sample = loader._sample

    def observe_read(shard, row, *args):
        sample = read_sample(shard, row, *args)
        materialized[row].set()
        return sample

    monkeypatch.setattr(loader, "_sample", observe_read)
    with loader.iter_prefetched(13) as entries:
        assert materialized[0].wait(5)
        assert not materialized[1].wait(0.2)
        assert next(entries) == expected[0]
        assert list(entries) == expected[1:]

    for event in materialized:
        event.clear()
    with loader.iter_prefetched(14) as entries:
        assert materialized[1].wait(5)
        assert not materialized[2].wait(0.2)
        assert next(entries) == expected[0]

    with loader.iter_prefetched(1, shard_index=0, start=1, stop=3) as entries:
        assert list(entries) == expected[1:]


def test_parquet_prefetch_shuffles_shards_and_resumes(tmp_path):
    from webshart._webshart import _shuffled_shard_order

    path = write_source(tmp_path)
    for i in range(4):
        path.with_name(f"part-{i}.parquet").write_bytes(path.read_bytes())
    dataset = webshart.discover_parquet_dataset(str(tmp_path))
    loader = webshart.ParquetDataLoader(dataset)
    order = _shuffled_shard_order(dataset.num_shards, 42)
    indices = list(order)
    assert indices != sorted(indices)
    expected = [sample for shard in indices for sample in loader.iter_shard(shard)]

    with loader.iter_prefetched(10, shuffle_seed=42) as entries:
        assert list(entries) == expected
    with loader.iter_prefetched(10, shuffle_seed=42, start_shard_position=2) as entries:
        assert list(entries) == expected[6:]
    with pytest.raises(ValueError, match="single-shard range"):
        loader.iter_prefetched(10, shuffle_seed=42, shard_index=0)


def test_parquet_prefetch_propagates_worker_error_in_order(tmp_path, monkeypatch):
    write_source(tmp_path)
    dataset = webshart.discover_parquet_dataset(str(tmp_path))
    loader = webshart.ParquetDataLoader(dataset)
    read_sample = loader._sample

    def read_or_fail(shard, row, *args):
        if row == 1:
            raise OSError("test read failed")
        return read_sample(shard, row, *args)

    monkeypatch.setattr(loader, "_sample", read_or_fail)
    with loader.iter_prefetched(100) as entries:
        assert next(entries).data == b"first"
        with pytest.raises(OSError, match="test read failed"):
            next(entries)
        assert list(entries) == []


@pytest.mark.parametrize("kind", ["json", "parquet"])
def test_custom_metadata_joins_by_row_not_id_or_order(tmp_path, kind):
    source = tmp_path / "source"
    path = write_source(source)
    metadata = tmp_path / "metadata"
    write_metadata(
        metadata,
        path,
        [
            {"source_row": 2, "captions": {"text": "changed third"}, "custom": "three"},
            {"source_row": 0, "captions": {"text": "changed first"}, "custom": "one"},
        ],
        kind=kind,
    )
    dataset = webshart.discover_parquet_dataset(str(source), metadata=str(metadata))
    loader = webshart.ParquetDataLoader(dataset)
    assert loader.load_sample(0, 0).captions == {"text": "changed first"}
    assert loader.get_metadata(0, 0)["width"] == 4
    assert loader.get_metadata(0, 1)["captions"]["text"] == "two"
    assert loader.get_metadata(0, 2)["custom"] == "three"
    assert loader.get_metadata(0, 0)["id"] == 0
    assert loader.get_metadata(0, 1)["id"] == 0
    changed = loader.get_metadata(0, 0)
    changed["captions"]["text"] = "must not mutate cache"
    assert loader.get_metadata(0, 0)["captions"]["text"] == "changed first"


@pytest.mark.parametrize("kind", ["json", "parquet"])
def test_projected_overlay_and_source_pin_after_restart(tmp_path, monkeypatch, kind):
    source = tmp_path / "source"
    path = write_source(source)
    metadata = tmp_path / "metadata"

    def publish(caption):
        descriptor = write_metadata(
            metadata,
            path,
            [{"source_row": 2, "captions": {"text": caption}}],
            kind=kind,
        )
        del descriptor["shards"][0]["metadata_sha256"]
        (metadata / "webshart-parquet.json").write_text(json.dumps(descriptor))

    publish("first revision")
    dataset = webshart.discover_parquet_dataset(str(source), metadata=str(metadata))
    monkeypatch.setattr(
        dataset, "_metadata", lambda *_: pytest.fail("Full-shard metadata read")
    )
    fields = ["captions", "width"]
    old = dataset.read_metadata_rows(0, [2, 0, 2], fields=fields)
    assert [row["source_row"] for row in old] == [2, 0, 2]
    assert old[0]["captions"] == {"text": "first revision"}
    assert old[0] == old[2] and old[0] is not old[2]
    assert all(set(row) == {"source_row", "source_path", *fields} for row in old)
    revision = dataset.source_revision_for_shard(0)
    publish("other revision")
    reopened = webshart.discover_parquet_dataset(str(source), metadata=str(metadata))
    assert reopened.fingerprint == dataset.fingerprint
    reopened.bind_source_revisions(lambda index: revision)
    with pytest.raises(ValueError, match="changed"):
        reopened.read_metadata_rows(0, [2], fields=fields)


def test_pinned_companion_projects_columns_from_validated_physical_rows(tmp_path, monkeypatch):
    import webshart.parquet as provider

    source, metadata = tmp_path / "source", tmp_path / "metadata"
    path = write_source(source)
    write_metadata(metadata, path, [
        {"source_row": 2, "caption_present": True, "prompt": "third"},
        {"source_row": 0, "caption_present": False, "prompt": None},
    ], kind="parquet")
    reads, scans, snapshots = [], [], []
    native = provider._ParquetFile

    class ObservedCompanion:
        def __init__(self, path, **options):
            self.reader = native(path, **options)
            snapshots.append(Path(path))

        def info(self):
            return self.reader.info()

        def rows(self, *, columns):
            scans.append(columns)
            return self.reader.rows(columns=columns)

        def rows_at(self, offsets, *, columns, parallel_reads):
            reads.append((offsets, columns))
            return self.reader.rows_at(offsets, columns=columns, parallel_reads=parallel_reads)

    def open_reader(path, **options):
        if Path(path).name == "companion.parquet":
            return ObservedCompanion(path, **options)
        return native(path, **options)

    monkeypatch.setattr(provider, "_ParquetFile", open_reader)
    dataset = webshart.discover_parquet_dataset(str(source), metadata=str(metadata))
    presence = dataset.read_metadata_rows(0, [0, 1, 2], fields=["caption_present"])
    assert [r.get("caption_present") for r in presence] == [False, None, True]
    assert scans == [["source_row"]]
    assert reads == [([1, 0], ["caption_present"])]
    (metadata / "custom.parquet").write_bytes(b"changed after verification")
    text = dataset.read_metadata_rows(0, [2, 1, 2], fields=["prompt"])
    assert [r.get("prompt") for r in text] == ["third", None, "third"]
    assert reads[-1] == ([0, 0], ["prompt"])
    assert dataset.get_metadata(0, 2)["prompt"] == "third"
    dataset.bind_source_revisions(None)
    assert len(snapshots) == 1 and not snapshots[0].exists()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        dataset.read_metadata_rows(0, [0], fields=["caption_present"])


def test_pinned_replacement_index_reuses_validated_source_schema(tmp_path, monkeypatch):
    source, metadata = tmp_path / "source", tmp_path / "metadata"
    path = write_source(source)
    rows = [{"source_row": i, "width": 10 + i} for i in range(3)]
    write_metadata(metadata, path, rows, mode="replace", kind="parquet")
    dataset = webshart.discover_parquet_dataset(str(source), metadata=str(metadata))
    # Model a pinned Hub source while reading the real checksummed companion locally.
    reader = dataset._file(0)
    monkeypatch.setattr(dataset._source_repo, "local", False)
    monkeypatch.setattr(dataset._source_repo, "revision", "a" * 40)
    monkeypatch.setattr(
        dataset, "_file", lambda *a, **kw: pytest.fail("opened source parquet")
    )
    revision = dataset.source_revision_for_shard(0)
    assert revision == "hub:" + "a" * 40
    assert dataset.physical_row_count == 3
    dataset.bind_source_revisions(lambda _: revision)
    monkeypatch.setattr(dataset, "_file", lambda index: reader)
    assert dataset.read_metadata_rows(0, [1], fields=["width"])[0]["width"] == 11
    monkeypatch.setattr(
        dataset, "_file", lambda *a, **kw: pytest.fail("reopened validated source")
    )
    assert [
        r["width"] for r in dataset.read_metadata_rows(0, [2, 0, 2], fields=["width"])
    ] == [12, 10, 12]
    dataset.bind_source_revisions(lambda _: "other")
    with pytest.raises(ValueError, match="changed"):
        dataset.read_metadata_rows(0, [1], fields=["width"])


def test_unpublished_row_count_stays_unknown_after_read(tmp_path):
    write_source(tmp_path)
    dataset = webshart.discover_parquet_dataset(str(tmp_path))
    assert dataset.physical_row_count is None
    assert dataset.get_shard_info(0)["num_rows"] == 3
    assert dataset.physical_row_count is None


def test_json_caption_objects_and_mixed_lists_are_not_stringified(tmp_path):
    source = tmp_path / "source"
    path = write_source(source)
    metadata = tmp_path / "metadata"
    values = [{"scene": {"lighting": "soft"}}, [{"text": "structured"}, "plain"], []]
    write_metadata(
        metadata,
        path,
        [
            {"source_row": index, "captions": json.dumps(value)}
            for index, value in enumerate(values)
        ],
        kind="parquet",
        json_columns=["captions"],
        mode="replace",
    )
    loader = webshart.ParquetDataLoader(
        webshart.discover_parquet_dataset(str(source), metadata=str(metadata))
    )
    entries = list(loader)
    assert [entry.captions for entry in entries] == values
    assert entries[1].caption == {"text": "structured"}
    assert entries[2].caption is None


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("write_statistics", [False, True])
def test_count_rows_can_exclude_null_image_bytes(tmp_path, nested, write_statistics):
    values = [b"embedded", None, b"", None, b"last"]
    rows = [
        {
            "image": (
                None if index == 3 else {"bytes": value, "path": f"{index}.jpg"}
            )
            if nested
            else value
        }
        for index, value in enumerate(values)
    ]
    write_source(tmp_path, rows, write_statistics=write_statistics)
    write_source(tmp_path / "second", rows[:2], write_statistics=write_statistics)
    dataset = webshart.discover_parquet_dataset(str(tmp_path))
    assert len(dataset) == dataset.count_rows() == 7
    assert dataset.count_rows(shard_index=0) in (2, 5)
    for index in range(2):
        reader = dataset._file(index)
        before = reader.bytes_read
        expected = {2: 1, 5: 3}[dataset.count_rows(shard_index=index)]
        assert dataset.count_rows(shard_index=index, exclude_null_images=True) == expected
        if write_statistics:
            assert reader.bytes_read == before
        else:
            assert reader.bytes_read > before
    assert dataset.count_rows(exclude_null_images=True) == 4
    loader = webshart.ParquetDataLoader(dataset)
    assert [entry["sample_idx"] for entry in loader.list_samples_in_shard(0)] == list(
        range(dataset.count_rows(shard_index=0))
    )


def test_count_rows_does_not_treat_external_image_urls_as_embedded_bytes(tmp_path):
    write_source(tmp_path, [{"image_url": "https://invalid.example/image.jpg"}])
    dataset = webshart.discover_parquet_dataset(str(tmp_path), image_url_column="image_url")
    assert dataset.count_rows() == 1
    with pytest.raises(ValueError, match="embedded image column"):
        dataset.count_rows(exclude_null_images=True)


def test_native_lists_of_objects_and_huggingface_image_structs(tmp_path):
    write_source(
        tmp_path,
        [
            {
                "image": {"bytes": b"embedded", "path": "image.jpg"},
                "captions": [{"text": "one"}, {"text": "two"}],
            },
            {
                "image": {
                    "bytes": None,
                    "path": "https://invalid.example/do-not-fetch",
                },
                "captions": [],
            },
        ],
    )
    loader = webshart.ParquetDataLoader(
        webshart.discover_parquet_dataset(str(tmp_path))
    )
    entries = list(loader)
    assert entries[0].data == b"embedded"
    assert entries[0].captions == [{"text": "one"}, {"text": "two"}]
    assert entries[1].data is None
    assert entries[1].size == 0
    assert entries[1].payloads["image"]["path"].startswith("https://invalid.example")


@pytest.mark.parametrize(
    "rows, message",
    [
        ([{"source_row": 0}, {"source_row": 0}], "Duplicate"),
        ([{"source_row": 3}], "out-of-bounds"),
        ([{"source_row": -1}], "source_row"),
        ([{"source_row": True}], "source_row"),
        ([{"id": 0}], "source_row"),
        ([{"source_row": 0, "source_path": "wrong.parquet"}], "source_path"),
        ([{"source_row": 0, "image": "not payload"}], "payload"),
    ],
)
@pytest.mark.parametrize("kind", ["json", "parquet"])
def test_invalid_custom_metadata_is_rejected(tmp_path, rows, message, kind):
    path = write_source(tmp_path / "source")
    write_metadata(tmp_path / "metadata", path, rows, kind=kind)
    dataset = webshart.discover_parquet_dataset(
        str(tmp_path / "source"), metadata=str(tmp_path / "metadata")
    )
    with pytest.raises(ValueError, match=message):
        dataset.get_metadata(0, 0)


@pytest.mark.parametrize("kind", ["json", "parquet"])
def test_replace_metadata_requires_complete_coverage(tmp_path, kind):
    path = write_source(tmp_path / "source")
    write_metadata(tmp_path / "metadata", path, [{"source_row": 0}], mode="replace", kind=kind)
    dataset = webshart.discover_parquet_dataset(
        str(tmp_path / "source"), metadata=str(tmp_path / "metadata")
    )
    with pytest.raises(ValueError, match="cover every"):
        dataset.get_metadata(0, 0)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"path": "../part.parquet"}, "Unsafe"),
        ({"metadata_path": "/tmp/metadata.json"}, "Unsafe"),
        ({"size": 1}, "size mismatch"),
        ({"num_rows": 100}, "row count"),
        ({"metadata_sha256": "0" * 64}, "SHA-256 mismatch"),
    ],
)
def test_manifest_validation(tmp_path, change, message):
    path = write_source(tmp_path / "source")
    manifest = write_metadata(tmp_path / "metadata", path, [{"source_row": 0}])
    manifest["shards"][0].update(change)
    (tmp_path / "metadata" / "webshart-parquet.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        dataset = webshart.discover_parquet_dataset(
            str(tmp_path / "source"), metadata=str(tmp_path / "metadata")
        )
        dataset.get_metadata(0, 0)


def test_metadata_aliases_custom_caption_override_and_cache_bound(tmp_path):
    path = write_source(
        tmp_path / "source",
        [
            {
                "image": b"img",
                "instruction": "original",
                "image_width": 10,
                "image_height": 20,
            }
        ],
    )
    write_metadata(
        tmp_path / "metadata",
        path,
        [{"source_row": 0, "captions": {"edited": True}}],
        columns={
            "captions": "instruction",
            "width": "image_width",
            "height": "image_height",
        },
    )
    dataset = webshart.discover_parquet_dataset(
        str(tmp_path / "source"), metadata=str(tmp_path / "metadata")
    )
    entry = webshart.ParquetDataLoader(dataset).load_sample(0, 0)
    assert entry.captions == {"edited": True}
    assert (entry.width, entry.height) == (10, 20)
    second = tmp_path / "source" / "other.parquet"
    second.write_bytes(path.read_bytes())
    uncoupled = webshart.discover_parquet_dataset(
        str(tmp_path / "source"), caption_column="instruction"
    )
    for index in range(2):
        uncoupled.get_metadata(index, 0)
    assert len(uncoupled._files) == len(uncoupled._metadata_cache) == 1
    assert uncoupled.get_metadata(0, 0)["captions"] == "original"


def test_bounds_columns_corruption_and_concurrent_reads(tmp_path):
    path = write_source(tmp_path)
    dataset = webshart.discover_parquet_dataset(str(tmp_path))
    loader = webshart.ParquetDataLoader(dataset)
    for shard, row in [(-1, 0), (1, 0), (0, -1), (0, 3)]:
        with pytest.raises(IndexError):
            loader.load_sample(shard, row)
    with ThreadPoolExecutor(max_workers=3) as executor:
        assert list(
            executor.map(lambda index: loader.load_sample(0, index).data, [2, 0, 1])
        ) == [b"third", b"first", b"second"]
    reader = _ParquetFile(str(path))
    with pytest.raises(ValueError, match="Unknown"):
        reader.rows(columns=["missing"])
    with pytest.raises(ValueError, match="Duplicate"):
        reader.rows(columns=["id", "id"])
    with pytest.raises(IndexError):
        reader.rows(start=2, stop=1)
    with pytest.raises(ValueError, match="SHA-256"):
        reader.verify_sha256("0" * 64)
    path.write_bytes(b"not parquet")
    with pytest.raises(OSError):
        _ParquetFile(str(path))


@contextmanager
def range_server(content, mode="range", *, auth=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if auth is not None:
                auth.append(self.headers.get("Authorization"))
            if mode == "whole" or (mode == "both" and "Range" not in self.headers):
                requests.append(self.headers.get("Range"))
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            begin, end = self.headers["Range"].removeprefix("bytes=").split("-")
            begin, end = int(begin), int(end)
            requests.append((begin, end))
            if mode == "ignore":
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                return
            body = content[begin : end + 1]
            self.send_response(206)
            first = begin + 1 if mode == "wrong" else begin
            self.send_header("Content-Range", f"bytes {first}-{end}/{len(content)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/part.parquet", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_retrieval_stats_keep_carry_download_counts_across_cache_readers(tmp_path):
    from webshart._webshart import _ParquetCache

    content = write_source(tmp_path / "source").read_bytes()
    directory = str(tmp_path / "cache")
    first = _ParquetCache(directory)
    second = _ParquetCache(directory)
    second.share_retrieval_stats(first)
    with range_server(content, mode="both") as (url, requests):
        reader = _ParquetFile(url + "?query=not-in-stats", size=len(content))
        lease = reader.cache_shard(first, reason="prefill")
        cached = Path(lease.path)
        del lease
        reader.cache_shard(second)
        cached.unlink()
        reader.cache_shard(second, reason="carry_over")

    stats = first.retrieval_stats()
    assert stats == second.retrieval_stats()
    assert requests.count(None) == 2
    assert stats["by_reason"]["read"]["hits"] == 1
    assert stats["by_reason"]["carry_over"]["misses"] == 1
    assert stats["by_reason"]["carry_over"]["downloads"]["count"] == 1
    assert stats["recent"][0]["name"] == "part.parquet"
    assert stats["recent"][0]["count"] == 2
    assert stats["recent"][0]["by_reason"] == {"prefill": 1, "carry_over": 1}


def test_pinned_hub_companion_download_feeds_multiple_column_projections(tmp_path, monkeypatch):
    source, index = tmp_path / "source", tmp_path / "index"
    path = write_source(source)
    write_metadata(index, path, [{"source_row": 1, "width": 9, "note": "one"}], kind="parquet")
    dataset = webshart.discover_parquet_dataset(str(source), metadata=str(index))
    repository = dataset._metadata_repo
    data = (index / "custom.parquet").read_bytes()
    monkeypatch.setattr(repository, "local", False)
    repository.files["custom.parquet"] = len(data)
    with range_server(data, mode="whole") as (url, requests):
        monkeypatch.setattr(repository, "location", lambda _: url)
        assert dataset.read_metadata_rows(0, [1], fields=["width"])[0]["width"] == 9
        assert dataset.read_metadata_rows(0, [1], fields=["note"])[0]["note"] == "one"
    assert requests == [None]


def test_remote_page_streaming_does_not_download_whole_column_chunk(tmp_path):
    rows = [
        {"image": bytes([index]) * 100_000, "captions": f"row {index}"}
        for index in range(100)
    ]
    path = write_source(
        tmp_path,
        rows,
        row_group_size=100,
        compression="none",
        use_dictionary=False,
        data_page_size=100_000,
        write_batch_size=1,
    )
    with range_server(path.read_bytes()) as (url, requests):
        reader = _ParquetFile(url, size=path.stat().st_size)
        metadata = list(reader.rows(columns=["captions"]))
        assert len(metadata) == 100
        assert reader.bytes_read < 50_000
        entries = reader.rows(columns=["image"], start=0, stop=2)
        assert [row["image"] for row in entries] == [rows[0]["image"], rows[1]["image"]]
        assert reader.bytes_read < 500_000
        assert max(end - begin + 1 for begin, end in requests) <= 100_010
        assert reader.bytes_read < path.stat().st_size // 10


def test_scattered_hub_payloads_use_ranges_on_cold_image_structs(tmp_path):
    import random

    rng = random.Random(42)
    image_type = arrow.struct([("bytes", arrow.binary()), ("path", arrow.string())])
    images = [{"bytes": rng.randbytes(8_000), "path": str(i)} for i in range(384)]
    table = arrow.table({"image": arrow.array(images, type=image_type)})
    path = tmp_path / "images.parquet"
    parquet.write_table(table, path, row_group_size=128, data_page_size=24_000, write_batch_size=2, use_dictionary=False)
    dataset = webshart.discover_parquet_dataset(str(tmp_path))
    loader = webshart.ParquetDataLoader(dataset)
    assert dataset.get_shard_info(0)["num_rows"] == len(images)
    with range_server(path.read_bytes()) as (url, requests):
        from webshart._webshart import _ParquetCache

        cache = tmp_path / "cache"
        dataset._shard_cache = _ParquetCache(str(cache), 1, 2)
        reader = _ParquetFile(url, size=path.stat().st_size)
        dataset._file = lambda *_, **__: reader
        # One carried shard can appear as a single-shard batch after caller-side grouping.
        result = loader.load_samples([(0, 300), (0, 15), (0, 300)], metadata_fields=(), cache_payload=False)
        assert [sample.payloads["image"] for sample in result] == [images[i] for i in (300, 15, 300)]
        assert not list(cache.glob("*.parquet"))
        assert sum(end - start + 1 for start, end in requests) < path.stat().st_size // 3


def test_pooled_native_reads_rotate_only_on_the_hub(tmp_path):
    path = write_source(tmp_path)
    observed = []
    with range_server(path.read_bytes(), auth=observed) as (url, _):
        pool = webshart.HubTokenPool(["seat-a", "seat-b"], endpoint=url, start_index=1)
        assert pool.token_for("https://cdn.example/data") is None
        for _ in range(2):
            assert _ParquetFile(url, size=path.stat().st_size, hf_token=pool.handle).info()
        assert len(observed) >= 2
        assert observed == [["Bearer seat-b", "Bearer seat-a"][i % 2] for i in range(len(observed))]
        observed.clear()
        foreign = webshart.HubTokenPool(["seat-c"])
        assert _ParquetFile(url, size=path.stat().st_size, hf_token=foreign.handle).info()
        assert observed and all(value is None for value in observed)


@pytest.mark.parametrize("mode", ["ignore", "wrong"])
def test_http_range_failures_are_not_treated_as_full_files(tmp_path, mode):
    path = write_source(tmp_path)
    with range_server(path.read_bytes(), mode) as (url, requests):
        with pytest.raises(OSError, match="range request failed"):
            _ParquetFile(url, size=path.stat().st_size)
        assert len(requests) == 1


def test_large_page_guard(tmp_path):
    path = write_source(
        tmp_path, [{"image": b"x" * 100_000}], compression="none", use_dictionary=False
    )
    reader = _ParquetFile(str(path), max_page_bytes=10_000)
    with pytest.raises(OSError, match="max_page_bytes"):
        next(reader.rows())


def test_small_remote_metadata_is_buffered_once_and_hash_verified(tmp_path):
    path = write_source(
        tmp_path,
        [{"source_row": index, "captions": f"row {index}"} for index in range(20)],
        row_group_size=1,
    )
    content = path.read_bytes()
    with range_server(content) as (url, requests):
        reader = _ParquetFile(url, size=len(content), cache_bytes=64 * 1024 * 1024)
        reader.verify_sha256(hashlib.sha256(content).hexdigest())
        assert list(reader.rows()) == parquet.read_table(path).to_pylist()
        assert requests == [(0, len(content) - 1)]
        assert reader.bytes_read == len(content)
        with pytest.raises(ValueError, match="SHA-256"):
            reader.verify_sha256("0" * 64)
    with range_server(content) as (url, requests):
        reader = _ParquetFile(url, size=len(content), cache_bytes=1)
        assert len(list(reader.rows())) == 20
        assert len(requests) > 1


def test_explicit_parquet_dispatch_does_not_change_tar(tmp_path):
    with pytest.raises(ValueError, match="format"):
        webshart.discover_dataset(str(tmp_path), format="csv")
    with pytest.raises(ValueError, match="Parquet-specific"):
        webshart.discover_dataset(str(tmp_path), image_column="image")
    with pytest.raises(ValueError, match="No Parquet"):
        webshart.discover_parquet_dataset(str(tmp_path))


def test_hub_metadata_pins_source_and_metadata_revisions(monkeypatch):
    from webshart.parquet import _Repository

    source_revision = "a" * 40
    metadata_revision = "b" * 40
    manifest = {
        "format": "webshart-parquet",
        "version": 1,
        "source": {"repo_id": "owner/source", "revision": source_revision},
        "columns": {"image": "edited_image"},
        "metadata_mode": "replace",
        "shards": [
            {
                "path": "part.parquet",
                "size": 1000,
                "num_rows": 3,
                "metadata_path": "custom.parquet",
            }
        ],
    }
    calls = []

    class FakeApi:
        def __init__(self, token):
            assert token == "test-token"

        def dataset_info(self, source, revision, files_metadata):
            calls.append((source, revision, files_metadata))
            names = (
                ["webshart-parquet.json", "custom.parquet"]
                if source == "owner/metadata"
                else ["part.parquet"]
            )
            return SimpleNamespace(
                sha=(
                    metadata_revision if source == "owner/metadata" else source_revision
                ),
                siblings=[SimpleNamespace(rfilename=name, size=1000) for name in names],
            )

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeApi))
    monkeypatch.setitem(sys.modules, "hf_xet", None)
    monkeypatch.setattr(_Repository, "read_json", lambda self, path: manifest)
    dataset = webshart.discover_parquet_dataset(
        "owner/source",
        metadata="owner/metadata",
        hf_token="test-token",
        metadata_revision="release",
    )
    assert calls == [
        ("owner/metadata", "release", True),
        ("owner/source", source_revision, True),
    ]
    assert dataset.source_revision == source_revision
    assert dataset.metadata_revision == metadata_revision
    assert dataset.image_column == "edited_image"
    assert len(dataset) == 3
    with pytest.raises(ValueError, match="different source"):
        webshart.discover_parquet_dataset(
            "owner/wrong", metadata="owner/metadata", hf_token="test-token"
        )
    with pytest.raises(ValueError, match="conflicts"):
        webshart.discover_parquet_dataset(
            "owner/source",
            metadata="owner/metadata",
            hf_token="test-token",
            revision="c" * 40,
        )
    manifest["source"]["revision"] = "main"
    with pytest.raises(ValueError, match="commit SHA"):
        webshart.discover_parquet_dataset(
            "owner/source", metadata="owner/metadata", hf_token="test-token"
        )


@pytest.mark.parametrize("codec", ["snappy", "zstd", "gzip", "brotli", "lz4"])
def test_compressed_parquet_matches_arrow(tmp_path, codec):
    path = write_source(tmp_path, compression=codec)
    assert list(_ParquetFile(str(path)).rows()) == parquet.read_table(path).to_pylist()


def test_repository_endpoint_and_model_type(monkeypatch):
    import sys
    from types import SimpleNamespace
    from webshart.parquet import _Repository

    calls = []

    class FakeApi:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def repo_info(self, source, **kwargs):
            calls.append((source, kwargs))
            return SimpleNamespace(sha="a" * 40, siblings=[])

    def url(source, path, **kwargs):
        calls.append(kwargs)
        return "https://hub.example/file"

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeApi, hf_hub_url=url)
    )
    repo = _Repository(
        "owner/images",
        "upload-token",
        endpoint="https://hub.example",
        repo_type="model",
    )
    assert repo.location("data/part.parquet") == "https://hub.example/file"
    assert calls[0] == {"token": "upload-token", "endpoint": "https://hub.example"}
    assert calls[1][1]["repo_type"] == calls[2]["repo_type"] == "model"
    assert calls[2]["endpoint"] == "https://hub.example"


def test_projected_rows_and_payloads_preserve_order_without_loading_shard_metadata(
    tmp_path, monkeypatch
):
    write_source(tmp_path)
    dataset = webshart.discover_parquet_dataset(str(tmp_path), caption_column="id")
    loader = webshart.ParquetDataLoader(dataset)
    native = dataset._file(0)
    reads = []
    yielded = []

    class Reader:
        def info(self):
            return native.info()

        def rows_at(
            self, indices, *, columns, parallel_reads, shard_cache=None,
            cache_payload=False,
        ):
            assert shard_cache is None
            reads.append((list(indices), columns))
            return native.rows_at(
                indices, columns=columns, parallel_reads=parallel_reads
            )

        def rows(self, *, columns):
            reads.append(("stream", columns))
            for index, row in enumerate(native.rows(columns=columns)):
                yielded.append(index)
                yield row

    monkeypatch.setattr(dataset, "_file", lambda *args, **kwargs: Reader())

    def unexpected(*args):
        raise AssertionError("Projected reads must not materialize the complete shard")

    monkeypatch.setattr(dataset, "_metadata", unexpected)
    requested = [2, 0, 2]
    values = dataset.read_metadata_rows(0, requested, fields=["width"])
    assert [r["width"] for r in values] == [2, 4, 2]
    assert [r["source_row"] for r in values] == requested
    assert all(set(r) == {"source_path", "source_row", "width"} for r in values)
    assert reads == [(requested, ["width"])]
    reads.clear()
    samples = loader.load_samples([(0, i) for i in requested], metadata_fields=[])
    assert [v.data for v in samples] == [b"third", b"first", b"third"]
    assert reads == [(requested, ["image"])]
    reads.clear()
    entries = loader.iter_samples_in_shard(0, metadata_fields=["width"], batch_size=1)
    assert next(entries)["source_row"] == 0
    assert yielded == [0]
    assert len(reads) == 1 and reads[0][0] == "stream" and "image" not in reads[0][1]
    list(entries)
    assert yielded == [0, 1, 2] and len(reads) == 1
    with pytest.raises(IndexError):
        dataset.read_metadata_rows(0, [True], fields=[])


def test_distinct_shard_readers_can_open_in_parallel(tmp_path, monkeypatch):
    from webshart import parquet as module

    first = write_source(tmp_path)
    first.with_name("second.parquet").write_bytes(first.read_bytes())
    dataset = webshart.discover_parquet_dataset(str(tmp_path), metadata_cache_size=2)
    ready = threading.Barrier(2)

    def open_reader(*args, **kwargs):
        ready.wait(timeout=5)
        return _ParquetFile(*args, **kwargs)

    monkeypatch.setattr(module, "_ParquetFile", open_reader)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(
            pool.map(
                lambda shard: dataset.read_metadata_rows(shard, [0], fields=["width"]),
                (0, 1),
            )
        )
    assert [result[0]["width"] for result in rows] == [4, 4]
    assert len(dataset._files) == 2


def test_projected_overlay_preserves_native_decimal_values(tmp_path):
    from decimal import Decimal

    source = tmp_path / "source"
    path = write_source(source)
    metadata = tmp_path / "metadata"
    expected = {"score": Decimal("12.30"), "tags": ["first", "second"]}
    write_metadata(
        metadata, path, [{"source_row": 0, "captions": expected}], kind="parquet"
    )
    dataset = webshart.discover_parquet_dataset(str(source), metadata=str(metadata))
    assert dataset.get_metadata(0, 0)["captions"] == expected
    projected = dataset.read_metadata_rows(0, [0, 0], fields=["captions"])
    assert [row["captions"] for row in projected] == [expected, expected]
    projected[0]["captions"]["tags"].append("changed")
    assert projected[1]["captions"] == expected
    assert (
        dataset.read_metadata_rows(0, [0], fields=["captions"])[0]["captions"]
        == expected
    )


def test_large_overlay_and_row_group_remain_bounded(tmp_path):
    import gc
    import os
    import tracemalloc

    source = tmp_path / "source"
    source.mkdir()
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    rows = 16_384
    table = arrow.table(
        {"width": [8] * rows, "height": [4] * rows, "image": [b"p" * 2048] * rows}
    )
    first = source / "0.parquet"
    parquet.write_table(
        table, first, row_group_size=rows, compression="NONE", use_dictionary=False
    )
    del table
    overlay = metadata / "custom.json"
    with overlay.open("w") as f:
        f.write("[")
        for i in range(rows):
            if i:
                f.write(",")
            json.dump({"source_row": i, "captions": {"text": "a" * 720}}, f)
        f.write("]")
    with overlay.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    shards = []
    for i in range(12):
        name = f"{i}.parquet"
        if i:
            os.link(first, source / name)
        shards.append(
            {
                "path": name,
                "size": first.stat().st_size,
                "num_rows": rows,
                "metadata_path": overlay.name,
                "metadata_sha256": checksum,
            }
        )
    (metadata / "webshart-parquet.json").write_text(
        json.dumps(
            {
                "format": "webshart-parquet",
                "version": 1,
                "shards": shards,
                "metadata_mode": "overlay",
            }
        )
    )
    dataset = webshart.discover_parquet_dataset(
        str(source), metadata=str(metadata), metadata_cache_size=2
    )
    gc.collect()
    warm_heap = None
    tracemalloc.start()
    try:
        for i in range(len(shards)):
            result = dataset.read_metadata_rows(
                i, [rows - 1, 0, rows - 1], fields=["width", "captions"]
            )
            assert [r["source_row"] for r in result] == [rows - 1, 0, rows - 1]
            assert all(
                r["width"] == 8 and len(r["captions"]["text"]) == 720 for r in result
            )
            assert len(dataset._overlays) <= 2 and len(dataset._files) <= 2
            assert not dataset._metadata_cache
            assert dataset._file(i).bytes_read < first.stat().st_size // 10
            gc.collect()
            current, peak = tracemalloc.get_traced_memory()
            if i == 2:
                warm_heap = current
        assert current < warm_heap + 2 * 1024**2
        assert peak < 48 * 1024**2
        print(
            f"shards={len(shards)} group_bytes={first.stat().st_size} overlay_bytes={overlay.stat().st_size} "
            f"warm_heap={warm_heap} final_heap={current} peak_heap={peak}"
        )
    finally:
        tracemalloc.stop()
        dataset.bind_source_revisions(None)


@pytest.mark.parametrize("structured", [False, True])
def test_load_samples_decodes_jxl_in_retrieval(tmp_path, structured):
    # A 3 × 2 lossless RGB codestream with six distinct colors.
    payload = b64decode("/woIQBBQXAgIAAEAWABLEsWChSRSw8YBBIBA/gIBAAyJA6IG")
    corrupt = payload[:4]
    jpeg = b"\xff\xd8encoded jpeg"
    values = (payload, corrupt, jpeg, None)
    if structured:
        values = tuple({"bytes": value, "path": None} for value in values)
    write_source(tmp_path, [{"image": value} for value in values])
    dataset = webshart.discover_dataset(str(tmp_path), format="parquet")
    loader = webshart.ParquetDataLoader(dataset)
    requests = [(0, index) for index in (2, 0, 3, 1, 0)]
    normal = loader.load_samples(requests, metadata_fields=())
    decoded = loader.load_samples(requests, metadata_fields=(), decode_jxl=True, parallel_reads=2)
    assert all(sample.decoded_jxl is None for sample in normal)
    assert [sample.path for sample in decoded] == [sample.path for sample in normal]
    assert [sample.data for sample in decoded] == [
        jpeg,
        payload,
        None,
        corrupt,
        payload,
    ]
    assert [sample.metadata for sample in decoded] == [
        sample.metadata for sample in normal
    ]
    assert [sample.payloads for sample in decoded] == [sample.payloads for sample in normal]
    image = decoded[1].decoded_jxl
    assert isinstance(image, webshart.DecodedJxlImage)
    assert (image.width, image.height, image.mode) == (3, 2, "RGB")
    assert image.pixels == bytes(
        (255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 0, 255, 255, 255, 0, 255)
    )
    assert decoded[4].decoded_jxl is image
    pixels = image.pixels
    assert pixels.readonly
    assert pixels == image.pixels
    with pytest.raises(TypeError):
        pixels[0] = 0
    assert decoded[0].decoded_jxl is None
    assert decoded[2].decoded_jxl is None
    assert isinstance(decoded[3].decoded_jxl, webshart.JxlDecodeError)
    assert decoded[3].decoded_jxl.message
    assert loader.load_samples([], decode_jxl=True) == []


def test_load_samples_jxl_pixel_limit(tmp_path):
    payload = b64decode("/woIQBBQXAgIAAEAWABLEsWChSRSw8YBBIBA/gIBAAyJA6IG")
    write_source(tmp_path, [{"image": payload}])
    loader = webshart.ParquetDataLoader(webshart.discover_parquet_dataset(str(tmp_path)))
    with pytest.raises(ValueError, match="pixel limit"):
        loader.load_samples([(0, 0)], decode_jxl=True, jxl_max_pixels=0)
    sample, = loader.load_samples([(0, 0)], decode_jxl=True, jxl_max_pixels=5)
    assert isinstance(sample.decoded_jxl, webshart.JxlDecodeError)
    assert "pixel limit" in sample.decoded_jxl.message


def test_load_samples_jxl_preserves_reconstructed_jpeg_pixels(tmp_path):
    # A losslessly transcoded 3 × 2 JPEG and its reference libjpeg pixels.
    payload = b64decode(
        "AAAADEpYTCANCocKAAAAFGZ0eXBqeGwgAAAAAGp4bCAAAAASanhscAAAAAD/CghAEAkAAAHgamJy"
        "ZMBtAwiCILQMCIBQo0DIVSUAACDkqGzBUJz/E0TGCGWcUwraj5AhzFIHGWagdIcarA8ZTj5mwCEH"
        "FRY5aNiB7aOG/v2RZQ477kBD0f0vxjhjkks2+WSUU56Z5pptvhnnnIUemuiijT4a6aSlnprqqq2+"
        "GuusxR6b7LLNPhvttOWem+667b4b77wFH5zwwg0/HPHEI5d8csort/xyzDMPXfTRSS/d9NNRTz12"
        "2WenvXbbb8c99+CFH5744o0/Hvnko5d+euqrt/567LMHP3zxxye/fPPPRz99+OOXf37667f/fvzz"
        "/1cwVVUCACDkqGzBUJz/F0RCKaOsU4rEeEDIZtQgw6Q60FA92HDuIccMKMgHDTnosAMbiyxz1O/2"
        "YccNreiPPDP4JMP7X4xxxiWbfDLKKdNcs80345yz0EMTXbTRRyOdtNRTU1211VdjnbXYY5Ndttln"
        "o5223HPTXbfdd+Odd+CCD0544YYfjnjikUs+OeWVW3455pmHLvropJdu+umopx677LPTXrvtt+Oe"
        "e/DCD0988cYfj3zy0Us/PfXVW3899tmHL/745Jdv/vnopx+//PPTX7/99+Of/7/ADwBUFgALCIDg"
        "ABBKRklGAAEBAAABAAEAAAMAAAEManhscIAAAAHgWwAQAOQDDGQMZAxk/v8OgOgDAIXGxm4AAAAF"
        "AADwAwAAAAAAAAAQsCRRZBw7Ic0dBiCkQDoKNvocGRUVo2KMF4PFkQEVICYoAIEKD/iMVmN3AohZ"
        "dCcA+F6nvfRyhBdrDd172L89pciAZKMBP99hfo82OO9G965YVActEohawoV0tio+Y86bA9X+t/GE"
        "nAYAAAAAAFBIgWwArmU2SjGyUlTFRsaoyJ83n2O3+xf26hJVhxlt5/3K+XPM+4p2YIB6ezeQ9dC3"
        "/ogLt9fyeot7Q3rHBtl5arqaEzjLrSru91h3Xm75XpYQUhkY9yIZNsRcudHspqdrn3BnNWiFgWcC"
    )
    write_source(tmp_path, [{"image": payload}])
    loader = webshart.ParquetDataLoader(webshart.discover_parquet_dataset(str(tmp_path)))
    sample, = loader.load_samples([(0, 0)], decode_jxl=True)
    image = sample.decoded_jxl
    assert isinstance(image, webshart.DecodedJxlImage)
    assert (image.width, image.height, image.mode) == (3, 2, "RGB")
    assert image.pixels == bytes((255, 3, 5, 0, 255, 0, 8, 0, 242, 255, 248, 0, 5, 255, 255, 237, 4, 243))


def test_projected_row_filter_uses_aliases_overlays_and_physical_indices(tmp_path):
    source = tmp_path / "source"
    rows = [
        dict(image=b"sample", prompt=caption, p_watermark=score, width=16, height=8)
        for caption, score in [
            ("ordinary", 0.3), ("Stock Photo", 0.1), ("ordinary", 0.4),
            ("WATERmarked", 0.1), ("ordinary", None), ("stockXphoto", 0.3),
        ]
    ]
    path = write_source(source, rows)
    metadata = tmp_path / "metadata"
    write_metadata(metadata, path, [{"source_row": 3, "prompt": "updated"}], columns={"captions": "prompt"})
    loader = webshart.ParquetDataLoader(webshart.discover_parquet_dataset(str(source), metadata=str(metadata)))
    rule = webshart.ParquetRowFilter(max_p_watermark=0.3, caption_exclude_substrings=["watermark", "stock photo", "stock.photo"])
    for projection in (None, ["width"]):
        entries = list(loader.iter_samples_in_shard(0, metadata_fields=projection, batch_size=2, row_filter=rule))
        assert [entry["source_row"] for entry in entries] == [0, 3, 5]
        if projection is not None:
            assert all(not {"captions", "p_watermark", "image"} & entry.keys() for entry in entries)
    result, = loader.list_shard_sample_aspect_buckets([0], metadata_fields=[], row_filter=rule)
    assert [row["sample_idx"] for batch in result["buckets"].values() for row in batch] == [0, 3, 5]
    assert len(loader.list_samples_in_shard(0)) == 6


def test_row_filter_nested_text_invalid_scores_and_resume(tmp_path):
    rule = webshart.ParquetRowFilter(max_p_watermark=0, caption_exclude_substrings=["watermark"])
    assert rule.accepts({"p_watermark": 0, "captions": {"watermark": "clear"}})
    assert not rule.accepts({"p_watermark": 0, "captions": ["fine", {"text": "Watermark"}]})
    for score in (None, True, -1, float("nan"), "0", 0.01):
        assert not rule.accepts({"p_watermark": score})
    assert not rule.accepts({})
    with pytest.raises(ValueError, match="max_p_watermark"):
        webshart.ParquetRowFilter(max_p_watermark=True)
    with pytest.raises(ValueError, match="nonempty"):
        webshart.ParquetRowFilter(caption_exclude_substrings=[" "])
    with pytest.raises(TypeError):
        webshart.ParquetRowFilter(caption_exclude_substrings="watermark")

    write_source(tmp_path)
    dataset = webshart.discover_parquet_dataset(str(tmp_path))
    filtered = webshart.BucketDataLoader(dataset, row_filter=webshart.ParquetRowFilter(caption_exclude_substrings=["two"]))
    state = filtered.state_dict()
    with pytest.raises(ValueError):
        webshart.BucketDataLoader(dataset).load_state_dict(state)
    assert sorted(sample.metadata["source_row"] for sample in filtered) == [0, 2]


def test_filtered_source_scan_only_projects_metadata_from_requested_shard(tmp_path, monkeypatch):
    rows = [
        dict(image=b"image", prompt=text, width=8, height=8)
        for text in ("first", "with WATERMARK", "third")
    ]
    write_source(tmp_path, rows)
    write_source(tmp_path / "other", rows)
    dataset = webshart.discover_parquet_dataset(str(tmp_path), caption_column="prompt")
    loader = webshart.ParquetDataLoader(dataset)
    requested = []
    original = dataset._iter_source_metadata

    def observe(shard_index, shard, fields):
        requested.append((shard_index, fields))
        return original(shard_index, shard, fields)

    monkeypatch.setattr(dataset, "_iter_source_metadata", observe)
    entries = loader.iter_samples_in_shard(
        1, metadata_fields=["width"],
        row_filter=webshart.ParquetRowFilter(caption_exclude_substrings=["watermark"]),
    )
    assert not requested
    assert [entry["source_row"] for entry in entries] == [0, 2]
    assert requested == [(1, {"width", "captions", "url_status", "stored_bytes", "stored_format"})]
