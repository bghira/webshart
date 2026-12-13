"""Authenticated S3 transport and captured-Parquet training reads."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing, contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import multiprocessing
import threading

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from webshart import ParquetDataset, ParquetDataLoader
from webshart._webshart import _ParquetFile, _S3Store


@contextmanager
def s3_server(objects, hashes=None, *, whole_get=None):
    calls = []
    etags = {
        key: '"' + hashlib.md5(data).hexdigest() + '"' for key, data in objects.items()
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

        def respond(self, body):
            key = self.path.removeprefix("/test-bucket/")
            calls.append((self.command, key, dict(self.headers)))
            if not self.headers.get("Authorization", "").startswith(
                "AWS4-HMAC-SHA256 "
            ):
                self.send_error(403)
                return
            if key not in objects:
                self.send_error(404)
                return
            if self.headers.get("If-Match", etags[key]) != etags[key]:
                self.send_error(412)
                return
            data = objects[key]
            span = self.headers.get("Range")
            if body and not span and whole_get is not None:
                data = whole_get(key, data)
            self.send_response(206 if span else 200)
            if span:
                start, end = (int(v) for v in span.removeprefix("bytes=").split("-"))
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                data = data[start : end + 1]
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", etags[key])
            if hashes and key in hashes:
                self.send_header("x-amz-meta-sha256", hashes[key])
            self.send_header("Last-Modified", "Mon, 01 Jan 2024 00:00:00 GMT")
            self.end_headers()
            if body:
                self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    options = dict(
        endpoint_url=f"http://127.0.0.1:{server.server_port}",
        allow_http=True,
        aws_access_key_id="test-access",
        aws_secret_access_key="test-secret",
        aws_session_token="test-session",
        max_connections=4,
    )
    try:
        yield options, calls, etags
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def capture(tmp_path):
    path = tmp_path / "part.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(
                    image=dict(bytes=b"first", path=None),
                    captions="one",
                    width=8,
                    height=4,
                    url_status="ok",
                    stored_bytes=5,
                    stored_format="jxl",
                ),
                dict(
                    image=None,
                    captions="dead",
                    width=None,
                    height=None,
                    url_status="http_error",
                    stored_bytes=None,
                    stored_format=None,
                ),
                dict(
                    image=dict(bytes=b"third", path=None),
                    captions="three",
                    width=4,
                    height=4,
                    url_status="ok",
                    stored_bytes=5,
                    stored_format="original",
                ),
                dict(
                    image=dict(bytes=b"fourth", path=None),
                    captions="four",
                    width=4,
                    height=4,
                    url_status="ok",
                    stored_bytes=6,
                    stored_format="original",
                ),
            ]
        ),
        path,
        row_group_size=2,
    )
    manifest = (
        json.dumps(
            dict(key="parts/part.parquet", size_bytes=path.stat().st_size, num_rows=4)
        )
        + "\n"
    ).encode()
    descriptor = json.dumps(
        dict(
            format="parquet-image-capture",
            version=2,
            files_manifest="catalog/manifest.jsonl",
            manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        )
    ).encode()
    return {
        "parts/part.parquet": path.read_bytes(),
        "combined/dataset.json": descriptor,
        "catalog/manifest.jsonl": manifest,
    }


def _open_shared_capture(options, cache):
    dataset = ParquetDataset(
        "s3://test-bucket",
        manifest="combined/dataset.json",
        s3_options=options,
        catalogue_cache_dir=cache,
    )
    return dataset.fingerprint, dataset.physical_row_count


def _open_single_shard_cache(options, cache, size):
    dataset = ParquetDataset(
        "s3://test-bucket",
        manifest="combined/dataset.json",
        s3_options=options,
        metadata_cache_size=1,
    )
    dataset.enable_shard_cache(str(cache), size / 1024**3)
    return ParquetDataLoader(dataset)


def _read_cached_shard(options, cache, size, shard):
    loader = _open_single_shard_cache(options, cache, size)
    return loader.load_samples([(shard, 0)], metadata_fields=())[0].data


def test_sparse_paired_batch_uses_cached_shard_and_only_requested_pages(tmp_path):
    objects = capture(tmp_path)
    keys = ["parts/first.parquet", "parts/second.parquet"]
    row_count = 64
    values = []
    for shard, key in enumerate(keys):
        rows = [
            {
                "image": bytes([row, shard]) * 32768,
                "source_image": bytes([shard, row]) * 32768 if row % 5 else None,
            }
            for row in range(row_count)
        ]
        path = tmp_path / key.split("/")[-1]
        pq.write_table(
            pa.Table.from_pylist(rows), path, row_group_size=row_count,
            compression="none", use_dictionary=False, write_batch_size=1, data_page_size=1024,
        )
        objects[key] = path.read_bytes()
        values.append(rows)
    objects["catalog/manifest.jsonl"] = "".join(
        json.dumps(dict(key=key, size_bytes=len(objects[key]), num_rows=row_count)) + "\n"
        for key in keys
    ).encode()
    descriptor = json.loads(objects["combined/dataset.json"])
    descriptor["manifest_sha256"] = hashlib.sha256(objects["catalog/manifest.jsonl"]).hexdigest()
    objects["combined/dataset.json"] = json.dumps(descriptor).encode()
    cache = tmp_path / "shards"
    with s3_server(objects) as (options, calls, etags):
        dataset = _open_single_shard_cache(options, cache, len(objects[keys[0]])).dataset
        loader = ParquetDataLoader(dataset, image_columns=["source_image"])
        loader.load_samples([(0, 0)], metadata_fields=())
        (resident,) = cache.glob("*.parquet")
        calls.clear()
        refs = [(1, 63), (0, 2), (1, 5), (1, 63)]
        result = loader.load_samples(refs, metadata_fields=())
        assert [sample.payloads for sample in result] == [values[s][r] for s, r in refs]
        assert list(cache.glob("*.parquet")) == [resident]
        assert not any(key == keys[0] for _, key, _ in calls)
        reads = [headers for method, key, headers in calls if method == "GET" and key == keys[1]]
        assert reads and all(h.get("if-match") == etags[keys[1]] and "range" in h for h in reads)
        spans = [h["range"][6:].split("-") for h in reads]
        assert sum(int(b) - int(a) + 1 for a, b in spans) < len(objects[keys[1]]) // 8
        original = etags[keys[1]]
        etags[keys[1]] = '"replacement"'
        with pytest.raises(OSError, match="S3 object changed"):
            loader.load_samples(refs, metadata_fields=())
        etags[keys[1]] = original
        calls.clear()
        complete = [(0, 0)] + [(1, row) for row in range(row_count)]
        loader.load_samples(complete, metadata_fields=())
        assert any(key == keys[1] and method == "GET" and "range" not in h for method, key, h in calls)


def test_projected_companion_keeps_one_verified_s3_download(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    shard = source / "part.parquet"
    pq.write_table(pa.table({"image": [b"a", b"b"]}), shard)
    companion = tmp_path / "metadata.parquet"
    pq.write_table(pa.table({"source_row": [1, 0], "width": [2, 1], "captions": ["second", "first"]}), companion)
    manifest = {
        "format": "webshart-parquet", "version": 1, "metadata_mode": "replace",
        "shards": [{
            "path": shard.name, "size": shard.stat().st_size, "num_rows": 2,
            "metadata_path": companion.name, "metadata_sha256": hashlib.sha256(companion.read_bytes()).hexdigest(),
        }],
    }
    objects = {"index/webshart-parquet.json": json.dumps(manifest).encode(), "index/metadata.parquet": companion.read_bytes()}
    with s3_server(objects) as (options, calls, _):
        dataset = ParquetDataset(str(source), metadata="s3://test-bucket/index", s3_options=options)
        assert dataset.read_metadata_rows(0, [1], fields=["width"])[0]["width"] == 2
        before = len(calls)
        assert dataset.read_metadata_rows(0, [0], fields=["captions"])[0]["captions"] == "first"
        assert len(calls) == before
        assert sum(method == "GET" and key == "index/metadata.parquet" for method, key, _ in calls) == 1


def test_s3_cache_evicts_idle_readers_and_reopens_with_verified_etag(tmp_path):
    objects = capture(tmp_path)
    first = "parts/part.parquet"
    second = "parts/other.parquet"
    objects[second] = objects[first]
    manifest_key = "catalog/manifest.jsonl"
    descriptor_key = "combined/dataset.json"
    record = json.loads(objects[manifest_key])
    objects[manifest_key] += (json.dumps({**record, "key": second}) + "\n").encode()
    descriptor = json.loads(objects[descriptor_key])
    descriptor["manifest_sha256"] = hashlib.sha256(objects[manifest_key]).hexdigest()
    objects[descriptor_key] = json.dumps(descriptor).encode()
    cache = tmp_path / "shards"
    size = len(objects[first])

    with s3_server(objects) as (options, calls, etags):
        loader = _open_single_shard_cache(options, cache, size)
        assert loader.load_samples([(0, 0)], metadata_fields=())[0].data == b"first"
        assert sum(method == "HEAD" and key == first for method, key, _ in calls) == 1
        (first_file,) = cache.glob("*.parquet")
        stream = loader.iter_shard(0)
        assert next(stream).data == b"first"

        # A separate rank evicts the shard while the first stream is still live.
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            assert pool.submit(_read_cached_shard, options, cache, size, 1).result(
                timeout=30
            ) == b"first"
        (second_file,) = cache.glob("*.parquet")
        assert second_file != first_file
        assert not first_file.exists()

        assert [sample.data for sample in stream] == [None, b"third", b"fourth"]
        assert list(cache.glob("*.parquet")) == [first_file]
        assert sum(method == "HEAD" and key == first for method, key, _ in calls) == 1

        assert loader.load_samples([(1, 0)], metadata_fields=())[0].data == b"first"
        assert list(loader.dataset._files) == [1]
        assert list(cache.glob("*.parquet")) == [second_file]
        calls.clear()
        assert loader.load_samples([(0, 3)], metadata_fields=())[0].data == b"fourth"
        reads = [(method, headers) for method, key, headers in calls if key == first]
        assert reads and all(
            method == "GET" and headers.get("if-match") == etags[first]
            for method, headers in reads
        )
        assert sum("range" not in headers for _, headers in reads) == 1

        loader.load_samples([(1, 0)], metadata_fields=())
        etags[first] = '"replacement"'
        with pytest.raises(OSError, match="S3 object changed"):
            loader.load_samples([(0, 0)], metadata_fields=())


def test_capture_catalogue_is_published_once_and_reused_across_processes(tmp_path):
    objects = capture(tmp_path)
    cache = tmp_path / "shared"
    with s3_server(objects) as (options, calls, etags):
        with ProcessPoolExecutor(
            max_workers=4, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(_open_shared_capture, options, cache) for _ in range(8)
            ]
            opened = [future.result(timeout=60) for future in futures]
        assert len(set(opened)) == 1
        assert opened[0][1] == 4
        assert (
            sum(
                method == "GET" and key == "catalog/manifest.jsonl"
                for method, key, _ in calls
            )
            == 1
        )
        assert len(list(cache.glob("*.sqlite3"))) == 1

        dataset = ParquetDataset(
            "s3://test-bucket",
            manifest="combined/dataset.json",
            s3_options=options,
            catalogue_cache_dir=cache,
        )
        with ParquetDataLoader(dataset).iter_prefetched(5) as entries:
            assert [entry.data for entry in entries] == [
                b"first", None, b"third", b"fourth"
            ]
        assert "etag" in dataset.get_shard_info(0)
        other = ParquetDataset(
            "s3://test-bucket",
            manifest="combined/dataset.json",
            s3_options=options,
            catalogue_cache_dir=cache,
        )
        assert "etag" not in other.get_shard_info(0)
        assert (
            sum(
                method == "GET" and key == "catalog/manifest.jsonl"
                for method, key, _ in calls
            )
            == 1
        )

        manifest_key = "catalog/manifest.jsonl"
        replaced = objects[manifest_key].replace(b'"num_rows": 4', b'"num_rows": 5')
        descriptor = json.loads(objects["combined/dataset.json"])
        descriptor["manifest_sha256"] = hashlib.sha256(replaced).hexdigest()
        for key, data in (
            (manifest_key, replaced),
            ("combined/dataset.json", json.dumps(descriptor).encode()),
        ):
            objects[key] = data
            etags[key] = '"' + hashlib.md5(data).hexdigest() + '"'
        revised = _open_shared_capture(options, cache)
        assert revised[1] == 5
        assert revised[0] != opened[0][0]
        assert dataset.physical_row_count == 4
        assert len(list(cache.glob("*.sqlite3"))) == 2


def test_failed_capture_index_build_does_not_publish(tmp_path):
    objects = capture(tmp_path)
    objects["catalog/manifest.jsonl"] += b"\n"
    cache = tmp_path / "shared"
    with s3_server(objects) as (options, _, _):
        with pytest.raises(ValueError, match="Manifest SHA-256"):
            _open_shared_capture(options, cache)
    assert not list(cache.glob("*.sqlite3"))


def test_signed_capture_discovery_projection_batch_and_cache(tmp_path):
    objects = capture(tmp_path)
    with s3_server(objects) as (options, calls, _):
        dataset = ParquetDataset(
            "s3://test-bucket", manifest="combined/dataset.json", s3_options=options
        )
        assert dataset.num_shards == 1
        assert dataset.physical_row_count == len(dataset) == 4
        assert dataset.get_shard_position("parts/part.parquet") == 0
        assert dataset.get_shard_position("parts/missing.parquet") is None
        assert not any(key == "parts/part.parquet" for _, key, _ in calls)
        assert dataset.count_rows(exclude_null_images=True) == 3
        assert all(
            headers.get("range")
            for method, key, headers in calls
            if method == "GET" and key == "parts/part.parquet"
        )
        loader = ParquetDataLoader(dataset)
        assert [r["sample_idx"] for r in loader.list_samples_in_shard(0)] == [0, 2, 3]
        assert set(loader.list_shard_sample_aspect_buckets([0])[0]["buckets"]) == {
            "2.00",
            "1.00",
        }
        assert loader.get_metadata(0, 2)["captions"] == "three"
        assert [
            s.data for s in loader.load_samples([(0, 3), (0, 0), (0, 3), (0, 1)])
        ] == [b"fourth", b"first", b"fourth", None]
        assert all(h.get("x-amz-security-token") == "test-session" for _, _, h in calls)
        assert any(
            h.get("range") and h.get("if-match")
            for method, key, h in calls
            if method == "GET" and key.endswith(".parquet")
        )
        dataset.enable_shard_cache(str(tmp_path / "cache"), 0.01)
        assert loader.load_sample(0, 2).data == b"third"
        before = len(
            [
                1
                for method, key, _ in calls
                if method == "GET" and key.endswith(".parquet")
            ]
        )
        dataset._files.clear()
        assert loader.load_sample(0, 3).data == b"fourth"
        assert (
            len(
                [
                    1
                    for method, key, _ in calls
                    if method == "GET" and key.endswith(".parquet")
                ]
            )
            == before
        )
        assert len(list((tmp_path / "cache").glob("*.parquet"))) == 1
        stats = dataset.io_stats()
        assert stats["head_requests"] == sum(method == "HEAD" for method, _, _ in calls)
        assert stats["range_requests"] == sum(
            method == "GET" and "range" in headers for method, _, headers in calls
        )
        assert stats["downloads"] == sum(
            method == "GET" and "range" not in headers for method, _, headers in calls
        )
        assert stats["download_bytes"] == len(objects["catalog/manifest.jsonl"]) + len(
            objects["parts/part.parquet"]
        )
        assert stats["range_bytes"] > 0
        assert stats["list_operations"] == 0


def test_s3_projection_reuses_a_shard_populated_by_another_reader(tmp_path):
    objects = capture(tmp_path)
    cache = tmp_path / "cache"
    path = "parts/part.parquet"
    with s3_server(objects) as (options, calls, etags):

        def open_dataset():
            dataset = ParquetDataset(
                "s3://test-bucket", manifest="combined/dataset.json", s3_options=options
            )
            dataset.enable_shard_cache(str(cache), 0.01)
            return dataset

        def projection(dataset):
            return dataset.read_metadata_rows(0, [3, 0, 3], fields=["captions"])

        projecting = open_dataset()
        before = len(calls)
        expected = projection(projecting)
        assert [row["captions"] for row in expected] == ["four", "one", "four"]
        assert all(set(row) == {"captions", "source_path", "source_row"} for row in expected)
        reads = [
            headers
            for method, key, headers in calls[before:]
            if method == "GET" and key == path
        ]
        assert reads and all(headers.get("range") for headers in reads)
        assert not list(cache.glob("*.parquet"))

        payload_reader = open_dataset()
        assert ParquetDataLoader(payload_reader).load_sample(0, 3).data == b"fourth"
        assert len(list(cache.glob("*.parquet"))) == 1

        before = len(calls)
        assert projection(projecting) == expected
        assert len(calls) == before

        reopened = open_dataset()
        revision = projecting.source_revision_for_shard(0)
        reopened.bind_source_revisions({0: revision}.get)
        assert reopened.source_revision_for_shard(0) == revision
        before = len(calls)
        assert projection(reopened) == expected
        assert len(calls) == before

        etags[path] = '"replacement"'
        replaced = open_dataset()
        replaced.source_revision_for_shard(0)
        before = len(calls)
        assert projection(replaced) == expected
        assert any(method == "GET" and key == path for method, key, _ in calls[before:])
        assert len(list(cache.glob("*.parquet"))) == 1
        replaced.bind_source_revisions({0: revision}.get)
        with pytest.raises(ValueError, match="accepted dataset view"):
            projection(replaced)


def test_s3_limits_missing_and_etag_change(tmp_path):
    objects = capture(tmp_path)
    with s3_server(objects) as (options, calls, etags):
        store = _S3Store("test-bucket", **options)
        with pytest.raises(FileNotFoundError):
            store.head("missing")
        with pytest.raises(ValueError, match="max_bytes"):
            store.read("parts/part.parquet", max_bytes=1)
        reader = _ParquetFile("s3://test-bucket/parts/part.parquet", s3=store)
        etags["parts/part.parquet"] = '"changed"'
        with pytest.raises(OSError, match="S3"):
            list(reader.rows(columns=["image"]))
        with pytest.raises(ValueError, match="SHA-256"):
            key = "combined/dataset.json"
            descriptor = json.loads(objects[key])
            objects[key] = json.dumps(
                {**descriptor, "manifest_sha256": "0" * 64}
            ).encode()
            ParquetDataset("s3://test-bucket", manifest=key, s3_options=options)


def test_batch_reads_share_row_groups_and_preserve_order(tmp_path):
    objects = capture(tmp_path)
    path = tmp_path / "local.parquet"
    path.write_bytes(objects["parts/part.parquet"])
    reader = _ParquetFile(str(path))
    before = reader.bytes_read
    rows = reader.rows_at([3, 2, 3, 0], columns=["image"], parallel_reads=2)
    batch_bytes = reader.bytes_read - before
    assert [row["image"]["bytes"] for row in rows] == [
        b"fourth",
        b"third",
        b"fourth",
        b"first",
    ]
    before = reader.bytes_read
    for index in [3, 2, 3, 0]:
        list(reader.rows(columns=["image"], start=index, stop=index + 1))
    assert reader.bytes_read - before > batch_bytes
    with pytest.raises(IndexError):
        reader.rows_at([4])
    with pytest.raises(ValueError):
        reader.rows_at([0], parallel_reads=0)


def test_capture_catalogue_supports_parallel_reads(tmp_path):
    objects = capture(tmp_path)
    with s3_server(objects) as (options, _, _):
        dataset = ParquetDataset(
            "s3://test-bucket", manifest="combined/dataset.json", s3_options=options
        )
        start = threading.Barrier(8)

        def visit(worker):
            start.wait(timeout=10)
            for index in range(200):
                assert dataset.get_shard_info(0)["num_rows"] == 4
                if (index + worker) % 32 == 0:
                    row = dataset.read_metadata_rows(0, [0], fields=("captions",))
                    assert row[0]["captions"] == "one"

        with ThreadPoolExecutor(max_workers=8) as executor:
            for _ in executor.map(visit, range(8)):
                pass


def test_capture_manifest_rejects_unsafe_paths_and_wrong_sizes(tmp_path):
    objects = capture(tmp_path)
    objects["catalog/manifest.jsonl"] = (
        b'{"key":"../escape.parquet","size_bytes":10,"num_rows":1}\n'
    )
    descriptor = json.loads(objects["combined/dataset.json"])
    descriptor.pop("manifest_sha256")
    objects["combined/dataset.json"] = json.dumps(descriptor).encode()
    with s3_server(objects) as (options, _, _):
        with pytest.raises(ValueError, match="Unsafe"):
            ParquetDataset(
                "s3://test-bucket", manifest="combined/dataset.json", s3_options=options
            )


def test_metadata_uses_ranges_without_downloading_image_cache(tmp_path):
    with s3_server(capture(tmp_path)) as (options, calls, _):
        dataset = ParquetDataset(
            "s3://test-bucket", manifest="combined/dataset.json", s3_options=options
        )
        dataset.enable_shard_cache(str(tmp_path / "cache"), 0.01)
        loader = ParquetDataLoader(dataset)
        assert loader.get_metadata(0, 0)["width"] == 8
        assert not list((tmp_path / "cache").glob("*.parquet"))
        assert all(
            headers.get("range")
            for method, key, headers in calls
            if method == "GET" and key.endswith(".parquet")
        )
        assert loader.load_sample(0, 0).data == b"first"
        assert len(list((tmp_path / "cache").glob("*.parquet"))) == 1


def test_capture_manifest_size_is_verified_on_first_open(tmp_path):
    objects = capture(tmp_path)
    descriptor = json.loads(objects["combined/dataset.json"])
    descriptor.pop("manifest_sha256")
    objects["combined/dataset.json"] = json.dumps(descriptor).encode()
    row = json.loads(objects["catalog/manifest.jsonl"])
    row["size_bytes"] += 1
    objects["catalog/manifest.jsonl"] = json.dumps(row).encode()
    with s3_server(objects) as (options, _, _):
        dataset = ParquetDataset(
            "s3://test-bucket", manifest="combined/dataset.json", s3_options=options
        )
        with pytest.raises(ValueError, match="size"):
            dataset.get_metadata(0, 0)


def test_metadata_prefetch_coalesces_columns_and_respects_budget(tmp_path):
    objects = capture(tmp_path)
    with s3_server(objects) as (options, calls, _):
        reader = _ParquetFile(
            "s3://test-bucket/parts/part.parquet", s3=_S3Store("test-bucket", **options)
        )
        calls.clear()
        columns = [
            "captions",
            "width",
            "height",
            "url_status",
            "stored_bytes",
            "stored_format",
        ]
        assert reader.prefetch_columns(columns, max_bytes=0) is False
        assert calls == []
        assert reader.prefetch_columns(columns, parallel_reads=2)
        gets = sum(method == "GET" for method, _, _ in calls)
        assert gets == 2
        rows = reader.rows_at([3, 0, 2], columns=columns)
        assert [row["captions"] for row in rows] == ["four", "one", "three"]
        assert sum(method == "GET" for method, _, _ in calls) == gets


def test_projected_scan_coalesces_remote_metadata_ranges(tmp_path):
    with s3_server(capture(tmp_path)) as (options, calls, _):
        dataset = ParquetDataset(
            "s3://test-bucket", manifest="combined/dataset.json", s3_options=options
        )
        dataset.get_metadata(0, 0)
        calls.clear()
        rows = list(
            ParquetDataLoader(dataset).iter_samples_in_shard(
                0, metadata_fields=["captions"], batch_size=1
            )
        )
        assert [row["captions"] for row in rows] == ["one", "three", "four"]
        gets = [headers for method, _, headers in calls if method == "GET"]
        assert len(gets) <= 5
        assert all(headers.get("range") for headers in gets)


@pytest.mark.parametrize("budget", [0, 64 * 1024 * 1024])
def test_projected_scan_reuses_cached_shard_without_populating_on_miss(
    tmp_path, monkeypatch, budget
):
    monkeypatch.setattr("webshart.parquet.PROJECTED_SCAN_CACHE_BYTES", budget)
    objects = capture(tmp_path)
    cache = tmp_path / "shards"
    key = "parts/part.parquet"
    with s3_server(objects) as (options, calls, _):
        loader = _open_single_shard_cache(options, cache, len(objects[key]))

        def captions(loader):
            return [
                row["captions"]
                for row in loader.iter_samples_in_shard(0, metadata_fields=["captions"])
            ]

        assert captions(loader) == ["one", "three", "four"]
        assert not list(cache.glob("*.parquet"))
        assert loader.load_samples([(0, 0)], metadata_fields=())[0].data == b"first"

        # A new reader has no column ranges left over from the cold scan.
        loader = _open_single_shard_cache(options, cache, len(objects[key]))
        loader.dataset.get_shard_info(0)
        calls.clear()
        assert captions(loader) == ["one", "three", "four"]
        assert not any(method == "GET" and path == key for method, path, _ in calls)


def test_projected_scan_prefetches_windows_when_a_shard_exceeds_budget(
    tmp_path, monkeypatch
):
    with s3_server(capture(tmp_path)) as (options, calls, _):
        dataset = ParquetDataset(
            "s3://test-bucket", manifest="combined/dataset.json", s3_options=options
        )
        reader = dataset._file(0)
        columns = dataset._metadata_columns(
            reader.info(), {"captions", "url_status", "stored_bytes", "stored_format"}
        )

        def prefetched_ranges(group):
            calls.clear()
            assert reader.prefetch_columns(
                columns, start_group=group, stop_group=group + 1
            )
            return [headers["range"] for method, _, headers in calls if method == "GET"]

        def range_bytes(ranges):
            bounds = (value.removeprefix("bytes=").split("-") for value in ranges)
            return sum(int(stop) - int(start) + 1 for start, stop in bounds)

        windows = [prefetched_ranges(group) for group in range(2)]
        budget = max(map(range_bytes, windows))
        assert not reader.prefetch_columns(columns, max_bytes=budget)
        monkeypatch.setattr("webshart.parquet.PROJECTED_SCAN_CACHE_BYTES", budget)

        calls.clear()
        rows = list(ParquetDataLoader(dataset).iter_samples_in_shard(0, metadata_fields=["captions"]))
        assert [(row["sample_idx"], row["captions"]) for row in rows] == [
            (0, "one"), (2, "three"), (3, "four")
        ]
        gets = [headers["range"] for method, _, headers in calls if method == "GET"]
        # Each projected column run is fetched in its window without falling back to page reads.
        assert sorted(gets) == sorted(windows[0] + windows[1])


def test_explicit_credentials_do_not_inherit_environment_session_token(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AWS_SESSION_TOKEN", "ambient-session")
    with s3_server(capture(tmp_path)) as (options, calls, _):
        options.pop("aws_session_token")
        _S3Store("test-bucket", **options).head("parts/part.parquet")
        assert "x-amz-security-token" not in calls[-1][2]


def test_environment_credentials_are_used_when_keys_are_omitted(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "environment-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "environment-secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "environment-session")
    with s3_server(capture(tmp_path)) as (options, calls, _):
        for key in ("aws_access_key_id", "aws_secret_access_key", "aws_session_token"):
            options.pop(key)
        _S3Store("test-bucket", **options).head("parts/part.parquet")
        assert calls[-1][2]["x-amz-security-token"] == "environment-session"
        assert "Credential=environment-access/" in calls[-1][2]["authorization"]


def test_capture_hash_is_checked_on_new_process_equivalent_open(tmp_path):
    objects = capture(tmp_path)
    path = "parts/part.parquet"
    manifest = "catalog/manifest.jsonl"
    descriptor = "combined/dataset.json"
    original = hashlib.sha256(objects[path]).hexdigest()
    hashes = {path: original}
    record = json.loads(objects[manifest])
    objects[manifest] = (json.dumps({**record, "sha256": original}) + "\n").encode()
    objects[descriptor] = json.dumps(
        {
            **json.loads(objects[descriptor]),
            "manifest_sha256": hashlib.sha256(objects[manifest]).hexdigest(),
        }
    ).encode()
    with s3_server(objects, hashes) as (options, calls, etags):

        def reopen():
            return ParquetDataset(
                "s3://test-bucket", manifest=descriptor, s3_options=options
            )

        first = reopen()
        assert first.get_shard_info(0)["sha256"] == original
        assert first.read_metadata_rows(0, [2], fields=["width"])[0]["width"] == 4
        hashes[path] = "0" * 64
        etags[path] = '"replacement"'
        second = reopen()
        assert first.fingerprint == second.fingerprint
        calls.clear()
        with pytest.raises(ValueError, match="SHA-256 metadata"):
            second.read_metadata_rows(0, [2], fields=["width"])
        assert [(method, key) for method, key, _ in calls] == [("HEAD", path)]


def test_prepared_etag_pin_survives_reopen_without_object_checksum(tmp_path):
    objects = capture(tmp_path)
    with s3_server(objects) as (options, _, etags):

        def open_source():
            return ParquetDataset(
                "s3://test-bucket", manifest="combined/dataset.json", s3_options=options
            )

        first = open_source()
        revision = first.source_revision_for_shard(0)
        second = open_source()
        etags["parts/part.parquet"] = '"new-object"'
        second.bind_source_revisions({0: revision}.get)
        with pytest.raises(ValueError, match="accepted dataset view"):
            second.read_metadata_rows(0, [0], fields=["width"])


def test_grouped_prefill_validates_window_bounds(tmp_path):
    objects = capture(tmp_path)
    with s3_server(objects) as (options, _, _):
        loader = _open_single_shard_cache(options, tmp_path / "shards", len(objects["parts/part.parquet"]))
        prefill = loader.dataset.sequential_prefill
        for options, error in [
            ({"group_size": 0}, "group_size"),
            ({"group_size": True}, "group_size"),
            ({"prefix_groups": -1}, "prefix_groups"),
            ({"lookahead_windows": -1}, "lookahead_windows"),
            ({"group_size": 4, "prefix_groups": 2}, "prefix_groups"),
        ]:
            with pytest.raises(ValueError, match=error):
                prefill(shuffle_seed=42, **options)
        with pytest.raises(ValueError, match="shuffle seed"):
            prefill(group_size=4)
        # The sole, partial group can be included in the fixed prefix.
        with closing(prefill(shuffle_seed=42, group_size=4, prefix_groups=1)) as cursor:
            assert cursor.shard_at(0) == 0
            with pytest.raises(IndexError):
                cursor.shard_at(1)


def repeated_capture(tmp_path, count):
    objects = capture(tmp_path)
    contents = objects["parts/part.parquet"]
    manifest_key = "catalog/manifest.jsonl"
    descriptor_key = "combined/dataset.json"
    row = json.loads(objects[manifest_key])
    records = []
    for index in range(count):
        key = f"parts/{index:02d}.parquet"
        objects[key] = contents
        records.append(json.dumps({**row, "key": key}))
    objects[manifest_key] = ("\n".join(records) + "\n").encode()
    descriptor = json.loads(objects[descriptor_key])
    descriptor["manifest_sha256"] = hashlib.sha256(objects[manifest_key]).hexdigest()
    objects[descriptor_key] = json.dumps(descriptor).encode()
    return objects, contents


@pytest.mark.parametrize("recovers", [True, False])
def test_sequential_prefill_retries_a_failed_shard_on_demand(tmp_path, recovers, caplog):
    import time

    objects, contents = repeated_capture(tmp_path, 3)
    attempts = []

    def short_response(key, data):
        if key == "parts/01.parquet":
            attempts.append(key)
            if len(attempts) == 1 or not recovers:
                return data[:-1]
        return data

    def wait_for_range(cursor, expected):
        deadline = time.monotonic() + 5
        while cursor.ready_range != expected:
            assert cursor.error is None and time.monotonic() < deadline
            time.sleep(0.01)

    with s3_server(objects, whole_get=short_response) as (options, _, _):
        cache = tmp_path / "shards"
        loader = _open_single_shard_cache(options, cache, 2 * len(contents))
        with closing(loader.dataset.sequential_prefill(active_shards=1)) as cursor:
            cursor.advance(0)
            wait_for_range(cursor, (0, 1))
            assert len(list(cache.glob("*.parquet"))) == 1
            assert loader.load_samples([(0, 0)], metadata_fields=())[0].data == b"first"

            cursor.advance(1)
            wait_for_range(cursor, (1, 1))
            assert len(attempts) == 1
            if recovers:
                assert loader.load_samples([(1, 2)], metadata_fields=())[0].data == b"third"
            else:
                with pytest.raises(OSError, match=f"expected {len(contents)} bytes, received {len(contents) - 1}"):
                    loader.load_samples([(1, 2)], metadata_fields=())
            assert len(attempts) == 2

            cursor.advance(2)
            wait_for_range(cursor, (2, 3))
            assert loader.load_samples([(2, 3)], metadata_fields=())[0].data == b"fourth"
        assert "Could not prefill shard 1" in caplog.text
        assert "S3 shard length mismatch" in caplog.text


@pytest.mark.parametrize("order_options", [
    {},
    {"shuffle_seed": 42},
    {"shuffle_seed": 42, "group_size": 3, "prefix_groups": 1},
])
def test_sequential_prefill_refills_byte_budget_from_resume(tmp_path, order_options):
    import time

    objects, contents = repeated_capture(tmp_path, 20)
    cache = tmp_path / "shards"
    with s3_server(objects) as (options, calls, _):
        loader = _open_single_shard_cache(options, cache, 8 * len(contents))
        with closing(loader.dataset.sequential_prefill(
            active_shards=4, **order_options
        )) as cursor:
            if "group_size" in order_options:
                assert [cursor.shard_at(i) for i in range(20)] == [
                    0, 1, 2, 15, 16, 17, 3, 4, 5, 12, 13, 14, 9, 10, 11, 6, 7, 8, 18, 19
                ]
            elif "shuffle_seed" in order_options:
                assert [cursor.shard_at(i) for i in range(20)] != list(range(20))
            for first in (4, 8, 12):
                cursor.advance(first)
                deadline = time.monotonic() + 10
                while cursor.ready_range != (first, first + 8):
                    assert cursor.error is None and time.monotonic() < deadline
                    time.sleep(0.01)
                before = loader.dataset.io_stats()
                batch = loader.load_samples(
                    [(cursor.shard_at(i), 0) for i in range(first, first + 8)],
                    metadata_fields=(),
                )
                assert [sample.data for sample in batch] == [b"first"] * 8
                assert loader.dataset.io_stats() == before
                assert sum(
                    file.stat().st_size for file in cache.glob("*.parquet")
                ) == 8 * len(contents)
            peer = loader.dataset.sequential_prefill(active_shards=4, **order_options)
            peer.advance(8)
        with closing(peer):
            deadline = time.monotonic() + 10
            while peer.ready_range != (8, 16):
                assert peer.error is None and time.monotonic() < deadline
                time.sleep(0.01)
        skipped = {f"parts/{peer.shard_at(position):02d}.parquet" for position in range(4)}
        assert all(key not in skipped for _, key, _ in calls)
        loader.dataset.enable_shard_cache(str(cache), 2 * len(contents) / 1024**3)
        before = loader.dataset.io_stats()
        with closing(loader.dataset.sequential_prefill(
            active_shards=4, **order_options
        )) as cursor:
            cursor.advance(0)
            deadline = time.monotonic() + 10
            while cursor.ready_range is None:
                assert cursor.error is None and time.monotonic() < deadline
                time.sleep(0.01)
            assert cursor.ready_range == (0, 0)
            assert loader.dataset.io_stats() == before


@pytest.mark.parametrize("ahead_shards", [0, 4, 20])
def test_sequential_read_ahead_leaves_disk_space_for_previously_read_shards(tmp_path, ahead_shards):
    import time

    objects, contents = repeated_capture(tmp_path, 20)
    cache = tmp_path / "shards"
    with s3_server(objects) as (options, calls, _):
        size = len(contents)
        loader = _open_single_shard_cache(options, cache, 8 * size)
        with closing(loader.dataset.sequential_prefill(
            active_shards=2, max_bytes=ahead_shards * size, lookahead_windows=None
        )) as cursor:
            planned = min(8, max(2, ahead_shards))
            for first in (0, 2):
                calls.clear()
                cursor.advance(first)
                deadline = time.monotonic() + 10
                while cursor.ready_range != (first, first + planned):
                    assert cursor.error is None and time.monotonic() < deadline
                    time.sleep(0.01)
                expected = range(first if not first else planned, first + planned)
                assert {key for method, key, _ in calls if method == "GET"} == {
                    f"parts/{index:02d}.parquet" for index in expected
                }
            if planned + 2 <= 8:
                before = loader.dataset.io_stats()
                batch = loader.load_samples([(0, 0), (2, 0)], metadata_fields=())
                assert [sample.data for sample in batch] == [b"first", b"first"]
                assert loader.dataset.io_stats() == before
                assert len(list(cache.glob("*.parquet"))) == planned + 2


@pytest.mark.parametrize("options,byte_shards,width", [
    ({}, 20, 4),  # Two active shards and one future window.
    ({"lookahead_windows": 0}, 20, 2),
    ({"lookahead_windows": 2}, 20, 6),
    ({"lookahead_windows": 2}, 3, 3),
])
def test_window_horizon_bounds_remote_gets_from_resume(tmp_path, options, byte_shards, width):
    import time

    objects, contents = repeated_capture(tmp_path, 20)
    with s3_server(objects) as (connection, calls, _):
        loader = _open_single_shard_cache(connection, tmp_path / "shards", 20 * len(contents))
        with closing(loader.dataset.sequential_prefill(
            active_shards=2, shuffle_seed=42, group_size=2, max_bytes=byte_shards * len(contents), **options
        )) as cursor:
            downloaded = set()
            for first in (4, 6, 19, 20):
                calls.clear()
                cursor.advance(first)
                stop = min(first + width, 20)
                deadline = time.monotonic() + 10
                while cursor.ready_range != (first, stop):
                    assert cursor.error is None and time.monotonic() < deadline
                    time.sleep(0.01)
                horizon = 2 * (1 + options.get("lookahead_windows", 1))
                assert cursor.prefetch_positions(first) == range(first, min(first + horizon, 20))
                expected = {f"parts/{cursor.shard_at(i):02d}.parquet" for i in range(first, stop)}
                assert {key for method, key, _ in calls if method == "GET"} == expected - downloaded
                downloaded.update(expected)


def test_batch_prefill_retains_carried_shards_under_peer_eviction(tmp_path):
    objects, contents = repeated_capture(tmp_path, 6)
    cache = tmp_path / "shards"
    budget = 2 * len(contents)
    with s3_server(objects) as (options, calls, _):
        loader = _open_single_shard_cache(options, cache, budget)
        with loader.dataset.batch_prefill() as plan:
            plan.update([4, 0, 4, 5])
            plan.wait([0, 4])
            keys = {f"parts/{i:02d}.parquet" for i in (4, 0)}
            assert {k for _, k, _ in calls if k.startswith("parts/")} == keys
            assert all(sum(m == "GET" and k == key and "range" not in h for m, k, h in calls) == 1 for key in keys)
            files = set(cache.glob("*.parquet"))
            assert len(files) == 2
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
                assert pool.submit(_read_cached_shard, options, cache, budget, 2).result(timeout=30) == b"first"
                assert all(f.exists() for f in files)
                plan.update([0, 5])
                plan.wait([0, 5])
                assert sum(f.exists() for f in files) == 1
                # The older physical shard remains resident across the plan transition.
                calls.clear()
                assert [s.data for s in loader.load_samples([(5, 0), (0, 3), (5, 0)], metadata_fields=())] == [
                    b"first", b"fourth", b"first"
                ]
                assert not any(k in {"parts/05.parquet", "parts/00.parquet"} for _, k, _ in calls)
            assert len(list(cache.glob("*.parquet"))) == 2


def test_remote_bucket_plan_matches_uncached_order_at_resume(tmp_path):
    from webshart import BucketDataLoader

    objects, contents = repeated_capture(tmp_path, 7)
    opts = dict(shard_batch_size=1, batch_size=4, shuffle_seed=31)
    with s3_server(objects) as (options, _, _):
        def open_loader(name, limit):
            ds = _open_single_shard_cache(options, tmp_path / name, 4 * len(contents)).dataset
            return BucketDataLoader(ds, prefetch_max_bytes=limit, **opts)

        with open_loader("control", 0) as control:
            expected = [[(s.path, s.data) for s in batch] for batch in control.iter_batches()]
        with open_loader("first-rank", 4 * len(contents)) as loader:
            first = [(s.path, s.data) for s in loader.next_batch()]
            assert first == expected[0]
            state = json.loads(json.dumps(loader.state_dict()))
        with open_loader("first-rank", 2 * len(contents)) as resumed:
            resumed.load_state_dict(state)
            assert [[(s.path, s.data) for s in batch] for batch in resumed.iter_batches()] == expected[1:]


def test_disk_inventory_reads_only_signed_manifest_objects(tmp_path):
    from webshart import DiskInventory

    objects = capture(tmp_path)
    with s3_server(objects) as (options, calls, _):
        inventory = DiskInventory.from_capture_manifest(
            "s3://test-bucket", "combined/dataset.json", s3_options=options
        )
        assert inventory.rows == 4
        assert inventory.largest_shard_bytes == len(objects["parts/part.parquet"])
        assert {key for _, key, _ in calls} == {
            "combined/dataset.json",
            "catalog/manifest.jsonl",
        }
