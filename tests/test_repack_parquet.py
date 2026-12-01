import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from webshart.repack import repack_parquet


def test_repack_preserves_sparse_pairs_and_metadata(tmp_path):
    source, dest = tmp_path / "source.parquet", tmp_path / "prepared.parquet"
    table = pa.table({
        "image": [bytes([i % 251]) * 16000 for i in range(301)],
        "reference": [None if i % 5 == 0 else bytes([i % 251]) * 29 for i in range(301)],
        "caption": ["caption"] * 301,
        "score": [float("nan"), None, -0.0, 0.25] * 75 + [1.0],
    }).replace_schema_metadata({b"annotation": b"test"})
    pq.write_table(table, source, row_group_size=137)
    assert repack_parquet(source, dest, ["image", "reference"])["rows"] == len(table)
    with pq.ParquetFile(dest) as f:
        assert f.read().drop(["score"]).equals(table.drop(["score"]), check_metadata=True)
        assert f.read()["score"].combine_chunks().view(pa.int64()).equals(table["score"].combine_chunks().view(pa.int64()))
        assert f.num_row_groups > 1
        for i in range(f.num_row_groups):
            group = f.metadata.row_group(i)
            for col in (0, 1):
                assert group.column(col).dictionary_page_offset is None
                assert group.column(col).has_offset_index
    with pytest.raises(FileExistsError):
        repack_parquet(source, dest, ["image"])
    with pytest.raises(ValueError, match="binary"):
        repack_parquet(source, tmp_path / "invalid.parquet", ["caption"])
    assert not (tmp_path / "invalid.parquet").exists()


@pytest.mark.parametrize("ipc_writer", [pa.ipc.new_file, pa.ipc.new_stream])
def test_cli_repack_arrow_preserves_paired_physical_rows(tmp_path, monkeypatch, capsys, ipc_writer):
    import json
    import sys
    import webshart

    source, dest = tmp_path / "shard.arrow", tmp_path / "prepared" / "shard.parquet"
    rows = 291
    table = pa.table({
        "image": [{"path": f"{i}.png", "bytes": f"target-{i}".encode()} for i in range(rows)],
        "reference": [None if i == 138 else f"ref-{i}".encode() for i in range(rows)],
        "caption": [f"caption {i}" for i in range(rows)],
        "width": [64] * rows,
        "height": [48] * rows,
        "tags": [["example"]] * rows,
    }).replace_schema_metadata({b"annotations": b"paired"})
    with source.open("wb") as f, ipc_writer(f, table.schema) as writer:
        writer.write_table(table, max_chunksize=140)

    monkeypatch.setattr(sys, "argv", ["webshart", "repack-parquet", "--source-format", "arrow",
                                      "--source", str(source), "--destination", str(dest),
                                      "--image-columns", "image", "reference"])
    webshart.main()
    assert json.loads(capsys.readouterr().out)["rows"] == rows
    assert pq.read_table(dest).equals(table, check_metadata=True)
    with pq.ParquetFile(dest) as p:
        for i in range(p.num_row_groups):
            group = p.metadata.row_group(i)
            assert group.num_rows <= 128
            payloads = [group.column(j) for j in range(group.num_columns)
                        if group.column(j).path_in_schema in ("image.bytes", "reference")]
            assert len(payloads) == 2
            assert all(col.has_offset_index and col.dictionary_page_offset is None for col in payloads)

    ds = webshart.discover_parquet_dataset(str(dest.parent), caption_column="caption")
    loader = webshart.ParquetDataLoader(ds, image_columns=["reference"])
    indices = [140, 138, 0, rows - 1, 140]
    samples = loader.load_samples([(0, i) for i in indices])
    for i, sample in zip(indices, samples, strict=True):
        assert sample.data == table["image"][i].as_py()["bytes"]
        assert sample.payloads["reference"] == table["reference"][i].as_py()
        assert (sample.metadata["source_row"], sample.metadata["width"], sample.metadata["height"]) == (i, 64, 48)
        assert sample.metadata["captions"] == f"caption {i}"


def test_truncated_ipc_stream_leaves_no_published_shard(tmp_path):
    source, dest = tmp_path / "stream.arrow", tmp_path / "out.parquet"
    table = pa.table({"image": [b"first", b"second"]})
    with source.open("wb") as f, pa.ipc.new_stream(f, table.schema) as writer:
        writer.write_table(table, max_chunksize=1)
    source.write_bytes(source.read_bytes()[:-12])
    with pytest.raises((pa.ArrowInvalid, OSError)):
        repack_parquet(source, dest, source_format="arrow")
    assert not dest.exists()


def test_shared_repacked_cache_reuses_pinned_rows_and_evicts_between_batches(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from functools import partial

    import webshart

    root = tmp_path / "original"
    root.mkdir()
    rows = pa.table({"image": [bytes([n]) * 4096 for n in range(20)]})
    for name in ("a", "b"):
        pq.write_table(rows, root / (name + ".parquet"), compression="none")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=root))
    thread = Thread(target=server.serve_forever)
    thread.start()
    with ExitStack() as cleanup:
        cleanup.callback(thread.join)
        cleanup.callback(server.server_close)
        cleanup.callback(server.shutdown)
        ds = webshart.discover_parquet_dataset(str(root))
        # Model a resolved, immutable Hub URL without needing Hub credentials.
        monkeypatch.setattr(ds._source_repo, "local", False)
        monkeypatch.setattr(ds._source_repo, "location", lambda path: f"http://127.0.0.1:{server.server_port}/{path}")
        ds.enable_shard_cache(tmp_path / "raw", 1)
        ds.enable_repacked_cache(tmp_path / "derived", 1 / 1024**3)
        loader = webshart.ParquetDataLoader(ds)
        first = ds._prefill_shard(0)
        assert loader.load_samples([(0, 12)], metadata_fields=())[0].data == rows["image"][12].as_py()
        assert ds._prefill_shard(0).path == first.path
        path = first.path
        del first
        ds._prefill_shard(1)
        assert not path.exists()
        # The original revision remains readable when a derived entry was evicted.
        assert [s.data for s in loader.load_samples([(1, 4), (0, 12)], metadata_fields=())] == [
            rows["image"][4].as_py(), rows["image"][12].as_py(),
        ]
