import io
import json
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import webshart


@pytest.fixture
def datasets(tmp_path):
    tar, parquet = tmp_path / "tar", tmp_path / "parquet"
    tar.mkdir()
    parquet.mkdir()
    for shard in range(7):
        rows = []
        sizes = {}
        stem = f"{shard:03d}"
        with tarfile.open(tar / f"{stem}.tar", "w") as archive:
            for i, width in enumerate((16, 16, 32)):
                data = f"{shard}-{i}".encode()
                rows.append(dict(image=data, width=width, height=16, captions="sample"))
                name = f"{i}.jpg"
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
                sizes[name] = width
        with tarfile.open(tar / f"{stem}.tar") as archive:
            entries = {
                e.name: dict(
                    width=sizes[e.name],
                    height=16,
                    aspect=sizes[e.name] / 16,
                    offset=e.offset_data,
                    length=e.size,
                )
                for e in archive
            }
        (tar / f"{stem}.json").write_text(
            json.dumps(dict(filesize=(tar / f"{stem}.tar").stat().st_size, files=entries))
        )
        pq.write_table(pa.Table.from_pylist(rows), parquet / f"{stem}.parquet")
    return webshart.discover_dataset(str(tar)), webshart.discover_dataset(
        str(parquet), format="parquet"
    )


@pytest.mark.parametrize("strategy", ["sequential", "random_within_buckets", "fully_random"])
@pytest.mark.parametrize("lazy", [False, True])
def test_bucket_formats_share_order_and_carry(datasets, strategy, lazy):
    def read(dataset, seed):
        loader = webshart.BucketDataLoader(
            dataset,
            batch_size=4,
            lazy_load=lazy,
            shard_batch_size=1,
            sampling_strategy=strategy,
            shuffle_seed=seed,
        )

        def consume():
            result = []
            for batch in loader.iter_batches():
                assert len({(s.width, s.height) for s in batch}) == 1
                result.append([bytes(s.data) for s in batch])
            return result

        batches = consume()
        loader.reset()
        assert consume() == batches
        loader.reset()
        for i, batch in enumerate(batches):
            assert [bytes(s.data) for s in loader.next_batch()] == batch
            state = json.loads(json.dumps(loader.state_dict()))
            loader.load_state_dict(state)
        assert loader.next_batch() is None
        return batches

    expected = read(datasets[0], 17)
    assert sorted(len(b) for b in expected) == [2, 3, 4, 4, 4, 4]
    assert len(set(x for b in expected for x in b)) == 21
    assert read(datasets[1], 17) == expected
    assert read(datasets[0], 18) != expected


@pytest.mark.parametrize("dataset_index", [0, 1], ids=["tar", "parquet"])
def test_prefill_tracks_physical_batch_shards_across_groups_and_resume(datasets, monkeypatch, dataset_index):
    ds = datasets[dataset_index]
    plans = []

    class Cursor:
        def update(self, shards):
            self.plan = list(dict.fromkeys(shards))
            plans.append(self.plan)

        def wait(self, shards):
            assert dataset_index == 1, "indexed TAR reads must not wait for a whole shard"
            assert set(shards) <= set(self.plan)

        def close(self):
            pass

    monkeypatch.setattr(type(ds), "batch_prefill", lambda self, max_bytes: Cursor())
    opts = dict(batch_size=4, shard_batch_size=1, shuffle_seed=23)
    with webshart.BucketDataLoader(ds, prefetch_max_bytes=0, **opts) as baseline:
        expected, checkpoints = [], []
        for batch in baseline.iter_batches():
            expected.append([bytes(x.data) for x in batch])
            checkpoints.append(json.loads(json.dumps(baseline.state_dict())))

    def shards(batch):
        return [int(row.split(b"-")[0]) for row in batch]

    for start in (0, 1, len(expected) - 1):
        with webshart.BucketDataLoader(ds, **opts) as loader:
            if start:
                loader.load_state_dict(checkpoints[start - 1])
            for i in range(start, len(expected)):
                assert [bytes(x.data) for x in loader.next_batch()] == expected[i]
                current = shards(expected[i])
                following = shards(expected[i + 1]) if i + 1 < len(expected) else []
                positions = {shard: slot for slot, shard in enumerate(loader.order)}

                def planned(shards):
                    newest = max(loader.group_start or 0, max((positions[s] for s in shards), default=0))
                    return [s for s in shards if positions[s] == newest]

                current, following = planned(current), planned(following)
                assert plans[-2] == list(dict.fromkeys(current + following))
                assert plans[-1] == list(dict.fromkeys(following))
                assert json.loads(json.dumps(loader.state_dict())) == checkpoints[i]
            assert loader.next_batch() is None

    with webshart.BucketDataLoader(ds, **opts) as loader, webshart.BucketDataLoader(
        ds, prefetch_max_bytes=0, **opts
    ) as baseline:
        for size in (4, 1, 3, 2):
            loader.batch_size = baseline.batch_size = size
            assert [s.data for s in loader.next_batch()] == [s.data for s in baseline.next_batch()]
            assert next(loader).data == next(baseline).data
            assert loader.state_dict() == baseline.state_dict()


def test_tar_batch_can_finish_during_archive_download(datasets, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from webshart.parquet_prefill import BatchShardPrefill

    started, release = Event(), Event()

    def acquire(shard):
        started.set()
        assert release.wait(10)
        return object()

    ds = datasets[0]
    with BatchShardPrefill(7, 100, 1, lambda _: 10, acquire) as prefill:
        monkeypatch.setattr(type(ds), "batch_prefill", lambda self, max_bytes: prefill)
        with webshart.BucketDataLoader(ds, batch_size=2, shard_batch_size=1) as loader, ThreadPoolExecutor(1) as pool:
            batch = pool.submit(loader.next_batch)
            try:
                assert started.wait(5)
                assert [bytes(sample.data) for sample in batch.result(timeout=5)] == [b"0-0", b"0-1"]
            finally:
                release.set()


def test_batch_prefill_reserves_inflight_bytes_and_releases_retired_leases():
    from threading import Event
    from weakref import WeakValueDictionary
    from webshart.parquet_prefill import BatchShardPrefill

    started, finish = Event(), Event()
    acquired = []
    live = WeakValueDictionary()

    class Lease:
        pass

    def acquire(shard):
        if shard == 0:
            started.set()
            assert finish.wait(5)
        acquired.append(shard)
        lease = Lease()
        live[shard] = lease
        return lease

    with BatchShardPrefill(4, 100, 2, [20, 10, 20, 31].__getitem__, acquire, 30) as cursor:
        cursor.update([0, 3])
        assert started.wait(5)
        try:
            cursor.update([1, 2, 3])
            cursor.wait([1])
            assert acquired == [1] and set(live) == {1}
        finally:
            finish.set()
        cursor.wait([1, 2, 3])
        assert set(live) == {1, 2}
        cursor.update([2, 2])
        assert set(live) == {2}
    assert not live


def test_batch_prefill_errors_follow_requested_shards():
    from webshart.parquet_prefill import BatchShardPrefill

    def acquire(shard):
        if shard == 1:
            raise OSError("failed test shard")
        return object()

    with BatchShardPrefill(4, 40, 2, lambda _: 10, acquire) as cursor:
        cursor.update([0, 1])
        cursor.wait([0])
        with pytest.raises(OSError, match="failed test shard"):
            cursor.wait([1])
        cursor.update([0, 2])
        cursor.wait([0, 2])
        with pytest.raises(IndexError):
            cursor.update([4])
    with pytest.raises(RuntimeError, match="closed"):
        cursor.wait([0])
