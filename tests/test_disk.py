import json
import tempfile
import unittest
from pathlib import Path

from webshart import DiskInventory, ParquetDataset


class DiskPlanningTest(unittest.TestCase):
    def setUp(self):
        self.inventory = DiskInventory.from_shards(
            {"path": f"{i}.tar", "size": 300 + i, "num_rows": 128, "index_bytes": 7}
            for i in range(20)
        )

    def test_batch_and_rank_count_scale_active_and_upcoming_windows(self):
        plan = self.inventory.plan_disk_use(8, buckets=8)
        self.assertEqual(plan.window_shards, 1)
        self.assertEqual(plan.index_bytes, 140)
        self.assertEqual(plan.peak_bytes, 140 + 4 * 319)
        wider = self.inventory.plan_disk_use(32, buckets=8, ranks=2)
        self.assertEqual(wider.window_shards, 4)
        self.assertEqual(wider.shard_cache_bytes, 8 * 319)
        fixed = self.inventory.plan_disk_use(32, buckets=8, ranks=2, window_shards=1)
        self.assertEqual(fixed, plan)

    def test_full_index_and_transform_eviction(self):
        settings = dict(
            batch_size=4,
            full_index=True,
            remote=False,
            transform_bytes_per_row=192,
            membership_bytes_per_row=128,
        )
        full = self.inventory.plan_disk_use(**settings)
        self.assertEqual(full.peak_bytes, 140 + 2560 * 320 + 8192 * 20)
        capped = self.inventory.plan_disk_use(**settings, transform_limit_bytes=50000)
        self.assertEqual(capped.peak_bytes, 140 + 2560 * 128 + 50000)

    def test_capture_catalogue_reads_no_payload_and_excludes_other_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dataset.json").write_text(
                json.dumps(
                    dict(
                        format="parquet-image-capture",
                        version=1,
                        files_manifest="files.jsonl",
                    )
                )
            )
            (root / "files.jsonl").write_text(
                "".join(
                    json.dumps(
                        dict(
                            key=f"{folder}/data.parquet", num_rows=count, size_bytes=100
                        )
                    )
                    + "\n"
                    for folder, count in (("train", 120), ("test", 30))
                )
            )
            summary = DiskInventory.from_capture_manifest(
                root, "dataset.json", subfolder="train"
            )
            self.assertEqual(summary.rows, 120)
            for folder in ("train", "test"):
                (root / folder).mkdir()
                (root / folder / "data.parquet").write_bytes(b"x" * 100)
            dataset = ParquetDataset(
                str(root),
                manifest="dataset.json",
                subfolder="train",
                catalogue_cache_dir=root,
            )
            inventory = dataset.disk_inventory()
            self.assertEqual(inventory.rows, 120)
            self.assertEqual(inventory.shards, 1)
            self.assertGreater(inventory.catalogue_bytes, 0)
            self.assertEqual(
                inventory,
                DiskInventory.from_capture_catalogue(next(root.glob("*.sqlite3"))),
            )

    def test_unknown_or_invalid_inputs(self):
        with self.assertRaises(ValueError):
            DiskInventory.from_shards([])
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                self.inventory.plan_disk_use(invalid)
