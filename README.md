<img width="1530" height="492" alt="image" src="https://github.com/user-attachments/assets/99151a2e-b010-4a7f-be04-9172253c25ab" />

Fast dataloader and conversion utility for webdataset tar shards. Rust core with Python bindings.

Built for streaming large video and image datasets, but handles any byte data.

## Install

```bash
pip install webshart
```

## What is this?

Webshart is a fast reader for webdataset tar files with separate JSON index files. This format enables random access to any file in the dataset without downloading the entire archive.

**The indexed format** provides massive performance benefits:

- **Random access**: Jump to any file instantly
- **Selective downloads**: Only fetch the files you need
- **True parallelism**: Read from multiple shards simultaneously
- **Cloud-optimized**: Works efficiently with HTTP range requests
- **Aspect bucketing**: Optionally include image geometry hints `width`, `height` and `aspect` for the ability to bucket images by shape
- **Logical sample APIs**: Treat `image.ext` + `image.json` pairs as one sample while still allowing raw file access
- **Caption metadata**: Store captions under `captions` as strings, native JSON objects, or mixed lists of both
- **Custom DataLoader**: Includes state dict methods on the DataLoader so that you can resume training deterministically
- **Rate-limit friendly**: Local caching allows high-frequency random seeking without encountering storage provider rate limits
- **Instant start-up** with pre-sorted aspect buckets

**Growing ecosystem**: While not all datasets use this format yet, you can easily create indices for any tar-based dataset (see below).

## Quick Start

```python
import webshart

# Find your dataset
dataset = webshart.discover_dataset(
    source="laion/conceptual-captions-12m-webdataset",
    # we're able to upload metadata separately so that we reduce load on huggingface infra.
    metadata="webshart/conceptual-captions-12m-webdataset-metadata",
)
print(f"Found {dataset.num_shards} shards")

loader = webshart.TarDataLoader(dataset)

# File-oriented access is still available.
files = dataset.list_files_in_shard(0)

# Sample-oriented access skips paired JSON sidecars.
samples = dataset.list_samples_in_shard(0)
entry = loader.load_sample(0, 0)
print(entry.path, entry.captions, entry.json_metadata)
```

### Published image-caption datasets

**Photoroom Midjourney V6 Recap** has 1,235,432 images in 124 Parquet shards.
The companion provides image dimensions and caption-availability flags. Webshart
reads the selected caption and image from the pinned Photoroom revision.
LLaVA is the default. Pass `caption_column="gemini"`, `"qwen3"`, or `"prompt"`
to select another field. For Gemini and Qwen3, check both `<field>_present`
and `<field>_status` when selecting rows. [Photoroom companion and coverage](https://huggingface.co/datasets/webshart/midjourney-v6-recap-metadata)

```python
import webshart

dataset = webshart.discover_parquet_dataset(
    "Photoroom/midjourney-v6-recap",
    metadata="webshart/midjourney-v6-recap-metadata",
)
sample = next(webshart.ParquetDataLoader(dataset).iter_shard(0, stop=1))
caption = sample.captions
image_bytes = sample.data
```

**DALL·E 3 High Quality Captions** has 1,205,232 image entries across 69 TAR
shards. Webshart fetches the image and its paired JSON record by byte range.
Use `long_caption` for the detailed description or `short_caption` for its
summary. The companion lists two entries containing HTML that callers can skip
before decoding. [DALL·E 3 companion and scan results](https://huggingface.co/datasets/webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata)

```python
import webshart

dataset = webshart.discover_dataset(
    "ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions",
    subfolder="data",
    metadata="webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata",
)
sample = webshart.TarDataLoader(dataset).load_sample(0, 0)
caption = sample.captions["long_caption"]
image_bytes = sample.data
```

### Paired datasets

Two datasets can remain independently loadable while also exposing an opt-in
join by logical sample key. This works especially well for preference,
reference, and slider-training data stored in two subfolders of one repository:

```python
paired = webshart.discover_paired_dataset(
    "webshart/suno-various-94k",
    left_subfolder="original",
    right_subfolder="covers",
)

print(paired.num_pairs)
print(paired.get_pair(0))

loader = webshart.PairedTarDataLoader(paired)
sample = loader.load_pair(0)
print(sample.key, sample.left, sample.right)
```

The normal contract is unchanged: calling `discover_dataset(...,
subfolder="original")` or `subfolder="covers"` returns a standalone dataset.
Pair indexing is lazy, preserves left-dataset order, and validates identical key
sets by default. Pass `strict=False` to use only the intersection and inspect
`unmatched_left` / `unmatched_right`.

`max_file_size` is a visibility limit for loader APIs. Files larger than the
configured limit are omitted from iteration, batches, direct sample loading,
and aspect buckets instead of being returned with empty data. Direct
`load_sample()` calls return `None` for an oversized sample. The loader's
`list_samples_in_shard()` returns dictionaries containing `sample_idx` and
`filename`, so filtered listings retain the stable index required by
`load_sample()`.

### Byte-bounded read-ahead

Use `iter_prefetched()` on a `TarDataLoader` or `ParquetDataLoader` to overlap
sequential reads with work on the previous sample. Each iterator starts one
background thread and yields entries in source order.

```python
with loader.iter_prefetched(max_bytes=64 * 1024**2, max_items=128) as entries:
    for entry in entries:
        consume(entry)
```

The queue counts file bytes for tar and all requested binary payloads for
Parquet, including secondary image columns. `max_items` also bounds the number
of queued entries with empty or missing payloads. One oversized entry can pass
through an empty queue on its own. The worker can have a read in flight beyond
the queue, and the readers still use their own transport and decoding buffers.

Tar prefetch starts from a snapshot of the loader's current cursor and leaves
its checkpoint state untouched. Parquet prefetch starts at the first shard by
default. Pass `shard_index`, `start`, and `stop` to stream a physical row range
within one shard. The context manager closes the iterator on early exit and
waits for any in-flight read. Create the iterator in the process that consumes it.

Pass `shuffle_seed=42` to either loader's `iter_prefetched()` to build a shuffled
shard order in Rust. The worker follows that order and reads each shard
sequentially. The same seed and dataset shard order reproduce the permutation in
the same Webshart version. Set `start_shard_position` to resume at a shard
boundary in that permutation.

## Planning disk use

Use a capture descriptor, a cached capture SQLite catalogue, or a published list of
shards with sizes and row counts. Planning reads metadata only. A remote capture
requires downloading its files manifest. An open `ParquetDataset` also exposes
`dataset.disk_inventory()`.

```python
from webshart import DiskInventory

inventory = DiskInventory.from_capture_manifest("s3://my-bucket", "dataset.json")
for full in (False, True):
    plan = inventory.plan_disk_use(
        batch_size=8, ranks=4, buckets=16, full_index=full,
        # Example consumer-specific serialization costs in bytes per row.
        transform_bytes_per_row=192,
        membership_bytes_per_row=440 if full else 0,
    )
    print(plan.window_shards, plan.parallel_downloads, plan.peak_bytes)
```

The low-disk plan aims for one microbatch per bucket and budgets two windows
of shards and transforms. The full plan retains transforms for every row and
budgets four windows of payloads. Both use the largest shard for each slot
and reserve room for simultaneous downloads. Supply `window_shards` to keep
a fixed sampler width and `remote=False` for local payloads. Bucket imbalance
and filtering may require more shards. These are estimates per cache directory.
Apply limits to the reader and transform cache separately. The planner does
not change existing caches or sampler state.

## Native transform cache

`TransformCache` stores caller-computed transform values in local SQLite files
partitioned by shard. Supply a recipe fingerprint that covers the transform
settings and value format, and identify each shard by its pinned source object
and revision. Values are opaque bytes keyed by physical row number.

```python
from webshart import TransformCache

cache = TransformCache("cache/transforms", "recipe-fingerprint")
shard = "capture/shard-00003.parquet@source-version"
try:
    cache.enqueue(shard, [(7, b"packed-transform"), (11, b"another-transform")])
    cache.flush()
    assert cache.read_batch([(shard, 11), (shard, 8), (shard, 11)]) == [
        b"another-transform", None, b"another-transform",
    ]
finally:
    cache.close()
```

`enqueue` hands a shard batch to the Rust writer. It applies backpressure when
the queue is full and rejects batches above `max_batch_bytes`. A batch commits
in one SQLite transaction. Reads preserve order and duplicates and report
missing rows as `None`. Repeated writes keep the first committed value, so a
recipe must compute deterministic values. `flush` and `close` wait for accepted
writes and report writer errors. Open a separate handle in each process.

Set `max_disk_bytes` to a positive byte limit to enable automatic eviction.
The limit applies to the shard databases and SQLite journals for all recipes
and revisions in the cache directory. When the option is omitted, existing
cache entries are retained indefinitely.

```python
cache = TransformCache("cache/transforms", "recipe-fingerprint", max_disk_bytes=10 * 1024**3)
```

The cache checks its disk usage on open, periodically after writes, and when
`flush()` or `close()` waits for writes. It removes oversized databases first,
then evicts the least recently used idle databases until the cache fits. Reads
of evicted entries return `None`, so callers can recompute those values.
Active readers and transactions can temporarily keep the cache over budget.
All processes sharing an eviction-enabled directory must use the same limit
and an eviction-aware version of Webshart on storage that supports file locks.

## Native Hugging Face Xet Downloads

Hugging Face files stored in Xet are read directly by webshart's Rust transport.
Neither `hf_xet` nor `huggingface_hub` is needed for dataset reads. Non-Xet files
and other HTTP servers continue to use ordinary HTTP downloads and byte ranges.

The transport supports full-shard caching, individual sample/sidecar reads, and
batched range reads. It reconstructs files using concurrent 16 MiB windows,
decodes uncompressed, LZ4, and byte-grouped LZ4 chunks, and handles CAS v2
multi-range responses and the documented v1 compatibility path. Buffers and
request concurrency are bounded rather than proportional to the entire shard.
Full-shard downloads validate the size and Hub-provided SHA-256 before entering
the cache; partial reads validate ranges, chunk sizes, and reconstruction lengths.
Transient requests are retried, expired credentials/transfer URLs are refreshed,
and native Xet errors are reported rather than silently bypassing verification.

```python
dataset = webshart.discover_dataset("webshart/pseudo-camera-10k-structured", subfolder="data")
dataset.enable_shard_cache("cache/shards", cache_limit_gb=25, parallel_downloads=4)
loader = webshart.TarDataLoader(dataset)
loader.prepare_shards_ahead(4)
sample = loader.load_sample(0, 0)
```

`parallel_downloads` limits concurrent whole shards in each cache; prefetch must
be scheduled explicitly. Xet independently permits up to eight simultaneous
chunk transfers per process, including multiple transfers within one shard.
Set `WEBSHART_XET_CONCURRENCY=1..64` before the first read to change that limit.
`load_sample()` releases the Python GIL during I/O. Without a shard cache, only
the requested sample ranges are reconstructed, not the entire archive.

### Shard retrieval statistics

Call `dataset.get_shard_retrieval_stats()` on a TAR or Parquet dataset with a
source shard cache. It returns a snapshot without scanning disk or making a
request. It returns `None` when there is no source shard cache.

The snapshot includes hits, misses, failed fills, bytes and time spent filling
the cache, and evictions. It separates normal reads and prefill from requests
explicitly marked `carry_over` by an aspect-bucket scheduler. A miss can fall
back to a range read, so it does not necessarily count as a whole-shard
download. The recent list contains up to 16 distinct filled shards. Each entry
shows its leaf name, last reason and duration, and full-session download counts
by reason. Timings are summed across overlapping fills, not elapsed wall time.

Separate readers have separate counters by default. An auxiliary reader can
call `other_dataset.share_shard_retrieval_stats(dataset)` after enabling its
own cache and before issuing requests, so it contributes to the same session
without changing its download concurrency or leases.

For large Hub shards, set `WEBSHART_XET_SHARD_SDK=1` to download whole files
with the Hugging Face Rust Xet SDK. It manages its own chunk transfer concurrency.
Webshart still controls shard prefetch, validates size and available SHA-256, and
uses its native range reader for individual samples.

Set `WEBSHART_DISABLE_XET=1` to explicitly use the ordinary HTTP path instead.
`HF_ENDPOINT` selects the Hub origin recognized by the Xet transport for custom
resolve URLs; it does not change repository discovery's Hub endpoint.

Implemented from the public [download protocol](https://huggingface.co/docs/xet/download-protocol),
[authentication specification](https://huggingface.co/docs/xet/auth), and
[xorb format](https://huggingface.co/docs/xet/xorb). Run the opt-in live test with
`cargo test --lib xet::tests::live_public_hub_shard -- --ignored --nocapture`;
it downloads a 287 MiB public shard, verifies its SHA-256, and compares partial
reads with independent HTTP ranges.
`WEBSHART_TEST_LIVE_XET=1 .venv/bin/python -m pytest -q tests/test_xet_live.py`
also exercises the Python SDK, cache, batched reads, and ordinary HTTP opt-out
with both Hugging Face Python libraries blocked from import.

## Common Patterns

For real-world, working examples:

- [Use as a DataLoader](/examples/dataloader.py)
- [Retrieve data subset/range](/examples/retrieve_range.py)
- [Get dataset statistics without downloading](/examples/dataset_stats.py)
- [List aspect buckets](/examples/aspect_bucketing.py)
- [Write captions into metadata](/examples/write_captions_to_metadata.py)

## Creating Indices for / Converting Existing Datasets

Any tar-based webdataset can benefit from indexing! Webshart includes tools to generate indices:

A command-line tool that auto-discovers tars to process:

```bash
% webshart extract-metadata \
    --source laion/conceptual-captions-12m-webdataset \
    --destination laion_output/ \
    --checkpoint-dir ./laion_output/checkpoints \
    --max-workers 2 \
    --include-image-geometry
```

Or, if you prefer/require direct-integration to an existing Python application, [use the API](/examples/metadata_extractor.py)

### Uploading Indices to HuggingFace

Once you've generated indices, share them with the community:

```bash
# Upload all JSON files to your dataset
huggingface-cli upload --repo-type=dataset \
    username/dataset-name \
    ./indices/ \
    --include "*.json" \
    --path-in-repo "indices/"
```

Or if you want to contribute to an existing dataset you don't own:

1. Create a community dataset with indices: `username/original-dataset-indices`
2. Upload the JSON files there
3. Open a discussion on the original dataset suggesting they add the indices

### Creating New Indexed Datasets

If you're creating a new dataset, generate indices during creation:

```json
{
  "files": {
    "image_0001.webp": {"offset": 512, "length": 102400},
    "image_0002.webp": {"offset": 102912, "length": 98304},
    ...
  }
}
```

The JSON index should have the same name as the tar file (e.g., `shard_0000.tar` → `shard_0000.json`).

### Caption layouts and sidecars

Webshart recognizes both JSON metadata sidecars and plain-text caption sidecars:

```text
sample_0001.webp
sample_0001.json
sample_0002.webp
sample_0002.txt
```

Paired `.json` and `.txt` members are excluded from logical sample indexes. You
can inspect the layout from shard metadata without downloading tar members:

```python
layout = dataset.probe_caption_layout(max_shards=16)
print(layout["layout"])  # embedded, json_sidecar, txt_sidecar, mixed, or none
```

When metadata is extracted or loaded, sidecars are attached to their paired sample entries:

```json
{
  "files": {
    "sample_0001.webp": {
      "offset": 512,
      "length": 102400,
      "width": 1024,
      "height": 1024,
      "aspect": 1.0,
      "json_path": "sample_0001.json",
      "json_offset": 103424,
      "json_length": 128,
      "captions": "a product photo on a white background",
      "json_metadata": {
        "caption": "a product photo on a white background"
      }
    },
    "sample_0001.json": {
      "offset": 103424,
      "length": 128
    }
  }
}
```

Use file-oriented APIs when you want every archive member, including sidecars:

```python
dataset.list_files_in_shard(0)

reader = dataset.open_shard(0)
raw_file_bytes = reader.read_file(0)
```

Use sample-oriented APIs when you want training samples:

```python
dataset.list_samples_in_shard(0)
dataset.get_shard_sample_count(0)

reader = dataset.open_shard(0)
image_bytes = reader.read_sample(0)
json_bytes = reader.read_sample_json(0)

entry = loader.load_sample(0, 0)
print(entry.path)
print(entry.captions)
print(entry.json_data)

# Direct caption lookup also handles paired .txt sidecars.
caption = loader.load_caption(0, 0)
```

Captions are canonicalized to the plural `captions` metadata key. The value may be
a string, a native JSON object, a list containing either, or absent. Nested
objects, arrays, numbers, and booleans inside caption objects retain their JSON
types. `entry.captions` returns the complete value; `entry.caption` and
`loader.load_caption()` return the first string or object.

The optimizer and caption coalescer recognize JSON objects and mixed caption
lists in `.txt` sidecars. Plain text remains a string. JSON sidecars support
native values under their caption fields and standalone caption objects.

```python
webshart.write_captions_to_metadata(
    "shard_0000.json",
    {"sample_0001.webp": {"description": "a café", "elements": [{"bbox": [1, 2, 30, 40]}]}},
)
```

```python
webshart.write_captions_to_metadata(
    "shard_0000.json",
    {
        "sample_0001.webp": "a short caption",
        "sample_0002": ["caption one", "caption two"],
    },
)
```

The writer updates existing webshart metadata JSON in place, removes old singular `caption` keys from updated samples, and leaves paired `.json` sidecar entries untouched.

### Renaming metadata fields

Permanently rename a field across a dataset's JSON indexes:

```python
dataset = webshart.discover_dataset("/path/to/dataset")
updated = dataset.field_rename("captions", "v1_captions")

loader = webshart.TarDataLoader(dataset)
entry = loader.load_sample(0, 0)
print(entry.metadata["v1_captions"])
```

`field_rename(old_name, new_name, *, overwrite=False, destination=None)` returns
the number of file entries renamed. It moves top-level keys within each index's
`files` entries, preserving values, custom fields, and dict/list index layouts.
It processes one shard's metadata at a time without reading or rewriting tar
payloads. Nested `json_metadata` and sidecar contents are left intact.

Missing fields are skipped; renaming a field to itself returns zero. Existing
destination fields raise `ValueError` unless `overwrite=True`. Structural index
fields such as offsets, lengths, and paths cannot be renamed. All indexes are
validated before replacements begin, and each file replacement is atomic;
an I/O failure during replacement can still leave earlier shards updated.

Local indexes are rewritten in place and their loaded/disk metadata caches are
invalidated. Recreate existing loaders after renaming. Custom names are available
through `entry.metadata` and `loader.get_metadata()`; `entry.captions` continues
to represent the canonical caption field and may still read unchanged sidecars.

For remote indexes, pass `destination="./renamed-metadata"` to write a local
export, then upload those JSON files separately. This also works for local
datasets when an export is preferred. The dataset uses the exported indexes
afterward, and tar files stay at their original locations.

### Sharing a metadata cache

One cache root can serve multiple indexes for the same TAR dataset. Each
combination of source, subfolder, metadata location and catalogue digest gets
its own directory. The first read rebuilds older unscoped caches. If an index
changes in place at the same location, clear its cached metadata before reuse.
TAR downloads can still be shared.

### Coalescing caption metadata

To avoid repeated `.txt` range reads, fold all sidecar captions into standard
webshart metadata files. If metadata caching is enabled, omitting the destination
persists the enriched indexes in webshart's cache:

```python
dataset.enable_metadata_cache("cache/metadata", init_shard_count=0)
loader = webshart.TarDataLoader(dataset, load_file_data=False)
loader.coalesce_caption_metadata()

# Or create a portable export tree for copying or upload.
loader.coalesce_caption_metadata("caption-metadata")
webshart.upload_caption_metadata(
    "caption-metadata",
    "organization/dataset-metadata",
    hf_token="hf_...",
)
```

The CLI provides the same operation. `--shard-cache-dir` lets coalescing reuse
full cached shards instead of issuing one range read per sidecar:

```bash
webshart optimize-captions \
  --source organization/dataset \
  --metadata organization/dataset-metadata \
  --destination caption-metadata \
  --shard-cache-dir cache/shards \
  --push-to-hub organization/dataset-metadata
```

`optimize-captions` expects existing `.tar` shards and webshart indexes. To
fully repackage a repository of loose media plus `.txt`/`.json` sidecars, or a
legacy SimpleTuner layout containing unindexed `.tar` archives whose member
filenames are captions, use the rolling `optimize-dataset` command instead:

```bash
webshart optimize-dataset \
  --source stablellama/Qwen-Image-2512_samples \
  --push-to-hub stablellama/Qwen-Image-2512_samples \
  --output-prefix webshart \
  --max-shard-size-gb 1
```

The target is always a Hugging Face **dataset** repository. It may be the same
repository as the source because generated files live under `--output-prefix`.
The input layout is detected automatically. Loose sidecars are coalesced into
metadata. Legacy tar members are repacked into bounded shards and their
filename stems become captions, matching SimpleTuner's filename strategy
(underscores become spaces). Remote legacy inputs use aligned HTTP ranges from
the saved member offset and retain only the current output shard locally.

After each shard is indexed, its sidecar captions are embedded in the JSON
index and the tar, index, and `.webshart-optimize-state.json` are uploaded in a
single commit. The state records relative positions and conversion settings,
never local absolute paths. For legacy tars this includes the source archive
index and tar-block member offset, so a rerun resumes within an archive after
the last committed output shard. Use `--max-shards N` to bound each worker
invocation.

For a local-only conversion, replace `--push-to-hub` with a local destination:

```bash
webshart optimize-dataset \
  --source /datasets/loose-pairs \
  --destination /datasets/indexed \
  --max-shards 10
```

Plain-text sidecars are omitted from the tar after their captions are embedded.
JSON sidecars are likewise coalesced: recognized caption fields become the
canonical `captions` value and the complete object is retained as
`json_metadata` in the index.

Hub reads accept `hf_token=` and also honor `HF_TOKEN`. This includes gated
datasets and separately hosted metadata. Local discovery recursively pairs tar
and JSON indexes, preserving their relative subdirectories.

### Pinning indexed TAR datasets

With `webshart[hub]` installed, create a catalogue once from the payload and
index repositories. Generation resolves both revisions to commit hashes, reads
each JSON index, and checks its recorded TAR size against the Hub file listing.

```python
from webshart import discover_dataset, write_tar_catalogue

write_tar_catalogue(
    "catalogue.json",
    "org/images",
    metadata="org/image-indexes",
    subfolder="train",
)
ds = discover_dataset("org/images", metadata="catalogue.json")
print(ds.physical_row_count)
```

The count includes physical samples before training filters. Opening a catalogue
loads shard counts immediately and fetches individual indexes as needed. To
share it, upload the JSON file to a Hub dataset and pass
`hf://datasets/org/catalogues@<full-commit-hash>/catalogue.json` as `metadata`.
Caches and loader checkpoints distinguish catalogues with different shard
revisions. Export metadata changes to a separate directory when using a pinned
catalogue.

### Scanning whitespace in indexed TAR images

Install `webshart[scan]`. The scanner accepts local directories and Hugging Face
datasets, including separate structured-caption indexes. This command scans the
first shard into a local directory.

```bash
webshart whitespace-crop \
  --source laion/conceptual-captions-12m-webdataset \
  --metadata webshart/cc12m-structured-captions \
  --destination cc12m-whitespace --workers 4 --range 0,1
```

Each readable image gets `white_fraction` and `black_fraction` between 0 and
1, measured over the entire original image. White requires **all three** RGB
channels to be at least 242. Black requires all three to be at most 13.
Use `--white-threshold` and `--black-threshold` to adjust those cutoffs.
For example, `row["white_fraction"] >= 0.98` selects images that are at
least 98% near-white, including white-background product photos.

`whitespace_crop`, when present, is a Pillow-style pixel rectangle
`[left, top, right, bottom]` with exclusive right and bottom coordinates.
Apply it **after EXIF orientation**. Only contiguous near-white strips on the
outside can be removed. By default the detector keeps a margin of 4% of the
shorter edge (at least two pixels), caps removal at 15% per side, and requires
at least one side to lose 2% of its dimension. Use `--tight` for the bounding
rectangle of *all* nonwhite pixels. A solid white image has `white_fraction: 1`
and no crop. Black borders contribute to `black_fraction`. Transparent pixels
are composited on white. Animated images use the first frame. JPEG XL requires
a Pillow JPEG XL decoder such as `pillow-jxl-plugin`.

The scanner pins Hub inputs to revisions, stages one TAR at a time, and bounds
in-flight images by `--workers`. Use `--cache-dir` to retain Hub downloads
between runs. Output indexes preserve captions, annotations, and original
geometry. Consumers applying a crop must also transform spatial annotations.
Unreadable or oversized images are logged and counted with no measurements.
Each completed index is replaced atomically. Use a half-open `--range START,END`
to scan or repeat specific shards. Add `--push-to-hub REPO_ID` to upload the
selected indexes to an existing dataset repository after the scan succeeds.

### Aspect Bucketing Samples

`list_shard_aspect_buckets()` is file-oriented and buckets any indexed file that has `width` and `height`.

For training pipelines, prefer `list_shard_sample_aspect_buckets()`:

```python
loader = webshart.TarDataLoader(dataset)
buckets = loader.list_shard_sample_aspect_buckets(
    [0],
    key="geometry-tuple",
    target_pixel_area=1024**2,
)[0]["buckets"]

for bucket_key, entries in buckets.items():
    for item in entries:
        virtual_id = f"webshart://0/{item['sample_idx']}/{item['filename']}"
        image = loader.load_sample(0, item["sample_idx"])
```

This uses logical samples from `metadata.sample_range()` / `get_sample_by_index()` and excludes paired JSON sidecars before bucketing. Each bucket entry includes `sample_idx`, so callers can build stable IDs and load images directly with `loader.load_sample(shard_idx, sample_idx)`.

## Parquet Payloads With Custom Metadata

To exclude Parquet rows while building aspect batches, pass a reusable metadata filter.
This example requires a numeric watermark probability at or below 0.3. Omit the score
limit on datasets without that measurement.

```python
rule = webshart.ParquetRowFilter(
    max_p_watermark=0.3,
    caption_exclude_substrings=["watermark", "stock photo"],
)
batches = webshart.BucketDataLoader(dataset, batch_size=16, row_filter=rule)
```

The same `row_filter` argument is available on `iter_samples_in_shard`,
`list_samples_in_shard`, and `list_shard_sample_aspect_buckets`. With a field
projection, only the extra metadata fields needed by the filter are read.
Caption matching uses case-insensitive literal substrings in the effective
caption column, including string values inside lists and objects. Missing captions
contain no matching text. A configured score limit excludes missing, invalid,
and out-of-range scores. Physical row IDs remain valid for direct reads.
Changing the filter changes the bucket iterator’s checkpoint layout.

For direct Parquet row access use `ParquetDataLoader`. For aspect batches use
`BucketDataLoader` with a discovered TAR or Parquet dataset:

```python
dataset = webshart.discover_dataset(
    "InternVL-U/ScaleEdit-12M",
    format="parquet",
    metadata="webshart/ScaleEdit-12M-metadata",
)
loader = webshart.ParquetDataLoader(
    dataset, image_columns=["source_image", "edited_image"]
)
metadata = loader.get_metadata(0, 0)
sample = loader.load_sample(0, 0)
edited_bytes = sample.data
source_bytes = sample.payloads["source_image"]
instruction = sample.captions
```

Local directories work too. Without separate metadata, specify the source column
names with `image_column`, `caption_column`, `width_column`, and `height_column`.
`discover_parquet_dataset(...)` is equivalent to discovery with `format="parquet"`.
Hub discovery requires `webshart[hub]`; payload decoding is native Rust and does
not require PyArrow, `datasets`, or `hf_xet`. Hub payload ranges reuse webshart's
native Xet transport, with HTTP Range for non-Xet files.

For physical rows carried across aspect buckets, use
`loader.load_samples(requests, cache_payload=False)`. Each request is a
`(shard_index, row_index)` pair. The loader uses resident shards and reads
missing payloads by range, without fetching whole cold shards. Results preserve
request order and duplicates. `parallel_reads` bounds combined shard and
row-group concurrency.

Hub repository lookups and JSON metadata reads during Parquet discovery retry
transient connection failures and HTTP 408, 429, 500, 502, 503, and 504. There
are up to six attempts with jittered exponential backoff. A server-requested
wait longer than 30 seconds returns the error to the caller.

If your data loader reads pinned index files directly with the Hub SDK, use
the same policy around each read:

```python
from huggingface_hub import hf_hub_download
from webshart import retry_hub_read

index_path = retry_hub_read(
    hf_hub_download, repo_id, filename, repo_type="dataset", revision=commit_sha
)
```

For parallel transfers using multiple authorized Hub seats, keep a
`webshart.HubTokenPool(tokens, start_index=rank)` alive alongside the dataset
and pass `hf_token=pool.handle` to discovery. The handle identifies the pool
in the current process. Native TAR and Parquet reads take turns selecting a
seat at the Hub origin. Xet keeps that seat for the transfer and uses its
short-lived grant for CAS requests. Create a new pool in each spawned process.
The optional `endpoint` argument sets the trusted Hub origin.

### Counting Parquet image rows

`len(dataset)` counts physical rows. Call
`dataset.count_rows(exclude_null_images=True)` when you need to count rows
with embedded image bytes. Pass `shard_index` to limit either count to one
shard. A zero-length byte string is present, and the count leaves physical row
indices unchanged.

The image count uses footer statistics where available. For row groups without
null statistics, the reader scans the selected image column in bounded batches.
The count applies to embedded bytes, including the `bytes` field in an image
struct.

### Batched JPEG XL decoding

Pass `decode_jxl=True` to decode JPEG XL during a batched Parquet read.

```python
from webshart import DecodedJxlImage, JxlDecodeError

for sample in loader.load_samples([(0, 12), (0, 3)], decode_jxl=True):
    decoded = sample.decoded_jxl
    if isinstance(decoded, DecodedJxlImage):
        print(sample.path, decoded.mode, decoded.width, decoded.height)
    elif isinstance(decoded, JxlDecodeError):
        print(sample.path, decoded.message)
```

Rust decodes embedded images before constructing Python samples and releases
the cache read lock before decoding. `parallel_reads` bounds the number of
concurrent decodes, and `jxl_max_pixels` bounds image size. URL images are decoded
during fetch when `fetch_external_urls=True`.

`decoded_jxl` is `None` for other formats and missing payloads. The batch retains
its row order, duplicates, and encoded data. Decoded images expose the first
display frame as a read-only `pixels` memoryview of interleaved 8-bit values,
plus the `icc_profile` and optional `exif` metadata. Source builds use CMake and
libclang for the native codecs. NASM enables the bundled JPEG decoder’s SIMD
path on x86.

### Projected metadata reads

Read selected physical rows and columns without materializing every row's
metadata in the shard:

```python
rows = dataset.read_metadata_rows(0, [12, 3, 12], fields=["width", "height"])
samples = loader.load_samples([(0, 12), (0, 3), (0, 12)], metadata_fields=[])
for entry in loader.iter_samples_in_shard(0, metadata_fields=["width", "height"], batch_size=256):
    print(entry["sample_idx"], entry["width"], entry["height"])
```

Requested order and duplicates are preserved. Every metadata result includes
`source_path` and `source_row`; `fields=[]` returns only that identity.
`captions`, `width`, and `height` resolve configured column aliases and custom
overrides. Payload columns are excluded. `metadata_fields=[]` on `load_samples`
loads image payloads without captions or other optional metadata. Omitting
`fields` or `metadata_fields` returns all non-payload metadata.

For Parquet companions with `metadata_sha256`, the reader keeps a verified local
snapshot while the index is open. It scans row identity and validates coverage
once, then decodes the requested columns and rows from the snapshot. Bucket
scans can read geometry and caption-presence flags while training batches fetch
the corresponding caption text later.

Projected sample listings still read capture status fields and omit failed
captures. Aspect buckets accept `metadata_fields` too and add the dimensions
needed for bucketing. `list_samples_in_shard` materializes the resulting list;
`iter_samples_in_shard` bounds each projected read by `batch_size`.

Capture manifests and custom metadata overlays use temporary SQLite indexes.
Discovery streams and verifies the capture JSONL manifest without retaining a
Python dictionary per shard or sending a HEAD request per object. For capture
manifests, `dataset.physical_row_count` and `len(dataset)` return the published
physical row count without opening payloads; this includes failed fetches.
`physical_row_count` is `None` for other discovery modes.

Custom overlays are fully validated when their index is built, including sparse
row identity, duplicate rows, replacement coverage, and optional checksums.
Only requested source columns are decoded by the native reader. Index and reader
counts follow `metadata_cache_size`; large selected dictionaries can still cost
substantial memory, and JSON companions retain their 16 MiB limit.
Cached payload readers also follow the shard cache's byte budget, while allowing
one oversized shard to be opened.

For a persisted dataset view, save `dataset.source_revision_for_shard(index)`
alongside each shard's accepted rows, then call
`dataset.bind_source_revisions(lookup)` on the reopened dataset. `lookup(index)`
returns the saved revision or `None` for an unpinned shard. New reader opens reject
changed content: local files use SHA-256, Hub files use the pinned commit, and S3
objects use ETags. Unhashed custom overlays are included in the revision. Binding
a lookup clears existing reader and metadata caches.

`dataset.io_stats()` reports logical S3 HEAD, range, download, and listing
operations, plus transferred range/download bytes; SDK retries are internal.
It returns an empty dictionary for other transports. These counters include
manifest I/O. Per-shard `sha256` fields in a capture manifest are compared with
S3's `sha256` object metadata when that metadata is present; range reads retain
their ETag checks.

### Prepare Parquet image pages for sparse training reads

Use `webshart repack-parquet` from the `scan` extra to rewrite a local shard.
Select the columns containing embedded image bytes. Flat binary columns and Hugging Face image structs with a binary `bytes` field are supported.

```bash
webshart repack-parquet --source original/part.parquet --destination prepared/part.parquet --image-columns source_image edited_image
```

The writer targets 1 MiB data pages and disables dictionaries for the selected
image columns. A large individual image can exceed that target. Each row group
contains up to 128 rows. Before publishing the new file, the command reopens
it and checks the schema, row order and values against the source. Use a fresh
destination for each shard. A repacked file has a new physical size and digest.

For local Arrow IPC files and IPC streams, convert each source shard once with the same command.

```bash
webshart repack-parquet --source-format arrow --source original/part.arrow --destination prepared/part.parquet --image-columns image reference
```

Each converted shard preserves its physical row order, paired image columns, captions, and geometry columns. Point SimpleTuner’s Webshart dataset at the `prepared` directory and set `webshart.format` to `parquet`. Map the target and conditioning datasets to their respective image columns in `webshart.columns.image`. In the same `webshart.columns` mapping, set `captions`, `width`, and `height` to the original metadata field names. If geometry comes from a separate index, publish it as a Webshart metadata overlay keyed by the converted shard path and original physical `source_row`. Build the manifest against the new Parquet files.

For repeated access to a Hub dataset, call the following after enabling its
source shard cache. Install the `scan` extra for PyArrow.

```python
dataset.enable_repacked_cache("cache/repacked", cache_limit_gb=256)
```

Single-shard batches and sequential prefill build verified copies on demand.
Multi-shard batches use resident copies or read from the original source.
The cache key includes the pinned Hub URL and selected columns. Both views of
a paired dataset can share the directory. By default all flat binary columns
use the small-page layout. Pass `image_columns` to restrict it. Use a separate
directory from the source cache. Allow additional disk space for a shard being
written and for read leases held by other processes during eviction.

### Captured images on S3

Native S3 access and batched row-group reads require webshart 0.8.0 or later.

S3-compatible Parquet sources use native Rust AWS signing, connection pooling,
ETag-pinned range reads, and streamed shard downloads. No Python S3 transfer
library is required. Supply an endpoint without the bucket name:

```python
dataset = webshart.discover_parquet_dataset(
    "s3://training-images",
    manifest="combined/dataset.json",
    s3_options={"endpoint_url": "https://storage.example", "max_connections": 32},
)
dataset.enable_shard_cache("cache/parquet", cache_limit_gb=25, parallel_downloads=4)
loader = webshart.ParquetDataLoader(dataset)
samples = loader.load_samples([(0, 12), (0, 3), (0, 12)], parallel_reads=4)
```

Omit `manifest` to list Parquet objects below the source prefix. A capture
descriptor has `format: "parquet-image-capture"`, `version: 1` or `2`, and a
`files_manifest` pointing to source-relative JSONL entries containing `key`,
`size_bytes`, and `num_rows`. An optional `manifest_sha256` verifies the JSONL
contents. Discovery uses manifest sizes instead of sending one HEAD per part.
Object size and row counts are checked when a part is opened.

Credentials can come from AWS environment variables, web identity, or container
and instance roles. Explicit `aws_access_key_id`, `aws_secret_access_key`,
`aws_session_token`, and `region_name` are also accepted in `s3_options`.
`allow_http=True` is available for local S3 test servers. Shared AWS profile files
are not read by this transport.

Without a shard cache, only selected Parquet ranges are fetched. The shard cache
streams whole objects to disk and reuses webshart's download locks and eviction.
Cache entries are scoped by endpoint, bucket, object key, and ETag. A cached
shard is locked while it is being read, so another process can evict it while a
reader is idle. A dataset reuses the size and ETag it verified on first open.
Reopening an evicted reader uses conditional S3 reads and downloads with that
ETag. Reopen the dataset to verify the latest object revision.

Metadata preparation coalesces selected column chunks into a bounded 64 MiB
cache and leaves image columns unread. Whole-shard downloads begin on payload
access for single-shard batches and scans. When `load_samples` spans shards,
it reads resident shards locally. Sparse requests for flat binary image columns
fetch Parquet ranges on a cache miss and skip intervening data pages. Other
projections and requests for every row of a shard still populate the cache.
Transfer size depends on the page layout and any required dictionary pages.
For aspect-homogeneous batches, pass either a discovered TAR dataset or a
discovered Parquet dataset to the same loader:

```python
with webshart.BucketDataLoader(dataset, batch_size=8, shard_batch_size=4,
                               shuffle_seed=42, sampling_strategy="random_within_buckets") as loader:
    for batch in loader.iter_batches():
        train(batch)
        checkpoint = loader.state_dict()
```

The seed determines the physical shard order. Lazy iteration holds one shard
group plus unfinished aspect batches. A bucket can fill from later groups.
At epoch end each remaining aspect emits its own partial batch. The
`fully_random` strategy builds all bucket locations up front. To resume,
construct a loader with the same dataset and options and call
`load_state_dict(checkpoint)`. Samples retain their format-specific payload
types. Metadata-only iteration skips payload reads.

When lazy bucket iteration reads remote payloads, it plans whole-shard reads
from the physical shard IDs of the current and next batch. A carried sample can
therefore keep its shard leased across a change of group or a shuffle. After
loading a batch, the loader releases leases that the next batch no longer needs.
Looking ahead reads metadata without advancing the saved sample cursor.
`prefetch_max_bytes` on `BucketDataLoader` limits the indexed shard bytes
reserved for this iterator. Set it to zero to turn off payload read-ahead.

Custom batch samplers can give either a TAR or a Parquet dataset their own
physical shard order. For example, for a current batch using shards 10 and 12
and a following batch using shards 12 and 4, retain shard 12 across the update.

```python
cursor = dataset.batch_prefill(max_bytes=2 * 1024**3)
if cursor is not None:
    with cursor:
        cursor.update([10, 12, 12, 4])
        cursor.wait([10, 12])
        samples = loader.load_samples(current_refs)  # Parquet example
        cursor.update([12, 4])
```

Each update replaces the plan. Duplicate IDs share a lease. Shards that fit
are scheduled in next-use order up to the download parallelism. An in-flight
download keeps its byte reservation until completion, even if its shard has
left the plan. `wait(ids)` waits for the admitted subset and raises its download
errors. Foreground reads still handle shards outside the plan. Local and
uncached datasets return `None`. When multiple ranks share a directory, each
can plan its own batches. The native cache coordinates downloads and eviction
across processes. Divide the desired prefetch budget among those cursors using
`max_bytes` or `prefetch_max_bytes`. Active reads can temporarily exceed the
on-disk eviction target.

Sequential consumers can call `cursor = dataset.sequential_prefill(active_shards=4)`
after enabling the remote disk cache. At each window, call `cursor.advance(first_position)`
with the start position in the read order. Pass the same `shuffle_seed` to
`sequential_prefill()` and `iter_prefetched()` to use the same order. The
cursor's `ready_range` reports positions, and `cursor.shard_at(position)`
returns the corresponding physical shard ID.

By default, sequential prefill stages the active window and up to **one future
window**. Each window spans `active_shards` positions in the chosen order.
For example, with `active_shards=1`, advancing to position 7 can stage positions
7 and 8. Set `lookahead_windows=0` to stage only the active window, or
`lookahead_windows=None` to restore byte-budget-only read-ahead.

`max_bytes` bounds read-ahead within this horizon. The active window can exceed
`max_bytes` if it fits the disk cache. With no explicit byte limit the disk
cache capacity applies. Consumers that schedule their own transfers can use
`cursor.prefetch_positions(first)` to obtain the eligible positions, then map
them to physical shards with `cursor.shard_at(position)` and apply their byte
budget.

For consumers that read windows of consecutive shards, use
`dataset.sequential_prefill(shuffle_seed=42, group_size=4, prefix_groups=2)`.
This keeps the first two groups (eight shards) in physical order, shuffles the
remaining complete groups, and leaves a partial final group at the end. Read
each shard using `cursor.shard_at(position)`. On resume, use the same seed,
group size and prefix count, then advance to the saved shard position.

One worker per shared cache downloads upcoming shards up to the configured byte
limit, reserves in-flight bytes, and releases consumed read leases as the cursor
advances. Close the cursor at epoch end. A local or uncached dataset returns
`None`. Network I/O and Parquet decoding release the GIL. Batch requests share
each selected row group, use bounded native concurrency, and preserve input order
and duplicates.

`loader.get_metadata(shard)` returns logical sample metadata;
`loader.list_samples_in_shard(shard)` and
`loader.list_shard_sample_aspect_buckets([shard])` omit failed capture rows.
Physical row indices stay unchanged. `dataset.fingerprint` identifies the source
configuration and catalog snapshot for downstream metadata caches. Captured bytes are read directly, without
recompression or fetching the original URL. Applications decode the returned
bytes; JPEG XL requires a decoder such as `pillow-jxl-plugin`.

### Online images from URL columns

URL-only Parquet datasets such as
[Recap-DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B)
can use the same metadata overlays without storing a second copy of the images:

```python
dataset = webshart.discover_parquet_dataset(
    "UCSC-VLAA/Recap-DataComp-1B",
    subfolder="data/train_data",
    image_url_column="url",
    caption_column="re_caption",
)
loader = webshart.ParquetDataLoader(
    dataset,
    fetch_external_urls=True,
    url_options=webshart.URLImageOptions(timeout=10, retries=1, max_bytes=16 * 1024**2),
    on_url_error="return",
)
sample = loader.load_sample(0, 0)
if sample.error is None and sample.data is not None:
    image_bytes, caption = sample.data, sample.captions
```

Discovery and `get_metadata()` never fetch external images. Without
`fetch_external_urls=True`, URL samples have `data=None`. With it enabled,
Rust fetches HTTP(S) bytes on demand using a reusable connection pool, bounded
response sizes, a timeout covering each request and its body, and retries for
transient failures. Hub credentials are never passed to image hosts. Image
bytes are neither persisted nor uploaded; repeated loads fetch the URL again.
The loader returns raw bytes and does not decode or validate image contents.

Failures raise `URLImageError` by default. `on_url_error="return"` yields
`data=None` and an `error` string instead, preserving the physical row identity
and iteration order. A missing URL is an `invalid_url` failure. `payloads` retains
the original URL, and original captions and hash columns remain in metadata.
An existing `sha256` is not assumed to hash the currently served image bytes.

URL-source metadata reads use a bounded native Parquet cache to avoid repeated
small network reads. `url_metadata_cache_bytes` defaults to 128 MiB per cached
source shard; larger files use the existing page reader. Set it to zero to
disable this cache. This caches source Parquet bytes, never fetched image bytes.
The geometry scanner projects only the URL column and does not fill this cache.

### Scanning image dimensions and availability

Install `webshart[scan]` to build metadata overlays. The Rust scanner fetches
images concurrently, reads dimensions from their headers, computes downloaded
byte hashes, and by default discards image bytes. Python writes checkpointed Parquet
metadata. Header inspection is not a full pixel decode or image-quality check.

Start with a bounded pilot and pin the source revision for repeatable resumes:

```bash
webshart scan-url-metadata \
  --source UCSC-VLAA/Recap-DataComp-1B \
  --revision 457c44d98651bcfdfb3cc8695f5e60a0d2705e78 \
  --subfolder data/train_data \
  --url-column url --caption-column re_caption \
  --destination ./recap-metadata \
  --workers 128 --batch-size 1000 \
  --timeout 10 --retries 1 --max-bytes 16777216 \
  --max-samples 1000
```

`--workers` bounds simultaneous native requests, not Python threads. Peak image
buffer memory scales with concurrency times `--max-bytes`; metadata batches are
bounded by `--batch-size`. Checkpoints are separate per source shard. Re-running
with the same source and fetch options resumes after committed batches;
`--max-samples` limits **new** attempts in each invocation. Worker count and batch
size may change. An interrupted batch is retried. Previously recorded failures
are retained; use a fresh destination to reassess them. Do not run two writers
against the same destination. For distributed scans, use disjoint
`--start-shard`/`--stop-shard` ranges and separate output directories.

Add `--capture-images` to also write image-bearing Parquet shards under `data/`.
Each row contains `image: {bytes, path}`, `captions`, `url`, physical
`source_shard` and `source_row`, and the scan metadata. Failed probes retain
null images and their failure status. Filter `url_status == "ok"` for training.
Rust stages successful downloads while Python writes bounded Arrow row groups;
images are fetched only once per successful batch.

Optional `--recompress-images` (SDK: `recompress_images=True`) losslessly
recompresses captured JPEGs to JPEG XL. Install the reference `cjxl` and `djxl`
tools on `PATH`; missing tools fail the scan before downloading a batch. Rust
invokes the codecs without a shell, limits each codec to one thread, reconstructs
the JPEG, and compares the reconstructed file byte for byte with the download.
Only smaller, verified results replace originals. Other formats, codec failures,
and conversions that do not save space retain the original bytes. This is JPEG
bitstream recompression, not lossy pixel re-encoding.

`--recompress-workers` (SDK: `recompress_workers`, default 2) separately bounds
encoding concurrency per scan invocation. Codec calls have a 60-second timeout
each. Rust performs staging, hashing, verification, and cleanup with the Python
GIL released. The codec implementation is supplied by the external libjxl tools.
Captured rows include `stored_format` (`jxl` or `original`), `stored_bytes`,
`stored_sha256`, and `recompression_status`; the existing `download_*` fields
always describe the original response. Failed downloads have null storage fields.
JXL bytes require a compatible training decoder or JPEG reconstruction with
`djxl`; webshart returns the stored bytes unchanged. Enabling recompression
requires a fresh scan destination so a resume cannot silently mix policies.

To upload each completed shard and discard its local image copy, add:

```bash
--capture-images --upload-repo owner/dataset --no-local-images
```

The destination repository must already exist. Uploads use `huggingface_hub`
authentication and endpoint configuration; `--upload-endpoint` overrides only
the upload endpoint. `--upload-repo-type model` supports repositories exposed
through the model API. The SDK equivalents are `capture_images=True`,
`upload_repo="owner/dataset"`, `keep_local_images=False`, and optional
`upload_endpoint`, `upload_token`, and `upload_repo_type` arguments to
`scan_url_metadata`. Explicit upload credentials do not change source reads.

This mode needs temporary disk space for one download batch and its Parquet
shard per process (bounded by batch size times the maximum image size, plus
encoding overhead). It retains local metadata and checkpoints. Images are
removed only after a successful Hub commit and a durable local checkpoint.
A failed upload retains the completed batch for retry without refetching.
Resuming trusts recorded Hub commit receipts; keep the uploaded files intact.
The destination `data/` files are self-contained image/caption Parquet shards;
the metadata overlay still refers to the original URL source. Local captured
shards can be loaded with `discover_parquet_dataset("./recap-metadata/data")`.
For a remote captured repository, use `subfolder="data"` and optionally
`endpoint` and `repo_type="model"` in `discover_parquet_dataset`.
Use a fresh scan destination when enabling capture on an existing metadata-only
scan: discarded image bytes must be downloaded again. Use separate upload
repositories for different sources or revisions, and disjoint shard ranges
for concurrent writers to one repository.

For a separate uploader, give each producer a distinct child scan directory and
matching staging directory, then add `--defer-uploads --no-local-images` with
`--upload-repo`. For example, metadata in `./scans/000000` can stage bytes in
`./buffer/000000` using `--staging-directory`. Downloads, native recompression,
and image Parquet writing continue without waiting for Hub uploads.
`--min-staging-free-bytes` pauses producers when the staging filesystem is low
on free space. Keep staging directories exclusive to their corresponding scans.

A separate process can periodically run:

```bash
webshart upload-capture-queue \
  --destination ./scans --staging-directory ./buffer \
  --upload-repo owner/dataset --min-bytes 1099511627776
```

The uploader consumes **completed child scans** once at least 1 TiB is pending.
It retains individual Parquet files and uploads groups of at most 64 files per
commit, with four transfer threads by default. Only one uploader may operate on
a queue. The SDK equivalent is `upload_capture_queue`; its byte threshold,
commit size, and transfer concurrency are configurable. Run with `--flush` after
all producers finish to upload the final remainder. If resuming an interrupted
batch, repeat until the returned `pending_bytes` is zero. Capture completion alone
is not proof of upload completion.

Active batch state and commit receipts remain with the scan metadata. A small
receipt marker is committed alongside each remote file group, allowing retries
to recognize a successful commit even if its acknowledgment was lost. Staged
files are removed after the receipt and checkpoints are saved. Preserve both
metadata and staging across restarts; missing pending image files cause an error
rather than silently skipping rows. Deferred mode is part of scan identity;
existing immediate-upload scans require an explicit checkpoint migration or a
fresh destination before changing modes.

For independent workers claiming source shards dynamically, use the
[object-store shard queue](docs/shard-queue.md). Conditional writes give each
attempt a separate output prefix and prevent a replaced owner from publishing
its result. Keep renewing claims until their outputs and manifest are uploaded;
the shard queue coordinates ownership separately from the upload queue.

The resulting `webshart-parquet.json` and `metadata/` files can be used locally
or hosted together in a metadata-only Hub repository. Keep `scan-state.json`,
`checkpoints/`, and `parts/` locally for resuming. Each completed invocation
publishes an overlay covering the rows attempted so far, including partial
shards; unscanned rows retain their original metadata.

```python
dataset = webshart.discover_parquet_dataset(
    "UCSC-VLAA/Recap-DataComp-1B",
    metadata="./recap-metadata",
)
loader = webshart.ParquetDataLoader(dataset, fetch_external_urls=True)
metadata = loader.get_metadata(0, 0)
if metadata.get("url_status") == "ok":
    image = loader.load_sample(0, 0)
```

Overlay rows include `width`, `height`, `url_status`, `url_http_status`,
`download_bytes`, and `download_sha256`. `scan-summary.json` separates successful
geometry reads, HTTP status codes, timeouts, network errors, size limits and
invalid images. These are observations from one scan: access denial, temporary
failures, and unsupported formats are not proof of permanent link rot. A prefix
pilot is not a representative estimate of availability across the whole dataset.
Image URLs can change even when the Parquet source revision is pinned, and a
successful scan does not guarantee a later training request will succeed.

### Metadata manifest format

Pass a local metadata directory or Hub dataset repository containing
`webshart-parquet.json`. The source files stay unchanged. For example:

```json
{
  "format": "webshart-parquet",
  "version": 1,
  "source": {"repo_id": "owner/source", "revision": "<40-character commit SHA>"},
  "columns": {"image": "image", "captions": "instruction", "width": "width", "height": "height"},
  "metadata_mode": "overlay",
  "shards": [{
    "path": "data/part-000.parquet",
    "num_rows": 2,
    "metadata_path": "custom/part-000.json"
  }]
}
```

For URL sources, set `"image_url": "url"` in `columns` instead of `"image"`.
This declares the payload column but does not enable network loading; the loader
still requires `fetch_external_urls=True`. Overlays cannot replace payload URLs.

The JSON metadata file is a list of row objects:

```json
[
  {"source_row": 1, "captions": [{"scene": "sunset"}, "warm lighting"], "rating": 5},
  {"source_row": 0, "captions": {"scene": "forest", "lighting": "soft"}}
]
```

If every selected shard declares `num_rows`, `dataset.physical_row_count` returns their sum without opening the source shards. With a pinned Hub source and checksummed companion shards, source revision lookup also avoids opening source shards. In replacement mode the first projected read validates the source schema and row count. Subsequent reads can use the cached companion index alone.

Alternatively, `metadata_path` can name a Parquet file with a `source_row`
integer column and arbitrary custom columns. Row order and source IDs do not
matter: the join uses the **source shard path plus zero-based physical row**.
Optional `source_path` values must match the manifest. Duplicates, invalid row
positions, unsafe paths, mismatched file sizes/row counts, and incorrect optional
`metadata_sha256` checksums fail explicitly. `size`, when present, is the source
Parquet file size in bytes. Remote manifests must pin their source commit;
`metadata_revision` can additionally pin the metadata repository commit.

`overlay` merges custom values over source non-binary columns and permits sparse
overrides. Custom `captions`, `width`, and `height` override configured aliases.
`replace` reads metadata only from the companion file and requires every row to
be present. It avoids reading upstream metadata columns. Payload columns cannot
be overridden. Metadata is cached per shard with a bounded LRU (default: one
shard; adjust `metadata_cache_size`). Recreate the dataset after changing files.
Custom companion rows are indexed on temporary disk and read back by physical
row. Overlay indexes are retained up to `metadata_cache_size`; eviction closes
the least recently used index.

Parquet structs, lists, and maps retain their native Python representations.
For mixed strings/objects that Parquet cannot represent in one homogeneous
column, store JSON text and declare `"json_columns": ["captions"]` in the
manifest (or discovery options). Only explicitly declared columns are parsed;
ordinary caption strings are not guessed or stringified. Decimal values remain
`decimal.Decimal`; date/time values use their Parquet integer units.

### Streaming and access costs

`loader.iter_shard(shard_index, start=0, stop=None)` streams selected image
columns page by page, reusing dictionaries. `load_sample(shard_index, row_index)`
skips preceding row groups but scans earlier rows within the selected group.
Unlike indexed tar, compressed Parquet does **not** provide constant-cost
per-image byte offsets. Prefer sequential iteration for large row groups.
Memory scales with selected columns' decoded pages/dictionaries, not an entire
shard; oversized dictionaries can still require hundreds of MiB. The
`max_page_bytes` discovery option limits individual compressed page/footer reads
(default 512 MiB), not total or decompressed memory.

Binary image columns and Hugging Face `{bytes, path}` image structs are supported.
Missing bytes produce `sample.data is None`; original structs remain in
`sample.payloads`. External URLs/path-only images are **never fetched
automatically**. Keep URL/hash metadata and apply your own retrieval policy.
The loader does not rewrite or download whole source shards, and does not expose
tar-only byte-offset, bucket, shard-cache, or field-rewrite APIs.

## Why is indexed tar fast?

**Problem**: Standard tar files require sequential reading. To get file #10,000, you must read through files #1-9,999 first.

**Solution**: The indexed format stores byte offsets and sample metadata in a separate JSON file, enabling:

- HTTP range requests for any file
- True random access over network
- Parallel reads from multiple shards
- Large scale, aspect-bucketed datasets
- No wasted bandwidth

The Rust implementation provides:

- Real parallelism (no Python GIL)
- Zero-copy operations where possible
- Efficient HTTP connection pooling
- Optimized tokio async runtime
- Optional local caching for metadata and shards
- Fast aspect bucketing for image data

## Datasets Using This Format

I discovered after creating this library that [cheesechaser](https://github.com/deepghs/cheesechaser) is the origin of the indexed tar format, which webshart has formalised and extended to include aspect bucketing support.

- `NebulaeWis/e621-2024-webp-4Mpixel`
- `picollect/danbooru2` (subfolder: `images`)
- [`webshart/OpenVid-1M-webshart-indices`](https://huggingface.co/datasets/webshart/OpenVid-1M-webshart-indices) (indices for [`Dev-Jahn/OpenVid-1M-wds`](https://huggingface.co/datasets/Dev-Jahn/OpenVid-1M-wds))
- Many picollect image datasets
- Your dataset could be next! See "Creating Indices" above

## Requirements

- Python 3.12+
- Linux/macOS/Windows

## Roadmap

- image decoding is currently not handled by this library, but it will be added with zero-copy.
- more informative API for caching and other Rust implementation details
- multi-gpu/multi-node friendly dataloader

## Projects using webshart

- [CaptionFlow](https://github.com/bghira/CaptionFlow) uses this library to solve memory use and seek performance issues typical to webdatasets

## License

MIT
