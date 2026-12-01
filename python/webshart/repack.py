"""Write a Parquet shard for sparse image reads and verify it before publication."""

from contextlib import contextmanager
from pathlib import Path
import os
from tempfile import TemporaryDirectory


def repack_parquet(source, destination, image_columns=None, *, source_format="parquet"):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        rewritten = Path(temp) / "shard.parquet"
        count = _write_verified_shard(source, rewritten, image_columns, source_format)
        os.link(rewritten, destination)
    return {"rows": count, "bytes": destination.stat().st_size}


@contextmanager
def _source_batches(source, source_format):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if source_format == "parquet":
        with pq.ParquetFile(source) as reader:
            yield reader.schema_arrow, lambda: reader.iter_batches(batch_size=128), reader.metadata.num_rows
    elif source_format == "arrow":
        with pa.memory_map(os.fspath(source), "r") as mapped:
            is_file = mapped.read_at(6, 0) == b"ARROW1"
            open_ipc = pa.ipc.open_file if is_file else pa.ipc.open_stream
            schema = open_ipc(mapped).schema

            def batches():
                mapped.seek(0)
                reader = open_ipc(mapped)
                records = (reader.get_batch(i) for i in range(reader.num_record_batches)) if is_file else reader
                for batch in records:
                    for offset in range(0, len(batch), 128):
                        yield batch.slice(offset, 128)

            yield schema, batches, None
    else:
        raise ValueError(f"Unsupported input shard format: {source_format}")


def _write_verified_shard(source, rewritten, image_columns, source_format="parquet"):
    import pyarrow as pa
    import pyarrow.parquet as pq

    with _source_batches(source, source_format) as (schema, batches, source_rows):
        def holds_image(field):
            kind = field.type
            if pa.types.is_struct(kind) and kind.get_field_index("bytes") >= 0:
                kind = kind.field("bytes").type
            return pa.types.is_binary(kind) or pa.types.is_large_binary(kind)

        binary = {field.name for field in schema if holds_image(field)}
        images = binary if image_columns is None else set(image_columns)
        if not images or not images.issubset(binary):
            raise ValueError("Select binary image columns or image structs with a binary bytes field")
        dictionaries = [name for name in schema.names if name not in images]
        with pq.ParquetWriter(
            rewritten, schema, use_dictionary=dictionaries, data_page_size=1024**2,
            write_batch_size=1, write_page_index=True, use_compliant_nested_type=False,
        ) as writer:
            for batch in batches():
                writer.write_batch(batch)
        with pq.ParquetFile(rewritten) as result:
            if not result.schema_arrow.equals(schema, check_metadata=True):
                raise ValueError("Repacked shard schema differs from the source")
            count = 0
            for group, batch in enumerate(batches()):
                actual = result.read_row_group(group)
                for expected, column in zip(batch.columns, actual.columns, strict=True):
                    if pa.types.is_floating(expected.type):
                        # Arrow equality treats NaN as unequal. Compare the stored IEEE bits.
                        bits = pa.binary(expected.type.bit_width // 8)
                        equal = expected.view(bits).equals(column.combine_chunks().view(bits))
                    else:
                        equal = column.equals(pa.chunked_array([expected]))
                    if not equal:
                        raise ValueError(f"Repacked shard differs from the source at row {count}")
                count += len(batch)
            if count != result.metadata.num_rows or (source_rows is not None and count != source_rows):
                raise ValueError("Repacked shard row count differs from the source")
    return count
