"""Patch text columns in an IPC stream while preserving all radar/label bytes."""

import hashlib
from pathlib import Path

import pyarrow as pa


FIELDS = ("question", "answer", "correct_option", "options_json", "record_json")


def _batch_message(batch, schema):
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(
        sink, schema, options=pa.ipc.IpcWriteOptions(compression="zstd")
    ) as writer:
        writer.write_batch(batch.replace_schema_metadata(schema.metadata))
    stream = pa.BufferReader(sink.getvalue())
    pa.ipc.read_message(stream)
    return pa.ipc.read_message(stream)


def _buffer_signature(array):
    return [None if buf is None else (buf.address, buf.size) for buf in array.buffers()]


def patch_stream(source, target, replacements, expected_parent_sha256):
    """Copy untouched messages verbatim; round-trip every changed full batch."""
    source = Path(source)
    target = Path(target)
    temporary = target.with_suffix(".partial.arrow")
    parent_hash = hashlib.sha256()
    output_hash = hashlib.sha256()
    seen = set()
    n = modified = copied = rewritten = 0
    with (
        pa.memory_map(str(source), "r") as raw,
        pa.memory_map(str(source), "r") as projected,
    ):
        schema_message = pa.ipc.read_message(raw)
        schema = pa.ipc.read_schema(schema_message)
        assert not any(pa.types.is_dictionary(field.type) for field in schema)
        header_end = raw.tell()
        raw.seek(0)
        header = raw.read_buffer(header_end)
        parent_hash.update(header)
        metadata_reader = pa.ipc.open_stream(
            projected,
            options=pa.ipc.IpcReadOptions(
                included_fields=[schema.get_field_index("sample_id")]
            ),
        )
        with temporary.open("wb") as output:

            def write(buffer):
                output_hash.update(buffer)
                output.write(buffer)

            write(header)
            for projected_batch in metadata_reader:
                start = raw.tell()
                message = pa.ipc.read_message(raw)
                end = raw.tell()
                assert message.type == "record batch"
                raw.seek(start)
                original_bytes = raw.read_buffer(end - start)
                parent_hash.update(original_bytes)
                ids = projected_batch.column("sample_id").to_pylist()
                assert not seen.intersection(ids)
                seen.update(ids)
                n += len(ids)
                affected = [j for j, sid in enumerate(ids) if sid in replacements]
                if not affected:
                    write(original_bytes)
                    copied += 1
                    continue
                batch = pa.ipc.read_record_batch(message, schema)
                new = batch
                assert (
                    batch.num_rows == len(ids)
                    and batch.column("sample_id").to_pylist() == ids
                )
                for field in FIELDS:
                    values = batch.column(field).to_pylist()
                    for j in affected:
                        values[j] = replacements[ids[j]][field]
                    index = schema.get_field_index(field)
                    new = new.set_column(
                        index,
                        schema.field(index),
                        pa.array(values, type=schema.field(index).type),
                    )
                for field in schema.names:
                    if field not in FIELDS:
                        assert _buffer_signature(
                            batch.column(field)
                        ) == _buffer_signature(new.column(field))
                replacement_message = _batch_message(new, schema)
                decoded = pa.ipc.read_record_batch(replacement_message, schema)
                assert decoded.equals(new, check_metadata=True), (
                    "Serialized batch changed values"
                )
                write(replacement_message.serialize())
                modified += len(affected)
                rewritten += 1
            start = raw.tell()
            try:
                last = pa.ipc.read_message(raw)
            except EOFError:
                last = None
            assert last is None
            end = raw.size()
            raw.seek(start)
            tail = raw.read_buffer(end - start)
            parent_hash.update(tail)
            assert bytes(tail) in [b"", b"\xff\xff\xff\xff\0\0\0\0", b"\0\0\0\0"]
            write(b"\xff\xff\xff\xff\0\0\0\0")
    assert parent_hash.hexdigest() == expected_parent_sha256, (
        "Parent Arrow checksum differs"
    )
    assert set(replacements) <= seen and modified == len(replacements)
    temporary.replace(target)
    return {
        "path": str(target),
        "bytes": target.stat().st_size,
        "sha256": output_hash.hexdigest(),
        "parent_sha256": parent_hash.hexdigest(),
        "instructions": n,
        "modified_rows": modified,
        "verbatim_copied_batches": copied,
        "roundtrip_verified_rewritten_batches": rewritten,
        "all_iq_masks_and_nontext_fields_preserved": True,
    }
