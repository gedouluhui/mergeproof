"""Bounded file inspection; never deserialize Python objects."""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from contextlib import contextmanager

import numpy as np

from .manifest import unique_object

CHUNK = 1024 * 1024


class SnapshotError(ValueError):
    pass


def _digest_stream(stream, chunk_bytes=CHUNK, budget=None):
    value = hashlib.sha256()
    while True:
        if budget is not None:
            budget.check_time()
        block = stream.read(chunk_bytes)
        if not block:
            break
        if budget is not None:
            budget.read(len(block))
        value.update(block)
    return value.hexdigest()


def digest(path, chunk_bytes=CHUNK, budget=None):
    with Path(path).open('rb', buffering=0) as stream:
        return _digest_stream(stream, chunk_bytes, budget)


def _identity(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _path_identity(stat):
    # Some Windows filesystems update creation time as a side effect of open.
    # Descriptor before/after still compares every field, including ctime.
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _copy_source(source, target, chunk_bytes, budget):
    """Copy one open source descriptor while hashing source and destination."""
    source_hash, snapshot_hash = hashlib.sha256(), hashlib.sha256()
    source.seek(0)
    while True:
        budget.check_time()
        block = source.read(chunk_bytes)
        if not block:
            break
        budget.read(len(block))
        target.write(block)
        source_hash.update(block)
        snapshot_hash.update(block)
    target.flush()
    os.fsync(target.fileno())
    return source_hash.hexdigest(), snapshot_hash.hexdigest()


def _validate_snapshot(path, identity, expected_digest, chunk_bytes, budget):
    stat = path.stat()
    if _identity(stat) != identity:
        raise SnapshotError('snapshot identity changed')
    if digest(path, chunk_bytes, budget) != expected_digest:
        raise SnapshotError('snapshot bytes changed')


@contextmanager
def snapshot_inputs(paths, chunk_bytes=CHUNK, budget=None):
    """Capture private, stable copies using open descriptors, never mutable paths.

    Source metadata and two independent source digests must agree with the copy.
    A same-size modify-then-restore normally changes ctime; digest disagreement
    catches mutations even when metadata is restored. Privileged hosts can still
    mutate private temporary files, so snapshots are revalidated before use.
    """
    paths = dict(paths)
    with tempfile.TemporaryDirectory(prefix='mergeproof-') as temporary:
        captured = {}
        validated = {}
        for label, path in paths.items():
            if budget is not None:
                budget.check_time()
            source_path = Path(path)
            before = source_path.stat()
            flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
            fd = os.open(source_path, flags)
            with os.fdopen(fd, 'rb', buffering=0) as source:
                opened = os.fstat(source.fileno())
                if _path_identity(before) != _path_identity(opened):
                    raise SnapshotError('input identity changed before snapshot capture')
                destination = Path(temporary) / (label + '-' + source_path.name)
                out_fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(out_fd, 'wb', buffering=0) as target:
                    source_hash, snapshot_hash = _copy_source(source, target, chunk_bytes, budget)
                after = os.fstat(source.fileno())
                path_after = source_path.stat()
                if (_identity(opened) != _identity(after)
                        or _path_identity(before) != _path_identity(path_after)
                        or source_hash != snapshot_hash):
                    raise SnapshotError('input changed during snapshot capture')
                source.seek(0)
                if _digest_stream(source, chunk_bytes, budget) != source_hash:
                    raise SnapshotError('input bytes changed during snapshot capture')
                rehashed = os.fstat(source.fileno())
                if _identity(opened) != _identity(rehashed):
                    raise SnapshotError('input metadata changed during stability rehash')
                identity = _identity(destination.stat())
                _validate_snapshot(destination, identity, snapshot_hash, chunk_bytes, budget)
                captured[label] = destination
                validated[label] = (identity, snapshot_hash)
        yield captured
        for label, path in captured.items():
            if budget is not None:
                budget.check_time()
            identity, expected_digest = validated[label]
            _validate_snapshot(path, identity, expected_digest, chunk_bytes, budget)


def header(path, budget=None):
    with Path(path).open('rb') as stream:
        prefix = stream.read(8)
        if budget is not None:
            budget.read(len(prefix))
        if len(prefix) != 8:
            raise ValueError('truncated safetensors prefix')
        length = struct.unpack('<Q', prefix)[0]
        if length > 16 * CHUNK or length < 2:
            raise ValueError('safetensors header outside limit')
        raw = stream.read(length)
        if budget is not None:
            budget.read(len(raw))
        if len(raw) != length:
            raise ValueError('truncated safetensors header')
        result = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(result, dict) or len(result) > 100001:
        raise ValueError('invalid tensor inventory')
    result.pop('__metadata__', None)
    return result, length + 8


def compare_raw(left, right, left_info, right_info, left_start, right_start, chunk_bytes=CHUNK,
                budget=None):
    """Compare bounded float32 tensor chunks; safe_open validates offsets first."""
    count = left_info['data_offsets'][1] - left_info['data_offsets'][0]
    equal, finite = True, True
    with Path(left).open('rb', buffering=0) as a, Path(right).open('rb', buffering=0) as b:
        a.seek(left_start + left_info['data_offsets'][0])
        b.seek(right_start + right_info['data_offsets'][0])
        while count:
            if budget is not None:
                budget.check_time()
            n = min(chunk_bytes, count)
            x, y = a.read(n), b.read(n)
            if budget is not None:
                budget.read(len(x) + len(y))
            if len(x) != n or len(y) != n:
                raise ValueError('tensor data changed or truncated during inspection')
            equal = equal and x == y
            finite = finite and bool(np.isfinite(np.frombuffer(x, dtype='<f4')).all())
            finite = finite and bool(np.isfinite(np.frombuffer(y, dtype='<f4')).all())
            count -= n
    return equal, finite


def validate_outputs(outputs, inputs=()):
    seen = []
    protected = [Path(p).resolve() for p in inputs]
    for item in outputs:
        if item is None:
            continue
        path = Path(item)
        resolved = path.resolve()
        if resolved in protected or resolved in seen:
            raise ValueError('report destination aliases an input or another report')
        if path.is_symlink():
            raise ValueError('symlink report destinations are not supported')
        for other in list(inputs) + seen:
            if path.exists() and Path(other).exists() and os.path.samefile(path, other):
                raise ValueError('report destination aliases a protected file')
        if not path.parent.is_dir() or (path.exists() and not path.is_file()):
            raise ValueError('report destination must have an existing parent directory')
        seen.append(resolved)


def atomic_write(path, text):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix='.mergeproof-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
