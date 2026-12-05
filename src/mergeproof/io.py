"""Descriptor-backed bounded input capture and safetensors inspection."""
import hashlib
import json
import math  # noqa: F401  (patched by dotted path in tests/test_safetensors_reader.py)
import os
import shutil
import stat
import struct
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .budget import BudgetExceeded
from .manifest import unique_object

CHUNK = 1024 * 1024
MAX_HEADER = 16 * CHUNK
MAX_RANK = 64
MAX_DIMENSION = 2 ** 31 - 1
MAX_ELEMENTS = 2 ** 31 - 1
DTYPES = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2,
          'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}


class SnapshotError(ValueError):
    pass


def _identity(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _path_identity(stat):
    # Some Windows filesystems update creation time as a side effect of open.
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _source_identity(stat):
    return (stat.st_dev, stat.st_ino)


def _check_time(budget):
    if budget is not None:
        budget.check_time()


def _charge(budget, amount):
    if budget is not None:
        budget.read(amount)


def _pread(fd, offset, length, budget):
    """Bounded positional read; every returned byte is charged exactly once."""
    _check_time(budget)
    if budget is not None:
        length = budget.read_allowance(length)
    if hasattr(os, 'pread'):
        block = os.pread(fd, length, offset)
    else:
        position = os.lseek(fd, offset, os.SEEK_SET)
        if position != offset:
            raise SnapshotError('snapshot seek failed')
        block = os.read(fd, length)
    _charge(budget, len(block))
    return block


def _read_exact(fd, offset, length, budget):
    blocks = []
    remaining = length
    while remaining:
        block = _pread(fd, offset, remaining, budget)
        if not block:
            raise SnapshotError('snapshot data truncated')
        blocks.append(block)
        offset += len(block)
        remaining -= len(block)
    return b''.join(blocks)


def _digest_fd(fd, size, chunk_bytes=CHUNK, budget=None):
    value = hashlib.sha256()
    offset = 0
    while offset < size:
        _check_time(budget)
        block = _pread(fd, offset, min(chunk_bytes, size - offset), budget)
        if not block:
            raise SnapshotError('snapshot data truncated')
        value.update(block)
        offset += len(block)
    return value.hexdigest()


def _digest_stream(stream, chunk_bytes=CHUNK, budget=None):
    value = hashlib.sha256()
    while True:
        _check_time(budget)
        request = chunk_bytes if budget is None else budget.read_allowance(chunk_bytes)
        block = stream.read(request)
        if not block:
            break
        _charge(budget, len(block))
        value.update(block)
    return value.hexdigest()


@dataclass
class CapturedInput:
    fd: int
    path: Path
    name: str
    identity: tuple
    sha256: str
    size: int


def read_at(captured, offset, length, budget=None):
    return _read_exact(captured.fd, offset, length, budget)


def digest(path, chunk_bytes=CHUNK, budget=None):
    if isinstance(path, CapturedInput):
        if _identity(os.fstat(path.fd)) != path.identity:
            raise SnapshotError('snapshot identity changed')
        result = _digest_fd(path.fd, path.size, chunk_bytes, budget)
        if result != path.sha256:
            raise SnapshotError('snapshot bytes changed')
        return result
    with Path(path).open('rb', buffering=0) as stream:
        return _digest_stream(stream, chunk_bytes, budget)


def _copy_source(source, target, chunk_bytes, budget, max_bytes=None):
    """Copy one open source descriptor while hashing source and destination."""
    source_hash, snapshot_hash = hashlib.sha256(), hashlib.sha256()
    source.seek(0)
    copied = 0
    while True:
        _check_time(budget)
        if max_bytes is not None and copied >= max_bytes:
            break
        request = chunk_bytes if budget is None else budget.read_allowance(chunk_bytes)
        if max_bytes is not None:
            request = min(request, max_bytes - copied)
        block = source.read(request)
        if not block:
            break
        copied += len(block)
        _charge(budget, len(block))
        target.write(block)
        source_hash.update(block)
        snapshot_hash.update(block)
    target.flush()
    os.fsync(target.fileno())
    return source_hash.hexdigest(), snapshot_hash.hexdigest()


def _close_best_effort(fds):
    first_error = None
    for fd in fds:
        try:
            os.close(fd)
        except OSError as exc:
            if first_error is None:
                first_error = exc
    return first_error


@contextmanager
def snapshot_inputs(paths, chunk_bytes=CHUNK, budget=None, preflight=None):
    """Capture each physical source once and retain private snapshot descriptors.

    Aliases are grouped by device/inode. Parsing, tensor reads and final hashes
    never reopen snapshot paths. Cleanup cannot replace an in-flight exception.
    """
    paths = dict(paths)
    preflight = dict(preflight or {})
    temporary = tempfile.TemporaryDirectory(prefix='mergeproof-')
    captured: dict[str, CapturedInput] = {}
    descriptors = []
    active = set()
    failure = None
    try:
        groups: dict[tuple[int, int], list[tuple[str, Path, os.stat_result, int]]] = {}
        for label, path in paths.items():
            _check_time(budget)
            if label not in preflight:
                raise SnapshotError('missing input preflight identity')
            identity, size = preflight[label]
            groups.setdefault(_source_identity(identity), []).append((label, Path(path), identity, size))
        actual_total = 0
        for group in groups.values():
            _check_time(budget)
            label, source_path, identity, expected_size = group[0]
            before = source_path.stat()
            if (_path_identity(before) != _path_identity(identity) or before.st_size != expected_size
                    or not stat.S_ISREG(before.st_mode)):
                raise SnapshotError('input identity changed before snapshot capture')
            for _, alias_path, alias_identity, alias_size in group[1:]:
                current = alias_path.stat()
                if (_path_identity(current) != _path_identity(alias_identity)
                        or current.st_size != alias_size or not stat.S_ISREG(current.st_mode)):
                    raise SnapshotError('input alias identity changed before snapshot capture')
            flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
            source_fd = os.open(source_path, flags)
            active.add(source_fd)
            with os.fdopen(source_fd, 'rb', buffering=0) as source:
                active.discard(source_fd)
                opened = os.fstat(source.fileno())
                if (_path_identity(before) != _path_identity(opened)
                        or not stat.S_ISREG(opened.st_mode)
                        or any(_path_identity(opened) != _path_identity(item[2])
                               or opened.st_size != item[3] for item in group)):
                    raise SnapshotError('input identity changed before snapshot capture')
                actual_total += opened.st_size
                if actual_total > budget.limits['max_total_bytes']:
                    raise BudgetExceeded('max_total_bytes exhausted')
                destination = Path(temporary.name) / (str(len(captured)) + '-' + source_path.name)
                out_fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                active.add(out_fd)
                with os.fdopen(out_fd, 'wb', buffering=0) as target:
                    active.discard(out_fd)
                    source_hash, snapshot_hash = _copy_source(source, target, chunk_bytes, budget,
                                                               max_bytes=opened.st_size)
                after = os.fstat(source.fileno())
                path_after = source_path.stat()
                if (_identity(opened) != _identity(after)
                        or _path_identity(before) != _path_identity(path_after)
                        or source_hash != snapshot_hash):
                    raise SnapshotError('input changed during snapshot capture')
                for _, alias_path, alias_identity, alias_size in group[1:]:
                    alias_after = alias_path.stat()
                    if (_path_identity(alias_after) != _path_identity(alias_identity)
                            or alias_after.st_size != alias_size or not stat.S_ISREG(alias_after.st_mode)):
                        raise SnapshotError('input alias changed during snapshot capture')
                source.seek(0)
                if _digest_stream(source, chunk_bytes, budget) != source_hash:
                    raise SnapshotError('input bytes changed during snapshot capture')
                if _identity(opened) != _identity(os.fstat(source.fileno())):
                    raise SnapshotError('input metadata changed during stability rehash')
            snapshot_fd = os.open(destination, os.O_RDONLY | getattr(os, 'O_BINARY', 0))
            active.add(snapshot_fd)
            descriptors.append(snapshot_fd)
            snapshot_stat = os.fstat(snapshot_fd)
            item = CapturedInput(snapshot_fd, destination, source_path.name,
                                 _identity(snapshot_stat), snapshot_hash, snapshot_stat.st_size)
            if snapshot_stat.st_size != opened.st_size or digest(item, chunk_bytes, budget) != snapshot_hash:
                raise SnapshotError('snapshot capture validation failed')
            for alias, _, _, _ in group:
                captured[alias] = item
        yield captured
        for item in {id(item): item for item in captured.values()}.values():
            if _identity(os.fstat(item.fd)) != item.identity:
                raise SnapshotError('snapshot identity changed')
            if _digest_fd(item.fd, item.size, chunk_bytes, budget) != item.sha256:
                raise SnapshotError('snapshot bytes changed')
    except BaseException as exc:
        failure = exc
        raise
    finally:
        close_error = _close_best_effort(descriptors)
        active.difference_update(descriptors)
        # Stray descriptors are closed best-effort: their close error must not
        # mask a snapshot failure, so the result is deliberately discarded.
        _stray_error = _close_best_effort(list(active))
        try:
            temporary.cleanup()
        except BaseException as exc:
            if close_error is None:
                close_error = exc
        if failure is None:
            if close_error is not None:
                raise close_error
            _check_time(budget)


def _metadata_inventory(raw):
    try:
        result = json.loads(raw, object_pairs_hook=unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('invalid safetensors header') from exc
    if not isinstance(result, dict) or len(result) > 100001:
        raise ValueError('invalid tensor inventory')
    metadata = result.pop('__metadata__', None)
    if metadata is not None and (not isinstance(metadata, dict)
                                 or any(not isinstance(k, str) or not isinstance(v, str)
                                        for k, v in metadata.items())):
        raise ValueError('invalid safetensors metadata')
    spans = []
    total_elements = 0
    for name, info in result.items():
        if not isinstance(name, str) or not name or not isinstance(info, dict) or set(info) != {'dtype', 'shape', 'data_offsets'}:
            raise ValueError('invalid tensor descriptor')
        dtype, shape, offsets = info['dtype'], info['shape'], info['data_offsets']
        if dtype not in DTYPES:
            raise ValueError('unsupported safetensors dtype')
        if not isinstance(shape, list) or len(shape) > MAX_RANK:
            raise ValueError('invalid tensor rank')
        elements = 1
        for dimension in shape:
            if type(dimension) is not int or not 0 <= dimension <= MAX_DIMENSION:
                raise ValueError('invalid tensor dimension')
            elements *= dimension
            if elements > MAX_ELEMENTS:
                raise ValueError('tensor element count outside limit')
        total_elements += elements
        if total_elements > MAX_ELEMENTS:
            raise ValueError('tensor element inventory outside limit')
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(value) is not int or not 0 <= value <= 2 ** 63 - 1 for value in offsets)
                or offsets[0] > offsets[1]):
            raise ValueError('invalid tensor offsets')
        if offsets[1] - offsets[0] != elements * DTYPES[dtype]:
            raise ValueError('tensor byte length disagrees with shape')
        spans.append((offsets[0], offsets[1], name))
    position = 0
    for start, end, _ in sorted(spans):
        if start != position:
            raise ValueError('tensor offsets must be contiguous and non-overlapping')
        position = end
    return result, position


def header(path, budget=None):
    owned = None
    if isinstance(path, CapturedInput):
        fd, size = path.fd, path.size
    else:
        owned = os.open(Path(path), os.O_RDONLY | getattr(os, 'O_BINARY', 0))
        fd = owned
        size = os.fstat(fd).st_size
    try:
        prefix = _read_exact(fd, 0, 8, budget)
        length = struct.unpack('<Q', prefix)[0]
        if length < 2 or length > MAX_HEADER or length > size - 8:
            raise ValueError('safetensors header outside limit')
        raw = _read_exact(fd, 8, length, budget)
        result, payload = _metadata_inventory(raw)
        if 8 + length + payload != size:
            raise ValueError('safetensors payload length mismatch or trailing bytes')
        return result, length + 8
    finally:
        if owned is not None:
            os.close(owned)


class SafetensorsReader:
    """Validated 2-D FP32 tile reader over one retained snapshot descriptor."""
    def __init__(self, captured, budget, chunk_bytes=CHUNK):
        self.captured = captured
        self.budget = budget
        self.chunk_bytes = chunk_bytes
        self.inventory, self.data_start = header(captured, budget)
        self.keys = set(self.inventory)

    def tile(self, key, rows, cols):
        info = self.inventory[key]
        if info['dtype'] != 'F32' or len(info['shape']) != 2:
            raise ValueError('tensor is not a 2-D FP32 tensor')
        height, width = info['shape']
        rows = slice(0 if rows.start is None else rows.start,
                     height if rows.stop is None else rows.stop, rows.step)
        cols = slice(0 if cols.start is None else cols.start,
                     width if cols.stop is None else cols.stop, cols.step)
        if rows.step not in (None, 1) or cols.step not in (None, 1):
            raise ValueError('tensor slices must be contiguous')
        if not (0 <= rows.start <= rows.stop <= height and 0 <= cols.start <= cols.stop <= width):
            raise ValueError('tensor slice outside bounds')
        nr, nc = rows.stop - rows.start, cols.stop - cols.start
        result = np.empty((nr, nc), dtype='<f4')
        row_bytes = nc * 4
        for output_row, source_row in enumerate(range(rows.start, rows.stop)):
            _check_time(self.budget)
            offset = self.data_start + info['data_offsets'][0] + (source_row * width + cols.start) * 4
            raw = _read_exact(self.captured.fd, offset, row_bytes, self.budget)
            result[output_row] = np.frombuffer(raw, dtype='<f4')
        return result


def compare_raw(left, right, left_info, right_info, left_start, right_start,
                chunk_bytes=CHUNK, budget=None, left_fd=None, right_fd=None):
    """Compare exact tensor bytes and FP32 finiteness in bounded chunks."""
    count = left_info['data_offsets'][1] - left_info['data_offsets'][0]
    equal, finite = True, True
    offset = 0
    while offset < count:
        _check_time(budget)
        n = min(chunk_bytes, count - offset)
        if budget is not None and left_fd is None:
            n = budget.read_allowance(2 * n) // 2
            if n == 0:
                raise BudgetExceeded('max_total_read_bytes exhausted')
        if budget is not None and left_fd is not None:
            n = budget.read_allowance(n)
        if left_fd is None:
            with Path(left).open('rb', buffering=0) as a, Path(right).open('rb', buffering=0) as b:
                a.seek(left_start + left_info['data_offsets'][0] + offset)
                b.seek(right_start + right_info['data_offsets'][0] + offset)
                x, y = a.read(n), b.read(n)
        else:
            x = _read_exact(left_fd, left_start + left_info['data_offsets'][0] + offset, n, budget)
            y = _read_exact(right_fd, right_start + right_info['data_offsets'][0] + offset, n, budget)
        if left_fd is None:
            _charge(budget, len(x) + len(y))
        if len(x) != n or len(y) != n:
            raise ValueError('tensor data changed or truncated during inspection')
        equal = equal and x == y
        finite = finite and bool(np.isfinite(np.frombuffer(x, dtype='<f4')).all())
        finite = finite and bool(np.isfinite(np.frombuffer(y, dtype='<f4')).all())
        offset += n
    return equal, finite


def validate_outputs(outputs, inputs=(), force=False):
    seen: list[Path] = []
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
        if path.exists() and not force:
            raise ValueError(f'report destination already exists: {path} (use --force to replace it)')
        seen.append(resolved)


class PublicationError(ValueError):
    """Publication failed and one or more recovery files were retained."""

    def __init__(self, message, recovery):
        super().__init__(message)
        self.recovery = tuple(recovery)


def _stage_text(path, text):
    fd, staged_name = tempfile.mkstemp(prefix='.mergeproof-stage-', dir=path.parent)
    temporary = Path(staged_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return temporary


def _backup(path):
    fd, staged_name = tempfile.mkstemp(prefix=f'.mergeproof-recovery-{path.name}-', dir=path.parent)
    os.close(fd)
    temporary = Path(staged_name)
    try:
        shutil.copy2(path, temporary)
        return temporary
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _discard(path):
    try:
        path.unlink()
    except OSError:
        # Cleanup must never hide the publication/rollback error. A retained
        # stage is not a published report; failed recovery files are reported.
        pass


def _published_identity(path):
    try:
        info = path.lstat()
    except OSError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _rollback(published):
    """Undo committed outputs in reverse order, retaining failed recovery files."""
    recovery = []
    conflicts = []
    for path, backup, published_identity in reversed(published):
        if _published_identity(path) != published_identity:
            conflicts.append(str(path))
            if backup is not None:
                recovery.append(backup)
            continue
        try:
            if backup is None:
                path.unlink()
            else:
                os.replace(backup, path)
        except OSError:
            recovery.append(backup if backup is not None else path)
    return recovery, conflicts


def atomic_write(path, text, *, force=False):
    """Atomically publish one file, refusing to clobber unless explicitly forced."""
    path = Path(path)
    temporary = _stage_text(path, text)
    try:
        if force:
            os.replace(temporary, path)
        else:
            # A same-directory hard link publishes complete bytes with O_EXCL-like
            # semantics. Unlike replace(), it cannot overwrite a racing writer.
            os.link(temporary, path)
    finally:
        _discard(temporary)


def publish_reports(reports, *, force=False):
    """Stage a report set, then publish it with reverse rollback on failure.

    Existing files are backed up before the first replacement. Both new and
    replaced destinations are removed/restored if a later publication fails.
    Backups that cannot be restored are retained and named in PublicationError.
    """
    reports = [(Path(path), text) for path, text in reports if path is not None]
    if not reports:
        return
    validate_outputs([path for path, _ in reports], force=force)
    replaceable = [path for path, _ in reports if path.exists()]
    staged = []
    backups = {}
    published = []
    try:
        # Finish every potentially failing write before exposing any report.
        for path, text in reports:
            staged.append((path, _stage_text(path, text)))
        # Likewise, secure every original before replacing the first output.
        # Without --force, a file that appears during staging must be refused,
        # not backed up and silently reclassified as replaceable.
        if force:
            for path in replaceable:
                backups[path] = _backup(path)
        for path, temporary in staged:
            # --force applies to originals observed before publication, not to
            # a destination another writer created while reports were staged.
            if path in backups:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
            published.append((path, backups.get(path), _published_identity(path)))
    except BaseException as exc:
        recovery, conflicts = _rollback(published)
        for _, temporary in staged:
            _discard(temporary)
        retained = set(recovery)
        for backup in backups.values():
            if backup not in retained:
                _discard(backup)
        if recovery or conflicts:
            details = [f'recovery files: {", ".join(str(path) for path in recovery)}'] if recovery else []
            if conflicts:
                details.append('foreign replacements preserved: ' + ', '.join(conflicts))
            raise PublicationError(
                f'report publication failed ({type(exc).__name__}); ' + '; '.join(details),
                recovery) from exc
        raise
    else:
        for _, temporary in staged:
            _discard(temporary)
        for backup in backups.values():
            _discard(backup)
