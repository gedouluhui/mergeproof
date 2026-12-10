"""Tiled standard Linear LoRA artifact verification, not model evaluation.

Outward-rounded interval enclosures certify the requested inequality. Elements
whose intervals straddle a decision boundary are re-evaluated by a bounded
exact rational oracle, so neither cancellation nor a rounded subtraction can
produce a false PASS. The compensated float reference is reported only as a
diagnostic and never decides a status.
"""
import os
import stat
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from ._version import __version__
from .budget import DEFAULTS, Budget, BudgetExceeded
from .io import (
    SafetensorsReader,
    SnapshotError,
    _identity,
    _source_identity,
    compare_raw,
    digest,
    header,
    snapshot_inputs,
)
from .manifest import Unsupported, finite_number, load_manifest
from .numerics import MATCH, MISMATCH, UNKNOWN, comparison_bounds, dot_interval, exact_compare

INDETERMINATE_RULES = frozenset({'unobservable_update', 'unresolved_elements'})


def rank_ordered_product(left, right):
    """Neumaier-compensated rank-order diagnostic, independent of output tiles."""
    total = np.zeros((left.shape[0], right.shape[1]), dtype=np.float64)
    correction = np.zeros_like(total)
    for k in range(left.shape[1]):
        product = left[:, k:k + 1] * right[k:k + 1, :]
        updated = total + product
        correction += np.where(np.abs(total) >= np.abs(product),
                               (total - updated) + product, (product - updated) + total)
        total = updated
    return total + correction


def _finite_float(value):
    """Exact evidence as a JSON-safe float; None when it is not representable."""
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if np.isfinite(result) else None


def _consider(worst, witness, value, coordinate):
    """Deterministic maximum with lowest-coordinate tie-breaking."""
    if value is None:
        return worst, witness
    if (worst is None or value > worst
            or (value == worst and value > 0 and (witness is None or list(coordinate) < witness))):
        return value, list(coordinate)
    return worst, witness


def verify(base, adapter, merged, manifest, *, block_size=128, atol=1e-6, rtol=1e-5,
           max_exact_terms=100000, max_working_bytes=67108864,
           max_total_bytes=DEFAULTS['max_total_bytes'],
           max_total_elements=DEFAULTS['max_total_elements'],
           max_total_read_bytes=DEFAULTS['max_total_read_bytes'],
           max_seconds=DEFAULTS['max_seconds']):
    report: dict[str, Any] = {'schema_version': 1, 'tool': 'mergeproof', 'version': __version__,
              'status': 'ERROR', 'inputs': {}, 'config': {}, 'targets': [], 'findings': [],
              'summary': {'targets_checked': 0, 'non_targets_checked': 0, 'exact_terms_used': 0,
                          'certified_elements': 0, 'exact_elements': 0, 'unresolved_elements': 0,
                          'mismatched_elements': 0, 'nonfinite_elements': 0},
              'scope': 'Explicit single-file FP32 standard Linear LoRA. Not model quality, provenance or proof of execution.'}

    def finding(rule, tensor, detail):
        report['findings'].append({'rule': rule, 'tensor': tensor, 'detail': detail})

    snapshot_stack = ExitStack()
    original_error: BaseException | None = None
    try:
        budget = Budget(max_total_bytes=max_total_bytes, max_total_elements=max_total_elements,
                        max_total_read_bytes=max_total_read_bytes, max_seconds=max_seconds)
        for name, value in [('block_size', block_size), ('max_working_bytes', max_working_bytes)]:
            if type(value) is not int or value <= 0:
                raise ValueError(name + ' must be a positive integer')
        if max_working_bytes < 4096:
            raise ValueError('max_working_bytes must be at least 4096 for streaming buffers')
        if type(max_exact_terms) is not int or max_exact_terms < 0:
            raise ValueError('max_exact_terms must be a non-negative integer')
        io_chunk = min(1024 * 1024, (max_working_bytes // 8 // 4) * 4)
        atol = finite_number(atol, 'atol')
        rtol = finite_number(rtol, 'rtol')
        report['config'] = dict(block_size=block_size, atol=atol, rtol=rtol,
                                max_working_bytes=max_working_bytes,
                                max_exact_terms=max_exact_terms, **budget.limits,
                                comparison='certified enclosure of abs((merged-base)-delta) <= atol+rtol*abs(delta)',
                                certification='outward-rounded binary64 intervals; exact rational fallback in row-major order under one shared term budget',
                                diagnostic='rank-ordered Neumaier float64 residual for interval-certified elements; never decides a status',
                                io_chunk_bytes=io_chunk,
                                reduction='rank-ordered Neumaier compensated float64',
                                read_accounting='actual logical descriptor bytes: snapshot copy, stability rehash, manifest/header/tensor/raw/final-hash reads; scheduled panels are an estimate only and are not double counted; excludes OS readahead/page cache',
                                snapshot='one private descriptor-backed copy per device/inode source identity; aliases share it; all parsing, tensor, raw and final-hash reads use retained descriptors',
                                memory_scope='estimated tile arrays and bounded streaming buffers; excludes metadata, interpreter/library overhead, snapshot disk usage and OS page cache')
        original_paths = dict(base=base, adapter=adapter, merged=merged, manifest=manifest)
        total_bytes = 0
        preflight = {}
        seen_sources = set()
        seen_paths: dict[str, os.stat_result] = {}
        for label, path in original_paths.items():
            info = Path(path).stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('input is not a regular file: ' + label)
            canonical = os.path.normcase(os.path.realpath(path))
            if canonical in seen_paths and _identity(seen_paths[canonical]) != _identity(info):
                raise SnapshotError('one input pathname changed identity between roles')
            seen_paths[canonical] = info
            preflight[label] = (info, info.st_size)
            source = _source_identity(info)
            if source not in seen_sources:
                total_bytes += info.st_size
                seen_sources.add(source)
            report['config']['input_stat_bytes'] = total_bytes
            if total_bytes > max_total_bytes:
                raise BudgetExceeded('max_total_bytes exhausted')
        snapshot_started = True
        captured = snapshot_stack.enter_context(snapshot_inputs(original_paths, io_chunk, budget, preflight))
        paths = captured
        spec = load_manifest(paths['manifest'], budget)
        for label, path in paths.items():
            report['inputs'][label] = {'name': Path(original_paths[label]).name,
                                       'sha256': digest(path, io_chunk, budget)}
        bh, bs = header(paths['base'], budget)
        ah, _ = header(paths['adapter'], budget)
        mh, ms = header(paths['merged'], budget)
        def element_count(shape):
            total = 1
            for dimension in shape:
                total *= dimension
            return total

        total_elements = sum(element_count(info['shape']) for inventory in (bh, ah, mh)
                             for info in inventory.values())
        report['config']['tensor_elements_scheduled'] = total_elements
        if total_elements > max_total_elements:
            raise BudgetExceeded('max_total_elements exhausted')
        target_keys = {t['base'] for t in spec['targets']}
        scheduled_reads = 0
        for target in spec['targets']:
            key = target['base']
            if key not in bh:
                raise ValueError('missing target tensor: ' + key)
            rows, cols = bh[key]['shape']
            rank = ah.get(target['a'], {}).get('shape', [0])[0]
            scheduled_reads += 4 * (2 * rows * cols
                                    + rank * cols * ((rows + block_size - 1) // block_size)
                                    + rank * rows * ((cols + block_size - 1) // block_size))
        for key in set(bh) - target_keys:
            count = bh[key]['data_offsets'][1] - bh[key]['data_offsets'][0]
            scheduled_reads += 2 * count
        budget.reserve_reads(scheduled_reads)
        report['config']['tensor_read_bytes_scheduled'] = scheduled_reads
        exact_terms_used = 0
        b = SafetensorsReader(paths['base'], budget, io_chunk)
        a = SafetensorsReader(paths['adapter'], budget, io_chunk)
        m = SafetensorsReader(paths['merged'], budget, io_chunk)
        if set(b.keys) != set(m.keys):
            raise ValueError('base and merged tensor inventories differ')
        for inventory in (bh, ah, mh):
            if any(info['dtype'] != 'F32' for info in inventory.values()):
                raise Unsupported('v0.2 accepts only FP32 tensor files')
        target_keys = {t['base'] for t in spec['targets']}
        adapter_keys = {t[k] for t in spec['targets'] for k in ('a', 'b')}
        if not target_keys <= set(bh) or adapter_keys != set(ah):
            raise ValueError('missing targets or missing/unused adapter tensors')
        for key in bh:
            if bh[key]['shape'] != mh[key]['shape'] or bh[key]['dtype'] != mh[key]['dtype']:
                raise ValueError('base/merged shape or dtype mismatch: ' + key)
        for target in spec['targets']:
            key = target['base']
            shape = bh[key]['shape']
            ashape, bshape = ah[target['a']]['shape'], ah[target['b']]['shape']
            if (len(shape) != 2 or len(ashape) != 2 or len(bshape) != 2
                    or any(d <= 0 for d in shape + ashape + bshape)
                    or ashape[1] != shape[1] or bshape[0] != shape[0] or bshape[1] != ashape[0]):
                raise ValueError('invalid Linear LoRA dimensions: ' + key)
            rows, cols = shape
            rank = ashape[0]
            nr, nc = min(rows, block_size), min(cols, block_size)
            # Tile panels plus the bounded exact-fallback buffers.
            estimate = 32 * rank * (nr + nc) + 256 * nr * nc + 32 * max_exact_terms
            if estimate > max_working_bytes:
                raise ValueError('tile allocation estimate exceeds memory budget; decrease block_size or max_exact_terms')
            scale = float(target['alpha']) / rank
            if not np.isfinite(scale):
                raise ValueError('nonfinite LoRA scale')
            affordable = max(0, (max_exact_terms - exact_terms_used) // rank)
            worst, witness, excesses = None, None, None
            finite, exclusion = True, False
            certified, exact_count, mismatches, unresolved, nonfinite = 0, 0, 0, 0, 0
            pending: list[tuple[int, int, Any, Any, float, float]] = []
            for i in range(0, rows, block_size):
                for j in range(0, cols, block_size):
                    budget.check_time()
                    ii, jj = slice(i, min(i + block_size, rows)), slice(j, min(j + block_size, cols))
                    bt = b.tile(key, ii, jj).astype(np.float64)
                    mt = m.tile(key, ii, jj).astype(np.float64)
                    at = a.tile(target['a'], slice(None), jj).astype(np.float64)
                    lt = a.tile(target['b'], ii, slice(None)).astype(np.float64)
                    if not all(np.isfinite(v).all() for v in (bt, mt, at, lt)):
                        finite = False
                        nonfinite += int(np.count_nonzero(~np.isfinite(bt)))
                        nonfinite += int(np.count_nonzero(~np.isfinite(mt)))
                        # Adapter panels overlap across output tiles; count each entry once.
                        if i == 0:
                            nonfinite += int(np.count_nonzero(~np.isfinite(at)))
                        if j == 0:
                            nonfinite += int(np.count_nonzero(~np.isfinite(lt)))
                        del bt, mt, at, lt
                        continue
                    low, high = dot_interval(lt, at)
                    bounds = comparison_bounds(bt, mt, (low, high), target['alpha'],
                                               rank, atol, rtol)
                    matched = bounds['match'] == MATCH
                    mismatched = bounds['match'] == MISMATCH
                    undecided = bounds['match'] == UNKNOWN
                    certified += int(matched.sum()) + int(mismatched.sum())
                    mismatches += int(mismatched.sum())
                    if np.any(bounds['baseline'] == MISMATCH):
                        exclusion = True
                    positions = np.argwhere(undecided)
                    room = affordable - len(pending)
                    taken = positions[:room] if room > 0 else positions[:0]
                    for row, col in taken:
                        pending.append((i + int(row), j + int(col),
                                        at[:, int(col)].copy(), lt[int(row), :].copy(),
                                        float(bt[row, col]), float(mt[row, col])))
                    unresolved += len(positions) - len(taken)
                    if np.any(matched | mismatched):
                        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
                            compensated = rank_ordered_product(lt, at) * scale
                            diagnostic = np.abs((mt - bt) - compensated)
                            evidence = np.where(matched, np.where(np.isfinite(diagnostic), diagnostic,
                                                                 bounds['error_upper']),
                                                np.where(mismatched, bounds['error_lower'], np.nan))
                            excess = evidence - bounds['tolerance_lower']
                        usable = np.isfinite(evidence)
                        if usable.any():
                            filled = np.where(usable, evidence, -np.inf)
                            position = np.unravel_index(int(np.argmax(filled)), filled.shape)
                            worst, witness = _consider(worst, witness, float(filled.max()),
                                                       (i + int(position[0]), j + int(position[1])))
                        usable = np.isfinite(excess)
                        if usable.any():
                            highest = float(np.where(usable, excess, -np.inf).max())
                            if excesses is None or highest > excesses:
                                excesses = highest
                        del compensated, diagnostic, evidence, excess
                    del bt, mt, at, lt, low, high, bounds
            exact_target = 0
            for i, j, a_column, b_row, base_value, merged_value in pending:
                budget.check_time()
                outcome = exact_compare(base_value, merged_value, a_column, b_row,
                                        target['alpha'], rank, atol, rtol)
                exact_terms_used += rank
                exact_target += rank
                exact_count += 1
                certified += 1
                if not outcome['match']:
                    mismatches += 1
                if not outcome['baseline_match']:
                    exclusion = True
                residual = _finite_float(outcome['residual'])
                tolerance = _finite_float(outcome['tolerance'])
                worst, witness = _consider(worst, witness, residual, (i, j))
                if residual is not None and tolerance is not None:
                    if excesses is None or residual - tolerance > excesses:
                        excesses = residual - tolerance
            status = 'PASS'
            if not finite:
                status = 'FAIL'
                finding('nonfinite_tensor', key, 'A numerical input contains NaN or infinity.')
            elif mismatches:
                status = 'FAIL'
                finding('merge_mismatch', key, 'Observed update exceeds the declared delta-relative tolerance.')
            elif unresolved:
                status = 'INDETERMINATE'
                finding('unresolved_elements', key,
                        'Interval bounds could not decide the comparison and the exact term budget was exhausted.')
            elif not exclusion:
                status = 'INDETERMINATE'
                finding('unobservable_update', key,
                        'No element certifies that the unchanged base lies outside the tolerance; merge execution is not distinguishable.')
            report['targets'].append({'tensor': key, 'status': status, 'shape': shape, 'rank': rank,
                                      'alpha': _finite_float(target['alpha']),
                                      'elements_checked': rows * cols,
                                      'elements_exact': exact_count,
                                      'elements_certified': certified,
                                      'elements_mismatch': mismatches,
                                      'elements_unresolved': unresolved,
                                      'elements_nonfinite': nonfinite,
                                      'exact_terms_used': exact_target,
                                      'baseline_exclusion': exclusion,
                                      'max_abs_error': worst if finite else None,
                                      'max_tolerance_excess': excesses if finite else None,
                                      'witness_coordinate': witness if finite else None})
            report['summary']['targets_checked'] += 1
            report['summary']['exact_terms_used'] += exact_target
            report['summary']['exact_elements'] += exact_count
            report['summary']['certified_elements'] += certified
            report['summary']['mismatched_elements'] += mismatches
            report['summary']['unresolved_elements'] += unresolved
            report['summary']['nonfinite_elements'] += nonfinite
        for key in sorted(set(bh) - target_keys):
            same, finite = compare_raw(paths['base'], paths['merged'], bh[key], mh[key],
                                       bs, ms, io_chunk, budget, paths['base'].fd, paths['merged'].fd)
            report['summary']['non_targets_checked'] += 1
            if not same:
                finding('non_target_changed', key, 'Non-target tensor bytes are not identical.')
            if not finite:
                finding('nonfinite_tensor', key, 'A non-target tensor contains NaN or infinity.')
        # The lifecycle revalidates retained descriptors, closes them, removes
        # private files, and checks time after cleanup. Only then check total
        # logical reads and assign a final status.
        snapshot_stack.close()
        budget.final_check()
        report['config']['logical_read_bytes'] = budget.read_bytes
        rules = {f['rule'] for f in report['findings']}
        status = ('FAIL' if rules - INDETERMINATE_RULES else
                  'INDETERMINATE' if rules else 'PASS')
        budget.check_time()
        report['status'] = status
    except (BudgetExceeded, SnapshotError) as exc:
        original_error = exc
        report['status'] = 'ERROR'
        rule = 'total_budget' if isinstance(exc, BudgetExceeded) else 'snapshot'
        finding(rule, '', str(exc))
    except OSError as exc:
        original_error = exc
        report['status'] = 'ERROR'
        rule = 'snapshot' if locals().get('snapshot_started') else 'input_or_execution_error'
        finding(rule, '', type(exc).__name__)
    except Unsupported as exc:
        original_error = exc
        report['status'] = 'UNSUPPORTED'
        finding('unsupported', '', str(exc))
    except Exception as exc:
        original_error = exc
        report['status'] = 'ERROR'
        # Do not leak arbitrary OS messages containing user paths.
        detail = str(exc) if type(exc) in (ValueError, FloatingPointError) else type(exc).__name__
        finding('input_or_execution_error', '', detail)
    finally:
        report['config']['logical_read_bytes'] = getattr(locals().get('budget'), 'read_bytes', 0)
        if original_error is None:
            try:
                snapshot_stack.close()
            except Exception as exc:
                report['status'] = 'ERROR'
                rule = 'total_budget' if isinstance(exc, BudgetExceeded) else 'snapshot'
                detail = str(exc) if isinstance(exc, BudgetExceeded | SnapshotError) else type(exc).__name__
                finding(rule, '', detail)
        else:
            # Forward the original exception to the context so cleanup errors
            # cannot mask the budget/snapshot failure already being reported.
            try:
                snapshot_stack.__exit__(type(original_error), original_error,
                                        getattr(original_error, '__traceback__', None))
            except Exception:
                pass
    return report
