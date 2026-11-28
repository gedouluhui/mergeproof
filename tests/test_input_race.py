from contextlib import contextmanager
import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from safetensors.numpy import save_file

from mergeproof import verify
from mergeproof.io import snapshot_inputs


class InputRaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = {'layer.weight': np.array([[10, 20], [30, 40]], dtype='float32')}
        self.adapter = {'A': np.array([[1, 2]], dtype='float32'),
                        'B': np.array([[3], [4]], dtype='float32')}
        self.merged = {'layer.weight': np.array([[13, 26], [34, 48]], dtype='float32')}
        self.manifest = {'schema_version': 1, 'variant': 'standard_linear',
                         'targets': [{'base': 'layer.weight', 'a': 'A', 'b': 'B', 'alpha': 1.0}]}
        self.paths = [self.root / (name + '.safetensors')
                      for name in ('base', 'adapter', 'merged')]
        self.spec = self.root / 'manifest.json'
        self.write(self.merged['layer.weight'])
        self.spec.write_text(json.dumps(self.manifest), encoding='utf-8')

    def write(self, weight):
        for name, values in [('base', self.base), ('adapter', self.adapter),
                             ('merged', {'layer.weight': weight})]:
            save_file(values, str(self.root / (name + '.safetensors')))

    def test_path_replacement_after_capture_cannot_redirect_verification(self):
        from mergeproof.manifest import load_manifest
        verify_module = importlib.import_module('mergeproof.verify')
        replacements = []

        def replace_after_capture(path, budget=None):
            result = load_manifest(path)
            replacements.append(self.paths[2])
            replacement = self.root / 'replacement.safetensors'
            save_file({'layer.weight': np.zeros((2, 2), dtype='float32')}, str(replacement))
            os.replace(replacement, self.paths[2])
            return result

        with mock.patch.object(verify_module, 'load_manifest', side_effect=replace_after_capture):
            report = verify(*self.paths, self.spec)
        self.assertEqual(replacements, [self.paths[2]])
        self.assertEqual(report['status'], 'PASS')
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_modify_then_restore_during_capture_is_not_pass(self):
        verify_module = importlib.import_module('mergeproof.verify')
        io_module = importlib.import_module('mergeproof.io')
        original = io_module._digest_stream
        changed = []

        def corrupt_then_restore(stream, chunk_bytes, budget=None):
            # Capture has copied the old bytes. Mutate the source, hash the mixed
            # state, then restore it before the metadata check.
            if not changed:
                changed.append(True)
                old = self.paths[0].read_bytes()
                with self.paths[0].open('r+b') as target:
                    target.seek(len(old) - 1)
                    last = target.read(1)
                    target.seek(len(old) - 1)
                    target.write(bytes([last[0] ^ 1]))
                try:
                    return original(stream, chunk_bytes, budget)
                finally:
                    self.paths[0].write_bytes(old)
            return original(stream, chunk_bytes, budget)

        with mock.patch.object(io_module, '_digest_stream', side_effect=corrupt_then_restore):
            report = verify(*self.paths, self.spec)
        self.assertEqual(changed, [True])
        self.assertNotEqual(report['status'], 'PASS')
        self.assertIn('snapshot', {f['rule'] for f in report['findings']})

    def test_real_source_replacement_during_copy_is_not_pass(self):
        io_module = importlib.import_module('mergeproof.io')
        original = io_module._copy_source
        replaced = []

        def replace_while_copying(source, target, chunk_bytes, budget, **kwargs):
            if not replaced:
                replaced.append(True)
                replacement = self.root / 'new-base.safetensors'
                save_file(self.base, str(replacement))
                os.replace(replacement, self.paths[0])
            return original(source, target, chunk_bytes, budget, **kwargs)

        with mock.patch.object(io_module, '_copy_source', side_effect=replace_while_copying):
            report = verify(*self.paths, self.spec)
        self.assertEqual(replaced, [True])
        self.assertNotEqual(report['status'], 'PASS')
        self.assertIn('snapshot', {f['rule'] for f in report['findings']})

    def test_corrupted_snapshot_fails_closed(self):
        verify_module = importlib.import_module('mergeproof.verify')

        @contextmanager
        def corrupt(paths, chunk_bytes, budget, preflight=None):
            with snapshot_inputs(paths, chunk_bytes, budget, preflight) as captured:
                target = captured['base'].path
                with target.open('r+b') as stream:
                    stream.seek(0, os.SEEK_END)
                    stream.write(b'x')
                yield captured

        with mock.patch.object(verify_module, 'snapshot_inputs', side_effect=corrupt):
            report = verify(*self.paths, self.spec)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('snapshot', {f['rule'] for f in report['findings']})
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_snapshot_identity_change_fails_closed(self):
        verify_module = importlib.import_module('mergeproof.verify')

        @contextmanager
        def replace_snapshot(paths, chunk_bytes, budget, preflight=None):
            with snapshot_inputs(paths, chunk_bytes, budget, preflight) as captured:
                target = captured['base'].path
                replacement = target.with_name('other')
                os.replace(target, replacement)
                target.write_bytes(replacement.read_bytes() + b'x')
                yield captured

        with mock.patch.object(verify_module, 'snapshot_inputs', side_effect=replace_snapshot):
            report = verify(*self.paths, self.spec)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('snapshot', {f['rule'] for f in report['findings']})

    def test_same_source_path_can_serve_base_and_merged(self):
        report = verify(self.paths[0], self.paths[1], self.paths[0], self.spec)
        self.assertEqual(report['status'], 'FAIL')
        self.assertIn('merge_mismatch', {finding['rule'] for finding in report['findings']})
        self.assertNotIn('snapshot', {finding['rule'] for finding in report['findings']})

    @unittest.skipIf(os.name == 'nt', 'Windows denies replacing an open snapshot; descriptor retention is checked on POSIX')
    def test_snapshot_replace_then_restore_cannot_change_tensor_reads(self):
        io_module = importlib.import_module('mergeproof.io')
        verify_module = importlib.import_module('mergeproof.verify')
        original = verify_module.header
        replaced = []

        def replace_before_header(path, budget=None):
            result = original(path, budget)
            if not replaced:
                replaced.append(True)
                target = getattr(path, 'path', path)
                old = target.read_bytes()
                replacement = target.with_name('good-snapshot')
                save_file({'layer.weight': np.zeros((2, 2), dtype='float32')}, str(replacement))
                os.replace(replacement, target)
                try:
                    # A path-based reader would now observe the replacement.
                    self.assertNotEqual(target.read_bytes(), old)
                finally:
                    target.write_bytes(old)
            return result

        with mock.patch.object(verify_module, 'header', side_effect=replace_before_header):
            report = verify(*self.paths, self.spec)
        self.assertEqual(replaced, [True])
        self.assertEqual(report['status'], 'PASS')
        expected = __import__('hashlib').sha256(self.paths[2].read_bytes()).hexdigest()
        self.assertEqual(report['inputs']['merged']['sha256'], expected)

    def test_same_physical_input_is_captured_once_for_all_aliases(self):
        io_module = importlib.import_module('mergeproof.io')
        original = io_module._copy_source
        calls = []

        def count(source, target, chunk_bytes, budget, **kwargs):
            calls.append(source)
            return original(source, target, chunk_bytes, budget, **kwargs)

        with mock.patch.object(io_module, '_copy_source', side_effect=count):
            report = verify(self.paths[0], self.paths[1], self.paths[0], self.spec)
        self.assertEqual(len(calls), 3)  # base/adapter once, merged aliases base
        self.assertEqual(report['inputs']['base']['sha256'], report['inputs']['merged']['sha256'])
        self.assertNotEqual(report['status'], 'ERROR')

    def test_identity_helpers_include_device_size_and_mtime(self):
        from mergeproof.io import _path_identity, _source_identity

        info = self.paths[0].stat()
        self.assertEqual(_path_identity(info),
                         (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns))
        self.assertEqual(_source_identity(info), (info.st_dev, info.st_ino))

    def test_same_pathname_cannot_change_identity_between_roles(self):
        verify_module = importlib.import_module('mergeproof.verify')
        shared = self.paths[0]
        real_stat = Path.stat
        identities = iter((real_stat(shared), real_stat(self.paths[2])))

        def role_stat(path, *args, **kwargs):
            if path == shared:
                return next(identities)
            return real_stat(path, *args, **kwargs)

        with mock.patch.object(Path, 'stat', role_stat), \
                mock.patch.object(verify_module, 'snapshot_inputs',
                                  side_effect=AssertionError('contradictory roles must fail before capture')):
            report = verify(shared, self.paths[1], shared, self.spec)
        self.assertNotEqual(report['status'], 'PASS')
        self.assertIn('snapshot', {finding['rule'] for finding in report['findings']})

    def test_same_size_mtime_change_between_preflight_and_open_is_rejected(self):
        io_module = importlib.import_module('mergeproof.io')
        original = io_module.os.open
        changed = []

        def mutate_then_open(path, flags, *args, **kwargs):
            if not changed and Path(path) == self.paths[2]:
                changed.append(True)
                info = self.paths[2].stat()
                with self.paths[2].open('r+b') as stream:
                    stream.seek(0)
                    first = stream.read(1)
                    stream.seek(0)
                    stream.write(bytes([first[0] ^ 1]))
                os.utime(self.paths[2], ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
            return original(path, flags, *args, **kwargs)

        with mock.patch.object(io_module.os, 'open', side_effect=mutate_then_open):
            report = verify(*self.paths, self.spec)
        self.assertEqual(changed, [True])
        self.assertNotEqual(report['status'], 'PASS')
        self.assertIn('snapshot', {finding['rule'] for finding in report['findings']})

    def test_cleanup_failure_cannot_mask_original_snapshot_failure(self):
        from mergeproof.budget import BudgetExceeded
        from mergeproof.io import SnapshotError

        io_module = importlib.import_module('mergeproof.io')
        real_cleanup = tempfile.TemporaryDirectory.cleanup

        def failing_cleanup(directory):
            real_cleanup(directory)
            raise BudgetExceeded('cleanup budget failure')

        with mock.patch.object(io_module, '_copy_source', side_effect=SnapshotError('original capture failure')), \
                mock.patch.object(tempfile.TemporaryDirectory, 'cleanup', failing_cleanup):
            report = verify(*self.paths, self.spec)
        details = ' '.join(finding['detail'] for finding in report['findings'])
        self.assertIn('original capture failure', details)
        self.assertNotIn('cleanup budget failure', details)

    def test_read_exhaustion_reports_bytes_actually_read_without_overshoot(self):
        report = verify(*self.paths, self.spec, max_total_read_bytes=1)
        self.assertEqual(report['status'], 'ERROR')
        self.assertEqual(report['config']['logical_read_bytes'], 1)
        self.assertIn('total_budget', {finding['rule'] for finding in report['findings']})

    def test_replaced_hardlink_alias_fails_closed_before_role_capture(self):
        io_module = importlib.import_module('mergeproof.io')
        self.paths[2].unlink()
        os.link(self.paths[0], self.paths[2])
        replacement = self.root / 'alias-replacement.safetensors'
        save_file(self.merged, str(replacement))
        real_stat = Path.stat
        replacement_info = real_stat(replacement)
        alias_calls = []

        def alias_stat(path, *args, **kwargs):
            if path == self.paths[2]:
                alias_calls.append(True)
                if len(alias_calls) == 2:
                    return replacement_info
            return real_stat(path, *args, **kwargs)

        with mock.patch.object(Path, 'stat', alias_stat), \
                mock.patch.object(io_module, '_copy_source',
                                  side_effect=AssertionError('alias must fail before capture')):
            report = verify(*self.paths, self.spec)
        self.assertEqual(len(alias_calls), 2)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('snapshot', {finding['rule'] for finding in report['findings']})

    def test_copy_source_cap_prevents_post_open_growth_from_expanding_snapshot(self):
        from io import BytesIO
        from mergeproof.budget import Budget
        from mergeproof.io import _copy_source

        expected = 96
        source = BytesIO(b'x' * (expected + 2 * 1024 * 1024))
        target_path = self.root / 'bounded.snapshot'
        budget = Budget(max_total_bytes=expected, max_total_elements=1024,
                        max_total_read_bytes=expected + 1, max_seconds=5)
        with target_path.open('wb', buffering=0) as target:
            _copy_source(source, target, 1024 * 1024, budget, max_bytes=expected)
        self.assertEqual(target_path.stat().st_size, expected)
        self.assertEqual(budget.read_bytes, expected)

    def test_preflight_to_capture_growth_is_rejected(self):
        io_module = importlib.import_module('mergeproof.io')
        original = io_module.os.open
        grown = []

        def grow_then_open(path, flags, *args, **kwargs):
            if not grown and Path(path) == self.paths[0]:
                grown.append(True)
                with self.paths[0].open('ab') as stream:
                    stream.write(b'x')
            return original(path, flags, *args, **kwargs)

        with mock.patch.object(io_module.os, 'open', side_effect=grow_then_open):
            report = verify(*self.paths, self.spec)
        self.assertEqual(grown, [True])
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('snapshot', {f['rule'] for f in report['findings']})

    def test_non_target_comparison_checks_time_on_every_chunk(self):
        io_module = importlib.import_module('mergeproof.io')
        verify_module = importlib.import_module('mergeproof.verify')
        original = verify_module.compare_raw
        calls = []

        comparing = []

        def compare(*args, **kwargs):
            calls.append(True)
            comparing.append(True)
            return original(*args, **kwargs)

        # Add a non-target with more than one comparison chunk.
        self.base['large'] = np.arange(600000, dtype='float32')
        self.merged['large'] = self.base['large'].copy()
        self.write(self.merged['layer.weight'])
        save_file(self.base, str(self.paths[0]))
        save_file(self.merged, str(self.paths[2]))
        with mock.patch.object(verify_module, 'compare_raw', side_effect=compare), \
                mock.patch('mergeproof.budget.monotonic', side_effect=lambda: 2 if comparing else 0):
            report = verify(*self.paths, self.spec, max_working_bytes=4096, max_exact_terms=0, max_seconds=1)
        self.assertEqual(calls, [True])
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('total_budget', {f['rule'] for f in report['findings']})

    def test_stable_inputs_preserve_pass_and_fail(self):
        self.assertEqual(verify(*self.paths, self.spec)['status'], 'PASS')
        self.write(np.zeros((2, 2), dtype='float32'))
        report = verify(*self.paths, self.spec)
        self.assertEqual(report['status'], 'FAIL')
        self.assertIn('merge_mismatch', {f['rule'] for f in report['findings']})

    def test_snapshot_cleanup_on_success_and_error(self):
        created = []
        original = tempfile.TemporaryDirectory

        def track(*args, **kwargs):
            result = original(*args, **kwargs)
            created.append(Path(result.name))
            return result

        with mock.patch('mergeproof.io.tempfile.TemporaryDirectory', side_effect=track):
            self.assertEqual(verify(*self.paths, self.spec)['status'], 'PASS')
            self.paths[0].unlink()
            self.assertEqual(verify(*self.paths, self.spec)['status'], 'ERROR')
        self.assertTrue(created)
        self.assertTrue(all(not path.exists() for path in created))


if __name__ == '__main__':
    unittest.main()
