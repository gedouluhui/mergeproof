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

        def replace_while_copying(source, target, chunk_bytes, budget):
            if not replaced:
                replaced.append(True)
                replacement = self.root / 'new-base.safetensors'
                save_file(self.base, str(replacement))
                os.replace(replacement, self.paths[0])
            return original(source, target, chunk_bytes, budget)

        with mock.patch.object(io_module, '_copy_source', side_effect=replace_while_copying):
            report = verify(*self.paths, self.spec)
        self.assertEqual(replaced, [True])
        self.assertNotEqual(report['status'], 'PASS')
        self.assertIn('snapshot', {f['rule'] for f in report['findings']})

    def test_corrupted_snapshot_fails_closed(self):
        verify_module = importlib.import_module('mergeproof.verify')

        @contextmanager
        def corrupt(paths, chunk_bytes, budget):
            with snapshot_inputs(paths, chunk_bytes, budget) as captured:
                target = captured['base']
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
        def replace_snapshot(paths, chunk_bytes, budget):
            with snapshot_inputs(paths, chunk_bytes, budget) as captured:
                target = captured['base']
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
