from contextlib import contextmanager
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from safetensors.numpy import save_file

from mergeproof import verify
from mergeproof.io import SnapshotError


class TotalBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = {'layer.weight': np.array([[10, 20], [30, 40]], dtype='float32'),
                     'bias': np.array([1, 2], dtype='float32')}
        self.adapter = {'A': np.array([[1, 2]], dtype='float32'),
                        'B': np.array([[3], [4]], dtype='float32')}
        self.merged = {'layer.weight': np.array([[13, 26], [34, 48]], dtype='float32'),
                       'bias': self.base['bias'].copy()}
        self.manifest = {'schema_version': 1, 'variant': 'standard_linear',
                         'targets': [{'base': 'layer.weight', 'a': 'A', 'b': 'B', 'alpha': 1.0}]}
        self.paths = [self.root / (name + '.safetensors')
                      for name in ('base', 'adapter', 'merged')]
        self.spec = self.root / 'manifest.json'
        self.spec.write_text(json.dumps(self.manifest), encoding='utf-8')

    def write(self):
        for name, values in [('base', self.base), ('adapter', self.adapter), ('merged', self.merged)]:
            save_file(values, str(self.root / (name + '.safetensors')))
        return verify(*self.paths, self.spec)

    def test_sparse_total_size_rejected_before_hashing(self):
        self.write()
        total = sum(p.stat().st_size for p in self.paths) + self.spec.stat().st_size
        with mock.patch('mergeproof.io.digest', side_effect=AssertionError('must not hash')) as hashed:
            report = verify(*self.paths, self.spec, max_total_bytes=total - 1)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('total_budget', {f['rule'] for f in report['findings']})
        hashed.assert_not_called()

    def test_sparse_files_are_rejected_without_allocating_logical_contents(self):
        self.write()
        # Replace a tiny tensor with a sparse apparent 2 GiB file. The limit is
        # checked from stat, before opening or allocating the contents.
        self.paths[0].unlink()
        with self.paths[0].open('wb') as stream:
            stream.truncate(2 * 1024 ** 3)
        report = verify(*self.paths, self.spec, max_total_bytes=1024 ** 3)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('max_total_bytes', report['config'])
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_cumulative_elements_rejected_before_tensor_reads(self):
        self.write()
        # Every stored tensor counts, including tensors shared logically between
        # files: 6 base + 4 adapter + 6 merged = 16 elements.
        verify_module = importlib.import_module('mergeproof.verify')
        with mock.patch.object(verify_module, 'SafetensorsReader', side_effect=AssertionError('must not read tensors')) as reader:
            report = verify(*self.paths, self.spec, max_total_elements=13)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('total_budget', {f['rule'] for f in report['findings']})
        reader.assert_not_called()

    def test_read_budget_exhaustion_never_passes(self):
        self.write()
        report = verify(*self.paths, self.spec, max_total_read_bytes=1)
        self.assertIn(report['status'], ('ERROR', 'INDETERMINATE'))
        self.assertIn('total_budget', {f['rule'] for f in report['findings']})

    def test_elapsed_time_exhaustion_never_passes(self):
        self.write()
        with mock.patch('mergeproof.budget.monotonic', side_effect=[0, 2, 2, 2]):
            report = verify(*self.paths, self.spec, max_seconds=1)
        self.assertIn(report['status'], ('ERROR', 'INDETERMINATE'))
        self.assertIn('total_budget', {f['rule'] for f in report['findings']})

    def test_actual_reserved_and_final_reads_cannot_pass_together(self):
        self.write()
        # Tensor work fits, but actual reads plus snapshot revalidation do not.
        report = verify(*self.paths, self.spec, max_total_read_bytes=3800)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('total_budget', {f['rule'] for f in report['findings']})
        self.assertIn('logical_read_bytes', report['config'])
        self.assertGreater(report['config']['logical_read_bytes'], 0)

    def test_cleanup_time_exhaustion_is_error_and_preserves_original_finding(self):
        self.write()
        from mergeproof.budget import BudgetExceeded

        original_cleanup = tempfile.TemporaryDirectory.cleanup

        def cleanup_failure(self, *args, **kwargs):
            original_cleanup(self, *args, **kwargs)
            raise BudgetExceeded('max_seconds exhausted')

        with mock.patch('mergeproof.io.tempfile.TemporaryDirectory.cleanup', new=cleanup_failure):
            report = verify(*self.paths, self.spec)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('total_budget', {f['rule'] for f in report['findings']})

        original_close = __import__('mergeproof.io', fromlist=['_close_best_effort'])._close_best_effort

        def close_failure(fds):
            error = original_close(fds)
            return OSError('cleanup failed')

        with mock.patch('mergeproof.io._close_best_effort', side_effect=close_failure):
            report = verify(*self.paths, self.spec)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('logical_read_bytes', report['config'])

    def test_cleanup_failure_does_not_mask_snapshot_exception(self):
        self.write()
        verify_module = importlib.import_module('mergeproof.verify')

        @contextmanager
        def broken(paths, chunk_bytes, budget, preflight=None):
            raise SnapshotError('original snapshot failure')
            yield

        with mock.patch.object(verify_module, 'snapshot_inputs', side_effect=broken), \
                mock.patch('mergeproof.io.tempfile.TemporaryDirectory.cleanup', side_effect=OSError('cleanup')):
            report = verify(*self.paths, self.spec)
        self.assertEqual(report['status'], 'ERROR')
        self.assertIn('original snapshot failure', [f['detail'] for f in report['findings']])

    def test_budgets_are_recorded_and_validated(self):
        self.write()
        report = verify(*self.paths, self.spec)
        for name in ('max_total_bytes', 'max_total_elements', 'max_total_read_bytes', 'max_seconds'):
            self.assertGreater(report['config'][name], 0)
        for name in ('max_total_bytes', 'max_total_elements', 'max_total_read_bytes', 'max_seconds'):
            for value in (0, -1, True, float('inf')):
                with self.subTest(name=name, value=value):
                    bad = verify(*self.paths, self.spec, **{name: value})
                    self.assertEqual(bad['status'], 'ERROR')

    def test_path_helpers_never_read_beyond_remaining_budget(self):
        from mergeproof.budget import Budget, BudgetExceeded
        from mergeproof.io import compare_raw
        from mergeproof.manifest import read_json

        left, right = self.root / 'left.bin', self.root / 'right.bin'
        left.write_bytes(b'12345678')
        right.write_bytes(b'12345678')
        info = {'data_offsets': [0, 8]}
        budget = Budget(max_total_bytes=1024, max_total_elements=1024,
                        max_total_read_bytes=1, max_seconds=5)
        with self.assertRaises(BudgetExceeded):
            compare_raw(left, right, info, info, 0, 0, chunk_bytes=8, budget=budget)
        self.assertEqual(budget.read_bytes, 0)

        manifest = self.root / 'tiny.json'
        manifest.write_bytes(b'not-json')
        budget = Budget(max_total_bytes=1024, max_total_elements=1024,
                        max_total_read_bytes=1, max_seconds=5)
        with self.assertRaises((ValueError, BudgetExceeded)):
            read_json(manifest, budget=budget)
        self.assertEqual(budget.read_bytes, 1)

    def test_existing_tile_and_exact_term_limits_still_work(self):
        self.write()
        tile = verify(*self.paths, self.spec, block_size=128, max_working_bytes=4096)
        self.assertEqual(tile['status'], 'ERROR')
        exact = verify(*self.paths, self.spec, atol=0, rtol=0, max_exact_terms=0)
        self.assertEqual(exact['status'], 'INDETERMINATE')
        self.assertIn('unresolved_elements', {f['rule'] for f in exact['findings']})


if __name__ == '__main__':
    unittest.main()
