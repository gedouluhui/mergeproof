"""Manifest generation from PEFT configuration and real tensor inventories."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

import mergeproof.manifest as manifest_module


class ManifestGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write_json(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def save_tensors(self, name, tensors):
        path = self.root / name
        save_file(tensors, str(path))
        return path

    def test_derives_standard_linear_target_from_real_inventories(self):
        base = self.save_tensors('base.safetensors', {
            'model.layers.0.q_proj.weight': np.zeros((3, 2), dtype=np.float32),
            'model.layers.0.q_proj.bias': np.zeros(3, dtype=np.float32),
        })
        adapter = self.save_tensors('adapter.safetensors', {
            'base_model.model.model.layers.0.q_proj.lora_A.default.weight':
                np.zeros((4, 2), dtype=np.float32),
            'base_model.model.model.layers.0.q_proj.lora_B.default.weight':
                np.zeros((3, 4), dtype=np.float32),
        })
        config = self.write_json('adapter_config.json', {
            'peft_type': 'LORA', 'r': 4, 'lora_alpha': 8,
            'target_modules': ['q_proj'], 'bias': 'none',
            'use_rslora': False, 'use_dora': False,
        })

        manifest = manifest_module.build_manifest(config, base, adapter)

        self.assertEqual(manifest, {
            'schema_version': 1,
            'variant': 'standard_linear',
            'targets': [{
                'base': 'model.layers.0.q_proj.weight',
                'a': 'base_model.model.model.layers.0.q_proj.lora_A.default.weight',
                'b': 'base_model.model.model.layers.0.q_proj.lora_B.default.weight',
                'alpha': 8,
            }],
        })

    def test_json_inventories_apply_suffix_rank_and_alpha_patterns(self):
        base = self.write_json('base.json', {
            'model.layers.0.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
            'model.layers.0.o_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        adapter = self.write_json('adapter.json', {
            'base_model.model.model.layers.0.q_proj.lora_A.default.weight':
                {'dtype': 'F32', 'shape': [2, 2]},
            'base_model.model.model.layers.0.q_proj.lora_B.default.weight':
                {'dtype': 'F32', 'shape': [3, 2]},
            'base_model.model.model.layers.0.o_proj.lora_A.default.weight':
                {'dtype': 'F32', 'shape': [4, 2]},
            'base_model.model.model.layers.0.o_proj.lora_B.default.weight':
                {'dtype': 'F32', 'shape': [3, 4]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 8, 'target_modules': ['q_proj', 'o_proj'],
            'rank_pattern': {'o_proj': 4}, 'alpha_pattern': {'q_proj': 12},
        })

        manifest = manifest_module.build_manifest(config, base, adapter)

        self.assertEqual([(target['base'], target['alpha']) for target in manifest['targets']], [
            ('model.layers.0.o_proj.weight', 8),
            ('model.layers.0.q_proj.weight', 12),
        ])
        self.assertEqual(manifest['targets'][0]['a'],
                         'base_model.model.model.layers.0.o_proj.lora_A.default.weight')

    def test_rejects_ambiguous_suffix_target_instead_of_guessing(self):
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
            'encoder.model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        adapter = self.write_json('adapter.json', {
            'base_model.model.encoder.model.q_proj.lora_A.default.weight':
                {'dtype': 'F32', 'shape': [2, 2]},
            'base_model.model.encoder.model.q_proj.lora_B.default.weight':
                {'dtype': 'F32', 'shape': [3, 2]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 2, 'target_modules': ['q_proj'],
        })

        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            manifest_module.build_manifest(config, base, adapter)

    def test_rejects_transposed_weight_storage(self):
        # PEFT stores fan_in_fan_out weights as (in_features, out_features) and
        # applies W - (B A)^T, so a manifest that says W - W_base ~ (alpha/r) B A
        # describes a different update. These shapes are deliberately
        # self-consistent under the transposed reading (base [16, 12], A [2, 12],
        # B [16, 2]), so the dimension checks alone accept them; only the explicit
        # fan_in_fan_out rejection stands between this config and a wrong manifest.
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [16, 12]},
        })
        adapter = self.write_json('adapter.json', {
            'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [2, 12]},
            'base_model.model.q_proj.lora_B.weight': {'dtype': 'F32', 'shape': [16, 2]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 2, 'target_modules': ['q_proj'],
            'fan_in_fan_out': True,
        })

        with self.assertRaises(ValueError) as caught:
            manifest_module.build_manifest(config, base, adapter)
        self.assertIsInstance(caught.exception, manifest_module.Unsupported)
        self.assertRegex(str(caught.exception), 'fan_in_fan_out.*transposed')

    def test_rejects_unsupported_peft_variants(self):
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        adapter = self.write_json('adapter.json', {
            'base_model.model.q_proj.lora_A.default.weight': {'dtype': 'F32', 'shape': [2, 2]},
            'base_model.model.q_proj.lora_B.default.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        for index, variant in enumerate((
                {'use_rslora': True}, {'use_dora': True}, {'bias': 'all'},
                {'lora_bias': True}, {'peft_type': 'IA3'}, {'init_lora_weights': 'pissa'})):
            with self.subTest(variant=variant):
                config = self.write_json(f'config-{index}.json', {
                    'r': 2, 'lora_alpha': 2, 'target_modules': ['q_proj'], **variant,
                })
                with self.assertRaises(manifest_module.Unsupported):
                    manifest_module.build_manifest(config, base, adapter)

    def test_rejects_overflowing_alpha_as_a_structured_input_error(self):
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        adapter = self.write_json('adapter.json', {
            'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [2, 2]},
            'base_model.model.q_proj.lora_B.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 10 ** 1000, 'target_modules': ['q_proj'],
        })

        with self.assertRaises(ValueError):
            manifest_module.build_manifest(config, base, adapter)

    def test_rejects_non_fp32_and_unselected_base_targets(self):
        adapter = self.write_json('adapter.json', {
            'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [2, 2]},
            'base_model.model.q_proj.lora_B.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 2, 'target_modules': ['q_proj'],
        })
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F16', 'shape': [3, 2]},
        })
        with self.assertRaises(manifest_module.Unsupported):
            manifest_module.build_manifest(config, base, adapter)
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 2, 'target_modules': ['o_proj'],
        })
        with self.assertRaises(ValueError):
            manifest_module.build_manifest(config, base, adapter)

    def test_rejects_regex_target_modules_instead_of_interpreting_them(self):
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        adapter = self.write_json('adapter.json', {
            'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [2, 2]},
            'base_model.model.q_proj.lora_B.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        for index, target_modules in enumerate(('.*q_proj', 'all-linear', 'q_proj')):
            with self.subTest(target_modules=target_modules):
                config = self.write_json(f'regex-config-{index}.json', {
                    'r': 2, 'lora_alpha': 2, 'target_modules': target_modules,
                })
                with self.assertRaises(manifest_module.Unsupported):
                    manifest_module.build_manifest(config, base, adapter)

    def test_rejects_missing_pair_for_selected_base_tensor(self):
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
            'model.o_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        adapter = self.write_json('adapter.json', {
            'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [2, 2]},
            'base_model.model.q_proj.lora_B.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 2, 'target_modules': ['q_proj', 'o_proj'],
        })

        with self.assertRaisesRegex(ValueError, 'missing.*o_proj.weight'):
            manifest_module.build_manifest(config, base, adapter)

    def test_allows_non_selected_base_tensors(self):
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
            'model.o_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
            'model.o_proj.bias': {'dtype': 'F32', 'shape': [3]},
        })
        adapter = self.write_json('adapter.json', {
            'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [2, 2]},
            'base_model.model.q_proj.lora_B.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 2, 'target_modules': ['q_proj'],
        })

        manifest = manifest_module.build_manifest(config, base, adapter)

        self.assertEqual([target['base'] for target in manifest['targets']],
                         ['model.q_proj.weight'])

    def test_rejects_incomplete_pairs_rank_drift_and_extra_adapter_tensors(self):
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 2, 'target_modules': ['q_proj'],
        })
        cases = (
            {'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [2, 2]}},
            {'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [1, 2]},
             'base_model.model.q_proj.lora_B.weight': {'dtype': 'F32', 'shape': [3, 1]}},
            {'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [2, 2]},
             'base_model.model.q_proj.lora_B.weight': {'dtype': 'F32', 'shape': [3, 2]},
             'base_model.model.q_proj.bias': {'dtype': 'F32', 'shape': [3]}},
        )
        for index, tensors in enumerate(cases):
            with self.subTest(case=index):
                adapter = self.write_json(f'invalid-adapter-{index}.json', tensors)
                with self.assertRaises(ValueError):
                    manifest_module.build_manifest(config, base, adapter)

    def test_cli_inventory_aliases_no_clobber_and_unsupported_exit(self):
        base = self.write_json('base.json', {
            'model.q_proj.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        adapter = self.write_json('adapter.json', {
            'base_model.model.q_proj.lora_A.weight': {'dtype': 'F32', 'shape': [2, 2]},
            'base_model.model.q_proj.lora_B.weight': {'dtype': 'F32', 'shape': [3, 2]},
        })
        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 2, 'target_modules': ['q_proj'],
        })
        output = self.root / 'manifest.json'
        output.write_text('sentinel', encoding='utf-8')
        command = [sys.executable, '-m', 'mergeproof', 'manifest', '--config', str(config),
                   '--base-inventory', str(base), '--adapter-inventory', str(adapter),
                   '--output', str(output)]
        refused = subprocess.run(command, text=True, capture_output=True, encoding='utf-8')
        self.assertEqual(refused.returncode, 2)
        self.assertEqual(json.loads(refused.stdout)['status'], 'ERROR')
        self.assertEqual(output.read_text(encoding='utf-8'), 'sentinel')
        replaced = subprocess.run([*command, '--force'], text=True, capture_output=True, encoding='utf-8')
        self.assertEqual(replaced.returncode, 0, replaced.stdout + replaced.stderr)
        self.assertEqual(json.loads(output.read_text(encoding='utf-8'))['variant'], 'standard_linear')

        config = self.write_json('adapter_config.json', {
            'r': 2, 'lora_alpha': 2, 'target_modules': ['q_proj'], 'use_dora': True,
        })
        unsupported = subprocess.run([*command, '--force'], text=True, capture_output=True, encoding='utf-8')
        self.assertEqual(unsupported.returncode, 4)
        self.assertEqual(json.loads(unsupported.stdout)['status'], 'UNSUPPORTED')

    def test_cli_manifest_verifies_good_merge_and_detects_both_controls(self):
        base_tensors = {
            'model.q_proj.weight': np.array([[1, 2], [3, 4]], dtype=np.float32),
            'model.o_proj.weight': np.array([[5, 6], [7, 8]], dtype=np.float32),
        }
        adapter_tensors = {
            'base_model.model.model.q_proj.lora_A.default.weight':
                np.array([[1, 0]], dtype=np.float32),
            'base_model.model.model.q_proj.lora_B.default.weight':
                np.array([[1], [2]], dtype=np.float32),
            'base_model.model.model.o_proj.lora_A.default.weight':
                np.array([[0, 1]], dtype=np.float32),
            'base_model.model.model.o_proj.lora_B.default.weight':
                np.array([[3], [4]], dtype=np.float32),
        }
        merged_tensors = {
            'model.q_proj.weight': base_tensors['model.q_proj.weight'] + 2 * np.array(
                [[1, 0], [2, 0]], dtype=np.float32),
            'model.o_proj.weight': base_tensors['model.o_proj.weight'] + 2 * np.array(
                [[0, 3], [0, 4]], dtype=np.float32),
        }
        base = self.save_tensors('base.safetensors', base_tensors)
        adapter = self.save_tensors('adapter.safetensors', adapter_tensors)
        merged = self.save_tensors('merged.safetensors', merged_tensors)
        config = self.write_json('adapter_config.json', {
            'r': 1, 'lora_alpha': 2, 'target_modules': ['q_proj', 'o_proj'], 'bias': 'none',
        })
        output = self.root / 'manifest.json'

        generated = subprocess.run([
            sys.executable, '-m', 'mergeproof', 'manifest', '--config', str(config),
            '--base', str(base), '--adapter', str(adapter), '--output', str(output),
        ], text=True, capture_output=True, encoding='utf-8')
        self.assertEqual(generated.returncode, 0, generated.stderr + generated.stdout)
        manifest = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(json.loads(generated.stdout), manifest)
        self.assertEqual(len(manifest['targets']), 2)

        def verify(path):
            result = subprocess.run([
                sys.executable, '-m', 'mergeproof', 'verify', '--base', str(base),
                '--adapter', str(adapter), '--merged', str(merged), '--manifest', str(path),
            ], text=True, capture_output=True, encoding='utf-8')
            return result.returncode, json.loads(result.stdout)

        code, report = verify(output)
        self.assertEqual((code, report['status']), (0, 'PASS'), report['findings'])

        wrong_alpha = json.loads(output.read_text(encoding='utf-8'))
        for target in wrong_alpha['targets']:
            target['alpha'] = 4
        wrong_alpha_path = self.write_json('wrong-alpha.json', wrong_alpha)
        code, report = verify(wrong_alpha_path)
        self.assertEqual((code, report['status']), (1, 'FAIL'), report['findings'])
        self.assertIn('merge_mismatch', {finding['rule'] for finding in report['findings']})

        swapped = json.loads(output.read_text(encoding='utf-8'))
        swapped['targets'][0]['base'], swapped['targets'][1]['base'] = (
            swapped['targets'][1]['base'], swapped['targets'][0]['base'])
        swapped_path = self.write_json('swapped.json', swapped)
        code, report = verify(swapped_path)
        self.assertEqual((code, report['status']), (1, 'FAIL'), report['findings'])
        self.assertIn('merge_mismatch', {finding['rule'] for finding in report['findings']})


if __name__ == '__main__':
    unittest.main()
