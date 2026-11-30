"""Optional end-to-end check against a real PEFT merge; explicit runner covers CI."""
import json
from pathlib import Path
import tempfile
import unittest

from safetensors.numpy import save_file

import mergeproof
import mergeproof.manifest as manifest_module

from peft_case import build_case, missing_dependencies

MISSING = missing_dependencies()


@unittest.skipIf(MISSING, 'optional integration dependencies missing: ' + ', '.join(MISSING))
class PeftIntegrationTests(unittest.TestCase):
    def check_rank(self, rank, block_size):
        with tempfile.TemporaryDirectory() as tmp:
            case = build_case(tmp, rank)
            self.assertGreater(case['max_update'], 0.0, 'the fixture must contain a nonzero LoRA update')
            arguments = dict(block_size=block_size)
            good = mergeproof.verify(case['base'], case['adapter'], case['merged'], case['manifest'], **arguments)
            wrong = mergeproof.verify(case['base'], case['adapter'], case['merged'], case['wrong_manifest'], **arguments)
            swapped = mergeproof.verify(case['base'], case['adapter'], case['merged'], case['swapped_manifest'], **arguments)
            unchanged = mergeproof.verify(case['base'], case['adapter'], case['unchanged'], case['manifest'], **arguments)
            return good, wrong, swapped, unchanged

    def test_ranks_one_four_eight(self):
        for rank in (1, 4, 8):
            for block_size in (2, 128):
                with self.subTest(rank=rank, block_size=block_size):
                    good, wrong, swapped, unchanged = self.check_rank(rank, block_size)
                    self.assertEqual(good['status'], 'PASS', good['findings'])
                    self.assertEqual(wrong['status'], 'FAIL', wrong['findings'])
                    self.assertEqual(swapped['status'], 'FAIL', swapped['findings'])
                    self.assertEqual(unchanged['status'], 'FAIL', unchanged['findings'])
                    self.assertEqual(good['summary']['targets_checked'], 2)
                    self.assertEqual(good['summary']['unresolved_elements'], 0)
                    self.assertEqual(good['summary']['non_targets_checked'], 2)
                    self.assertIn('merge_mismatch', {f['rule'] for f in wrong['findings']})
                    self.assertIn('merge_mismatch', {f['rule'] for f in swapped['findings']})
                    self.assertIn('merge_mismatch', {f['rule'] for f in unchanged['findings']})
    def test_rejects_real_peft_conv1d_at_ranks_one_four_eight(self):
        import torch
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from transformers.pytorch_utils import Conv1D

        class TinyConv1DBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = Conv1D(12, 16)

            def forward(self, value):
                return self.q_proj(value)

        def as_numpy(state):
            return {name: value.detach().cpu().contiguous().numpy()
                    for name, value in state.items()}

        for rank in (1, 4, 8):
            with self.subTest(rank=rank), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                torch.manual_seed(2000 + rank)
                model = TinyConv1DBlock()
                base = {name: value.detach().clone() for name, value in model.state_dict().items()}
                wrapped = get_peft_model(model, LoraConfig(
                    r=rank, lora_alpha=rank, target_modules=['q_proj'],
                    lora_dropout=0., bias='none'))
                config_data = wrapped.peft_config['default'].to_dict()
                config_data['target_modules'] = ['q_proj']
                self.assertTrue(config_data['fan_in_fan_out'])
                adapter = get_peft_model_state_dict(wrapped)
                merged = wrapped.merge_and_unload(safe_merge=True)
                self.assertEqual(tuple(base['q_proj.weight'].shape), (16, 12))
                self.assertEqual(tuple(adapter[
                    'base_model.model.q_proj.lora_A.weight'].shape), (rank, 16))
                self.assertEqual(tuple(adapter[
                    'base_model.model.q_proj.lora_B.weight'].shape), (12, rank))
                self.assertEqual(tuple(merged.state_dict()['q_proj.weight'].shape), (16, 12))
                save_file(as_numpy(base), str(root / 'base.safetensors'))
                save_file(as_numpy(adapter), str(root / 'adapter.safetensors'))
                config = root / 'adapter_config.json'
                config.write_text(json.dumps(config_data), encoding='utf-8')

                with self.assertRaises(ValueError) as caught:
                    manifest_module.build_manifest(config, root / 'base.safetensors',
                                                   root / 'adapter.safetensors')
                self.assertIsInstance(caught.exception, manifest_module.Unsupported)
                self.assertRegex(str(caught.exception), 'fan_in_fan_out.*transposed')


if __name__ == '__main__':
    unittest.main()
