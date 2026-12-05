"""Build a genuine PEFT LoRA merge fixture on CPU; optional dependencies only."""
import importlib.util
import json
from pathlib import Path

import mergeproof.manifest as manifest_module

OPTIONAL = ('torch', 'peft')


def missing_dependencies():
    return [name for name in OPTIONAL if importlib.util.find_spec(name) is None]


def build_case(root, rank):
    """Save a genuine two-target PEFT merge, config, generated manifest and controls."""
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors.numpy import save_file

    class TinyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 6)
            self.o_proj = torch.nn.Linear(8, 6)

        def forward(self, value):
            return self.q_proj(value) + self.o_proj(value)

    root = Path(root)
    torch.manual_seed(1000 + rank)
    model = TinyBlock()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0., .1)
    base = {name: value.detach().clone() for name, value in model.state_dict().items()}
    wrapped = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank,
                                               target_modules=['q_proj', 'o_proj'],
                                               lora_dropout=0., bias='none'))
    with torch.no_grad():
        for name, parameter in wrapped.named_parameters():
            if 'lora_A' in name:
                parameter.normal_(0., .1)
            elif 'lora_B' in name:
                parameter.normal_(0., .05)
    adapter = {name: value.detach() for name, value in get_peft_model_state_dict(wrapped).items()}
    merged = wrapped.merge_and_unload(safe_merge=True)
    merged_state = {name: value.detach().clone() for name, value in merged.state_dict().items()}

    def as_numpy(state):
        return {name: value.detach().cpu().contiguous().numpy() for name, value in state.items()}

    save_file(as_numpy(base), str(root / 'base.safetensors'))
    save_file(as_numpy(adapter), str(root / 'adapter.safetensors'))
    save_file(as_numpy(merged_state), str(root / 'merged.safetensors'))
    save_file(as_numpy(base), str(root / 'unchanged.safetensors'))
    config = root / 'adapter_config.json'
    config_data = wrapped.peft_config['default'].to_dict()
    config_data['target_modules'] = sorted(config_data['target_modules'])
    config.write_text(json.dumps(config_data), encoding='utf-8')

    spec = manifest_module.build_manifest(config, root / 'base.safetensors', root / 'adapter.safetensors')
    wrong = json.loads(json.dumps(spec))
    for target in wrong['targets']:
        target['alpha'] = 2 * rank
    swapped = json.loads(json.dumps(spec))
    swapped['targets'][0]['base'], swapped['targets'][1]['base'] = (
        swapped['targets'][1]['base'], swapped['targets'][0]['base'])
    (root / 'manifest.json').write_text(json.dumps(spec), encoding='utf-8')
    (root / 'wrong-alpha.json').write_text(json.dumps(wrong), encoding='utf-8')
    (root / 'swapped-target.json').write_text(json.dumps(swapped), encoding='utf-8')
    update = max((merged_state[name] - base[name]).abs().max().item()
                 for name in ('q_proj.weight', 'o_proj.weight'))
    return {'base': root / 'base.safetensors', 'adapter': root / 'adapter.safetensors',
            'merged': root / 'merged.safetensors', 'unchanged': root / 'unchanged.safetensors',
            'config': config, 'manifest': root / 'manifest.json', 'wrong_manifest': root / 'wrong-alpha.json',
            'swapped_manifest': root / 'swapped-target.json',
            'rank': rank, 'max_update': update}
