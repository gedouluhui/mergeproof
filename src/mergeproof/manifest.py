"""The intentionally narrow, explicit merge contract."""
import json
import math
import re
from pathlib import Path


class Unsupported(ValueError):
    pass


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def read_json(path, limit=2 * 1024 * 1024, budget=None):
    if hasattr(path, 'fd') and hasattr(path, 'size'):
        from .io import read_at
        if path.size > limit:
            raise ValueError('JSON size limit exceeded')
        raw = read_at(path, 0, path.size, budget)
    else:
        with Path(path).open('rb') as stream:
            if budget is not None:
                budget.check_time()
                request = budget.read_allowance(limit + 1)
            else:
                request = limit + 1
            raw = stream.read(request)
            if budget is not None:
                budget.read(len(raw))
        if len(raw) > limit:
            raise ValueError('JSON size limit exceeded')
    return json.loads(raw, object_pairs_hook=unique_object)


def finite_number(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError(name + ' must be finite and numeric')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(name + ' must be finite and numeric')
    if value < 0 or (positive and value == 0):
        raise ValueError(name + ' is outside its permitted range')
    return float(value)


def load_manifest(path, budget=None):
    data = read_json(path, budget=budget)
    if not isinstance(data, dict) or set(data) != {'schema_version', 'variant', 'targets'}:
        raise ValueError('manifest fields must be schema_version, variant, targets')
    if type(data['schema_version']) is not int or data['schema_version'] != 1:
        raise ValueError('unsupported manifest schema')
    if data['variant'] != 'standard_linear':
        raise Unsupported('only standard_linear LoRA is supported')
    targets = data['targets']
    if not isinstance(targets, list) or not 1 <= len(targets) <= 10000:
        raise ValueError('manifest needs 1..10000 targets')
    bases: set[str] = set()
    used: set[str] = set()
    for target in targets:
        if not isinstance(target, dict) or set(target) != {'base', 'a', 'b', 'alpha'}:
            raise ValueError('each target needs exactly base, a, b, alpha')
        for key in ('base', 'a', 'b'):
            if not isinstance(target[key], str) or not target[key] or len(target[key]) > 2048:
                raise ValueError('invalid tensor name')
        if target['base'] in bases or target['a'] in used or target['b'] in used or target['a'] == target['b']:
            raise ValueError('tensor mappings must be unique')
        bases.add(target['base'])
        used.update((target['a'], target['b']))
        finite_number(target['alpha'], 'alpha', positive=True)
    return data


_ADAPTER_KEY = re.compile(
    r'^(?P<module>.+)\.lora_(?P<kind>[AB])(?:\.(?P<adapter>[^.]+))?\.weight$')


def _inventory(path):
    if Path(path).suffix.lower() != '.safetensors':
        data = read_json(path)
        if not isinstance(data, dict) or not 1 <= len(data) <= 10000:
            raise ValueError('tensor inventory must contain 1..10000 tensors')
        from .io import DTYPES, MAX_DIMENSION, MAX_RANK
        for name, info in data.items():
            if not isinstance(name, str) or not name or not isinstance(info, dict):
                raise ValueError('invalid tensor inventory entry')
            if not {'dtype', 'shape'} <= set(info) <= {'dtype', 'shape', 'data_offsets'}:
                raise ValueError('inventory descriptors need dtype and shape')
            if not isinstance(info['dtype'], str) or info['dtype'] not in DTYPES:
                raise ValueError('unsupported safetensors dtype')
            shape = info['shape']
            if not isinstance(shape, list) or len(shape) > MAX_RANK:
                raise ValueError('invalid tensor shape')
            if any(type(value) is not int or not 0 <= value <= MAX_DIMENSION for value in shape):
                raise ValueError('invalid tensor dimension')
        return data
    from .io import header
    return header(path)[0]


def _pattern_value(config, field, module, default, *, rank=False):
    patterns = config.get(field, {})
    if patterns is None:
        patterns = {}
    if not isinstance(patterns, dict):
        raise ValueError(field + ' must be an object')
    matches = []
    for suffix, value in patterns.items():
        if not isinstance(suffix, str) or not suffix or any(char in suffix for char in '.*+?[](){}|^$\\'):
            raise ValueError(field + ' accepts only literal module suffixes')
        if _target_matches(module, suffix):
            matches.append(value)
    if len(matches) > 1:
        raise ValueError('ambiguous ' + field + ' for ' + module)
    value = matches[0] if matches else default
    if rank:
        if type(value) is not int or value <= 0:
            raise ValueError(field + ' rank must be a positive integer')
    else:
        finite_number(value, field, positive=True)
    return value


def _target_matches(module, target):
    return module == target or module.endswith('.' + target)


def _validate_peft_config(config):
    if config.get('peft_type', 'LORA') != 'LORA':
        raise Unsupported('only PEFT LORA configs are supported')
    for field in ('use_rslora', 'use_dora', 'lora_bias'):
        if config.get(field, False) not in (False, None):
            raise Unsupported(field + ' is not supported by standard_linear')
    if config.get('fan_in_fan_out', False) not in (False, None):
        raise Unsupported('fan_in_fan_out=true transposed weight storage is not supported by standard_linear')
    if config.get('bias', 'none') != 'none':
        raise Unsupported('only bias="none" is supported')
    if config.get('init_lora_weights', True) not in (True, False, 'gaussian'):
        raise Unsupported('modified-base LoRA initialization is not supported')
    for field in ('loftq_config', 'alora_invocation_tokens', 'runtime_config'):
        if config.get(field) not in (None, {}, []):
            raise Unsupported(field + ' is not supported by standard_linear')


def build_manifest(config_path, base_inventory, adapter_inventory):
    """Derive an explicit standard Linear manifest without inferring missing keys."""
    config = read_json(config_path)
    if not isinstance(config, dict):
        raise ValueError('adapter config must be a JSON object')
    _validate_peft_config(config)
    base = _inventory(base_inventory)
    adapter = _inventory(adapter_inventory)
    if any(info['dtype'] != 'F32' for info in base.values()):
        raise Unsupported('manifest generation accepts only FP32 base tensors')
    targets_config = config.get('target_modules')
    if isinstance(targets_config, str):
        raise Unsupported('target_modules must be a list of literal suffixes, not a regex string')
    if (not isinstance(targets_config, list) or not targets_config
            or any(not isinstance(value, str) or not value for value in targets_config)):
        raise ValueError('target_modules must contain nonempty module names')
    if any(any(char in value for char in '.*+?[](){}|^$\\') for value in targets_config):
        raise Unsupported('target_modules regex matching is not supported')
    default_rank = config.get('r')
    if type(default_rank) is not int or default_rank <= 0:
        raise ValueError('r must be a positive integer')
    alpha = config.get('lora_alpha')
    finite_number(alpha, 'lora_alpha', positive=True)
    pairs: dict[tuple[str, str], dict[str, str]] = {}
    for key, info in adapter.items():
        match = _ADAPTER_KEY.fullmatch(key)
        if match is None:
            raise ValueError('unsupported adapter tensor: ' + key)
        identity = (match['module'], match['adapter'] or '')
        pair = pairs.setdefault(identity, {})
        if match['kind'] in pair:
            raise ValueError('duplicate LoRA adapter pair')
        pair[match['kind']] = key
        if info['dtype'] != 'F32' or len(info['shape']) != 2:
            raise Unsupported('manifest generation accepts only 2-D FP32 Linear LoRA tensors')
    result = []
    used = set()
    for (module, _), pair in sorted(pairs.items()):
        if set(pair) != {'A', 'B'}:
            raise ValueError('incomplete LoRA adapter pair')
        akey, bkey = pair['A'], pair['B']
        exact = module + '.weight'
        if exact in base:
            if not any(_target_matches(exact[:-7], target) for target in targets_config):
                raise ValueError('Linear target is not selected by target_modules: ' + exact)
            candidates = [exact]
        else:
            candidates = [key for key, info in base.items()
                          if key.endswith('.weight') and info['dtype'] == 'F32' and len(info['shape']) == 2
                          and (module == key[:-7] or module.endswith('.' + key[:-7]))
                          and any(_target_matches(key[:-7], target) for target in targets_config)]
        if len(candidates) != 1:
            raise ValueError('missing or ambiguous Linear target for ' + module)
        bkey_target = candidates[0]
        rows, cols = base[bkey_target]['shape']
        rank, acols = adapter[akey]['shape']
        brows, brank = adapter[bkey]['shape']
        expected_rank = _pattern_value(config, 'rank_pattern', bkey_target[:-7], default_rank, rank=True)
        target_alpha = _pattern_value(config, 'alpha_pattern', bkey_target[:-7], alpha)
        if (min(rows, cols, rank, acols, brows, brank) <= 0 or acols != cols
                or brows != rows or brank != rank or rank != expected_rank):
            raise ValueError('invalid Linear LoRA dimensions or rank for ' + bkey_target)
        if bkey_target in used:
            raise ValueError('multiple adapter pairs resolve to one Linear target')
        used.add(bkey_target)
        result.append({'base': bkey_target, 'a': akey, 'b': bkey, 'alpha': target_alpha})
    selected = {key for key in base if key.endswith('.weight')
                and any(_target_matches(key[:-7], target) for target in targets_config)}
    missing = sorted(selected - used)
    if missing:
        raise ValueError('selected Linear targets are missing LoRA adapter pairs: ' + ', '.join(missing))
    if not result:
        raise ValueError('no standard Linear LoRA adapter pairs found')
    return {'schema_version': 1, 'variant': 'standard_linear', 'targets': result}
