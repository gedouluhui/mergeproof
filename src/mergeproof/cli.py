"""Small public CLI, with no remote services or credential requirements."""
import argparse
import json
import sys
from pathlib import Path

from .budget import DEFAULTS
from .io import PublicationError, atomic_write, publish_reports, validate_outputs
from .manifest import Unsupported, build_manifest
from .report import to_html
from .verify import verify

EXIT_CODES = {'PASS': 0, 'FAIL': 1, 'ERROR': 2, 'INDETERMINATE': 3, 'UNSUPPORTED': 4}


class StructuredParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def demo(output):
    import numpy as np
    from safetensors.numpy import save_file
    out = Path(output)
    if out.exists():
        raise ValueError('demo output must be a new directory')
    out.mkdir(parents=False)
    base = np.array([[10, 20], [30, 40]], dtype='float32')
    a, b = np.array([[1, 2]], dtype='float32'), np.array([[3], [4]], dtype='float32')
    save_file({'layer.weight': base}, str(out / 'base.safetensors'))
    save_file({'A': a, 'B': b}, str(out / 'adapter.safetensors'))
    save_file({'layer.weight': base + b @ a}, str(out / 'good.safetensors'))
    save_file({'layer.weight': base + 2 * (b @ a)}, str(out / 'bad.safetensors'))
    spec = {'schema_version': 1, 'variant': 'standard_linear',
            'targets': [{'base': 'layer.weight', 'a': 'A', 'b': 'B', 'alpha': 1.0}]}
    atomic_write(out / 'manifest.json', json.dumps(spec, indent=2))
    statuses = {}
    for case in ('good', 'bad'):
        r = verify(out / 'base.safetensors', out / 'adapter.safetensors',
                   out / (case + '.safetensors'), out / 'manifest.json')
        publish_reports([(out / (case + '.json'), json.dumps(r, indent=2, allow_nan=False)),
                         (out / (case + '.html'), to_html(r))])
        statuses[case] = r['status']
    return statuses


def main(argv=None):
    parser = StructuredParser(description='Independently verify declared FP32 Linear LoRA merge artifacts.')
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('verify', help='verify three local safetensors files against an explicit manifest')
    for name in ('base', 'adapter', 'merged', 'manifest'):
        check.add_argument('--' + name, required=True)
    check.add_argument('--json')
    check.add_argument('--html')
    check.add_argument('--force', action='store_true', help='replace existing report destinations')
    check.add_argument('--block-size', type=int, default=128)
    check.add_argument('--atol', type=float, default=1e-6)
    check.add_argument('--rtol', type=float, default=1e-5)
    check.add_argument('--max-exact-terms', type=int, default=100000)
    check.add_argument('--max-working-bytes', type=int, default=67108864)
    for name in ('max_total_bytes', 'max_total_elements', 'max_total_read_bytes'):
        check.add_argument('--' + name.replace('_', '-'), type=int, default=DEFAULTS[name])
    check.add_argument('--max-seconds', type=float, default=DEFAULTS['max_seconds'])
    make = sub.add_parser('manifest', help='derive an explicit manifest from PEFT config and tensor inventories')
    make.add_argument('--config', '--adapter-config', dest='config', required=True,
                      help='PEFT adapter_config.json')
    make.add_argument('--base', '--base-inventory', dest='base', required=True,
                      help='base safetensors file or JSON tensor inventory')
    make.add_argument('--adapter', '--adapter-inventory', dest='adapter', required=True,
                      help='adapter safetensors file or JSON tensor inventory')
    make.add_argument('--output', required=True, help='new manifest JSON destination')
    make.add_argument('--force', action='store_true', help='replace an existing manifest explicitly')
    sub.add_parser('demo', help='generate and verify a tiny good/broken example').add_argument('--output', required=True)
    try:
        args = parser.parse_args(argv)
        if args.command == 'demo':
            statuses = demo(args.output)
            print(json.dumps(statuses))
            return 0 if statuses == {'good': 'PASS', 'bad': 'FAIL'} else 2
        if args.command == 'manifest':
            validate_outputs([args.output], [args.config, args.base, args.adapter], force=args.force)
            manifest = build_manifest(args.config, args.base, args.adapter)
            text = json.dumps(manifest, indent=2, ensure_ascii=True, allow_nan=False)
            atomic_write(args.output, text + '\n', force=args.force)
            print(text)
            return 0
        inputs = [args.base, args.adapter, args.merged, args.manifest]
        validate_outputs([args.json, args.html], inputs, force=args.force)
        report = verify(*inputs, block_size=args.block_size, atol=args.atol, rtol=args.rtol,
                        max_exact_terms=args.max_exact_terms,
                        max_working_bytes=args.max_working_bytes,
                        max_total_bytes=args.max_total_bytes,
                        max_total_elements=args.max_total_elements,
                        max_total_read_bytes=args.max_total_read_bytes,
                        max_seconds=args.max_seconds)
        text = json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False)
        reports = []
        if args.json:
            reports.append((args.json, text + '\n'))
        if args.html:
            reports.append((args.html, to_html(report)))
        publish_reports(reports, force=args.force)
        print(text)
        return EXIT_CODES[report['status']]
    except PublicationError as exc:
        error = {'status': 'ERROR', 'error': str(exc),
                 'recovery': [str(path) for path in exc.recovery]}
        print(json.dumps(error))
        return 2
    except Unsupported as exc:
        print(json.dumps({'status': 'UNSUPPORTED', 'error': str(exc)}))
        return 4
    except (ValueError, OSError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        print(json.dumps({'status': 'ERROR', 'error': detail}))
        return 2


if __name__ == '__main__':
    sys.exit(main())
