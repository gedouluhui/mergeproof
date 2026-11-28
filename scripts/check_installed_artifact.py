#!/usr/bin/env python3
"""Prove imports use an installation and run the installed demo outside checkout."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check_installed(checkout, workdir, *, python=sys.executable, env=None):
    checkout = Path(checkout).resolve()
    workdir = Path(workdir).resolve()
    if workdir == checkout or checkout in workdir.parents:
        raise ValueError('installed artifact work directory must be outside checkout')
    env = dict(os.environ if env is None else env)
    env.pop('PYTHONHOME', None)
    # The caller installs the wheel into a clean environment. An inherited
    # PYTHONPATH is allowed only so the unit test can supply a tiny fake install;
    # CI explicitly removes it before installing and running the real wheel.
    probe = (
        'import json, mergeproof, pathlib, sys; '
        'p=pathlib.Path(mergeproof.__file__).resolve(); '
        'print(json.dumps({"file":str(p),"version":mergeproof.__version__}))'
    )
    try:
        result = subprocess.run([str(python), '-c', probe], cwd=workdir, env=env,
                                text=True, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        raise ValueError('installed import probe failed') from exc
    info = json.loads(result.stdout)
    module = Path(info['file']).resolve()
    source = checkout / 'src'
    if module == source or source in module.parents:
        raise ValueError('import resolved to checkout src')
    if info['version'] != '0.2.0':
        raise ValueError('unexpected installed version')
    output = workdir / 'demo'
    result = subprocess.run([str(python), '-m', 'mergeproof', 'demo', '--output', str(output)],
                            cwd=workdir, env=env, text=True, capture_output=True, check=True)
    statuses = json.loads(result.stdout)
    if statuses != {'good': 'PASS', 'bad': 'FAIL'}:
        raise ValueError('installed demo returned unexpected statuses')
    for case, expected in statuses.items():
        report = json.loads((output / (case + '.json')).read_text(encoding='utf-8'))
        if report['status'] != expected:
            raise ValueError('installed demo report status mismatch')
    return statuses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--workdir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        statuses = check_installed(args.checkout, args.workdir)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print('installed-artifact: ' + str(exc), file=sys.stderr)
        return 1
    print('installed-artifact: OK (' + json.dumps(statuses, sort_keys=True) + ')')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
