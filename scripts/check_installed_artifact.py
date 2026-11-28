#!/usr/bin/env python3
"""Prove wheel provenance, site-packages imports and installed demo outside checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from urllib.parse import unquote, urlparse
try:
    import tomllib
except ImportError:
    import tomli as tomllib


def _wheel_url(path):
    parsed = urlparse(path)
    if parsed.scheme != 'file' or parsed.netloc not in ('', 'localhost'):
        raise ValueError('wheel provenance is not a local file')
    value = unquote(parsed.path)
    if os.name == 'nt' and len(value) > 2 and value[0] == '/' and value[2] == ':':
        value = value[1:]
    return Path(value).resolve()


def check_installed(checkout, workdir, *, wheel, python=sys.executable, env=None):
    checkout = Path(checkout).resolve()
    workdir = Path(workdir).resolve()
    wheel = Path(wheel).resolve()
    if workdir == checkout or checkout in workdir.parents:
        raise ValueError('installed artifact work directory must be outside checkout')
    env = dict(os.environ if env is None else env)
    env.pop('PYTHONHOME', None)
    if env.get('PYTHONPATH'):
        raise ValueError('installed artifact gate requires an empty PYTHONPATH')
    probe = (
        'import hashlib, importlib.metadata as md, json, mergeproof, pathlib, sys, sysconfig; '
        'p=pathlib.Path(mergeproof.__file__).resolve(); '
        'd=md.distribution("mergeproof"); '
        'direct=json.loads(d.read_text("direct_url.json")); '
        'print(json.dumps({"file":str(p),"version":mergeproof.__version__,'
        '"site":str(pathlib.Path(sysconfig.get_paths()["purelib"]).resolve()),'
        '"direct_url":direct,"installer":d.read_text("INSTALLER")}))'
    )
    try:
        result = subprocess.run([str(python), '-c', probe], cwd=workdir, env=env,
                                text=True, capture_output=True, check=True)
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        raise ValueError('installed import/provenance probe failed') from exc
    info = json.loads(result.stdout)
    module = Path(info['file']).resolve()
    site_packages = Path(info['site']).resolve()
    if module == checkout or checkout in module.parents:
        raise ValueError('import resolved inside checkout')
    if site_packages == checkout or checkout in site_packages.parents or site_packages not in module.parents:
        raise ValueError('import is not from external site-packages')
    project = tomllib.loads((checkout / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    if info['version'] != project['version'] or (info['installer'] or '').strip() != 'pip':
        raise ValueError('unexpected installed distribution')
    direct = info['direct_url']
    if direct.get('dir_info', {}).get('editable') or _wheel_url(direct.get('url', '')) != wheel:
        raise ValueError('installed distribution did not come from the requested wheel')
    expected = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if direct.get('archive_info', {}).get('hashes', {}).get('sha256') != expected:
        raise ValueError('installed wheel provenance hash mismatch')
    output = workdir / 'demo'
    result = subprocess.run([str(python), '-m', 'mergeproof', 'demo', '--output', str(output)],
                            cwd=workdir, env=env, text=True, capture_output=True, check=True)
    statuses = json.loads(result.stdout)
    if statuses != {'good': 'PASS', 'bad': 'FAIL'}:
        raise ValueError('installed demo returned unexpected statuses')
    for case, expected_status in statuses.items():
        report = json.loads((output / (case + '.json')).read_text(encoding='utf-8'))
        if report['status'] != expected_status:
            raise ValueError('installed demo report status mismatch')
    return statuses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--wheel', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        statuses = check_installed(args.checkout, args.workdir, wheel=args.wheel)
    except (ValueError, OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print('installed-artifact: ' + str(exc), file=sys.stderr)
        return 1
    print('installed-artifact: OK (' + json.dumps(statuses, sort_keys=True) + ')')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
