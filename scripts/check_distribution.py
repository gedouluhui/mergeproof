#!/usr/bin/env python3
"""Check sdist/wheel allowlists, member safety and exact checkout source bytes."""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile
import zipfile

REQUIRED_DOCS = (
    'README.md', 'README.zh-CN.md', 'CHANGELOG.md', 'SECURITY.md',
    'CONTRIBUTING.md', 'CODE_OF_CONDUCT.md', 'LICENSE', 'pyproject.toml', 'MANIFEST.in',
    'docs/IMPLEMENTATION.md', 'docs/verification.json', 'docs/verification-0.2.0.json',
)


def safe_name(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or '\\' in name:
        raise ValueError('unsafe archive member: ' + name)
    if any(part in {'.git', '.superpowers', 'artifacts', 'build', 'dist', '__pycache__'}
           for part in path.parts):
        raise ValueError('private or local archive member: ' + name)
    if path.suffix in {'.pyc', '.pyo'}:
        raise ValueError('compiled archive member: ' + name)
    return path.as_posix()


def sdist_members(path):
    result = {}
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            name = safe_name(member.name)
            if member.isdir():
                continue
            if name in result:
                raise ValueError('duplicate archive member: ' + name)
            if member.issym() or member.islnk() or not member.isfile():
                raise ValueError('non-regular archive member: ' + name)
            parts = PurePosixPath(name).parts
            if len(parts) < 2:
                raise ValueError('sdist member outside project root: ' + name)
            relative = PurePosixPath(*parts[1:]).as_posix()
            if relative in result:
                raise ValueError('duplicate archive member: ' + relative)
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError('unreadable archive member: ' + name)
            result[relative] = stream.read()
    return result


def wheel_members(path):
    result = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            name = safe_name(member.filename)
            if name in result:
                raise ValueError('duplicate archive member: ' + name)
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode) or member.is_dir():
                raise ValueError('non-regular archive member: ' + name)
            result[name] = archive.read(member)
    return result


def check_archives(sdist, wheel, checkout):
    checkout = Path(checkout)
    source = sdist_members(sdist)
    packaged = wheel_members(wheel)
    required = {path.relative_to(checkout).as_posix(): path.read_bytes()
                for folder in ('src', 'tests', 'scripts')
                for path in (checkout / folder).rglob('*.py')}
    required.update({name: (checkout / name).read_bytes() for name in REQUIRED_DOCS})
    for name, expected in required.items():
        if name not in source:
            raise ValueError('sdist missing required file: ' + name)
        if source[name] != expected:
            raise ValueError('sdist bytes differ from checkout: ' + name)
        if name.startswith('src/'):
            wheel_name = name.removeprefix('src/')
            if wheel_name not in packaged or packaged[wheel_name] != expected:
                raise ValueError('wheel source missing or differs: ' + name)
    allowed_sdist = set(required) | {'PKG-INFO', 'setup.cfg'}
    for name in source:
        if name not in allowed_sdist and not name.startswith('src/mergeproof.egg-info/'):
            raise ValueError('unexpected sdist member: ' + name)
    for name in packaged:
        if not (name.startswith('mergeproof/') or name.endswith('.dist-info/METADATA')
                or name.endswith('.dist-info/WHEEL') or name.endswith('.dist-info/RECORD')
                or name.endswith('.dist-info/entry_points.txt') or name.endswith('.dist-info/top_level.txt')
                or name.endswith('.dist-info/licenses/LICENSE')):
            raise ValueError('unexpected wheel member: ' + name)
    return len(required)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdist', required=True, type=Path)
    parser.add_argument('--wheel', required=True, type=Path)
    parser.add_argument('--checkout', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    try:
        count = check_archives(args.sdist, args.wheel, args.checkout)
    except (ValueError, OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print('distribution: ' + str(exc), file=sys.stderr)
        return 1
    print(f'distribution: OK ({count} required files byte-match checkout)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
