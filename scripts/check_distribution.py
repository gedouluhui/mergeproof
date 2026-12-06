#!/usr/bin/env python3
"""Strict sdist/wheel allowlists, safe members, provenance metadata and source bytes."""
from __future__ import annotations

import argparse
import base64
import configparser
import csv
import hashlib
import io
import re
import stat
import sys
import tarfile
from collections import Counter
from email.parser import BytesParser
from pathlib import Path, PurePosixPath, PureWindowsPath

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib
import zipfile

REQUIRED_DOCS = (
    'README.md', 'README.zh-CN.md', 'CHANGELOG.md', 'SECURITY.md',
    'CONTRIBUTING.md', 'CODE_OF_CONDUCT.md', 'LICENSE', 'pyproject.toml', 'MANIFEST.in',
    'docs/IMPLEMENTATION.md', 'docs/verification.json', 'docs/verification-0.2.0.json',
)
METADATA_VERSIONS = frozenset({'2.1', '2.2', '2.3', '2.4'})
SINGLETON_METADATA_HEADERS = frozenset({
    'metadata-version', 'name', 'version', 'summary', 'description',
    'description-content-type', 'keywords', 'home-page', 'download-url',
    'author', 'author-email', 'maintainer', 'maintainer-email', 'license',
    'license-expression', 'requires-python',
})
BENIGN_SETUP_CFG = b'[egg_info]\ntag_build = \ntag_date = 0\n\n'
MAX_MEMBER = 16 * 1024 * 1024
MAX_TOTAL = 64 * 1024 * 1024
MAX_MEMBERS = 10_000
MAX_COMPRESSION_RATIO = 100


def safe_name(name):
    windows = PureWindowsPath(name)
    path = PurePosixPath(name)
    if (not name or windows.drive or windows.root or path.is_absolute()
            or '..' in path.parts or '\\' in name or ':' in name):
        raise ValueError('unsafe archive member: ' + name)
    if any(part in {'.git', '.superpowers', 'artifacts', 'build', 'dist', '__pycache__'}
           for part in path.parts):
        raise ValueError('private or local archive member: ' + name)
    if path.suffix in {'.pyc', '.pyo'}:
        raise ValueError('compiled archive member: ' + name)
    return path.as_posix()


def _bounded_size(member, total):
    size = getattr(member, 'size', None)
    if size is None:
        size = member.file_size
    if size > MAX_MEMBER or total + size > MAX_TOTAL:
        raise ValueError('archive member exceeds size limit: ' + member.name)
    compressed = getattr(member, 'compress_size', None)
    if compressed is not None and size and size / max(1, compressed) > MAX_COMPRESSION_RATIO:
        raise ValueError('archive member compression ratio exceeds limit: ' + member.name)


def sdist_members(path):
    result = {}
    roots = set()
    seen = set()
    total = 0
    with tarfile.open(path, 'r:gz') as archive:
        for count, member in enumerate(archive, 1):
            if count > MAX_MEMBERS:
                raise ValueError('archive member count exceeds limit')
            name = safe_name(member.name)
            parts = PurePosixPath(name).parts
            if member.isdir() and len(parts) == 1:
                roots.add(parts[0])
                continue
            if len(parts) < 2:
                raise ValueError('sdist member outside project root: ' + name)
            roots.add(parts[0])
            if len(roots) != 1:
                raise ValueError('inconsistent sdist roots')
            if member.isdir():
                continue
            _bounded_size(member, total)
            total += member.size
            relative = PurePosixPath(*parts[1:]).as_posix()
            folded = relative.casefold()
            if relative in result or folded in seen:
                raise ValueError('duplicate archive member: ' + name)
            seen.add(folded)
            if member.issym() or member.islnk() or not member.isfile():
                raise ValueError('non-regular archive member: ' + name)
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError('unreadable archive member: ' + name)
            result[relative] = stream.read(MAX_MEMBER + 1)
    if Path(path).stat().st_size and total / Path(path).stat().st_size > MAX_COMPRESSION_RATIO:
        raise ValueError('sdist compression ratio exceeds limit')
    return result


def wheel_members(path):
    result = {}
    seen = set()
    total = 0
    with zipfile.ZipFile(path) as archive:
        for count, member in enumerate(archive.infolist(), 1):
            if count > MAX_MEMBERS:
                raise ValueError('archive member count exceeds limit')
            name = safe_name(member.filename)
            if name in result or name.casefold() in seen:
                raise ValueError('duplicate archive member: ' + name)
            seen.add(name.casefold())
            _bounded_size(member, total)
            total += member.file_size
            mode = member.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            if (member.create_system not in (0, 3) or file_type not in (0, stat.S_IFREG)
                    or member.is_dir() or member.flag_bits & 1):
                raise ValueError('non-regular or encrypted archive member: ' + name)
            result[name] = archive.read(member)
    return result


def _dist_info(project):
    distribution = re.sub(r'[-_.]+', '_', project['name']).lower()
    return f"{distribution}-{project['version']}.dist-info"


def _validate_header_bytes(raw, *, body):
    if body:
        separators = [index + 2 for index in (raw.find(b'\r\n\r\n'), raw.find(b'\n\n')) if index >= 0]
        if not separators:
            raise ValueError('metadata header/body separator missing')
        header = raw[:min(separators)]
    else:
        header = raw
    if any(byte < 32 and byte not in (9, 10, 13) or byte == 127 or byte >= 128
           for byte in header):
        raise ValueError('metadata headers must be printable ASCII without controls')
    if b'\r' in header.replace(b'\r\n', b''):
        raise ValueError('metadata headers contain bare CR line endings')


def _metadata(packaged, project, dist_info):
    raw = packaged[dist_info + '/METADATA']
    _validate_header_bytes(raw, body=True)
    message = BytesParser().parsebytes(raw)
    if message.defects:
        raise ValueError('malformed wheel metadata')
    counts = Counter(name.lower() for name, _ in message.raw_items())
    for field in SINGLETON_METADATA_HEADERS:
        if counts[field] > 1:
            raise ValueError('duplicate singleton wheel metadata header: ' + field)
    for field in ('metadata-version', 'name', 'version'):
        if counts[field] != 1:
            raise ValueError('missing or duplicate wheel metadata header: ' + field)
    if message['Metadata-Version'] not in METADATA_VERSIONS:
        raise ValueError('invalid wheel Metadata-Version')
    if message['Name'] != project['name'] or message['Version'] != project['version']:
        raise ValueError('untrusted wheel metadata identity')
    requires_python = message.get_all('Requires-Python', [])
    if len(requires_python) != 1:
        raise ValueError('duplicate or missing wheel Requires-Python')
    if requires_python[0] != project['requires-python']:
        raise ValueError('wheel Python requirement differs from project')
    return message


def _canonical_requirement(value):
    return value.replace("'", '"')


def _check_wheel_metadata(packaged, checkout, project, dist_info):
    message = _metadata(packaged, project, dist_info)
    body = message.get_payload(decode=True).decode('utf-8').replace('\r\n', '\n')
    if body != (checkout / 'README.md').read_text(encoding='utf-8'):
        raise ValueError('wheel metadata body differs from README')
    expected = Counter(_canonical_requirement(value) for value in project['dependencies'])
    for requirement in project.get('optional-dependencies', {}).get('peft', []):
        expected[_canonical_requirement(requirement + '; extra == "peft"')] += 1
    observed = Counter(_canonical_requirement(value) for value in message.get_all('Requires-Dist', []))
    if Counter(observed) != expected or message.get_all('Provides-Extra', []) != ['peft']:
        raise ValueError('wheel dependencies differ from project')
    wheel_raw = packaged[dist_info + '/WHEEL']
    _validate_header_bytes(wheel_raw, body=False)
    wheel = BytesParser().parsebytes(wheel_raw)
    if wheel.defects or wheel.get_payload():
        raise ValueError('malformed wheel WHEEL metadata')
    counts = Counter(name.lower() for name, _ in wheel.raw_items())
    if set(counts) != {'wheel-version', 'generator', 'root-is-purelib', 'tag'}:
        raise ValueError('untrusted wheel WHEEL fields')
    if any(count != 1 for count in counts.values()):
        raise ValueError('duplicate wheel WHEEL field')
    fields = {name.lower(): value for name, value in wheel.items()}
    if (fields['wheel-version'] != '1.0' or fields['root-is-purelib'] != 'true'
            or fields['tag'] != 'py3-none-any' or not fields['generator'].strip()):
        raise ValueError('untrusted wheel tag, purity, version, or generator metadata')
    entry = configparser.ConfigParser()
    entry.optionxform = str
    entry.read_string(packaged[dist_info + '/entry_points.txt'].decode('utf-8'))
    if entry.sections() != ['console_scripts'] or dict(entry['console_scripts']) != {'mergeproof': 'mergeproof.cli:main'}:
        raise ValueError('untrusted wheel entry points')
    if packaged[dist_info + '/top_level.txt'] != b'mergeproof\n':
        raise ValueError('untrusted wheel top-level package')
    if packaged[dist_info + '/licenses/LICENSE'] != (checkout / 'LICENSE').read_bytes():
        raise ValueError('wheel license differs from checkout')


def _check_sdist_metadata(source, packaged, dist_info):
    metadata = packaged[dist_info + '/METADATA']
    for name in ('PKG-INFO', 'src/mergeproof.egg-info/PKG-INFO'):
        if source.get(name) != metadata:
            raise ValueError('sdist metadata differs from wheel: ' + name)
    if source.get('setup.cfg', b'').replace(b'\r\n', b'\n') != BENIGN_SETUP_CFG:
        raise ValueError('untrusted sdist setup.cfg')


def _check_record(packaged, dist_info):
    record = dist_info + '/RECORD'
    rows = list(csv.reader(io.StringIO(packaged[record].decode('utf-8'))))
    if len(rows) != len(packaged) or {row[0] for row in rows} != set(packaged):
        raise ValueError('wheel RECORD inventory mismatch')
    for name, digest, size in rows:
        if len(size) != 0 and (not size.isdigit() or int(size) > MAX_MEMBER):
            raise ValueError('invalid RECORD size')
        if name == record:
            if digest or size:
                raise ValueError('RECORD must not hash itself')
            continue
        value = packaged[name]
        expected = 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b'=').decode()
        if digest != expected or size != str(len(value)):
            raise ValueError('wheel RECORD hash or size mismatch: ' + name)


def check_archives(sdist, wheel, checkout):
    checkout = Path(checkout)
    project = tomllib.loads((checkout / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    dist_info = _dist_info(project)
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
    # py.typed carries the PEP 561 marker; it is the only non-.py file the package ships.
    allowed_sdist |= {'src/mergeproof/py.typed'}
    allowed_sdist |= {'src/mergeproof.egg-info/' + name for name in
                      ('PKG-INFO', 'SOURCES.txt', 'dependency_links.txt', 'entry_points.txt',
                       'requires.txt', 'top_level.txt')}
    for name in source:
        if name not in allowed_sdist:
            raise ValueError('unexpected sdist member: ' + name)
    allowed_wheel = {name.removeprefix('src/') for name in required if name.startswith('src/')}
    if 'mergeproof/py.typed' in packaged:
        # PEP 561 marker: permitted, and the only non-.py payload the package ships.
        allowed_wheel.add('mergeproof/py.typed')
    allowed_wheel |= {dist_info + '/' + name for name in
                      ('METADATA', 'WHEEL', 'RECORD', 'entry_points.txt', 'top_level.txt', 'licenses/LICENSE')}
    if set(packaged) != allowed_wheel:
        raise ValueError('wheel module or metadata allowlist mismatch')
    _check_wheel_metadata(packaged, checkout, project, dist_info)
    _check_sdist_metadata(source, packaged, dist_info)
    _check_record(packaged, dist_info)
    return len(required)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdist', required=True, type=Path)
    parser.add_argument('--wheel', required=True, type=Path)
    parser.add_argument('--checkout', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    try:
        count = check_archives(args.sdist, args.wheel, args.checkout)
    except (ValueError, OSError, KeyError, UnicodeError, configparser.Error,
            tarfile.TarError, zipfile.BadZipFile, csv.Error) as exc:
        print('distribution: ' + str(exc), file=sys.stderr)
        return 1
    print(f'distribution: OK ({count} required files byte-match checkout)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
