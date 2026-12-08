import base64
import builtins
import csv
import hashlib
import importlib.util
import io
import runpy
import sys
import tarfile
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

from scripts.check_distribution import check_archives


class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.files = {
            'src/mergeproof/__init__.py': b'VALUE = 1\n',
            'tests/test_verify.py': b'# test\n',
            'scripts/check_docs.py': b'# docs\n',
            'README.md': '# 项目\n'.encode(),
            'pyproject.toml': (b'[project]\nname = "mergeproof"\nversion = "0.2.0"\n'
                               b'requires-python = ">=3.10"\ndependencies = ["numpy>=1.26", "safetensors>=0.4.5", "tomli>=2; python_version < \'3.11\'"]\n'
                               b'[project.optional-dependencies]\npeft = ["torch>=2.2", "peft>=0.11"]\n'),
        }
        for name, value in self.files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        for name in ('README.zh-CN.md', 'CHANGELOG.md', 'SECURITY.md', 'CONTRIBUTING.md',
                     'CODE_OF_CONDUCT.md', 'LICENSE', 'MANIFEST.in', 'docs/IMPLEMENTATION.md',
                     'docs/verification.json', 'docs/verification-0.2.0.json'):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'# required\n')

    def wheel(self, members):
        path = self.root / 'demo.whl'
        with zipfile.ZipFile(path, 'w') as archive:
            for name, value in members:
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, value)
        return path

    def sdist(self, members):
        path = self.root / 'demo.tar.gz'
        with tarfile.open(path, 'w:gz') as archive:
            for name, value in members:
                info = tarfile.TarInfo('demo-1.0/' + name)
                info.size = len(value)
                archive.addfile(info, io.BytesIO(value))
        return path

    def source_members(self, metadata=None, setup_cfg=b'[egg_info]\ntag_build = \ntag_date = 0\n\n'):
        members = [(name, value) for name, value in self.files.items()]
        for name in ('README.zh-CN.md', 'CHANGELOG.md', 'SECURITY.md', 'CONTRIBUTING.md',
                     'CODE_OF_CONDUCT.md', 'LICENSE', 'MANIFEST.in', 'docs/IMPLEMENTATION.md',
                     'docs/verification.json', 'docs/verification-0.2.0.json'):
            members.append((name, (self.root / name).read_bytes()))
        metadata = self.valid_metadata() if metadata is None else metadata
        members.extend((('PKG-INFO', metadata), ('setup.cfg', setup_cfg),
                        ('src/mergeproof.egg-info/PKG-INFO', metadata)))
        return members

    def test_valid_source_bytes_and_required_content(self):
        wheel = self.wheel(self.valid_wheel_members())
        sdist = self.sdist(self.source_members())
        self.assertEqual(check_archives(sdist, wheel, self.root), 15)

    def valid_metadata(self, version='0.2.0', body=None):
        if body is None:
            body = '# 项目\n'.encode()
        return (b'Metadata-Version: 2.1\nName: mergeproof\nVersion: ' + version.encode('ascii') +
                b'\nSummary: Test\nRequires-Python: >=3.10\nRequires-Dist: numpy>=1.26\n'
                b'Requires-Dist: safetensors>=0.4.5\nRequires-Dist: tomli>=2; python_version < "3.11"\n'
                b'Provides-Extra: peft\nRequires-Dist: torch>=2.2; extra == "peft"\n'
                b'Requires-Dist: peft>=0.11; extra == "peft"\n\n' + body)

    def valid_wheel_metadata(self):
        return b'Wheel-Version: 1.0\nGenerator: mergeproof\nRoot-Is-Purelib: true\nTag: py3-none-any\n'

    def with_record(self, members, dist_info='mergeproof-0.2.0.dist-info'):
        members = [(name, value) for name, value in members if not name.endswith('/RECORD')]
        rows = []
        for name, value in members:
            digest = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b'=').decode()
            rows.append([name, 'sha256=' + digest, str(len(value))])
        rows.append([dist_info + '/RECORD', '', ''])
        stream = io.StringIO(newline='')
        csv.writer(stream, lineterminator='\n').writerows(rows)
        members.append((dist_info + '/RECORD', stream.getvalue().encode()))
        return members

    def altered_wheel_members(self, suffix, replacement):
        members = [(name, replacement if name.endswith(suffix) else value)
                   for name, value in self.valid_wheel_members() if not name.endswith('/RECORD')]
        return self.with_record(members)

    def valid_wheel_members(self, body=None, metadata=None,
                            wheel_metadata=None, dist_info='mergeproof-0.2.0.dist-info'):
        if body is None:
            body = '# 项目\n'.encode()
        metadata = self.valid_metadata(body=body) if metadata is None else metadata
        wheel_metadata = self.valid_wheel_metadata() if wheel_metadata is None else wheel_metadata
        entry = b'[console_scripts]\nmergeproof = mergeproof.cli:main\n'
        top = b'mergeproof\n'
        members = [('mergeproof/__init__.py', self.files['src/mergeproof/__init__.py']),
                   (dist_info + '/METADATA', metadata),
                   (dist_info + '/WHEEL', wheel_metadata),
                   (dist_info + '/entry_points.txt', entry),
                   (dist_info + '/top_level.txt', top),
                   (dist_info + '/licenses/LICENSE', b'# required\n')]
        return self.with_record(members, dist_info)

    def test_dist_info_version_is_derived_from_checkout(self):
        project = self.files['pyproject.toml'].replace(b'version = "0.2.0"', b'version = "0.2.1"')
        self.files['pyproject.toml'] = project
        (self.root / 'pyproject.toml').write_bytes(project)
        metadata = self.valid_metadata(version='0.2.1')
        wheel = self.wheel(self.valid_wheel_members(
            metadata=metadata, dist_info='mergeproof-0.2.1.dist-info'))
        sdist = self.sdist(self.source_members(metadata=metadata))
        self.assertEqual(check_archives(sdist, wheel, self.root), 15)

    def test_sdist_generated_metadata_and_setup_cfg_are_required(self):
        wheel = self.wheel(self.valid_wheel_members())
        for missing in ('PKG-INFO', 'src/mergeproof.egg-info/PKG-INFO', 'setup.cfg'):
            members = [(name, value) for name, value in self.source_members() if name != missing]
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                check_archives(self.sdist(members), wheel, self.root)

    def test_sdist_pkg_info_must_byte_match_wheel_metadata(self):
        wheel = self.wheel(self.valid_wheel_members())
        metadata = self.valid_metadata()
        for name in ('PKG-INFO', 'src/mergeproof.egg-info/PKG-INFO'):
            for drift in (metadata.replace(b'\n', b'\r\n'),
                          metadata.replace(b'Name: mergeproof', b'Name: forged'),
                          metadata.replace(b'Version: 0.2.0', b'Version: 9.9'),
                          metadata.replace(b'numpy>=1.26', b'numpy>=999')):
                members = [(member, drift if member == name else value)
                           for member, value in self.source_members()]
                with self.subTest(name=name, drift=drift[:60]), self.assertRaises(ValueError):
                    check_archives(self.sdist(members), wheel, self.root)

    def test_sdist_setup_cfg_only_allows_benign_generated_config(self):
        benign = b'[egg_info]\ntag_build = \ntag_date = 0\n\n'
        wheel = self.wheel(self.valid_wheel_members())
        crlf = self.sdist(self.source_members(setup_cfg=benign.replace(b'\n', b'\r\n')))
        self.assertEqual(check_archives(crlf, wheel, self.root), 15)
        overrides = (
            benign + b'[options]\npackages = evil\n',
            benign + b'[options]\ninstall_requires = evil\n',
            benign.replace(b'tag_date = 0', b'tag_date = 1'),
            benign.replace(b'\n', b'\r'),
            benign + b'\n',
        )
        for setup_cfg in overrides:
            with self.subTest(setup_cfg=setup_cfg), self.assertRaises(ValueError):
                check_archives(self.sdist(self.source_members(setup_cfg=setup_cfg)), wheel, self.root)

    def test_core_metadata_rejects_duplicate_singleton_headers(self):
        metadata = self.valid_metadata()
        headers = (
            b'Metadata-Version: 2.1', b'Name: mergeproof', b'Version: 0.2.0',
            b'Summary: fixture', b'Description-Content-Type: text/markdown',
            b'Keywords: fixture', b'Home-page: https://example.invalid',
            b'Download-URL: https://example.invalid', b'Author: fixture',
            b'Author-email: fixture@example.invalid', b'Maintainer: fixture',
            b'Maintainer-email: fixture@example.invalid', b'License: MIT',
            b'License-Expression: MIT', b'Requires-Python: >=3.10', b'Description: fixture',
        )
        for header in headers:
            if header + b'\n' in metadata:
                altered = metadata.replace(header + b'\n', header + b'\n' + header + b'\n', 1)
            else:
                altered = metadata.replace(b'\n\n', b'\n' + header + b'\n' + header + b'\n\n', 1)
            with self.subTest(header=header), self.assertRaises(ValueError):
                check_archives(self.sdist(self.source_members(metadata=metadata)),
                               self.wheel(self.altered_wheel_members('/METADATA', altered)), self.root)

    def test_core_metadata_requires_a_supported_metadata_version(self):
        metadata = self.valid_metadata()
        versions = (None, b'', b'2', b'2.0', b'2.5', b'99.0', b'not-a-version')
        for version in versions:
            if version is None:
                altered = metadata.replace(b'Metadata-Version: 2.1\n', b'', 1)
            else:
                altered = metadata.replace(b'Metadata-Version: 2.1',
                                           b'Metadata-Version: ' + version, 1)
            with self.subTest(version=version), self.assertRaises(ValueError):
                check_archives(self.sdist(self.source_members(metadata=metadata)),
                               self.wheel(self.altered_wheel_members('/METADATA', altered)), self.root)

    def test_core_metadata_rejects_duplicate_requires_python(self):
        metadata = self.valid_metadata()
        for requirement in (b'>=3.10', b'>=3.11'):
            altered = metadata.replace(b'Requires-Python: >=3.10\n',
                                       b'Requires-Python: >=3.10\nRequires-Python: ' +
                                       requirement + b'\n', 1)
            with self.subTest(requirement=requirement), self.assertRaises(ValueError):
                check_archives(self.sdist(self.source_members(metadata=metadata)),
                               self.wheel(self.altered_wheel_members('/METADATA', altered)), self.root)

    def test_core_metadata_rejects_forged_or_duplicate_dependencies(self):
        metadata = self.valid_metadata()
        alterations = (
            metadata.replace(b'Name: mergeproof', b'Name: forged'),
            metadata.replace(b'Version: 0.2.0', b'Version: 9.9'),
            metadata.replace(b'Requires-Dist: numpy>=1.26', b'Requires-Dist: evil>=1'),
            metadata.replace(b'Requires-Dist: numpy>=1.26',
                             b'Requires-Dist: numpy>=1.26\nRequires-Dist: numpy>=1.26'),
            metadata.replace(b'Requires-Dist: numpy>=1.26\n', b''),
        )
        for altered in alterations:
            with self.subTest(altered=altered[:80]), self.assertRaises(ValueError):
                check_archives(self.sdist(self.source_members(metadata=metadata)),
                               self.wheel(self.altered_wheel_members('/METADATA', altered)), self.root)

    def test_wheel_metadata_has_exact_unique_fields_and_tag(self):
        base = self.valid_wheel_metadata()
        cases = {
            'duplicate wheel version': base.replace(b'Wheel-Version: 1.0\n',
                                                    b'Wheel-Version: 1.0\nWheel-Version: 1.0\n'),
            'unsupported wheel version': base.replace(b'Wheel-Version: 1.0', b'Wheel-Version: 1.1'),
            'missing wheel version': base.replace(b'Wheel-Version: 1.0\n', b''),
            'duplicate purity': base.replace(b'Root-Is-Purelib: true\n',
                                             b'Root-Is-Purelib: true\nRoot-Is-Purelib: true\n'),
            'impure wheel': base.replace(b'Root-Is-Purelib: true', b'Root-Is-Purelib: false'),
            'missing purity': base.replace(b'Root-Is-Purelib: true\n', b''),
            'duplicate compatible tag': base + b'Tag: py3-none-any\n',
            'extra incompatible tag': base + b'Tag: py2-none-any\n',
            'wrong tag': base.replace(b'Tag: py3-none-any', b'Tag: cp312-none-any'),
            'missing tag': base.replace(b'Tag: py3-none-any\n', b''),
            'missing generator': base.replace(b'Generator: mergeproof\n', b''),
            'empty generator': base.replace(b'Generator: mergeproof', b'Generator:    '),
            'duplicate generator': base.replace(b'Generator: mergeproof\n',
                                                b'Generator: mergeproof\nGenerator: other\n'),
            'duplicate identical generator': base.replace(b'Generator: mergeproof\n',
                                                          b'Generator: mergeproof\nGenerator: mergeproof\n'),
            'case-insensitive duplicate': base + b'wheel-version: 1.0\n',
            'unknown field': base + b'Build: 1\n',
            'malformed header': base + b'Not a header\n',
            'nonempty payload': base + b'\nunexpected\n',
        }
        for label, wheel_metadata in cases.items():
            with self.subTest(case=label), self.assertRaises(ValueError):
                check_archives(self.sdist(self.source_members()),
                               self.wheel(self.altered_wheel_members('/WHEEL', wheel_metadata)), self.root)

    def test_core_metadata_rejects_nonascii_controls_and_bare_cr_headers(self):
        metadata = self.valid_metadata()
        invalid_metadata = (
            metadata.replace(b'Summary: Test', b'Summary: \xffTest'),
            metadata.replace(b'Summary: Test', b'Summary: Test\x00'),
            metadata.replace(b'Summary: Test', b'Summary: Test\x7f'),
            metadata.replace(b'\n', b'\r'),
        )
        for altered in invalid_metadata:
            with self.subTest(metadata=altered[:60]), self.assertRaises(ValueError):
                check_archives(self.sdist(self.source_members(metadata=altered)),
                               self.wheel(self.altered_wheel_members('/METADATA', altered)), self.root)
        wheel = self.valid_wheel_metadata()
        invalid_wheel = (
            wheel.replace(b'\n', b'\r'),
            wheel.replace(b'Generator: mergeproof', b'Generator: \xff'),
            wheel.replace(b'Generator: mergeproof', b'Generator: mergeproof\x00'),
        )
        for altered in invalid_wheel:
            with self.subTest(wheel=altered[:60]), self.assertRaises(ValueError):
                check_archives(self.sdist(self.source_members()),
                               self.wheel(self.altered_wheel_members('/WHEEL', altered)), self.root)

    def test_distribution_checker_uses_tomli_when_tomllib_is_unavailable(self):
        if sys.version_info >= (3, 11) and importlib.util.find_spec('tomli') is None:
            self.skipTest('tomli is only a runtime dependency on Python 3.10')
        import tomli

        script = Path(__file__).resolve().parents[1] / 'scripts' / 'check_distribution.py'
        original_import = builtins.__import__

        def without_tomllib(name, *args, **kwargs):
            if name == 'tomllib':
                raise ModuleNotFoundError("No module named 'tomllib'", name='tomllib')
            return original_import(name, *args, **kwargs)

        try:
            with mock.patch('builtins.__import__', side_effect=without_tomllib):
                namespace = runpy.run_path(str(script))
        except ModuleNotFoundError as exc:
            self.fail('distribution checker has no tomli fallback: ' + str(exc))
        self.assertIs(namespace['tomllib'], tomli)

    def test_python_310_tomli_dependency_is_declared(self):
        checkout = Path(__file__).resolve().parents[1]
        project = tomllib.loads((checkout / 'pyproject.toml').read_text(encoding='utf-8'))['project']
        self.assertIn("tomli>=2; python_version < '3.11'", project['dependencies'])

    def test_wheel_extra_module_case_alias_and_weak_metadata_are_rejected(self):
        sdist = self.sdist(self.source_members())
        cases = []
        extra = self.valid_wheel_members() + [('mergeproof/evil.py', b'bad')]
        cases.append(extra)
        alias = [(('mergeproof/__INIT__.py' if name == 'mergeproof/__init__.py' else name), value)
                 for name, value in self.valid_wheel_members()]
        cases.append(alias)
        weak = [(('mergeproof-0.2.0.extra.dist-info/METADATA' if name.endswith('/METADATA') else name), value)
                for name, value in self.valid_wheel_members()]
        cases.append(weak)
        for members in cases:
            with self.subTest(names=[name for name, _ in members]), self.assertRaises(ValueError):
                check_archives(sdist, self.wheel(members), self.root)

    def test_wheel_metadata_readme_drift_rejected(self):
        sdist = self.sdist(self.source_members())
        wheel = self.wheel(self.valid_wheel_members())
        self.assertEqual(check_archives(sdist, wheel, self.root), 15)
        altered = self.wheel(self.valid_wheel_members(body=b'# changed\n'))
        with self.assertRaisesRegex(ValueError, 'metadata body differs'):
            check_archives(sdist, altered, self.root)

    def test_wheel_altered_metadata_entry_point_and_record_are_rejected(self):
        sdist = self.sdist(self.source_members())
        for suffix, replacement in (('/METADATA', b'Name: other\nVersion: 0.2.0\n'),
                                    ('/entry_points.txt', b'[console_scripts]\nmergeproof = evil:main\n'),
                                    ('/entry_points.txt', b'[console_scripts]\nMERGEPROOF = mergeproof.cli:main\n'),
                                    ('/RECORD', b'mergeproof/__init__.py,,\n')):
            if suffix == '/RECORD':
                members = [(name, replacement if name.endswith(suffix) else value)
                           for name, value in self.valid_wheel_members()]
            else:
                members = self.altered_wheel_members(suffix, replacement)
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                check_archives(sdist, self.wheel(members), self.root)

    def test_wheel_fifo_and_nonregular_mode_are_rejected(self):
        path = self.root / 'special.whl'
        with zipfile.ZipFile(path, 'w') as archive:
            for name, value in self.valid_wheel_members():
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = ((0o100644 if name != 'mergeproof/__init__.py' else 0o010644) << 16)
                archive.writestr(info, value)
        with self.assertRaises(ValueError):
            check_archives(self.sdist(self.source_members()), path, self.root)

    def test_sdist_windows_paths_inconsistent_roots_private_egg_info_and_special_members_rejected(self):
        names = ['C:/escape.py', 'C:\\escape.py', '/absolute.py', 'other-1.0/file.py',
                 'src/private.egg-info/PKG-INFO']
        for name in names:
            with self.subTest(name=name):
                path = self.root / 'bad.tar.gz'
                with tarfile.open(path, 'w:gz') as archive:
                    info = tarfile.TarInfo('demo-1.0/' + name)
                    info.size = 1
                    archive.addfile(info, io.BytesIO(b'x'))
                with self.assertRaises(ValueError):
                    check_archives(path, self.wheel(self.valid_wheel_members()), self.root)
        for kind in (tarfile.FIFOTYPE, tarfile.SYMTYPE, tarfile.LNKTYPE):
            with self.subTest(kind=kind):
                path = self.root / 'special.tar.gz'
                with tarfile.open(path, 'w:gz') as archive:
                    info = tarfile.TarInfo('demo-1.0/src/mergeproof/__init__.py')
                    info.type = kind
                    info.linkname = '/etc/passwd'
                    archive.addfile(info)
                with self.assertRaises(ValueError):
                    check_archives(path, self.wheel(self.valid_wheel_members()), self.root)

    def test_archive_member_count_is_bounded_before_processing(self):
        from scripts.check_distribution import MAX_MEMBERS, wheel_members

        path = self.root / 'many.whl'
        with zipfile.ZipFile(path, 'w') as archive:
            for index in range(MAX_MEMBERS + 1):
                archive.writestr(f'empty/{index}', b'')
        with self.assertRaisesRegex(ValueError, 'member count'):
            wheel_members(path)

    def test_sdist_oversized_member_rejected_before_full_read(self):
        path = self.root / 'oversized.tar.gz'
        with tarfile.open(path, 'w:gz') as archive:
            info = tarfile.TarInfo('demo-1.0/huge.bin')
            info.size = 64 * 1024 * 1024 + 1
            archive.addfile(info, io.BytesIO(b'x' * (64 * 1024 * 1024 + 1)))
        with mock.patch('tarfile.ExFileObject.read', side_effect=AssertionError('full materialization')):
            with self.assertRaises(ValueError):
                check_archives(path, self.wheel(self.valid_wheel_members()), self.root)

    def test_sdist_duplicates_rejected(self):
        path = self.root / 'duplicate.tar.gz'
        with tarfile.open(path, 'w:gz') as archive:
            for _ in range(2):
                info = tarfile.TarInfo('demo-1.0/README.md')
                info.size = 1
                archive.addfile(info, io.BytesIO(b'x'))
        with self.assertRaises(ValueError):
            check_archives(path, self.wheel(self.valid_wheel_members()), self.root)
    def test_changed_source_bytes_rejected(self):
        members = self.source_members()
        with self.assertRaises(ValueError):
            check_archives(self.sdist(members), self.wheel([
                ('mergeproof/__init__.py', self.files['src/mergeproof/__init__.py'])]), self.root)

    def test_duplicate_traversal_and_private_members_rejected(self):
        for members in ([('mergeproof/__init__.py', b'x'), ('mergeproof/__init__.py', b'y')],
                        [('../escape.py', b'x')], [('/absolute.py', b'x')],
                        [('.superpowers/private.md', b'x')], [('artifacts/local.whl', b'x')]):
            with self.subTest(members=members):
                with self.assertRaises(ValueError):
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        check_archives(self.sdist(list(self.files.items())), self.wheel(members), self.root)

    def test_missing_tests_scripts_and_docs_rejected(self):
        for missing in ('tests/test_verify.py', 'scripts/check_docs.py', 'README.md'):
            members = [(name, value) for name, value in self.files.items() if name != missing]
            for name in ('README.zh-CN.md', 'CHANGELOG.md', 'SECURITY.md', 'CONTRIBUTING.md',
                         'CODE_OF_CONDUCT.md', 'LICENSE', 'MANIFEST.in', 'docs/IMPLEMENTATION.md',
                     'docs/verification.json', 'docs/verification-0.2.0.json'):
                if name != missing:
                    members.append((name, (self.root / name).read_bytes()))
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                check_archives(self.sdist(members), self.wheel([
                    ('mergeproof/__init__.py', self.files['src/mergeproof/__init__.py'])]), self.root)

    def test_symlink_member_rejected(self):
        path = self.root / 'link.tar.gz'
        with tarfile.open(path, 'w:gz') as archive:
            info = tarfile.TarInfo('demo-1.0/README.md')
            info.type = tarfile.SYMTYPE
            info.linkname = '/etc/passwd'
            archive.addfile(info)
        with self.assertRaises(ValueError):
            check_archives(path, self.wheel([('mergeproof/__init__.py', b'x')]), self.root)


if __name__ == '__main__':
    unittest.main()
