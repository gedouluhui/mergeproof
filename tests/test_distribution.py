import io
import tarfile
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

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
            'README.md': b'# project\n',
            'pyproject.toml': b'[project]\n',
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
                archive.writestr(name, value)
        return path

    def sdist(self, members):
        path = self.root / 'demo.tar.gz'
        with tarfile.open(path, 'w:gz') as archive:
            for name, value in members:
                info = tarfile.TarInfo('demo-1.0/' + name)
                info.size = len(value)
                archive.addfile(info, io.BytesIO(value))
        return path

    def test_valid_source_bytes_and_required_content(self):
        members = [(name, value) for name, value in self.files.items()]
        for name in ('README.zh-CN.md', 'CHANGELOG.md', 'SECURITY.md', 'CONTRIBUTING.md',
                     'CODE_OF_CONDUCT.md', 'LICENSE', 'MANIFEST.in', 'docs/IMPLEMENTATION.md',
                     'docs/verification.json', 'docs/verification-0.2.0.json'):
            members.append((name, (self.root / name).read_bytes()))
        wheel = self.wheel([('mergeproof/__init__.py', self.files['src/mergeproof/__init__.py']),
                            ('demo.dist-info/METADATA', b'Name: demo\n'),
                            ('demo.dist-info/WHEEL', b'Wheel-Version: 1.0\n'),
                            ('demo.dist-info/RECORD', b''),
                            ('demo.dist-info/entry_points.txt', b''),
                            ('demo.dist-info/top_level.txt', b'mergeproof\n')])
        sdist = self.sdist(members)
        self.assertEqual(check_archives(sdist, wheel, self.root), 15)

    def test_changed_source_bytes_rejected(self):
        members = [(name, value) for name, value in self.files.items()]
        for name in ('README.zh-CN.md', 'CHANGELOG.md', 'SECURITY.md', 'CONTRIBUTING.md',
                     'CODE_OF_CONDUCT.md', 'LICENSE', 'MANIFEST.in', 'docs/IMPLEMENTATION.md',
                     'docs/verification.json', 'docs/verification-0.2.0.json'):
            members.append((name, (self.root / name).read_bytes()))
        members[0] = ('src/mergeproof/__init__.py', b'VALUE = 2\n')
        with self.assertRaises(ValueError):
            check_archives(self.sdist(members), self.wheel([
                ('mergeproof/__init__.py', self.files['src/mergeproof/__init__.py'])]), self.root)

    def test_duplicate_traversal_and_private_members_rejected(self):
        good = [('mergeproof/__init__.py', b'x')]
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
