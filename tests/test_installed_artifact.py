import hashlib
import json
import os
from pathlib import Path
import site
import subprocess
import sys
import tempfile
import unittest

from scripts.check_installed_artifact import check_installed


class InstalledArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkout = self.root / 'checkout'
        (self.checkout / 'src').mkdir(parents=True)
        (self.checkout / 'pyproject.toml').write_text('[project]\nversion = "0.2.0"\n', encoding='utf-8')
        (self.root / 'outside').mkdir()
        self.venv = self.root / 'venv'
        subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(self.venv)],
                       check=True, capture_output=True)
        self.python = self.venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        site_packages = Path(subprocess.check_output(
            [str(self.python), '-c', 'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip())
        self.env = dict(os.environ)
        self.env.pop('PYTHONPATH', None)
        self.installed = site_packages
        self.wheel = self.root / 'mergeproof-0.2.0-py3-none-any.whl'
        self.wheel.write_bytes(b'fixture wheel provenance')
        package = self.installed / 'mergeproof'
        package.mkdir(parents=True)
        dist = self.installed / 'mergeproof-0.2.0.dist-info'
        dist.mkdir()
        (dist / 'direct_url.json').write_text(json.dumps({
            'url': self.wheel.as_uri(), 'archive_info': {'hashes': {'sha256': hashlib.sha256(self.wheel.read_bytes()).hexdigest()}}
        }), encoding='utf-8')
        (dist / 'INSTALLER').write_text('pip\n', encoding='utf-8')
        (package / '__init__.py').write_text('__version__ = "0.2.0"\n', encoding='utf-8')
        (package / '__main__.py').write_text(
            'import json, pathlib, sys\n'
            'out=pathlib.Path(sys.argv[sys.argv.index("--output")+1]);out.mkdir()\n'
            '(out/"good.json").write_text(json.dumps({"status":"PASS"}))\n'
            '(out/"bad.json").write_text(json.dumps({"status":"FAIL"}))\n'
            'print(json.dumps({"good":"PASS","bad":"FAIL"}))\n', encoding='utf-8')
        self.env = dict(os.environ)
        self.env.pop('PYTHONPATH', None)

    def test_demo_runs_outside_checkout_with_installed_import(self):
        work = self.root / 'outside'
        work.mkdir(exist_ok=True)
        result = check_installed(self.checkout, work, wheel=self.wheel, python=self.python, env=self.env)
        self.assertEqual(result, {'good': 'PASS', 'bad': 'FAIL'})
        self.assertTrue((work / 'demo/good.json').is_file())

    def test_checkout_shadowing_is_rejected(self):
        package = self.checkout / 'src/mergeproof'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('raise RuntimeError("checkout imported")\n', encoding='utf-8')
        env = dict(self.env, PYTHONPATH=str(self.checkout / 'src'))
        with self.assertRaises(ValueError):
            check_installed(self.checkout, self.root / 'outside', wheel=self.wheel,
                            python=self.python, env=env)

    def test_inherited_pythonpath_is_rejected(self):
        env = dict(self.env, PYTHONPATH=str(self.installed))
        with self.assertRaises(ValueError):
            check_installed(self.checkout, self.root / 'outside', wheel=self.wheel,
                            python=self.python, env=env)

    def test_checkout_local_install_is_rejected(self):
        package = self.checkout / 'mergeproof'
        package.mkdir()
        (package / '__init__.py').write_text('raise RuntimeError("checkout imported")\n', encoding='utf-8')
        env = dict(self.env, PYTHONPATH=str(self.checkout))
        with self.assertRaises(ValueError):
            check_installed(self.checkout, self.root / 'outside', wheel=self.wheel,
                            python=self.python, env=env)

    def test_missing_wrong_or_unhashed_wheel_provenance_is_rejected(self):
        for direct_url in (None,
                           {'url': (self.root / 'other.whl').as_uri(), 'archive_info': {}},
                           {'url': self.wheel.as_uri(), 'archive_info': {'hashes': {'sha256': '0' * 64}}},
                           {'url': self.wheel.as_uri(), 'dir_info': {'editable': True}}):
            with self.subTest(direct_url=direct_url):
                path = self.installed / 'mergeproof-0.2.0.dist-info/direct_url.json'
                if direct_url is None:
                    path.unlink()
                else:
                    path.write_text(json.dumps(direct_url), encoding='utf-8')
                with self.assertRaises(ValueError):
                    check_installed(self.checkout, self.root / 'outside', wheel=self.wheel,
                                    python=self.python, env=self.env)

    def test_wrong_demo_status_is_rejected(self):
        path = self.installed / 'mergeproof/__main__.py'
        path.write_text('import json; print(json.dumps({"good":"PASS","bad":"PASS"}))\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            check_installed(self.checkout, self.root / 'outside', wheel=self.wheel,
                            python=self.python, env=self.env)


if __name__ == '__main__':
    unittest.main()
