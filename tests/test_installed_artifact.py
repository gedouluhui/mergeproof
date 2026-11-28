import os
from pathlib import Path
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
        (self.root / 'outside').mkdir()
        self.installed = self.root / 'installed'
        package = self.installed / 'mergeproof'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('__version__ = "0.2.0"\n', encoding='utf-8')
        (package / '__main__.py').write_text(
            'import json, pathlib, sys\n'
            'out=pathlib.Path(sys.argv[sys.argv.index("--output")+1]);out.mkdir()\n'
            '(out/"good.json").write_text(json.dumps({"status":"PASS"}))\n'
            '(out/"bad.json").write_text(json.dumps({"status":"FAIL"}))\n'
            'print(json.dumps({"good":"PASS","bad":"FAIL"}))\n', encoding='utf-8')
        self.env = dict(os.environ, PYTHONPATH=str(self.installed))

    def test_demo_runs_outside_checkout_with_installed_import(self):
        work = self.root / 'outside'
        work.mkdir(exist_ok=True)
        result = check_installed(self.checkout, work, python=sys.executable, env=self.env)
        self.assertEqual(result, {'good': 'PASS', 'bad': 'FAIL'})
        self.assertTrue((work / 'demo/good.json').is_file())

    def test_checkout_shadowing_is_rejected(self):
        package = self.checkout / 'src/mergeproof'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('raise RuntimeError("checkout imported")\n', encoding='utf-8')
        env = dict(self.env, PYTHONPATH=str(self.checkout / 'src'))
        with self.assertRaises(ValueError):
            check_installed(self.checkout, self.root / 'outside', python=sys.executable, env=env)

    def test_wrong_demo_status_is_rejected(self):
        path = self.installed / 'mergeproof/__main__.py'
        path.write_text('import json; print(json.dumps({"good":"PASS","bad":"PASS"}))\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            check_installed(self.checkout, self.root / 'outside', python=sys.executable, env=self.env)


if __name__ == '__main__':
    unittest.main()
