"""The package must report the same version that the distribution declares.

A release bump that touches only `pyproject.toml` silently ships a wheel whose
`mergeproof.__version__` disagrees with its own metadata, which is exactly what the
installed-artifact gate rejects. This test fails at the bump instead of in CI.
"""

import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import mergeproof

ROOT = Path(__file__).resolve().parents[1]


class VersionTests(unittest.TestCase):
    def test_package_version_matches_pyproject(self):
        project = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
        self.assertEqual(
            mergeproof.__version__, project['version'],
            'bump src/mergeproof/_version.py together with pyproject.toml',
        )

    def test_reports_carry_the_package_version(self):
        from mergeproof.verify import verify

        report = verify(base=None, adapter=None, merged=None, manifest=None)
        self.assertEqual(report['version'], mergeproof.__version__,
                         'a report must not claim a version the package does not have')


if __name__ == '__main__':
    unittest.main()
