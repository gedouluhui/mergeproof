import re
import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def project_version() -> str:
    return tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']['version']


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.workflow = (ROOT / '.github/workflows/ci.yml').read_text(encoding='utf-8')
        version = project_version()
        self.wheel = f'mergeproof-{version}-py3-none-any.whl'
        self.sdist = f'mergeproof-{version}.tar.gz'

    def test_release_tags_run_the_same_ci_gates(self):
        trigger = re.search(r'^on:\s*(.*(?:\n[ \t]+.*)*)', self.workflow, re.MULTILINE)
        self.assertIsNotNone(trigger)
        self.assertRegex(trigger.group(1), r"tags:\s*\[?\s*['\"]?v\*")

    def test_distribution_commands_use_exact_versioned_artifacts(self):
        commands = [line.strip() for line in self.workflow.splitlines()
                    if 'check_distribution.py' in line or 'pip install dist/' in line]
        self.assertTrue(commands)
        for command in commands:
            with self.subTest(command=command):
                self.assertNotIn('*.whl', command)
                self.assertNotIn('*.tar.gz', command)
                self.assertIn(self.wheel, command)
                if 'check_distribution.py' in command:
                    self.assertIn(self.sdist, command)

    def test_installed_venv_and_workdir_are_external_with_clean_pythonpath(self):
        self.assertIn('$RUNNER_TEMP/mergeproof-venv', self.workflow)
        self.assertNotIn('.artifact-venv', self.workflow)
        self.assertIn('unset PYTHONPATH', self.workflow)
        self.assertIn(f'--wheel dist/{self.wheel}', self.workflow)
        self.assertIn('--workdir "$RUNNER_TEMP/mergeproof-installed"', self.workflow)


if __name__ == '__main__':
    unittest.main()
