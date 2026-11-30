import re
import unittest
from pathlib import Path


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.workflow = (Path(__file__).resolve().parents[1] / '.github/workflows/ci.yml').read_text(encoding='utf-8')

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
                self.assertIn('mergeproof-0.2.2-py3-none-any.whl', command)
                if 'check_distribution.py' in command:
                    self.assertIn('mergeproof-0.2.2.tar.gz', command)

    def test_installed_venv_and_workdir_are_external_with_clean_pythonpath(self):
        self.assertIn('$RUNNER_TEMP/mergeproof-venv', self.workflow)
        self.assertNotIn('.artifact-venv', self.workflow)
        self.assertIn('unset PYTHONPATH', self.workflow)
        self.assertIn('--wheel dist/mergeproof-0.2.2-py3-none-any.whl', self.workflow)
        self.assertIn('--workdir "$RUNNER_TEMP/mergeproof-installed"', self.workflow)


if __name__ == '__main__':
    unittest.main()
