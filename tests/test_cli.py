import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from mergeproof import cli
from mergeproof import io as mergeproof_io


class CLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def call(self, *args):
        return subprocess.run([sys.executable, '-m', 'mergeproof', *map(str, args)],
                              text=True, capture_output=True, encoding='utf-8')

    def test_real_demo_generates_opposite_results(self):
        out = self.root / 'demo'
        p = self.call('demo', '--output', out)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads((out / 'good.json').read_text())['status'], 'PASS')
        bad = json.loads((out / 'bad.json').read_text())
        self.assertEqual(bad['status'], 'FAIL')
        self.assertIn('merge_mismatch', [f['rule'] for f in bad['findings']])
        self.assertTrue((out / 'bad.html').is_file())
        self.assertNotEqual(self.call('demo', '--output', out).returncode, 0)

    def test_verify_exit_code_and_input_preservation(self):
        out = self.root / 'demo'
        p = self.call('demo', '--output', out)
        self.assertEqual(p.returncode, 0, p.stderr)
        args = ['verify', '--base', out / 'base.safetensors', '--adapter', out / 'adapter.safetensors',
                '--merged', out / 'bad.safetensors', '--manifest', out / 'manifest.json']
        p = self.call(*args)
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(json.loads(p.stdout)['status'], 'FAIL')
        target = out / 'base.safetensors'
        before = hashlib.sha256(target.read_bytes()).hexdigest()
        p = self.call(*args, '--json', target)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), before)

    def test_total_budget_cli_options_are_forwarded(self):
        out = self.root / 'demo'
        self.assertEqual(self.call('demo', '--output', out).returncode, 0)
        args = ['verify', '--base', out / 'base.safetensors', '--adapter', out / 'adapter.safetensors',
                '--merged', out / 'good.safetensors', '--manifest', out / 'manifest.json',
                '--max-total-bytes', '1', '--max-total-elements', '100',
                '--max-total-read-bytes', '10000', '--max-seconds', '30']
        p = self.call(*args)
        self.assertEqual(p.returncode, 2, p.stderr)
        report = json.loads(p.stdout)
        self.assertEqual(report['status'], 'ERROR')
        self.assertEqual(report['config']['max_seconds'], 30)
        self.assertIn('total_budget', [f['rule'] for f in report['findings']])

    def test_missing_input_structured_error(self):
        p = self.call('verify', '--base', 'absent', '--adapter', 'absent', '--merged', 'absent', '--manifest', 'absent')
        self.assertEqual(p.returncode, 2)
        self.assertEqual(json.loads(p.stdout)['status'], 'ERROR')

    def test_html_escapes_evidence(self):
        self.assertIsNotNone(importlib.util.find_spec('mergeproof.report'), 'report renderer must exist')
        from mergeproof.report import to_html
        text = '</script><img src=x onerror=alert(1)>'
        html = to_html({'status': 'FAIL', 'scope': text, 'inputs': {}, 'config': {}, 'targets': [],
                        'summary': {}, 'findings': [{'rule': text, 'tensor': text, 'detail': text}]})
        self.assertNotIn('<img', html)
        self.assertIn('&lt;img', html)
        self.assertNotIn('<script', html)

    def test_bad_argument_still_returns_json(self):
        p = self.call('verify', '--base', 'absent', '--adapter', 'absent', '--merged', 'absent',
                      '--manifest', 'absent', '--block-size', 'nope')
        self.assertEqual(p.returncode, 2)
        self.assertTrue(p.stdout.strip(), 'parse errors must have a structured response')
        self.assertEqual(json.loads(p.stdout)['status'], 'ERROR')

    def test_duplicate_json_keys_rejected(self):
        from mergeproof.manifest import read_json
        p = self.root / 'duplicate.json'
        p.write_text('{"a":1,"a":2}', encoding='utf-8')
        with self.assertRaises(ValueError):
            read_json(p)


class ReportPublicationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        demo = self.root / 'demo'
        self.assertEqual(cli.demo(demo), {'good': 'PASS', 'bad': 'FAIL'})
        self.inputs = [demo / name for name in
                       ('base.safetensors', 'adapter.safetensors', 'good.safetensors', 'manifest.json')]
        self.hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in self.inputs}
        self.args = ['verify', '--base', self.inputs[0], '--adapter', self.inputs[1],
                     '--merged', self.inputs[2], '--manifest', self.inputs[3]]

    def invoke(self, *extra):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = cli.main([*map(str, self.args), *map(str, extra)])
        return code, json.loads(stdout.getvalue())

    def assert_inputs_unchanged(self):
        self.assertEqual({path: hashlib.sha256(path.read_bytes()).hexdigest() for path in self.inputs},
                         self.hashes)

    def assert_no_publication_debris(self):
        self.assertEqual(list(self.root.rglob('.mergeproof-*')), [])

    def test_atomic_write_refuses_existing_destination_by_default(self):
        destination = self.root / 'atomic.json'
        destination.write_text('old', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            mergeproof_io.atomic_write(destination, 'new')
        self.assertEqual(destination.read_text(encoding='utf-8'), 'old')
        self.assert_no_publication_debris()

    def test_atomic_write_force_replaces_existing_destination(self):
        destination = self.root / 'forced-atomic.json'
        destination.write_text('old', encoding='utf-8')
        mergeproof_io.atomic_write(destination, 'new', force=True)
        self.assertEqual(destination.read_text(encoding='utf-8'), 'new')
        self.assert_no_publication_debris()

    def test_demo_html_failure_does_not_leave_new_json(self):
        output = self.root / 'broken-demo'
        original = mergeproof_io.os.link

        def fail_good_html(source, destination, *args, **kwargs):
            if Path(destination) == output / 'good.html':
                raise OSError('injected demo HTML publication failure')
            return original(source, destination, *args, **kwargs)

        with mock.patch.object(mergeproof_io.os, 'link', side_effect=fail_good_html):
            with self.assertRaises(OSError):
                cli.demo(output)
        self.assertFalse((output / 'good.json').exists())
        self.assertFalse((output / 'good.html').exists())
        self.assertFalse((output / 'bad.json').exists())
        self.assertFalse((output / 'bad.html').exists())
        self.assert_no_publication_debris()

    def test_existing_destinations_require_force_without_partial_writes(self):
        for existing in (('json',), ('html',), ('json', 'html')):
            with self.subTest(existing=existing):
                folder = self.root / ('-'.join(existing) or 'new')
                folder.mkdir()
                json_path, html_path = folder / 'report.json', folder / 'report.html'
                for kind, path in (('json', json_path), ('html', html_path)):
                    if kind in existing:
                        path.write_text('old-' + kind, encoding='utf-8')
                code, error = self.invoke('--json', json_path, '--html', html_path)
                self.assertEqual(code, 2)
                self.assertEqual(error['status'], 'ERROR')
                self.assertIn('--force', error['error'])
                for kind, path in (('json', json_path), ('html', html_path)):
                    if kind in existing:
                        self.assertEqual(path.read_text(encoding='utf-8'), 'old-' + kind)
                    else:
                        self.assertFalse(path.exists())
                self.assert_no_publication_debris()
                self.assert_inputs_unchanged()

    def test_new_paired_destinations_publish_both_reports(self):
        json_path, html_path = self.root / 'new.json', self.root / 'new.html'
        code, report = self.invoke('--json', json_path, '--html', html_path)
        self.assertEqual(code, 0)
        self.assertEqual(report['status'], 'PASS')
        self.assertEqual(json.loads(json_path.read_text(encoding='utf-8'))['status'], 'PASS')
        self.assertIn('<!doctype html>', html_path.read_text(encoding='utf-8').lower())
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_force_replaces_existing_paired_destinations(self):
        json_path, html_path = self.root / 'forced.json', self.root / 'forced.html'
        json_path.write_text('old-json', encoding='utf-8')
        html_path.write_text('old-html', encoding='utf-8')
        code, report = self.invoke('--json', json_path, '--html', html_path, '--force')
        self.assertEqual(code, 0)
        self.assertEqual(report['status'], 'PASS')
        self.assertEqual(json.loads(json_path.read_text(encoding='utf-8'))['status'], 'PASS')
        self.assertIn('<!doctype html>', html_path.read_text(encoding='utf-8').lower())
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_second_staging_failure_does_not_publish_either_report(self):
        json_path, html_path = self.root / 'staged.json', self.root / 'staged.html'
        original = mergeproof_io.tempfile.mkstemp
        calls = 0

        def fail_second_stage(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError('injected second staging failure')
            return original(*args, **kwargs)

        with mock.patch.object(mergeproof_io.tempfile, 'mkstemp', side_effect=fail_second_stage):
            code, error = self.invoke('--json', json_path, '--html', html_path)
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        self.assertFalse(json_path.exists())
        self.assertFalse(html_path.exists())
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_second_publication_failure_rolls_back_existing_reports_in_reverse(self):
        json_path, html_path = self.root / 'rollback.json', self.root / 'rollback.html'
        json_path.write_text('old-json', encoding='utf-8')
        html_path.write_text('old-html', encoding='utf-8')
        original = mergeproof_io.os.replace

        def fail_html(source, destination):
            if Path(destination) == html_path:
                raise OSError('injected HTML publication failure')
            return original(source, destination)

        with mock.patch.object(mergeproof_io.os, 'replace', side_effect=fail_html):
            code, error = self.invoke('--json', json_path, '--html', html_path, '--force')
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        self.assertEqual(json_path.read_text(encoding='utf-8'), 'old-json')
        self.assertEqual(html_path.read_text(encoding='utf-8'), 'old-html')
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_force_mixed_destinations_roll_back_each_original_state(self):
        for existing_kind in ('json', 'html'):
            with self.subTest(existing=existing_kind):
                folder = self.root / ('mixed-' + existing_kind)
                folder.mkdir()
                json_path, html_path = folder / 'report.json', folder / 'report.html'
                paths = {'json': json_path, 'html': html_path}
                paths[existing_kind].write_text('old-' + existing_kind, encoding='utf-8')
                original_replace = mergeproof_io.os.replace
                original_link = mergeproof_io.os.link

                def fail_html_replace(source, destination, html_path=html_path,
                                      original_replace=original_replace):
                    if Path(destination) == html_path:
                        raise OSError('injected HTML publication failure')
                    return original_replace(source, destination)

                def fail_html_link(source, destination, *args, html_path=html_path,
                                   original_link=original_link, **kwargs):
                    if Path(destination) == html_path:
                        raise OSError('injected HTML publication failure')
                    return original_link(source, destination, *args, **kwargs)

                with mock.patch.object(mergeproof_io.os, 'replace', side_effect=fail_html_replace), \
                        mock.patch.object(mergeproof_io.os, 'link', side_effect=fail_html_link):
                    code, error = self.invoke('--json', json_path, '--html', html_path, '--force')
                self.assertEqual(code, 2)
                self.assertEqual(error['status'], 'ERROR')
                if existing_kind == 'json':
                    self.assertEqual(json_path.read_text(encoding='utf-8'), 'old-json')
                    self.assertFalse(html_path.exists())
                else:
                    self.assertFalse(json_path.exists())
                    self.assertEqual(html_path.read_text(encoding='utf-8'), 'old-html')
                self.assert_no_publication_debris()
                self.assert_inputs_unchanged()

    def test_no_clobber_race_during_staging_is_not_reclassified_as_force(self):
        json_path, html_path = self.root / 'staging-race.json', self.root / 'staging-race.html'
        original = mergeproof_io.tempfile.mkstemp
        calls = 0

        def race_during_second_stage(*args, **kwargs):
            nonlocal calls
            calls += 1
            result = original(*args, **kwargs)
            if calls == 2:
                html_path.write_text('other-writer', encoding='utf-8')
            return result

        with mock.patch.object(mergeproof_io.tempfile, 'mkstemp', side_effect=race_during_second_stage):
            code, error = self.invoke('--json', json_path, '--html', html_path)
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        self.assertFalse(json_path.exists())
        self.assertEqual(html_path.read_text(encoding='utf-8'), 'other-writer')
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_force_staging_race_for_initially_new_destination_is_refused(self):
        json_path, html_path = self.root / 'force-staging-race.json', self.root / 'force-staging-race.html'
        json_path.write_text('old-json', encoding='utf-8')
        original = mergeproof_io.tempfile.mkstemp
        calls = 0

        def race_during_second_stage(*args, **kwargs):
            nonlocal calls
            calls += 1
            result = original(*args, **kwargs)
            if calls == 2:
                html_path.write_text('other-writer', encoding='utf-8')
            return result

        with mock.patch.object(mergeproof_io.tempfile, 'mkstemp', side_effect=race_during_second_stage):
            code, error = self.invoke('--json', json_path, '--html', html_path, '--force')
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        self.assertEqual(json_path.read_text(encoding='utf-8'), 'old-json')
        self.assertEqual(html_path.read_text(encoding='utf-8'), 'other-writer')
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_force_does_not_clobber_a_destination_that_was_initially_new(self):
        json_path, html_path = self.root / 'force-race.json', self.root / 'force-race.html'
        json_path.write_text('old-json', encoding='utf-8')
        original = mergeproof_io.os.replace

        def race_html(source, destination):
            if Path(destination) == json_path:
                html_path.write_text('other-writer', encoding='utf-8')
            return original(source, destination)

        with mock.patch.object(mergeproof_io.os, 'replace', side_effect=race_html):
            code, error = self.invoke('--json', json_path, '--html', html_path, '--force')
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        self.assertEqual(json_path.read_text(encoding='utf-8'), 'old-json')
        self.assertEqual(html_path.read_text(encoding='utf-8'), 'other-writer')
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_no_clobber_race_preserves_the_other_writers_destination(self):
        json_path, html_path = self.root / 'race.json', self.root / 'race.html'
        original = mergeproof_io.os.link

        def race_html(source, destination, *args, **kwargs):
            if Path(destination) == json_path:
                html_path.write_text('other-writer', encoding='utf-8')
            return original(source, destination, *args, **kwargs)

        with mock.patch.object(mergeproof_io.os, 'link', side_effect=race_html):
            code, error = self.invoke('--json', json_path, '--html', html_path)
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        self.assertFalse(json_path.exists())
        self.assertEqual(html_path.read_text(encoding='utf-8'), 'other-writer')
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_second_publication_failure_removes_new_json(self):
        json_path, html_path = self.root / 'new-rollback.json', self.root / 'new-rollback.html'
        original_link = mergeproof_io.os.link
        original_replace = mergeproof_io.os.replace

        def fail_html_link(source, destination, *args, **kwargs):
            if Path(destination) == html_path:
                raise OSError('injected HTML publication failure')
            return original_link(source, destination, *args, **kwargs)

        def fail_html_replace(source, destination):
            if Path(destination) == html_path:
                raise OSError('injected HTML publication failure')
            return original_replace(source, destination)

        with mock.patch.object(mergeproof_io.os, 'link', side_effect=fail_html_link), \
                mock.patch.object(mergeproof_io.os, 'replace', side_effect=fail_html_replace):
            code, error = self.invoke('--json', json_path, '--html', html_path)
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        self.assertFalse(json_path.exists())
        self.assertFalse(html_path.exists())
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_rollback_failure_reports_retained_recovery_name(self):
        json_path, html_path = self.root / 'recovery.json', self.root / 'recovery.html'
        json_path.write_text('old-json', encoding='utf-8')
        html_path.write_text('old-html', encoding='utf-8')
        original = mergeproof_io.os.replace

        def fail_html_and_json_restore(source, destination):
            source, destination = Path(source), Path(destination)
            if destination == html_path:
                raise OSError('injected HTML publication failure')
            if destination == json_path and '.mergeproof-recovery-' in source.name:
                raise OSError('injected JSON rollback failure')
            return original(source, destination)

        with mock.patch.object(mergeproof_io.os, 'replace', side_effect=fail_html_and_json_restore):
            code, error = self.invoke('--json', json_path, '--html', html_path, '--force')
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        backups = list(self.root.glob('.mergeproof-recovery-recovery.json-*'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding='utf-8'), 'old-json')
        self.assertEqual(error['recovery'], [str(backups[0])])
        self.assertIn(str(backups[0]), error['error'])
        self.assertEqual(json.loads(json_path.read_text(encoding='utf-8'))['status'], 'PASS')
        self.assertEqual(html_path.read_text(encoding='utf-8'), 'old-html')
        self.assertEqual(list(self.root.rglob('.mergeproof-*')), backups)
        self.assert_inputs_unchanged()
    def test_rollback_preserves_a_racing_replacement_of_a_new_report(self):
        json_path, html_path = self.root / 'foreign-new.json', self.root / 'foreign-new.html'
        original_link = mergeproof_io.os.link
        original_replace = mergeproof_io.os.replace

        def race_first_then_fail_html(source, destination, *args, **kwargs):
            if Path(destination) == html_path:
                foreign = self.root / 'foreign-writer.json'
                foreign.write_text('foreign-writer', encoding='utf-8')
                original_replace(foreign, json_path)
                raise OSError('injected HTML publication failure')
            return original_link(source, destination, *args, **kwargs)

        with mock.patch.object(mergeproof_io.os, 'link', side_effect=race_first_then_fail_html):
            code, error = self.invoke('--json', json_path, '--html', html_path)
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        self.assertEqual(json_path.read_text(encoding='utf-8'), 'foreign-writer')
        self.assertFalse(html_path.exists())
        self.assertEqual(error['recovery'], [])
        self.assert_no_publication_debris()
        self.assert_inputs_unchanged()

    def test_rollback_preserves_a_racing_replacement_of_a_forced_report(self):
        json_path, html_path = self.root / 'foreign-old.json', self.root / 'foreign-old.html'
        json_path.write_text('old-json', encoding='utf-8')
        html_path.write_text('old-html', encoding='utf-8')
        original_replace = mergeproof_io.os.replace

        def race_first_then_fail_html(source, destination):
            if Path(destination) == html_path:
                foreign = self.root / 'foreign-writer-old.json'
                foreign.write_text('foreign-writer', encoding='utf-8')
                original_replace(foreign, json_path)
                raise OSError('injected HTML publication failure')
            return original_replace(source, destination)

        with mock.patch.object(mergeproof_io.os, 'replace', side_effect=race_first_then_fail_html):
            code, error = self.invoke('--json', json_path, '--html', html_path, '--force')
        self.assertEqual(code, 2)
        self.assertEqual(error['status'], 'ERROR')
        self.assertEqual(json_path.read_text(encoding='utf-8'), 'foreign-writer')
        self.assertEqual(html_path.read_text(encoding='utf-8'), 'old-html')
        backups = list(self.root.glob('.mergeproof-recovery-foreign-old.json-*'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding='utf-8'), 'old-json')
        self.assertEqual(error['recovery'], [str(backups[0])])
        self.assertEqual(list(self.root.rglob('.mergeproof-*')), backups)
        self.assert_inputs_unchanged()


if __name__ == '__main__':
    unittest.main()
