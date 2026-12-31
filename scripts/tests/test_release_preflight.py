"""Test the read-only release decision with the actual pinned Atlas parser."""
import importlib.util
import json
import os
from pathlib import Path
import unittest

PREFLIGHT = Path(__file__).parents[1] / "release-preflight.py"
spec = importlib.util.spec_from_file_location("preflight", PREFLIGHT)
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)
policy = preflight.load_policy(Path(os.environ["ATLAS_RELEASE_IDENTITY"]))

NAME = "daedalus-optim"
VERSION = "0.2.0"
SHA = "a" * 64
INDEX = f"https://index.crates.io/da/ed/{NAME}"
API = f"https://crates.io/api/v1/crates/{NAME}/{VERSION}"


def metadata(**updates):
    package = dict(name=NAME, id="root", version=VERSION, publish=None)
    package.update(updates)
    return dict(packages=[package], workspace_members=["root"])


def row(version=VERSION, **updates):
    result = dict(name=NAME, vers=version, cksum=SHA, yanked=False)
    result.update(updates)
    return json.dumps(result).encode()


def version_record(**updates):
    result = dict(crate=NAME, num=VERSION, checksum=SHA, yanked=False)
    result.update(updates)
    return json.dumps({"version": result}).encode()


class PreflightTest(unittest.TestCase):
    def routes(self, index=(200, row()), api=(200, version_record())):
        self.asked = []

        def fetch(url, limit):
            self.asked.append(url)
            self.assertEqual(limit, policy.METADATA_LIMIT)
            return {INDEX: index, API: api}[url]

        return fetch

    def decide(self, fetch, data=None, event="push", ref="refs/heads/main",
               repo="ryancinsight/daedalus"):
        return preflight.admission(metadata() if data is None else data,
                                   event, ref, repo, policy, fetch)

    def test_pending_and_existing(self):
        for event in ("push", "schedule"):
            with self.subTest(event=event):
                self.assertEqual(self.decide(self.routes((200, row("0.1.0")), (404, b"")),
                                             event=event), (True, True))
                self.assertEqual(self.asked, [INDEX, API])
                self.assertEqual(self.decide(self.routes(), event=event), (False, False))

    def test_manual_dispatch_is_qualification_only_even_on_branch(self):
        self.assertEqual(self.decide(self.routes(), event="workflow_dispatch",
                                     ref="refs/heads/feature"), (False, True))
        self.assertEqual(self.asked, [])

    def test_pull_request_is_read_only_and_runs_no_duplicate_suite(self):
        self.assertEqual(self.decide(self.routes(), event="pull_request",
                                     ref="refs/pull/18/merge"), (False, False))
        self.assertEqual(self.asked, [])
        for ref in ("refs/heads/main", "refs/pull/18/head", "refs/pull/a/merge",
                    "refs/pull/0/merge", "refs/pull/18/nested/merge"):
            with self.subTest(ref=ref):
                with self.assertRaises(ValueError):
                    self.decide(self.routes(), event="pull_request", ref=ref)
                self.assertEqual(self.asked, [])
        with self.assertRaises(ValueError):
            self.decide(self.routes(), event="pull_request", ref="refs/pull/18/merge",
                        repo="other/daedalus")
        self.assertEqual(self.asked, [])
        with self.assertRaises(ValueError):
            self.decide(self.routes(), event="pull_request", ref="refs/pull/18/merge",
                        data=metadata(name="other"))
        self.assertEqual(self.asked, [])

    def test_workflow_concurrency_isolates_read_only_runs(self):
        workflow = (PREFLIGHT.parents[1] / ".github/workflows/rust-release.yml").read_text()
        group = next(line.strip() for line in workflow.splitlines() if line.startswith("  group: "))
        self.assertIn("github.event_name == 'pull_request' && format('daedalus-preflight-pr-{0}', github.event.pull_request.number)", group)
        self.assertIn("github.event_name == 'workflow_dispatch' && format('daedalus-qualify-{0}', github.run_id)", group)
        self.assertTrue(group.endswith("|| 'daedalus-crates-release' }}"))
        self.assertIn("cancel-in-progress: false", workflow)

    def test_wrong_scope_rejected_before_registry(self):
        cases = [
            dict(repo="other/daedalus"), dict(ref="refs/heads/feature"), dict(event="pull_request"),
            dict(data=metadata(name="other")), dict(data=metadata(publish=[])),
            dict(data=metadata(publish=["private"])), dict(data=metadata(version="0.2")),
            dict(data=dict(packages=[metadata()["packages"][0]] * 2, workspace_members=["root"])),
            dict(data=dict(packages=metadata()["packages"], workspace_members=["other"])),
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    self.decide(self.routes(), **case)
                self.assertEqual(self.asked, [])

    def test_nonempty_exact_crates_io_scope(self):
        self.assertEqual(self.decide(self.routes(), data=metadata(publish=["crates-io"])),
                         (False, False))

    def test_index_errors_fail_closed(self):
        for index in ((404, b""), (503, b""), (200, b""), (200, row(cksum="bad")),
                      (200, row(name="other")), (200, row() + b"\n" + row()),
                      (200, row(yanked="false")), (200, b'{"name":NaN}')):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    self.decide(self.routes(index=index))
                self.assertEqual(self.asked, [INDEX])

    def test_api_conflicts_outages_and_yanks_fail_closed(self):
        for index, api in [
            ((200, row()), (404, b"")),
            ((200, row("0.1.0")), (200, version_record())),
            ((200, row()), (429, b"")),
            ((200, row()), (200, version_record(checksum="b" * 64))),
            ((200, row()), (200, version_record(crate="other"))),
            ((200, row()), (200, version_record(num="0.1.0"))),
            ((200, row(yanked=True)), (200, version_record(yanked=True))),
            ((200, row()), (200, version_record(yanked=True))),
        ]:
            with self.subTest(index=index, api=api):
                with self.assertRaises(ValueError):
                    self.decide(self.routes(index, api))

    def test_network_exception_fails_closed(self):
        def failed(*_):
            raise TimeoutError("registry timeout")

        with self.assertRaises(TimeoutError):
            self.decide(failed)


if __name__ == "__main__":
    unittest.main()
