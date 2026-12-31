"""Read-only admission check; only the shared Atlas planner may publish."""
import importlib.util
import os
from pathlib import Path
import re
import sys

NAME = "daedalus-optim"
REPOSITORY = "ryancinsight/daedalus"


def load_policy(path):
    spec = importlib.util.spec_from_file_location("atlas_release_identity", path)
    if spec is None or spec.loader is None:
        raise ValueError("missing pinned Atlas release policy")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def registry_pending(version, policy, fetch=None):
    fetch = policy.read_url if fetch is None else fetch
    index_status, index_body = fetch(
        f"https://index.crates.io/{policy.index_path(NAME)}", policy.METADATA_LIMIT)
    if index_status != 200 or not index_body.strip():
        raise ValueError("registered crate index unavailable; bootstrap is outside this route")
    versions = {}
    for line in index_body.splitlines():
        record = policy.parse_json(line)
        value = record.get("vers")
        checksum = record.get("cksum")
        if (record.get("name") != NAME or not isinstance(value, str)
                or not policy.VERSION.fullmatch(value) or value in versions
                or not isinstance(checksum, str) or not policy.SHA256.fullmatch(checksum)
                or not isinstance(record.get("yanked"), bool)):
            raise ValueError("malformed or duplicate sparse index release identity")
        versions[value] = record
    api_status, api_body = fetch(
        f"https://crates.io/api/v1/crates/{NAME}/{version}", policy.METADATA_LIMIT)
    current = versions.get(version)
    if api_status == 404 and current is None:
        return True
    if api_status != 200 or current is None:
        raise ValueError("registry API and sparse index disagree")
    record = policy.parse_json(api_body)["version"]
    if (record.get("crate") != NAME or record.get("num") != version
            or record.get("checksum") != current["cksum"]
            or record.get("yanked") is not current["yanked"]):
        raise ValueError("registry API and sparse index release identities disagree")
    if current["yanked"]:
        raise ValueError("exact version is yanked; review instead of republishing")
    # Presence alone suppresses a redundant qualification run; it never proves
    # archive provenance or allows publication.
    return False


def admission(metadata, event, ref, repository, policy, fetch=None):
    if repository != REPOSITORY or event not in {"push", "schedule", "workflow_dispatch", "pull_request"}:
        raise ValueError("unexpected release source or event")
    if event in {"push", "schedule"} and ref != "refs/heads/main":
        raise ValueError("automatic qualification is limited to main")
    if event == "pull_request" and not re.fullmatch(r"refs/pull/[1-9][0-9]*/merge", ref):
        raise ValueError("expected a pull request merge ref")
    packages = metadata["packages"]
    if len(packages) != 1:
        raise ValueError("expected a single Daedalus workspace package")
    package = packages[0]
    if (package["name"] != NAME or package.get("publish") not in (None, ["crates-io"])
            or metadata["workspace_members"] != [package["id"]]):
        raise ValueError("unexpected Daedalus workspace package or publication scope")
    version = package["version"]
    if not isinstance(version, str) or not policy.VERSION.fullmatch(version):
        raise ValueError("invalid Cargo package version")
    if event == "pull_request":
        return False, False  # preflight tests only; ordinary Rust CI qualifies the PR
    if event == "workflow_dispatch":
        return False, True  # manual dispatch verifies without consulting or publishing to registry
    pending = registry_pending(version, policy, fetch)
    return pending, pending


def main():
    policy = load_policy(Path(os.environ["ATLAS_RELEASE_IDENTITY"]))
    data = sys.stdin.buffer.read(policy.METADATA_LIMIT + 1)
    if len(data) > policy.METADATA_LIMIT:
        raise ValueError("Cargo metadata exceeds scope bound")
    pending, qualify = admission(policy.parse_json(data), os.environ["GITHUB_EVENT_NAME"],
                                 os.environ["GITHUB_REF"], os.environ["GITHUB_REPOSITORY"], policy)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"pending={str(pending).lower()}", file=output)
        print(f"qualify={str(qualify).lower()}", file=output)


if __name__ == "__main__":
    main()
