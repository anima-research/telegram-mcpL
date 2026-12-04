"""MCPL 0.5 manifest digest conformance & capability handshake tests.

Validates `telegram_mcp.mcpl.digest`, `capabilities`, and `policy` against:
1. The official RFC-003 §3.1 / SPEC §17.2 conformance vectors bundled in
   `tests/fixtures/manifest-digest-vectors.json` (works standalone in CI).
2. The live sibling `../mcpl/conformance/manifest-digest-vectors.json` when
   present in a multi-repo workspace (guarantees zero drift from upstream).

Written with stdlib `unittest` so it runs cleanly under both
`python3 -m unittest` and `pytest` with zero third-party dependencies.
"""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from telegram_mcp.mcpl import MCPL_VERSION
from telegram_mcp.mcpl.capabilities import (
    build_experimental_capabilities,
    build_mcpl_capabilities,
    build_mcpl_manifest_digest,
)
from telegram_mcp.mcpl.digest import (
    ManifestDigestError,
    compute_manifest_digest,
    compute_manifest_digest_details,
    sort_utf8_set,
)
from telegram_mcp.mcpl.policy import (
    CAP_INCOMING,
    CAP_PUBLISH,
    CAP_REGISTER,
    FS_NAME,
    FS_USES,
    PolicyState,
    host_speaks_0_5,
)

FIXTURE_VECTORS_PATH = Path(__file__).resolve().parent / "fixtures" / "manifest-digest-vectors.json"
SIBLING_VECTORS_PATH = (
    Path(__file__).resolve().parents[2] / "mcpl" / "conformance" / "manifest-digest-vectors.json"
)


class TestManifestDigestConformanceVectors(unittest.TestCase):
    """Validate Python MCPL 0.5 digest against all official RFC-003 §3.1 vectors."""

    def _assert_vector_file(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        digests_by_name: dict[str, str] = {}

        for vec in data["vectors"]:
            name = vec["name"]
            with self.subTest(source=path.name, vector=name):
                if "expectError" in vec:
                    with self.assertRaises(ManifestDigestError) as ctx:
                        compute_manifest_digest_details(vec["input"])
                    self.assertEqual(ctx.exception.code, vec["expectError"])
                else:
                    res = compute_manifest_digest_details(vec["input"])
                    self.assertEqual(res.canonical_json, vec["canonicalJson"])
                    self.assertEqual(res.sha256_hex, vec["sha256Hex"])
                    self.assertEqual(res.digest, vec["digest"])
                    self.assertEqual(compute_manifest_digest(vec["input"]), vec["digest"])
                    digests_by_name[name] = res.digest

        for vec in data["vectors"]:
            name = vec["name"]
            if "sameDigestAs" in vec:
                with self.subTest(source=path.name, relation=f"{name} == {vec['sameDigestAs']}"):
                    self.assertEqual(digests_by_name[name], digests_by_name[vec["sameDigestAs"]])
            if "differentDigestFrom" in vec:
                with self.subTest(
                    source=path.name, relation=f"{name} != {vec['differentDigestFrom']}"
                ):
                    self.assertNotEqual(
                        digests_by_name[name], digests_by_name[vec["differentDigestFrom"]]
                    )

        for sv in data["sortVectors"]:
            with self.subTest(source=path.name, sortVector=sv["name"]):
                self.assertEqual(sort_utf8_set(sv["input"]), sv["sorted"])

    def test_bundled_official_conformance_vectors(self) -> None:
        self.assertTrue(FIXTURE_VECTORS_PATH.is_file(), f"Missing fixture: {FIXTURE_VECTORS_PATH}")
        self._assert_vector_file(FIXTURE_VECTORS_PATH)

    def test_sibling_mcpl_repo_vectors_when_present(self) -> None:
        if not SIBLING_VECTORS_PATH.is_file():
            self.skipTest("Sibling ../mcpl repo not checked out")
        self._assert_vector_file(SIBLING_VECTORS_PATH)
        self.assertEqual(
            json.loads(FIXTURE_VECTORS_PATH.read_text(encoding="utf-8")),
            json.loads(SIBLING_VECTORS_PATH.read_text(encoding="utf-8")),
            "Bundled fixture must stay in sync with sibling mcpl/conformance/manifest-digest-vectors.json",
        )

    def test_non_object_manifest_raises_manifest_not_object(self) -> None:
        for bad in (None, [], ["version"], "0.5", 42, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ManifestDigestError) as ctx:
                    compute_manifest_digest(bad)
                self.assertEqual(ctx.exception.code, "manifest_not_object")

    def test_non_finite_numbers_rejected(self) -> None:
        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_num=bad_num):
                with self.assertRaises(ManifestDigestError) as ctx:
                    compute_manifest_digest({"version": "0.5", "demoExt": {"limit": bad_num}})
                self.assertEqual(ctx.exception.code, "non_finite_number")


class TestTelegramServerManifestAndHandshake05(unittest.TestCase):
    """Validate telegram-mcpL's own MCPL 0.5 manifest and policy handshake."""

    def test_server_manifest_produces_stable_conforming_digest(self) -> None:
        manifest = build_mcpl_capabilities()
        self.assertEqual(manifest["version"], MCPL_VERSION)
        self.assertEqual(build_experimental_capabilities(), {"mcpl": manifest})

        digest = build_mcpl_manifest_digest()
        self.assertRegex(digest, r"^sha256:[A-Za-z0-9_-]{43}$")

        # Root `revision` is stripped before hashing
        with_rev = dict(manifest)
        with_rev["revision"] = "sha256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        self.assertEqual(compute_manifest_digest(with_rev), digest)

        # Reordering keys and `uses` (plus duplicate `uses`) yields identical digest
        reordered = {
            "featureSets": {
                FS_NAME: {
                    "uses": list(reversed(FS_USES)) + [FS_USES[0]],
                    "description": manifest["featureSets"][FS_NAME]["description"],
                }
            },
            "channels": dict(reversed(list(manifest["channels"].items()))),
            "pushEvents": manifest["pushEvents"],
            "version": manifest["version"],
        }
        self.assertEqual(compute_manifest_digest(reordered), digest)

        # Any semantic mutation changes the digest
        mutated = copy.deepcopy(manifest)
        mutated["channels"]["streaming"] = True
        self.assertNotEqual(compute_manifest_digest(mutated), digest)

    def test_host_speaks_0_5_handles_semver_and_prerelease_variants(self) -> None:
        for caps, expected in [
            (None, False),
            ({}, False),
            ({"version": "0.4"}, False),
            ({"version": "0.4.9"}, False),
            ({"version": "0.5"}, True),
            ({"version": "0.5-draft"}, True),
            ({"version": "0.5.0-draft"}, True),
            ({"version": "0.5.0+build.1"}, True),
            ({"version": "0.6"}, True),
            ({"version": "1.0"}, True),
            ({"version": "garbage"}, False),
            ({"version": 0.5}, False),
        ]:
            with self.subTest(caps=caps):
                self.assertEqual(host_speaks_0_5(caps), expected)

    def test_policy_handshake_request_degradation_and_notification_narrowing(self) -> None:
        p = PolicyState()
        # Fail-closed before Request
        self.assertFalse(p.policy_received)
        self.assertFalse(p.can_register)
        self.assertFalse(p.can_push_incoming)

        # Notification before Request cannot establish readiness
        self.assertIsNone(
            p.apply({"effectiveCapabilities": list(FS_USES), "enabled": [FS_NAME]}, is_request=False)
        )
        self.assertFalse(p.policy_received)

        # Full grant Request activates feature set
        receipt = p.apply(
            {"effectiveCapabilities": list(FS_USES), "enabled": [FS_NAME]}, is_request=True
        )
        self.assertEqual(receipt, {"accepted": True, "unavailableFeatures": [], "notes": []})
        self.assertTrue(p.can_register)
        self.assertTrue(p.can_push_incoming)

        # Non-list `deniedCapabilities` / `disabled` are ignored safely (no string char iteration)
        receipt2 = p.apply(
            {
                "effectiveCapabilities": list(FS_USES),
                "enabled": [FS_NAME],
                "deniedCapabilities": "channels.incoming",
                "disabled": FS_NAME,
            },
            is_request=True,
        )
        self.assertTrue(receipt2["accepted"])
        self.assertTrue(p.fs_enabled)

        # Notification narrowing `effectiveCapabilities` revokes dropped cap and disables FS
        reduced = [c for c in FS_USES if c != CAP_INCOMING]
        self.assertIsNone(p.apply({"effectiveCapabilities": reduced}, is_request=False))
        self.assertFalse(p.granted(CAP_INCOMING))
        self.assertTrue(p.granted(CAP_REGISTER))
        self.assertFalse(p.fs_enabled)
        self.assertFalse(p.can_push_incoming)

        # Notification attempting to widen back MUST be ignored
        self.assertIsNone(
            p.apply({"effectiveCapabilities": list(FS_USES), "enabled": [FS_NAME]}, is_request=False)
        )
        self.assertFalse(p.granted(CAP_INCOMING))
        self.assertFalse(p.fs_enabled)

        # Overlapping effective & denied in Request fails closed
        bad_receipt = p.apply(
            {"effectiveCapabilities": list(FS_USES), "deniedCapabilities": [CAP_PUBLISH]},
            is_request=True,
        )
        self.assertFalse(bad_receipt["accepted"])
        self.assertEqual(bad_receipt["fallback"], "mcp-only")
        self.assertFalse(p.policy_received)
        self.assertEqual(p.effective_capabilities, set())


if __name__ == "__main__":
    unittest.main()
