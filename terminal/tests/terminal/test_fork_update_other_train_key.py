"""kingdonb fork: `strata update` fetches an engine again when the installed one was signed by a key this Terminal does not trust.

The fork's two trains sign their own engines with different keys and give them the same version. On 2026-12-29 a PC went from `v0.2.46-mbp.rtx.1` to
`v0.2.46-wolf.1`: the Wolf Terminal refused to start `strata-glimmer` 0.1.98.1 (signed with the mbp.rtx key), and `strata update` called it current, because the
feed's package had the same version, backend, variant and archs, and every file matched its manifest. Nothing but deleting the folder by hand helped.

    python -m unittest terminal.tests.terminal.test_fork_update_other_train_key -v     (or pytest)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import engine_component as ec, shape_engine as SE, signing  # noqa: E402
from tests.terminal.test_component_start import FAMILY, install_fake_engine  # noqa: E402


class OtherTrainKey(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="strata-fork-other-key-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.components = self.root / "components"
        self.components.mkdir()
        os.environ.pop("STRATA_UPDATE_TRUSTED_KEYS", None)
        os.environ.pop(ec.ENV_REQUIRE_SIGNED, None)
        self.this_train, self.other_train = signing.generate_key(), signing.generate_key()
        shipped = self.root / "shipped-keys.json"                   # the keys this Terminal was built with: its own train's
        shipped.write_text(json.dumps({"keys": [signing.public_part(self.this_train)]}), encoding="utf-8")
        patch = mock.patch.object(signing, "BUILTIN_KEYS", shipped)
        patch.start()
        self.addCleanup(patch.stop)
        ec.register_signature_verifier(None)
        self.addCleanup(ec.register_signature_verifier, None)
        self.folder = install_fake_engine(self.components)

    def sign(self, key) -> None:
        manifest = self.folder / ec.MANIFEST
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["signature"] = signing.sign_bytes(key, ec.signing_payload(data)) if key is not None else None
        manifest.write_text(json.dumps(data), encoding="utf-8")

    def installed(self) -> list:
        found, problems = ec.scan(self.components)
        self.assertEqual(problems, [])
        self.assertEqual(len(found), 1)
        return found

    def feed_package(self):
        item = self.installed()[0]
        return SimpleNamespace(version=item.version, backend=item.backend, variant=item.variant or "", archs=tuple(item.archs),
                               platform=item.platform)       # upstream v0.2.48 compares the platform too

    def wanted(self, *, check_files: bool) -> bool:
        pkg = self.feed_package()
        with mock.patch.object(SE, "installed", return_value=self.installed()):
            return SE.newer_or_other_build("glimmer", None, pkg, pkg.version, check_files=check_files)

    def test_a_package_of_this_trains_key_is_current(self):
        self.sign(self.this_train)
        self.assertTrue(SE.signed_by_a_trusted_key(self.installed()[0]))
        self.assertFalse(self.wanted(check_files=True))
        self.assertFalse(self.wanted(check_files=False))

    def test_the_same_version_signed_by_the_other_train_is_fetched_again(self):
        self.sign(self.other_train)
        with self.assertRaises(ec.EngineIntegrityError) as refused:      # what a start says about it
            ec.resolve(self.components, backend=FAMILY)
        self.assertIn("does not trust", str(refused.exception))
        ec.register_signature_verifier(None)
        self.assertFalse(SE.signed_by_a_trusted_key(self.installed()[0]))
        self.assertTrue(self.wanted(check_files=True), "an explicit `strata update` must fetch the feed's package")
        self.assertTrue(self.wanted(check_files=False), "a launch must fetch it too: reading the signature hashes no file")

    def test_an_unsigned_package_counts_as_before(self):
        self.sign(None)
        self.assertTrue(SE.signed_by_a_trusted_key(self.installed()[0]))
        self.assertFalse(self.wanted(check_files=True))

    def test_a_package_object_without_a_signature_field_counts_as_before(self):
        self.assertTrue(SE.signed_by_a_trusted_key(SimpleNamespace(version="0.1.84")))


if __name__ == "__main__":
    unittest.main()
