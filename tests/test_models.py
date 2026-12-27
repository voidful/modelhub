import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from check_models import ROOT, identify, load_models, verify


class Checkpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.copy = Path(self.tmp.name) / "renamed model.pt"
        self.data = [b"abcd", b"efgh"]
        self.models = [
            dict(id=key, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            for key, data in zip(("one", "two"), self.data)
        ]

    def test_different_files_of_equal_size(self):
        self.copy.write_bytes(self.data[1])
        self.assertEqual(identify(self.copy, self.models)["id"], "two")
        with self.assertRaisesRegex(ValueError, "expected one, found two"):
            verify(self.copy, self.models[0], self.models)

    def test_verify_shows_expected_and_actual_digests_for_equal_sizes(self):
        self.copy.write_bytes(b"abce")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch") as caught:
            verify(self.copy, self.models[0], self.models)
        self.assertIn(self.models[0]["sha256"], str(caught.exception))
        self.assertIn(hashlib.sha256(b"abce").hexdigest(), str(caught.exception))

        self.copy.write_bytes(b"abc")
        with self.assertRaisesRegex(ValueError, "size mismatch: expected 4 bytes, got 3"):
            verify(self.copy, self.models[0], self.models)

    def test_incomplete_or_corrupt(self):
        for data in (b"", b"abc", b"abce", b"version https://git-lfs.github.com/spec/v1\n"):
            self.copy.write_bytes(data)
            with self.assertRaises(ValueError):
                identify(self.copy, self.models)

    def test_missing(self):
        with self.assertRaisesRegex(ValueError, "missing file"):
            identify(self.copy, self.models)

    def test_alias_collisions(self):
        raw = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
        raw["models"][0]["alias"] = raw["models"][1]["id"]
        self.copy.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_models(self.copy)

    def test_complete_checkout(self):
        models = load_models(ROOT / "models.json")
        files = {str(p.relative_to(ROOT)) for p in ROOT.glob("albert_chinese_small/*/model.pt")}
        self.assertEqual({m["path"] for m in models}, files)
        for model in models:
            with self.subTest(model=model["id"]):
                verify(ROOT / model["path"], model, models)
