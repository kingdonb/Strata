"""NemoChonk-Nano-95B-A7B downloads measure Hugging Face against ModelScope and take the faster one (0.2.35.1), the way the Qwen4 repo files do (tools/test_qwen4_hosts.py).

No network: the sources are fake, the measurement (download_source.measure) answers fake paces, download() records the addresses it was given.
1. the shipped list is tagged with download_source's site names (data/nemochonk-sources.json says "huggingface.co");
2. Automatic: Hugging Face first unless a ModelScope host is 1.25 times faster; a host that did not answer (modelscope.cn: 404 for this repo) is left out with no line;
3. nothing answered (offline): the listed order and no line; a source set by hand (STRATA_NEMOCHONK_SOURCE) first and nothing measured; --source huggingface measures nothing;
4. the measurement runs once per run, on the first big file; the tokenizer files take its order;
5. nemochonk_fetch downloads from the first host with the others as mirrors, and a crawling first host hands over to the next;
6. a host that holds a file at two addresses (the GSQ-RCO files: a pinned commit, then the branch) is asked at both, in the listed order; it is measured once and never left for itself.

    python -m unittest tools.test_nemochonk_hosts
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
import download_source as DS  # noqa: E402
from strata_control import nemochonk_family as F  # noqa: E402

BASES = {"huggingface.co": "https://huggingface.co/o/r/resolve/main", "modelscope.cn": "https://www.modelscope.cn/models/o/r/resolve/master",
         "modelscope.ai": "https://www.modelscope.ai/models/o/r/resolve/master"}
SHIPPED = [{"kind": "http", "site": s, "base": b, "files": {}} for s, b in BASES.items()]
HOST = {"huggingface": "huggingface.co", "modelscope.cn": "www.modelscope.cn", "modelscope.ai": "www.modelscope.ai"}
PIN, MAIN = (f"https://huggingface.co/o/r/resolve/{r}" for r in ("0" * 40, "main"))                    # one host, two addresses
CN, AI = BASES["modelscope.cn"], BASES["modelscope.ai"]
TWO_ON_ONE_HOST = [{"kind": "http", "site": s, "base": b, "files": {}} for s, b in (("huggingface.co", PIN), ("huggingface.co", MAIN), ("modelscope.cn", CN), ("modelscope.ai", AI))]


class Hosts(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.out = io.StringIO()
        self.stack.enter_context(contextlib.redirect_stdout(self.out))
        self.stack.enter_context(mock.patch.object(setup, "_NEMO_RATES", {}))
        self.stack.enter_context(mock.patch.object(setup, "_NEMO_SAID", set()))
        env = {k: v for k, v in os.environ.items() if k not in ("STRATA_SOURCE", "MODELSCOPE_ENDPOINT", F.SOURCE_ENV, F.GSQRCO_SOURCE_ENV, "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        self.stack.enter_context(mock.patch.dict(os.environ, env, clear=True))
        self.stack.enter_context(mock.patch.object(F, "sources", lambda env=None, cfg=None, shipped=None: [dict(s) for s in self.listed]))
        self.listed = list(SHIPPED)
        self.measured = []
        self.paces = {}
        self.stack.enter_context(mock.patch.object(setup.download_source, "measure", side_effect=self.fake_measure))
        self.setting("auto")

    def setting(self, word):
        self.stack.enter_context(mock.patch.object(setup, "source_setting", return_value=(word, "the test")))

    def fake_measure(self, url, size, opener, **kw):
        host = url.split("/")[2]
        self.measured.append(host)
        return self.paces.get(host)

    def hosts(self, name=F.MODEL_FILES["Compact"]):
        srcs, mirrors, switch = setup.nemochonk_source_plan(name)
        return [F.urls_for(name, s)[0].split("/")[2] for s in srcs], mirrors, switch

    def test_the_shipped_list_gets_download_source_site_names(self):
        sites = [DS.site_of(s) for s in setup.nemochonk_repo_sources()]
        self.assertEqual(sites, ["huggingface", "modelscope.cn", "modelscope.ai"])
        real = F.sources(cfg=None)
        self.assertTrue(all("token" not in str(s).lower() for s in real))

    def test_hugging_face_faster_stays_first_and_a_404_host_is_skipped_quietly(self):
        self.paces = {"huggingface.co": 300e6, "www.modelscope.ai": 40e6}          # modelscope.cn: None (404 for this repo)
        order, mirrors, switch = self.hosts()
        self.assertEqual(order, ["huggingface.co", "www.modelscope.ai"])
        self.assertEqual(len(mirrors), 2)
        self.assertIsNotNone(switch)
        text = self.out.getvalue()
        self.assertIn("Hugging Face first", text)
        result = next(line for line in text.splitlines() if "download source:" in line)
        self.assertNotIn("modelscope.cn", result)                                   # (the "measuring ..." line names every host it probes; the result names only the ones that answered)
        self.assertNotIn("did not answer", text)
        self.assertNotIn("[!]", text)

    def test_modelscope_faster_goes_first(self):
        self.paces = {"huggingface.co": 20e6, "www.modelscope.cn": None, "www.modelscope.ai": 90e6}
        order, _m, _s = self.hosts()
        self.assertEqual(order, ["www.modelscope.ai", "huggingface.co"])
        self.assertIn("ModelScope (modelscope.ai) first", self.out.getvalue())

    def test_hugging_face_keeps_first_place_on_a_near_tie(self):
        self.paces = {"huggingface.co": 100e6, "www.modelscope.ai": 110e6, "www.modelscope.cn": 50e6}
        self.assertEqual(self.hosts()[0], ["huggingface.co", "www.modelscope.ai", "www.modelscope.cn"])

    def test_nothing_answered_keeps_the_listed_order_without_a_line(self):
        self.paces = {}
        order, _m, switch = self.hosts()
        self.assertEqual(order, ["huggingface.co", "www.modelscope.cn", "www.modelscope.ai"])
        self.assertIsNone(switch)
        self.assertNotIn("download source:", self.out.getvalue())

    def test_a_source_set_by_hand_goes_first_and_nothing_is_measured(self):
        self.listed = [{"kind": "http", "base": "https://my.mirror/nemo", "files": {}}] + list(SHIPPED)
        self.paces = {"www.modelscope.ai": 999e6}
        order, _m, _s = self.hosts()
        self.assertEqual(order[0], "my.mirror")
        self.assertEqual(self.measured, [])

    def test_source_huggingface_measures_nothing(self):
        self.setting("huggingface")
        self.paces = {"www.modelscope.ai": 999e6}
        order, _m, _s = self.hosts()
        self.assertEqual(order[0], "huggingface.co")
        self.assertEqual(self.measured, [])

    def test_source_modelscope_puts_modelscope_first(self):
        self.setting("modelscope")
        self.paces = {"www.modelscope.ai": 60e6}                                   # .cn: 404
        order, _m, _s = self.hosts()
        self.assertEqual(order[0], "www.modelscope.ai")
        self.assertNotIn("www.modelscope.cn", order)
        self.assertEqual(order[-1], "huggingface.co")

    def test_measured_once_and_the_tokenizer_files_follow(self):
        self.paces = {"huggingface.co": 20e6, "www.modelscope.ai": 90e6}
        self.hosts(F.MODEL_FILES["Compact"])
        n = len(self.measured)
        self.assertEqual(n, 3)
        self.hosts(F.DMTP5_FILE)
        tok = self.hosts(F.TOKENIZER_NEEDED[0])[0]
        self.assertEqual(len(self.measured), n)                                     # no second measurement
        self.assertEqual(tok[0], "www.modelscope.ai")

    def test_a_small_file_first_is_not_measured(self):
        self.paces = {"www.modelscope.ai": 90e6}
        order = self.hosts(F.TOKENIZER_NEEDED[0])[0]
        self.assertEqual(self.measured, [])
        self.assertEqual(order, ["huggingface.co", "www.modelscope.cn", "www.modelscope.ai"])

    def fetch(self, side_effect, name=F.DMTP5_FILE):
        calls = []

        def dl(url, dst, what=None, **kw):
            calls.append((url, kw))
            return side_effect(url, dst, kw)
        with tempfile.TemporaryDirectory() as td, mock.patch.object(setup, "download", side_effect=dl), mock.patch.object(setup, "nemochonk_verify"):
            got = setup.nemochonk_fetch(mock.Mock(gguf_dir=None), name, Path(td), False)
            self.assertEqual(got.name, name)
        return calls

    def test_fetch_uses_the_fastest_host_with_the_others_as_mirrors(self):
        self.paces = {"huggingface.co": 20e6, "www.modelscope.ai": 90e6}
        calls = self.fetch(lambda url, dst, kw: None)
        self.assertEqual(len(calls), 1)
        url, kw = calls[0]
        self.assertTrue(url.startswith("https://www.modelscope.ai/"))
        self.assertEqual(len(kw["mirrors"]), 2)
        self.assertIsNotNone(kw["switch_below"])

    def test_a_crawling_first_host_hands_over(self):
        self.paces = {"huggingface.co": 300e6, "www.modelscope.ai": 280e6}

        def first_slow(url, dst, kw):
            if url.startswith("https://huggingface.co/"):
                raise setup.SourceTooSlow(1e6)
        calls = self.fetch(first_slow)
        self.assertEqual([c[0].split("/")[2] for c in calls], ["huggingface.co", "www.modelscope.ai"])
        self.assertIsNone(calls[1][1]["switch_below"])
        self.assertIn("continuing from www.modelscope.ai", self.out.getvalue())

    # ---- one host, two addresses ----
    def shipped_gsqrco(self, name):
        """The addresses of a GSQ-RCO file in the order data/nemochonk-sources.json lists them."""
        return [f"{s['base']}/{name}" for s in json.loads(F.SOURCES_FILE.read_text(encoding="utf-8"))["gsqrco_sources"]]

    def test_a_gsq_rco_file_is_asked_at_the_pinned_commit_then_at_main(self):
        for word in DS.CHOICES:
            self.setting(word)
            for name in F.GSQRCO_MODEL_FILES.values():
                with self.subTest(setting=word, name=name):
                    want = self.shipped_gsqrco(name)
                    self.assertIn(f"/resolve/{F.GSQRCO_REVISION}/", want[0])
                    self.assertIn("/resolve/main/", want[1])
                    srcs, mirrors, switch = setup.nemochonk_source_plan(name)
                    self.assertEqual([F.urls_for(name, s)[0] for s in srcs], want)
                    self.assertEqual(list(mirrors), want)
                    self.assertIsNone(switch)
        self.assertEqual(self.measured, [])                                         # one host: nothing to choose

    def test_fetch_takes_a_gsq_rco_file_from_the_pinned_commit(self):
        name = F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ3_S"]
        self.assertEqual([c[0] for c in self.fetch(lambda url, dst, kw: None, name)], self.shipped_gsqrco(name)[:1])

    def test_fetch_falls_back_to_main_when_the_pinned_commit_is_gone(self):
        name = F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ3_S"]

        def pin_gone(url, dst, kw):
            if F.GSQRCO_REVISION in url:
                raise SystemExit(1)
        self.assertEqual([c[0] for c in self.fetch(pin_gone, name)], self.shipped_gsqrco(name))
        self.assertIn("that source did not work; trying the next one", self.out.getvalue())

    def test_beside_modelscope_both_addresses_stay_under_every_setting(self):
        self.listed = TWO_ON_ONE_HOST
        fast, slow = ({"huggingface.co": hf, "www.modelscope.cn": 5e6, "www.modelscope.ai": 90e6} for hf in (300e6, 20e6))
        for word, paces, want in (("huggingface", fast, [PIN, MAIN, CN, AI]), ("modelscope", fast, [AI, CN, PIN, MAIN]), ("auto", fast, [PIN, MAIN, AI, CN]),
                                  ("auto", slow, [AI, PIN, MAIN, CN]), ("auto", {}, [PIN, MAIN, CN, AI])):
            with self.subTest(setting=word, paces=paces), mock.patch.object(setup, "_NEMO_RATES", {}):
                self.setting(word)
                self.paces = paces
                self.assertEqual([s["base"] for s in setup.nemochonk_source_plan(F.DMTP5_FILE)[0]], want)

    def test_a_host_with_two_addresses_is_measured_once_at_the_first(self):
        self.listed = TWO_ON_ONE_HOST
        self.paces = {"huggingface.co": 300e6, "www.modelscope.ai": 90e6}
        self.hosts(F.DMTP5_FILE)
        self.assertEqual([c.args[0] for c in setup.download_source.measure.call_args_list], [f"{b}/{F.DMTP5_FILE}" for b in (PIN, CN, AI)])
        self.assertEqual(self.out.getvalue().count("Hugging Face 300.0 MB/s"), 1)

    def test_a_crawling_host_is_not_left_for_its_own_second_address(self):
        self.listed = TWO_ON_ONE_HOST
        self.paces = {"huggingface.co": 300e6, "www.modelscope.ai": 280e6}

        def first_slow(url, dst, kw):
            if url.startswith(PIN):
                raise setup.SourceTooSlow(1e6)
        self.assertEqual([c[0] for c in self.fetch(first_slow)], [f"{b}/{F.DMTP5_FILE}" for b in (PIN, AI)])
        self.assertIn("continuing from www.modelscope.ai", self.out.getvalue())

    def test_no_switch_when_only_the_second_address_of_the_same_host_is_fast(self):
        self.listed = TWO_ON_ONE_HOST
        self.paces = {"huggingface.co": 300e6, "www.modelscope.ai": 1e6}            # ModelScope is not worth leaving for
        order, _m, switch = self.hosts(F.DMTP5_FILE)
        self.assertEqual(order, ["huggingface.co", "huggingface.co", "www.modelscope.ai"])
        self.assertIsNone(switch)


if __name__ == "__main__":
    unittest.main()
