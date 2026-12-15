import io
import json
import os
import tempfile
import unittest

from gpuensemble_planner import hub, mtp
from gpuensemble_planner.devices import GIB, Device, Host
from gpuensemble_planner.plan import Plan, Stage

try:  # run by discover (-s tests) or by name (tests.test_mtp)
    from test_gguf import write_gguf
except ImportError:
    from tests.test_gguf import write_gguf

MIB = 1024**2

# The files of unsloth/Qwen3.8-Flash-Next-GGUF that matter here (2026-12-04)
FLASH_NEXT = [
    hub.RemoteFile("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf", 11),
    hub.RemoteFile("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00002.gguf", 100),
    hub.RemoteFile("mtp-Qwen3.8-Flash-Next-Q8_0.gguf", 4137),
    hub.RemoteFile("MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf", 4137),
    hub.RemoteFile("MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", 2790),
    hub.RemoteFile("MTP/mtp-Qwen3.8-Flash-Next-BF16.gguf", 7770),
    hub.RemoteFile("MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", 2790),
    hub.RemoteFile("MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf", 1910),
]

HEAD_META = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 49, "qwen4exp.nextn_predict_layers": 1}


def head_tensors(experts=2700, table=680, output=680, attention=80):
    return [("token_embd.weight", table * MIB), ("output.weight", output * MIB),
            ("blk.48.attn_q.weight", attention * MIB), ("blk.48.nextn.eh_proj.weight", MIB),
            ("blk.48.ffn_gate_exps.weight", experts // 3 * MIB), ("blk.48.ffn_up_exps.weight", experts // 3 * MIB),
            ("blk.48.ffn_down_exps.weight", experts // 3 * MIB)]


def card(name, llama, rpc=None):
    return Device(name, vram_bytes=8 * GIB, bandwidth=400e9, llama_device=llama, rpc=rpc)


def plan_on(stages, cpu_bytes=40 * GIB):
    return Plan(model="m", mode="moe", context=8192, stages=stages, cpu_layers=0, cpu_bytes=cpu_bytes,
                seconds_per_token=0.2)


def stage(device, used_gib, capacity_gib=7.0):
    return Stage(device=device, first_layer=0, last_layer=5, weight_bytes=int(used_gib * GIB), kv_bytes=0,
                 head_bytes=0, capacity_bytes=int(capacity_gib * GIB), seconds_per_token=0.05)


class HeadFileTest(unittest.TestCase):
    def test_which_head(self):
        # the top folder's copy, Q8_0 before the smaller Q4_K_M; "shared" heads are never taken
        self.assertEqual(hub.select_mtp(FLASH_NEXT).path, "mtp-Qwen3.8-Flash-Next-Q8_0.gguf")
        self.assertEqual(hub.select_mtp(FLASH_NEXT[3:]).path, "MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf")
        self.assertEqual(hub.select_mtp(FLASH_NEXT[4:]).path, "MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf")
        with self.assertRaisesRegex(LookupError, "no MTP head"):
            hub.select_mtp(FLASH_NEXT[:2] + FLASH_NEXT[6:])
        self.assertFalse(hub.is_mtp_head("Qwen3.8-Flash-Next-DFlash2-mtp-Q4_0.gguf.part"))
        self.assertFalse(hub.is_mtp_head("dflash-mtp-model.gguf"))
        self.assertFalse(hub.is_mtp_head("smtpserver.gguf"))
        # the model itself is still picked without its head
        self.assertEqual([f.path.rsplit("/", 1)[-1] for f in hub.select_gguf(FLASH_NEXT, "UD-Q4_K_XL")],
                         ["Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf",
                          "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00002.gguf"])

    def test_downloaded_next_to_the_model(self):
        entry = {"id": "qwen3.8-flash-next", "name": "Flash-Next", "hf_repo": "unsloth/Qwen3.8-Flash-Next-GGUF"}
        listing = [{"type": "file", "path": f.path, "size": 5} for f in FLASH_NEXT]

        class Response(io.BytesIO):
            headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()
        urls = []

        def opener(req, timeout=None):
            urls.append(req.full_url)
            return Response(json.dumps(listing).encode() if "/api/" in req.full_url else b"12345")
        with tempfile.TemporaryDirectory() as base:
            self.assertIsNone(hub.find_mtp(entry, base))
            with self.assertRaisesRegex(LookupError, "not downloaded"):
                hub.pull_mtp(entry, base, opener=opener, say=lambda s: None, confirm=lambda q: False)
            asked = []
            path = hub.pull_mtp(entry, base, opener=opener, say=lambda s: None,
                                confirm=lambda q: asked.append(q) or True)
            self.assertIn("MTP head", asked[0])
            self.assertEqual(path, os.path.join(hub.local_path(entry, base), "mtp-Qwen3.8-Flash-Next-Q8_0.gguf"))
            self.assertTrue(urls[-1].endswith("/resolve/main/mtp-Qwen3.8-Flash-Next-Q8_0.gguf"))
            # found on disk: no network
            n = len(urls)
            self.assertEqual(hub.pull_mtp(entry, base, opener=opener), path)
            self.assertEqual(len(urls), n)
            # a catalog entry can turn it off
            off = dict(entry, mtp=False)
            self.assertIsNone(hub.find_mtp(off, base))
            with self.assertRaisesRegex(LookupError, "not used"):
                hub.pull_mtp(off, base, opener=opener)

    def test_head_from_another_repository(self):
        # ggml-org's Qwen4-35B-A3B files have no head; the catalog names unsloth's repository for it, and
        # the head still lands beside the model
        entry = {"id": "qwen4-35b-a3b", "name": "Qwen4", "hf_repo": "ggml-org/Qwen4-35B-A3B-GGUF",
                 "mtp": "auto", "mtp_repo": "unsloth/Qwen4-35B-A3B-GGUF"}
        listing = [{"type": "file", "path": p, "size": 5} for p in
                   ("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf",
                    "MTP/mtp-Qwen4-35B-A3B-BF16.gguf")]

        class Response(io.BytesIO):
            headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()
        urls = []

        def opener(req, timeout=None):
            urls.append(req.full_url)
            return Response(json.dumps(listing).encode() if "/api/" in req.full_url else b"12345")
        with tempfile.TemporaryDirectory() as base:
            path = hub.pull_mtp(entry, base, opener=opener, say=lambda s: None)
            self.assertEqual(path, os.path.join(hub.local_path(entry, base), "MTP", "mtp-Qwen4-35B-A3B-Q8_0.gguf"))
            self.assertIn("/api/models/unsloth/Qwen4-35B-A3B-GGUF/", urls[0])
            self.assertTrue(urls[-1].endswith("/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"))
            self.assertEqual(hub.find_mtp(entry, base), path)

    def test_qwen4_in_the_catalog(self):
        from gpuensemble_planner import catalogs
        with open(catalogs.BUNDLED, encoding="utf-8") as f:
            [qwen4] = [e for e in json.load(f)["models"] if e["id"] == "qwen4-35b-a3b"]
        usable = catalogs.usable_here(qwen4)
        # its head comes from unsloth's repository with --mtp auto; not by default (slower on b12375 with
        # the whole model on one RTX 4090, 2026-12-08)
        self.assertEqual(hub.mtp_repo(usable), "unsloth/Qwen4-35B-A3B-GGUF")
        self.assertNotIn("mtp", usable)
        # (under requires: versions before 0.1.5 never see the model, nor its head)
        self.assertNotIn("mtp", qwen4)


class HeadPlaceTest(unittest.TestCase):
    def test_read_head(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mtp.gguf")
            write_gguf(path, HEAD_META, head_tensors())
            head = mtp.read_head(path)
            # experts and the token table in RAM, the rest (and the draft's buffers) on a card
            self.assertAlmostEqual(head.ram_bytes / MIB, 2700 + 680, delta=2)
            self.assertAlmostEqual(head.card_bytes / MIB, 680 + 80 + 1 + 384, delta=2)
            # a file without a nextn block is not a head
            other = os.path.join(d, "model.gguf")
            write_gguf(other, {"general.architecture": "qwen4exp", "qwen4exp.block_count": 48},
                       [("blk.0.attn_q.weight", MIB)])
            with self.assertRaisesRegex(ValueError, "not an MTP head"):
                mtp.read_head(other)

    def test_card_with_room(self):
        head = mtp.MtpHead("h.gguf", card_bytes=1 * GIB, ram_bytes=3 * GIB)
        devices = [card("4090", "RPC0", rpc="10.0.0.2:50052"), card("CUDA0", "CUDA0"), card("CUDA1", "CUDA1")]
        # the card of this PC with the most room; a card on another PC is never taken
        p = plan_on([stage("4090", 1.0), stage("CUDA0", 4.8), stage("CUDA1", 5.5)])
        self.assertEqual(mtp.draft_card(p, devices, head).name, "CUDA0")
        # no room anywhere: all on the CPU, and then it needs RAM for the whole head
        full = plan_on([stage("4090", 1.0), stage("CUDA0", 6.5), stage("CUDA1", 6.5)])
        self.assertIsNone(mtp.draft_card(full, devices, head))
        self.assertEqual(mtp.ram_needed(head, None), 3 * GIB + 1 * GIB - mtp.DRAFT_BUFFER_BYTES)
        self.assertEqual(mtp.ram_needed(head, devices[1]), 3 * GIB)

    def test_ram(self):
        head = mtp.MtpHead("h.gguf", card_bytes=1 * GIB, ram_bytes=3 * GIB)
        host = Host(ram_bytes=50 * GIB, cpu_bandwidth=50e9, expert_bandwidth=50e9)
        self.assertTrue(mtp.fits_in_ram(plan_on([], cpu_bytes=46 * GIB), host, head, card("CUDA0", "CUDA0")))
        self.assertFalse(mtp.fits_in_ram(plan_on([], cpu_bytes=48 * GIB), host, head, card("CUDA0", "CUDA0")))

    def test_arguments(self):
        # what was measured on three PCs (2026-12-04), with the draft's experts on the CPU
        self.assertEqual(mtp.draft_args("D:/m/mtp.gguf", card("CUDA0", "CUDA0")),
                         ["-md", "D:/m/mtp.gguf", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                          "-devd", "CUDA0", "-ngld", "99", "-otd", "ffn_.*_exps=CPU"])
        self.assertEqual(mtp.draft_args("mtp.gguf", None, draft_tokens=2)[-2:], ["-ngld", "0"])


class UpTest(unittest.TestCase):
    def test_head_beside_a_named_file(self):
        from types import SimpleNamespace
        from gpuensemble_planner.cli import _mtp_extra
        host = Host(ram_bytes=50 * GIB, cpu_bandwidth=50e9, expert_bandwidth=50e9)
        devices = [card("CUDA0", "CUDA0")]
        p = plan_on([stage("CUDA0", 4.0)], cpu_bytes=40 * GIB)
        args = SimpleNamespace(dir=None, yes=True)
        said = []
        with tempfile.TemporaryDirectory() as d:
            model = os.path.join(d, "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf")
            self.assertEqual(_mtp_extra("auto", None, model, p, devices, host, args, said.append), [])
            head = os.path.join(d, "mtp-Qwen3.8-Flash-Next-Q8_0.gguf")
            write_gguf(head, HEAD_META, head_tensors())
            self.assertEqual(_mtp_extra("off", None, model, p, devices, host, args, said.append), [])
            got = _mtp_extra("auto", None, model, p, devices, host, args, said.append)
            self.assertEqual(got[:2], ["-md", head])
            self.assertIn("-devd", got)
            self.assertIn("drafts 3 tokens ahead", said[-1])
            # the model leaves too little RAM: not used, and said why
            tight = plan_on([stage("CUDA0", 4.0)], cpu_bytes=48 * GIB)
            self.assertEqual(_mtp_extra("auto", None, model, tight, devices, host, args, said.append), [])
            self.assertIn("RAM", said[-1])


try:  # run by discover (-s tests) or by name (tests.test_mtp)
    from test_up import UpCase
except ImportError:
    from tests.test_up import UpCase


class CatalogDefaultTest(UpCase):
    """A catalog model marked ``"mtp": "auto"`` gets its head in the usual mode too, unless --mtp off."""

    def up_with(self, entry_more: dict, *args: str):
        from unittest import mock
        from gpuensemble_planner import cli
        real = cli._find_entry
        path = os.path.join(self.home, "mtp-head-Q8_0.gguf")
        found = mtp.MtpHead(path, card_bytes=1 * GIB, ram_bytes=2 * GIB)
        with mock.patch.object(cli, "_find_entry", side_effect=lambda m, c: dict(real(m, c), **entry_more)), \
                mock.patch.object(cli.hub, "pull_mtp", return_value=path) as pull, \
                mock.patch.object(cli.mtp, "read_head", return_value=found):
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", *args)
        self.assertEqual(code, 0, err)
        return cli.run.call_args.args[3], pull, err

    def test_marked_model(self):
        extra, pull, err = self.up_with({"mtp": "auto"})
        pull.assert_called_once()
        self.assertEqual(extra[extra.index("-md") + 1], os.path.join(self.home, "mtp-head-Q8_0.gguf"))
        self.assertIn("--spec-type", extra)
        self.assertIn("drafts 3 tokens ahead", err)

    def test_turned_off(self):
        extra, pull, _ = self.up_with({"mtp": "auto"}, "--mtp", "off")
        pull.assert_not_called()
        self.assertNotIn("-md", extra)

    def test_unmarked_model(self):
        extra, pull, _ = self.up_with({})
        pull.assert_not_called()
        self.assertNotIn("-md", extra)


if __name__ == "__main__":
    unittest.main()


class DraftStatesTest(unittest.TestCase):
    """llama.cpp keeps a copy of each recurrent state for every drafted token (n_rs_seq): the plan counts them."""

    def model(self, architecture="qwen4exp"):
        from gpuensemble_planner.model import LayerProfile, ModelProfile
        # Flash-Next-like: three of every four layers recurrent (3.1 MiB of state each), the fourth attention
        layers = [LayerProfile(100 * MIB, 600 * MIB, 0 if i % 4 != 3 else 4096, int(3.1 * MIB) if i % 4 != 3 else 0)
                  for i in range(48)]
        return ModelProfile("m", architecture, layers, head_bytes=600 * MIB, embed_bytes=600 * MIB,
                            n_expert=512, n_expert_used=10)

    def test_counted_four_times(self):
        m = self.model()
        d = mtp.with_draft_states(m)
        self.assertEqual([lp.state_bytes for lp in d.layers[:4]], [4 * int(3.1 * MIB)] * 3 + [0])
        self.assertEqual(m.layers[0].state_bytes, int(3.1 * MIB))  # (the model itself is left as it was)
        # layers 12-34 of the E5's failed start: 18 recurrent layers x 3.1 MiB x 4 sequences x 3 copies
        self.assertEqual(mtp.draft_state_bytes(m, 12, 34), 18 * int(3.1 * MIB) * 4 * 3)
        self.assertGreater(mtp.draft_state_bytes(m), 1.2 * GIB)  # (all 36 recurrent layers)
        # a model llama.cpp does not take back keeps no copies
        other = self.model("gpt-oss")
        self.assertIs(mtp.with_draft_states(other), other)
        self.assertEqual(mtp.draft_state_bytes(other), 0)

    def test_plan_leaves_room(self):
        from gpuensemble_planner.plan import make_plan
        m = self.model()
        devices = [Device(f"GPU{i}", vram_bytes=8 * GIB, bandwidth=400e9, llama_device=f"CUDA{i}") for i in range(2)]
        host = Host(ram_bytes=60 * GIB, cpu_bandwidth=50e9, expert_bandwidth=50e9)
        plain = make_plan(m, devices, host, context=16384)
        drafting = make_plan(mtp.with_draft_states(m), devices, host, context=16384)
        for s in drafting.stages:
            if s.n_layers:
                # what the plan holds on each card covers the copies of its own layers
                self.assertLessEqual(s.used_bytes, s.capacity_bytes)
        # ... which the plan without them does not
        on_cards = lambda p: sum(s.kv_bytes for s in p.stages if not s.device.startswith("CPU"))
        self.assertGreater(on_cards(drafting), on_cards(plain))
        # a plan made without them is short where its cards are full
        full = plan_on([Stage("GPU0", 12, 34, int(6.2 * GIB), int(0.4 * GIB), 0, int(6.7 * GIB), 0.05)])
        self.assertEqual(mtp.short_of_draft_states(full, m), ["GPU0"])
        roomy = plan_on([Stage("GPU0", 12, 34, int(5.2 * GIB), int(0.4 * GIB), 0, int(6.7 * GIB), 0.05)])
        self.assertEqual(mtp.short_of_draft_states(roomy, m), [])
