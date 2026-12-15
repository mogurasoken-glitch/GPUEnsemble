"""Lookup tables left on the disk: Qwen3.8-Flash-Next's 27 GiB of n-gram rows (per_layer_token_embd)."""

import dataclasses
import os
import unittest

from gpuensemble_planner.devices import GIB, load_rig
from gpuensemble_planner.gguf import GGUFFile, TensorInfo
from gpuensemble_planner.llamacpp import lazy_lookup, llama_command
from gpuensemble_planner.model import ModelProfile, profile_from_gguf
from gpuensemble_planner.plan import PlanError, make_plan

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
ISTA = os.path.join(EXAMPLES, "qwen3.8-flash-next-ista-iq3_xxs.json")


def e5():
    return load_rig(os.path.join(EXAMPLES, "rig-e5-turing.json"))


def header(heads: list[int] | None) -> GGUFFile:
    """A two-layer qwen4exp-like header with a per-layer table of 160-wide rows."""
    meta = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 2, "qwen4exp.embedding_length": 2560,
            "qwen4exp.attention.head_count": 24, "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.expert_count": 512, "qwen4exp.expert_used_count": 10}
    if heads is not None:
        meta["qwen4exp.ple.head_vocab_sizes"] = heads
    rows = 320_001_536
    tensors = [
        TensorInfo("token_embd.weight", (2560, 248320), 11, 0, nbytes=272_000_000),
        TensorInfo("per_layer_token_embd.weight", (160, rows), 20, 0, nbytes=rows * 90),
        TensorInfo("blk.0.ffn_up_exps.weight", (2560, 640, 512), 18, 0, nbytes=400_000_000),
        TensorInfo("blk.1.ffn_up_exps.weight", (2560, 640, 512), 18, 0, nbytes=400_000_000),
        TensorInfo("output.weight", (2560, 248320), 13, 0, nbytes=430_000_000),
    ]
    return GGUFFile(path="x.gguf", version=3, metadata=meta, tensors=tensors)


class ProfileTest(unittest.TestCase):
    def test_ngram_table_is_a_lookup_table(self) -> None:
        p = profile_from_gguf(header([20_000_003] * 16))
        self.assertEqual(p.lookup_bytes, 320_001_536 * 90)
        self.assertEqual(p.embed_bytes, 272_000_000 + p.lookup_bytes)
        # 16 rows of 90 bytes a token, each in a 4 KiB page of its own.
        self.assertEqual(p.lookup_touch_bytes, 16 * 4096)

    def test_one_row_a_token_without_ngram_heads(self) -> None:
        self.assertEqual(profile_from_gguf(header(None)).lookup_touch_bytes, 4096)

    def test_token_embedding_alone_has_no_lookup_table(self) -> None:
        g = header(None)
        g.tensors = [t for t in g.tensors if not t.name.startswith("per_layer")]
        self.assertEqual(profile_from_gguf(g).lookup_bytes, 0)

    def test_lookup_fields_survive_json(self) -> None:
        p = profile_from_gguf(header([1] * 16))
        import json
        q = ModelProfile.from_dict(json.loads(p.to_json()))
        self.assertEqual((q.lookup_bytes, q.lookup_touch_bytes), (p.lookup_bytes, p.lookup_touch_bytes))


class RamTest(unittest.TestCase):
    def test_resident_rows_grow_with_the_context(self) -> None:
        m = ModelProfile.from_json_file(ISTA)
        ram = 52 * GIB
        self.assertTrue(m.lookup_on_disk(ram))
        small = m.embed_ram_bytes(8192, ram)
        self.assertAlmostEqual((small - (m.embed_bytes - m.lookup_bytes)) / GIB, 0.5, places=3)
        self.assertEqual(m.embed_ram_bytes(10**9, ram), m.embed_bytes)  # never more than the table

    def test_tables_stay_on_disk_with_less_ram_than_the_rest(self) -> None:
        # 43.6 GiB without the table and 22 GiB of RAM: the plan puts the rest on the GPUs.
        m = ModelProfile.from_json_file(ISTA)
        self.assertTrue(m.lookup_on_disk(22 * GIB))
        self.assertLess(m.embed_ram_bytes(8192, 22 * GIB), GIB)
        self.assertFalse(m.lookup_on_disk(None))
        self.assertEqual(m.embed_ram_bytes(8192, None), m.embed_bytes)


class E5Test(unittest.TestCase):
    def test_ista_iq3_xxs_fits_the_e5_with_the_table_on_disk(self) -> None:
        devices, host = e5()
        m = ModelProfile.from_json_file(ISTA)
        plan = make_plan(m, devices, host, context=8192)
        self.assertLess(plan.cpu_bytes, host.ram_bytes)
        self.assertGreater(plan.tokens_per_second, 0)
        cmd = llama_command(plan, m, devices, tool="server", threads=host.threads, ram_bytes=host.ram_bytes)
        # the rest is read into RAM; llama.cpp leaves the table mapped (lazy) also then
        self.assertEqual(cmd.args[cmd.args.index("-lm") + 1], "none")
        self.assertIn("--no-host", cmd.args)
        self.assertTrue(any("except its 26.8 GiB of lookup tables, which stay on the disk" in n for n in cmd.notes))

    def test_tables_llama_cpp_does_not_read_lazily_keep_the_file_mapped(self) -> None:
        devices, host = e5()
        m = ModelProfile.from_json_file(ISTA)
        plan = make_plan(m, devices, host, context=8192)
        for arch, lookup in (("other", m.lookup_bytes), ("qwen4exp", 3 * GIB)):
            other = dataclasses.replace(m, architecture=arch, lookup_bytes=lookup)
            self.assertFalse(lazy_lookup(other))
            cmd = llama_command(plan, other, devices, tool="server", threads=host.threads, ram_bytes=host.ram_bytes)
            self.assertNotIn("-lm", cmd.args)
            self.assertTrue(any("memory-mapped" in n for n in cmd.notes))
        self.assertTrue(lazy_lookup(m))

    def test_with_the_table_in_ram_it_does_not_fit(self) -> None:
        devices, host = e5()
        m = ModelProfile.from_json_file(ISTA)
        m.lookup_bytes = 0
        with self.assertRaises(PlanError):
            make_plan(m, devices, host, context=8192)

    def test_a_model_without_lookup_tables_is_still_read_into_ram(self) -> None:
        devices, host = e5()
        m = ModelProfile.from_json_file(os.path.join(EXAMPLES, "gpt-oss-120b.json"))
        plan = make_plan(m, devices, host, context=8192)
        cmd = llama_command(plan, m, devices, tool="server", threads=host.threads, ram_bytes=host.ram_bytes)
        self.assertIn("-lm", cmd.args)


if __name__ == "__main__":
    unittest.main()
