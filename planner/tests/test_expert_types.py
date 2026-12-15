"""The CPU's rate for experts by weight type: low-bit i-quants run slower per byte (benchmarks/cpu-expert-types.md)."""

import dataclasses
import json
import os
import unittest

from gpuensemble_planner.devices import GIB, SLOW_EXPERT_TYPES, detect_host, load_rig
from gpuensemble_planner.gguf import GGUFFile, TensorInfo, type_name
from gpuensemble_planner.llamacpp import llama_command
from gpuensemble_planner.model import ModelProfile, profile_from_gguf
from gpuensemble_planner.plan import MOE_OFFLOAD_MIN_BATCH, make_plan, offload_min_batch

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
ISTA = os.path.join(EXAMPLES, "qwen3.8-flash-next-ista-iq3_xxs.json")
GPT_OSS = os.path.join(EXAMPLES, "gpt-oss-120b.json")


def e5():
    return load_rig(os.path.join(EXAMPLES, "rig-e5-turing.json"))


class TypeNameTest(unittest.TestCase):
    def test_names(self) -> None:
        self.assertEqual(type_name(18), "IQ3_XXS")
        self.assertEqual(type_name(39), "MXFP4")
        self.assertEqual(type_name(42), "Q2_0")
        self.assertEqual(type_name(99), "TYPE99")


class ProfileTest(unittest.TestCase):
    def header(self) -> GGUFFile:
        meta = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 2, "qwen4exp.expert_count": 512,
                "qwen4exp.expert_used_count": 10}
        tensors = [
            TensorInfo("blk.0.ffn_up_exps.weight", (2560, 640, 512), 18, 0, nbytes=300),
            TensorInfo("blk.0.ffn_down_exps.weight", (640, 2560, 512), 20, 0, nbytes=500),
            TensorInfo("blk.1.ffn_up_exps.weight", (2560, 640, 512), 18, 0, nbytes=200),
            TensorInfo("blk.1.attn_q.weight", (2560, 2560), 8, 0, nbytes=1000),
            TensorInfo("output.weight", (2560, 248320), 13, 0, nbytes=100),
        ]
        return GGUFFile(path="x.gguf", version=3, metadata=meta, tensors=tensors)

    def test_expert_bytes_by_type(self) -> None:
        p = profile_from_gguf(self.header())
        self.assertEqual(p.expert_types, {"IQ3_XXS": 500, "IQ4_NL": 500})  # attention is not counted

    def test_the_largest_expert_tensor(self) -> None:
        # what a prompt chunk copies to a card at a time (plan._Prefix)
        p = profile_from_gguf(self.header())
        self.assertEqual((p.expert_tensor_bytes, p.largest_expert_tensor), (500, 500))
        self.assertEqual(ModelProfile.from_dict(json.loads(p.to_json())).largest_expert_tensor, 500)
        # a profile written before this was recorded: a third of the largest layer's experts
        old = json.loads(p.to_json())
        del old["expert_tensor_bytes"]
        self.assertEqual(ModelProfile.from_dict(old).largest_expert_tensor, 800 // 3)

    def test_types_survive_json(self) -> None:
        p = profile_from_gguf(self.header())
        self.assertEqual(ModelProfile.from_dict(json.loads(p.to_json())).expert_types, p.expert_types)


class FactorTest(unittest.TestCase):
    def test_time_adds_up_over_the_types(self) -> None:
        m = ModelProfile("m", "x", [], 0, 0, expert_types={"IQ3_XXS": 1, "MXFP4": 1})
        # half the bytes at a third of the rate: 1/3 + 1 = 4 units of time for 2 of bytes
        self.assertAlmostEqual(m.expert_rate_factor({"IQ3_XXS": 1 / 3}), 0.5)
        self.assertEqual(m.expert_rate_factor({}), 1.0)
        self.assertEqual(ModelProfile("m", "x", [], 0, 0).expert_rate_factor(SLOW_EXPERT_TYPES), 1.0)

    def test_ista_iq3_xxs_mix(self) -> None:
        # 80% of its experts in the slow types, 20% IQ4_NL
        f = ModelProfile.from_json_file(ISTA).expert_rate_factor(SLOW_EXPERT_TYPES)
        self.assertAlmostEqual(f, 0.38, places=2)

    def test_rig_file_and_detected_host_know_the_types(self) -> None:
        self.assertEqual(e5()[1].expert_type_rates, SLOW_EXPERT_TYPES)
        self.assertEqual(detect_host(52).expert_type_rates, SLOW_EXPERT_TYPES)


class PlanTest(unittest.TestCase):
    def test_ista_estimate_meets_the_e5_measurement(self) -> None:
        # Measured on the E5 (2026-11-25): 8.98 tokens/s; the MXFP4 rate gave 16.4.
        devices, host = e5()
        m = ModelProfile.from_json_file(ISTA)
        plan = make_plan(m, devices, host)
        self.assertAlmostEqual(plan.expert_rate, 0.38, places=2)
        self.assertGreater(plan.tokens_per_second_empty, 7.5)
        self.assertLess(plan.tokens_per_second_empty, 10.0)
        fast = make_plan(m, devices, dataclasses.replace(host, expert_type_rates={}))
        self.assertGreater(fast.tokens_per_second_empty, 15.0)

    def test_mxfp4_is_unchanged(self) -> None:
        devices, host = e5()
        m = ModelProfile.from_json_file(GPT_OSS)
        m.expert_types = {"MXFP4": sum(layer.expert_bytes for layer in m.layers)}
        plan = make_plan(m, devices, host, context=12288)
        self.assertEqual(plan.expert_rate, 1.0)
        bare = make_plan(m, devices, dataclasses.replace(host, expert_type_rates={}), context=12288)
        self.assertAlmostEqual(plan.seconds_per_token, bare.seconds_per_token)


class TwoSupersRigTest(unittest.TestCase):
    def test_estimates_meet_the_e5_measurements_with_two_supers(self) -> None:
        # Measured on the E5 with two 2080 SUPER, `up` alone (2026-11-27, benchmarks/e5-two-supers-rig.md):
        # gpt-oss-120b 11.79 and 11.72 tokens/s at ~4k context, Qwen3.8-Flash-Next IQ3_XXS 11.06 and 10.73.
        devices, host = load_rig(os.path.join(EXAMPLES, "rig-e5-supers.json"))
        for path, measured in ((GPT_OSS, 11.72), (ISTA, 10.73)):
            plan = make_plan(ModelProfile.from_json_file(path), devices, host)
            self.assertLess(abs(plan.tokens_per_second / measured - 1), 0.10, path)


class ChunkTest(unittest.TestCase):
    def test_ista_keeps_4096_chunks(self) -> None:
        # Measured on the E5 (2026-11-25): chunks of 4096 generated at 8.48 tokens/s, chunks of 512 at 6.72,
        # though the estimate put 512 ahead by 11%; 1024-token prompts at 69 tokens/s against 24.
        devices, _ = e5()
        m = ModelProfile.from_json_file(ISTA)
        for host in (e5()[1], detect_host(51)):
            self.assertEqual(make_plan(m, devices, host).ubatch, 4096)


class MinBatchTest(unittest.TestCase):
    def test_edge_falls_with_the_rate(self) -> None:
        devices, host = e5()
        m = ModelProfile.from_json_file(ISTA)
        plan = make_plan(m, devices, host, chunk=4096)
        self.assertEqual(plan.ubatch, 4096)
        cmd = llama_command(plan, m, devices)
        edge = int(cmd.env["GGML_OP_OFFLOAD_MIN_BATCH"])
        # 256-token prompts were read at 33.6 tokens/s copied, 19.9 on the CPU; 64-token ones at 15.5 on the CPU
        self.assertGreater(edge, 64)
        self.assertLess(edge, 256)
        self.assertEqual(edge, offload_min_batch(plan))

    def test_floor_and_ceiling(self) -> None:
        devices, host = e5()
        plan = make_plan(ModelProfile.from_json_file(ISTA), devices, host)
        plan.expert_rate = 0.01
        self.assertEqual(offload_min_batch(plan), 32)
        plan.expert_rate = 1.0
        self.assertEqual(offload_min_batch(plan), MOE_OFFLOAD_MIN_BATCH)
        plan.expert_rate = 2.0
        self.assertEqual(offload_min_batch(plan), MOE_OFFLOAD_MIN_BATCH)


if __name__ == "__main__":
    unittest.main()
