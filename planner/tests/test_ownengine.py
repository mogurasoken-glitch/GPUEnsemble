import contextlib
import dataclasses
import io
import os
import tempfile
import unittest
from unittest import mock

from gpuensemble_planner import cli, monitor
from gpuensemble_planner import gate
from gpuensemble_planner.devices import GIB, Device, load_rig
from gpuensemble_planner.llamabin import Install
from gpuensemble_planner.model import LayerProfile, ModelProfile
from gpuensemble_planner.ownengine import HOST_BYTES_NO_RING, HOST_BYTES, _ranges, auto_context, engine_command, engine_placement, engine_runtime_folders, find_engine
from gpuensemble_planner.plan import PlanError


# `up` without --port moves off 8080 when another program has it (cli._choose_port); these tests expect 8080
# whatever runs on the PC that tests them (the Local CI's PC had GPUEnsemble itself on 8080, 2026-12-06).
_port_free = mock.patch.object(gate, "port_taken", return_value=False)


def setUpModule() -> None:
    _port_free.start()


def tearDownModule() -> None:
    _port_free.stop()


EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
RIG = os.path.join(EXAMPLES, "rig-e5-turing.json")
GPT_OSS = ModelProfile.from_json_file(os.path.join(EXAMPLES, "gpt-oss-120b.json"))
QWEN = ModelProfile.from_json_file(os.path.join(EXAMPLES, "qwen3-32b-q4_k_m.json"))


def arg(cmd, flag):
    return cmd.args[cmd.args.index(flag) + 1]


class EngineCommandTest(unittest.TestCase):
    def test_the_development_pc_gets_the_placement_measured_there(self) -> None:
        devs, host = load_rig(RIG)
        cmd = engine_command(GPT_OSS, devs, 12288, threads=16)
        # the 8 GB card first, the 11 GB card last (it takes the output)
        self.assertEqual(arg(cmd, "--devices"), "CUDA1,CUDA0")
        self.assertEqual(arg(cmd, "--layers"), "18,19")
        self.assertEqual(arg(cmd, "--host-experts"), "0-30")
        self.assertEqual(cmd.cpu_expert_layers, list(range(31)))
        self.assertEqual(arg(cmd, "-c"), "12288")
        self.assertEqual(arg(cmd, "-t"), "16")
        for flag in ("--alternate", "--ram", "--flash"):
            self.assertIn(flag, cmd.args)
        # the small kernel on the last card has a backend of its own (it works at the start of an answer)
        self.assertEqual(cmd.env["GPUE_AWAKE"], "0,512,1,0,1")
        self.assertEqual(cmd.env["GGML_OP_OFFLOAD_MIN_BATCH"], arg(cmd, "--min-batch"))
        self.assertEqual(cmd.env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(cmd.env["GPUE_PARK"], "1")
        # experts stay in RAM: a PC with two processors computes them with both
        self.assertEqual(cmd.env["GPUE_SPLIT"], "auto")
        self.assertEqual("GPUE_KICK_EVERY_MS" in cmd.env, "--gen-device" in cmd.args)
        # generated tokens gather their attention on the 11 GB card
        self.assertEqual(arg(cmd, "--gen-device"), "1")

    def test_the_last_card_gives_experts_back_to_ram_when_it_has_no_room_for_the_copies(self) -> None:
        devs, host = load_rig(RIG)
        cmd = engine_command(GPT_OSS, devs, 16384, threads=16)
        # one more layer of experts in RAM than with the smaller context, and the attention is gathered
        # (measured with a card of another PC: 14.3-14.9 -> 16.6-17.1 tokens/s, experiment 64)
        self.assertEqual(arg(cmd, "--host-experts"), "0-31")
        self.assertEqual(arg(cmd, "--gen-device"), "1")
        self.assertEqual(cmd.env["GPUE_AWAKE"], "0,512,1,0,1")
        # asked not to, generation keeps the placement
        kept = engine_placement(GPT_OSS, devs, 16384, make_room=False)
        cmd = engine_command(GPT_OSS, devs, 16384, threads=16, placement=kept)
        self.assertEqual(arg(cmd, "--host-experts"), "0-30")
        self.assertNotIn("--gen-device", cmd.args)
        self.assertEqual(cmd.env["GPUE_AWAKE"], "0,512,1,0,1")

    def test_the_experts_stay_on_the_card_when_ram_has_no_room_for_them(self) -> None:
        devs, host = load_rig(RIG)
        kept = engine_placement(GPT_OSS, devs, 16384, make_room=False)
        # RAM for exactly the experts that are in it already: nothing more can come back from the card
        p = engine_placement(GPT_OSS, devs, 16384, ram_bytes=kept.host_expert_bytes + HOST_BYTES)
        self.assertEqual(p.host_expert_layers, kept.host_expert_layers)
        self.assertIsNone(p.gather)

    def test_two_8_gb_cards_fit_but_need_more_ram_than_a_64_gb_pc_gives(self) -> None:
        devs, host = load_rig(RIG)
        small = next(d for d in devs if "SUPER" in d.name)
        two = [dataclasses.replace(small, llama_device="CUDA0"), dataclasses.replace(small, llama_device="CUDA1")]
        p = engine_placement(GPT_OSS, two, 12288)
        # the rule of bytes still finds a placement: experts of three layers on the cards, 33 in RAM
        self.assertEqual(len(p.host_expert_layers), 33)
        self.assertEqual(p.gather, 1)
        for share in p.cards:
            self.assertLessEqual(share.used_bytes, share.capacity_bytes)
        self.assertGreater(p.host_expert_bytes, host.ram_bytes)
        # with the PC's RAM given, the plan is refused instead of starting a server that would swap
        with self.assertRaisesRegex(PlanError, "GiB of experts in RAM"):
            engine_placement(GPT_OSS, two, 12288, ram_bytes=host.ram_bytes, ring_slots=1)

    def test_two_8_gb_cards_alone_give_up_the_ring_to_fit_a_64_gb_pc(self) -> None:
        devs, host = load_rig(RIG)
        small = next(d for d in devs if "SUPER" in d.name)
        two = [dataclasses.replace(small, llama_device="CUDA0"), dataclasses.replace(small, llama_device="CUDA1")]
        ram = int(51.1 * GIB)  # what a PC with 64 GB keeps for weights
        p = engine_placement(GPT_OSS, two, 8192, ram_bytes=ram)
        # as measured on the development PC (experiment 72): without the slot for streamed experts each card
        # holds one more layer of them, 31 stay in RAM, and the attention is still gathered
        self.assertEqual(p.ring_slots, 0)
        self.assertEqual(p.host_expert_layers, list(range(30)) + [31])
        self.assertEqual([share.expert_layers for share in p.cards], [[30, 32, 34], [33, 35]])
        self.assertEqual(p.gather, 1)
        for share in p.cards:
            self.assertLessEqual(share.used_bytes, share.capacity_bytes)
        self.assertTrue(any("long prompts take longer" in note for note in p.notes))
        cmd = engine_command(GPT_OSS, two, 8192, threads=16, placement=p)
        self.assertEqual(arg(cmd, "--ring"), "0")
        self.assertEqual(arg(cmd, "--host-experts"), "0-29,31")
        self.assertEqual(arg(cmd, "--gen-device"), "1")
        # a prompt chunk sends the operations on experts in RAM to the card, as llama.cpp does
        self.assertIn("--op-offload", cmd.args)
        self.assertNotIn("GPUE_PARK", cmd.env)  # (nothing is parked in a slot)
        self.assertEqual(cmd.env["GPUE_SPLIT"], "auto")
        # a longer context leaves a card no room for its third layer of experts: refused
        with self.assertRaisesRegex(PlanError, "GiB beside them"):
            engine_placement(GPT_OSS, two, 16384, ram_bytes=ram)
        # with RAM for the usual placement, the cards keep the ring
        q = engine_placement(GPT_OSS, two, 8192, ram_bytes=64 * GIB)
        self.assertEqual(q.ring_slots, 1)
        cmd = engine_command(GPT_OSS, two, 8192, threads=16, placement=q)
        self.assertEqual(arg(cmd, "--ring"), "1")
        self.assertNotIn("--op-offload", cmd.args)
        self.assertEqual(cmd.env["GPUE_PARK"], "1")

    def test_the_ram_check_counts_what_the_engine_takes_beside_the_experts(self) -> None:
        devs, host = load_rig(RIG)
        p = engine_placement(GPT_OSS, devs, 12288)
        # 49.0 GiB of experts pass a count of the experts alone on a 64 GB PC, and ran there with 0.4-2.3 GiB
        # of RAM free; 50.6 GiB were stopped at 0.9 GiB free (experiment 72)
        self.assertLess(p.host_expert_bytes, host.ram_bytes)
        with self.assertRaisesRegex(PlanError, "GiB beside them"):
            engine_placement(GPT_OSS, devs, 12288, ram_bytes=host.ram_bytes, ring_slots=1)
        # with room for both, the placement is the same as without the check
        q = engine_placement(GPT_OSS, devs, 12288, ram_bytes=p.host_expert_bytes + HOST_BYTES)
        self.assertEqual(q.host_expert_layers, p.host_expert_layers)
        with self.assertRaises(PlanError):
            engine_placement(GPT_OSS, devs, 12288, ram_bytes=p.host_expert_bytes + HOST_BYTES - 1, make_room=False,
                             ring_slots=1)

    def test_a_card_on_another_pc_takes_a_run_of_whole_layers_from_the_start(self) -> None:
        devs, host = load_rig(RIG)
        far = Device("RTX 4090 24GB", 24 * GIB, 820e9, reserve_bytes=2 * GIB, rpc="192.0.2.7:50052")
        p = engine_placement(GPT_OSS, devs + [far], 12288, ram_bytes=host.ram_bytes)
        # as measured on the development PC with such a card: 12 layers there with their experts, the other
        # 24 on the two local cards in turn, the experts of 19 layers in RAM (31 without the card)
        self.assertEqual(p.n_remote, 1)
        self.assertEqual(p.cards[0].layers, list(range(12)))
        self.assertEqual(p.cards[0].expert_layers, list(range(12)))
        self.assertEqual(p.cards[1].layers, list(range(12, 36, 2)))
        self.assertEqual(p.cards[2].layers, list(range(13, 36, 2)))
        self.assertEqual(p.host_expert_layers, list(range(12, 31)))
        self.assertEqual(p.gather, 2)
        for share in p.cards:
            self.assertLessEqual(share.used_bytes, share.capacity_bytes)
        cmd = engine_command(GPT_OSS, devs + [far], 12288, threads=16, placement=p)
        self.assertEqual(arg(cmd, "--devices"), "rpc:192.0.2.7:50052,CUDA1,CUDA0")
        self.assertEqual(arg(cmd, "--layers"), "12,12,13")
        self.assertEqual(arg(cmd, "--block-first"), "1")
        self.assertEqual(arg(cmd, "--host-experts"), "12-30")
        self.assertEqual(arg(cmd, "--gen-device"), "2")
        self.assertEqual(cmd.env["GPUE_AWAKE"], "0,512,2,0,1")
        # without such a card nothing changes
        self.assertNotIn("--block-first", engine_command(GPT_OSS, devs, 12288).args)

    def test_the_keep_awake_kernel_runs_on_the_card_that_gathers(self) -> None:
        # 11 layers on the far card leave 25 for two local cards: the last layer, and so the gathering,
        # is then on the first of them, not on the last device (experiment 47)
        devs, host = load_rig(RIG)
        small = next(d for d in devs if "SUPER" in d.name)
        other = dataclasses.replace(small, name="RTX 2080 SUPER 8GB #2", llama_device="CUDA0")
        far = Device("RTX 4090 24GB", 24 * GIB, 820e9, reserve_bytes=4 * GIB, rpc="192.0.2.7:50052")
        p = engine_placement(GPT_OSS, [other, small, far], 8192)
        self.assertEqual([len(c.layers) for c in p.cards], [11, 13, 12])
        self.assertEqual(p.gather, 1)
        cmd = engine_command(GPT_OSS, [other, small, far], 8192, threads=16, placement=p)
        self.assertEqual(arg(cmd, "--gen-device"), "1")
        self.assertEqual(cmd.env["GPUE_AWAKE"], "0,512,1,0,1")
        # without the gathering the kernel stays on the last card
        q = engine_placement(GPT_OSS, [other, small, far], 8192, make_room=False)
        self.assertIsNone(q.gather)
        self.assertEqual(engine_command(GPT_OSS, [other, small, far], 8192, placement=q).env["GPUE_AWAKE"],
                         "0,512,2,0,1")

    def test_two_8_gb_cards_fit_in_ram_with_a_card_on_another_pc(self) -> None:
        devs, host = load_rig(RIG)
        small = next(d for d in devs if "SUPER" in d.name)
        far = Device("RTX 4090 24GB", 24 * GIB, 820e9, reserve_bytes=2 * GIB, rpc="192.0.2.7:50052")
        rig = [dataclasses.replace(small, llama_device="CUDA0"), dataclasses.replace(small, llama_device="CUDA1"), far]
        p = engine_placement(GPT_OSS, rig, 12288, ram_bytes=host.ram_bytes)
        self.assertEqual(len(p.cards[0].layers), 12)
        # 20 layers of experts as placed, one more for the copies of the gathering card
        self.assertEqual(len(p.host_expert_layers), 21)
        self.assertIsNotNone(p.gather)
        self.assertLess(p.host_expert_bytes, host.ram_bytes)

    def test_two_cards_of_one_server_count_as_one_and_a_local_card_is_still_needed(self) -> None:
        devs, host = load_rig(RIG)
        a = Device("far a", 24 * GIB, 820e9, rpc="192.0.2.7:50052")
        b = Device("far b", 24 * GIB, 820e9, rpc="192.0.2.7:50052")
        p = engine_placement(GPT_OSS, devs + [a, b], 12288)
        self.assertEqual(p.n_remote, 1)  # the engine reaches the first card of an rpc-server only
        with self.assertRaisesRegex(PlanError, "NVIDIA card in this PC"):
            engine_placement(GPT_OSS, [a], 12288)

    def test_one_large_card_keeps_more_experts(self) -> None:
        cmd = engine_command(GPT_OSS, [Device("big", 24 * GIB, 800e9, llama_device="CUDA0")], 8192)
        self.assertEqual(arg(cmd, "--devices"), "CUDA0")
        self.assertEqual(arg(cmd, "--layers"), "37")
        self.assertNotIn("--gen-device", cmd.args)
        self.assertEqual(cmd.env["GPUE_AWAKE"], "0,512,0")
        self.assertLess(len(cmd.cpu_expert_layers), 31)
        # the experts kept on the card are those of the last layers
        self.assertEqual(cmd.cpu_expert_layers, list(range(len(cmd.cpu_expert_layers))))

    def test_everything_on_the_cards_needs_no_host_experts(self) -> None:
        small = ModelProfile("s", "gpt-oss", [LayerProfile(GIB // 64, GIB // 4, 2048)] * 4, GIB // 4, GIB // 8,
                             n_expert=8, n_expert_used=2)
        cmd = engine_command(small, [Device("a", 8 * GIB, 300e9, llama_device="CUDA0")], 4096)
        self.assertNotIn("--host-experts", cmd.args)
        self.assertEqual(cmd.cpu_expert_layers, [])
        self.assertNotIn("GPUE_SPLIT", cmd.env)

    def test_cards_that_hold_every_expert_take_a_run_of_layers_each(self) -> None:
        # gpt-oss-20b on two 8 GB cards (the development PC, experiments 125-128): in turn, with a slot for
        # streamed experts and one layer's experts in RAM, 67-71 tokens/s where llama.cpp, with a run on
        # each card, gave 83-86. With nothing to stream the cards take a run each and keep no slot.
        devs, host = load_rig(os.path.join(EXAMPLES, "rig-e5-supers.json"))
        small = ModelProfile.from_json_file(os.path.join(EXAMPLES, "gpt-oss-20b.json"))
        p = engine_placement(small, devs, 8192, ram_bytes=host.ram_bytes, copies=True)
        self.assertEqual((p.host_expert_layers, p.alternate, p.ring_slots, p.gather), ([], False, 0, None))
        self.assertEqual([c.layers for c in p.cards], [list(range(13)), list(range(13, 24))])
        for c in p.cards:
            self.assertEqual(c.layers, c.expert_layers)
            self.assertLessEqual(c.used_bytes, c.capacity_bytes)
        self.assertTrue(p.copies)
        cmd = engine_command(small, devs, 8192, threads=16, placement=p)
        self.assertEqual((arg(cmd, "--devices"), arg(cmd, "--layers"), arg(cmd, "--ring")), ("CUDA0,CUDA1", "13,12", "0"))
        for flag in ("--alternate", "--host-experts", "--gen-device"):
            self.assertNotIn(flag, cmd.args)
        # nothing keeps the cards awake either: they work all through a token, and the kernel that does it
        # elsewhere cost a fifth of the speed in half of the starts (experiment 134)
        for name in ("GPUE_PARK", "GPUE_SPLIT", "GPUE_KICK_EVERY_MS", "GPUE_AWAKE"):
            self.assertNotIn(name, cmd.env)
        self.assertFalse(p.awake)
        # the same run at twice the context; at four times it the cards no longer hold every expert, and
        # the layers go to the cards in turn as before
        self.assertEqual(auto_context(small, devs, ram_bytes=host.ram_bytes).context, 16384)
        long = engine_placement(small, devs, 32768, ram_bytes=host.ram_bytes)
        self.assertTrue(long.alternate and long.host_expert_layers)
        self.assertIn("GPUE_AWAKE", engine_command(small, devs, 32768, threads=16, placement=long).env)
        # a larger model is placed as it was
        big = engine_placement(GPT_OSS, devs, 8192, ram_bytes=host.ram_bytes)
        self.assertTrue(big.alternate and len(big.host_expert_layers) == 31)
        # one card that holds all of it takes all of it
        roomy = [dataclasses.replace(devs[0], vram_bytes=8 * GIB), dataclasses.replace(devs[1], vram_bytes=24 * GIB)]
        one = engine_placement(small, roomy, 8192)
        self.assertEqual([(c.llama_device, len(c.layers)) for c in one.cards], [("CUDA1", 24)])
        self.assertEqual(engine_command(small, roomy, 8192, placement=one).env["GPUE_AWAKE"], "0,512,0")
        # with a card of another PC (not measured) and with one card, as before
        far = dataclasses.replace(devs[1], name="far", rpc="10.0.0.2:50052", rpc_slot=0, llama_device="RPC0")
        self.assertTrue(engine_placement(small, [devs[0], far], 8192).n_remote)
        self.assertTrue(engine_placement(small, devs[:1], 8192).alternate)

    def test_other_models_and_other_cards_are_refused(self) -> None:
        devs, _ = load_rig(RIG)
        llama = ModelProfile("l", "llama", [LayerProfile(GIB // 4, 0, 4096)] * 4, GIB // 4, GIB // 8)
        with self.assertRaisesRegex(PlanError, "Qwen4 models only .this one is llama."):
            engine_command(llama, devs, 4096)
        # a model without experts has nothing to leave in RAM: it has to fit on the cards whole
        with self.assertRaisesRegex(PlanError, "too small"):
            engine_command(QWEN, devs, 4096)
        with self.assertRaisesRegex(PlanError, "NVIDIA card in this PC"):
            engine_command(GPT_OSS, [Device("v", 16 * GIB, 300e9, llama_device="Vulkan0")], 4096)
        with self.assertRaisesRegex(PlanError, "NVIDIA card in this PC"):
            engine_command(GPT_OSS, [Device("r", 24 * GIB, 800e9, llama_device="CUDA0", rpc="10.0.0.2:50052")], 4096)
        with self.assertRaisesRegex(PlanError, "too small"):
            engine_command(GPT_OSS, [Device("tiny", 3 * GIB, 100e9, llama_device="CUDA0")], 4096)

    def test_a_qwen3_model_without_experts_is_on_the_cards_whole(self) -> None:
        dense = ModelProfile("q", "qwen3", [LayerProfile(GIB // 4, 0, 4096)] * 8, GIB // 4, GIB // 8)
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        cmd = engine_command(dense, cards, 4096, placement=engine_placement(dense, cards, 4096, ram_bytes=4 * GIB))
        # on one card when it holds the model: every change of card costs a generated token time (experiment 74)
        self.assertEqual((arg(cmd, "--devices"), arg(cmd, "--layers")), ("CUDA1", "9"))
        self.assertNotIn("--alternate", cmd.args)
        # else a run of layers for each card, not the cards in turn
        big = ModelProfile("q", "qwen3", [LayerProfile(GIB // 2, 0, 4096)] * 20, GIB // 4, GIB // 8)
        p = engine_placement(big, cards, 4096)
        self.assertEqual([c.layers for c in p.cards], [list(range(0, 11)), list(range(11, 20))])
        two = engine_command(big, cards, 4096, placement=p)
        self.assertEqual((arg(two, "--devices"), arg(two, "--layers")), ("CUDA0,CUDA1", "11,10"))
        self.assertNotIn("--alternate", two.args)
        self.assertEqual(arg(cmd, "--ring"), "0")
        self.assertNotIn("--host-experts", cmd.args)
        self.assertEqual(cmd.cpu_expert_layers, [])
        self.assertNotIn("--gen-device", cmd.args)
        self.assertFalse(any("too small" in n for n in cmd.notes), cmd.notes)

    def test_a_recurrent_layers_state_is_counted_on_its_card(self) -> None:
        with_state = ModelProfile("h", "qwen35", [LayerProfile(GIB // 4, 0, 1024, GIB // 8)] * 8, GIB // 4, GIB // 8)
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        p = engine_placement(with_state, cards, 4096)
        self.assertEqual([c.kv_bytes for c in p.cards], [8 * (4096 * 1024 + GIB // 8)])  # (on one card: it holds the model)

    def test_no_keep_awake_kernel_for_states_on_one_card(self) -> None:
        # Qwen3.5-9B on one card with GPUE_AWAKE ended in the warm-up (the E5, 2026-12-04); gpt-oss keeps it.
        one = [Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        with_state = ModelProfile("h", "qwen35", [LayerProfile(GIB // 4, 0, 1024, GIB // 8)] * 8, GIB // 4, GIB // 8)
        self.assertNotIn("GPUE_AWAKE", engine_command(with_state, one, 4096).env)
        without = ModelProfile("g", "gpt-oss", [LayerProfile(GIB // 4, 0, 1024)] * 8, GIB // 4, GIB // 8)
        self.assertIn("GPUE_AWAKE", engine_command(without, one, 4096).env)

    def test_a_model_with_experts_and_states_is_not_gathered(self) -> None:
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        for arch, state, gathered in (("qwen3moe", 0, True), ("qwen35moe", 2451456, False)):
            moe = ModelProfile("q", arch, [LayerProfile(GIB // 64, GIB, 2048, state)] * 24, GIB // 4, GIB // 8,
                               n_expert=128, n_expert_used=8)
            cmd = engine_command(moe, cards, 4096, placement=engine_placement(moe, cards, 4096, ram_bytes=64 * GIB))
            self.assertEqual("--gen-device" in cmd.args, gathered, arch)
            self.assertIn("--host-experts", cmd.args)
            # (in short chunks, where the kernel that keeps a card awake costs more than the clocks give)
            self.assertEqual("GPUE_AWAKE" in cmd.env, gathered, arch)

    def test_qwen4exp_is_placed_like_the_other_models_with_states_and_is_not_taken_by_itself(self) -> None:
        # (Qwen3.8-Flash-Next on two 8 GB cards: 48 layers, three in four keep a state, experts of 0.6-1.1 GiB a layer)
        from gpuensemble_planner import ownengine
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        layers = [LayerProfile(GIB // 16, int((0.64 + 0.5 * i / 47) * GIB), 0 if (i + 1) % 4 else 4096,
                               2451456 if (i + 1) % 4 else 0) for i in range(48)]
        moe = ModelProfile("f", "qwen4exp", layers, GIB // 4, GIB // 2, n_expert=512, n_expert_used=10)
        p = engine_placement(moe, cards, 16384, ram_bytes=51 * GIB)
        self.assertFalse(p.alternate)
        self.assertIsNone(p.gather)
        self.assertEqual([c.layers for c in p.cards], [list(range(24)), list(range(24, 48))])
        self.assertTrue(all(c.expert_layers and c.used_bytes <= c.capacity_bytes for c in p.cards))
        self.assertLessEqual(p.host_expert_bytes, 51 * GIB)
        self.assertIn("qwen4exp", ownengine.ARCHITECTURES.values())
        self.assertFalse(ownengine.runs("qwen4exp"))
        self.assertNotIn("GPUE_AWAKE", engine_command(moe, cards[:1], 4096).env)

    def test_qwen4_35b_runs_without_the_ring_in_shorter_chunks(self) -> None:
        # (Qwen4-35B-A3B Q4_K_M on two 8 GB cards, experiments 91-98: 15 and 16 layers of experts in RAM ran,
        # with the room a chunk of 1024 tokens needs; with the ring the planner left 21 in RAM)
        from gpuensemble_planner import ownengine
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        layers = [LayerProfile(int(0.06 * GIB), int(0.422 * GIB), 0 if (i + 1) % 4 else 2048,
                               2191524 if (i + 1) % 4 else 0) for i in range(40)]
        moe = ModelProfile("q", "qwen4exp", layers, GIB // 4, int(0.511 * GIB), n_expert=256, n_expert_used=8)
        p = engine_placement(moe, cards, 8192, ram_bytes=48 * GIB)
        self.assertEqual((p.ring_slots, p.chunk), (0, ownengine.STATE_CHUNK))
        self.assertGreaterEqual(ownengine.STATE_CHUNK, ownengine.MIN_BATCH)
        self.assertIn(len(p.host_expert_layers), (16, 17))
        self.assertTrue(all(c.used_bytes <= c.capacity_bytes for c in p.cards))
        self.assertFalse(any("RAM is too small" in note for note in p.notes))
        cmd = engine_command(moe, cards, 8192, placement=p)
        self.assertEqual(arg(cmd, "--chunk"), str(ownengine.STATE_CHUNK))
        self.assertIn("--op-offload", cmd.args)
        self.assertNotIn("GPUE_PARK", cmd.env)
        # (the kernel that keeps a card's clocks up slowed the experts in RAM more than the clocks gave)
        self.assertNotIn("GPUE_AWAKE", cmd.env)
        self.assertEqual(cmd.env.get("GPUE_SPLIT"), "auto")
        with_ring = engine_placement(moe, cards, 8192, ram_bytes=48 * GIB, ring_slots=1)
        self.assertEqual(with_ring.chunk, ownengine.CHUNK)
        self.assertGreater(len(with_ring.host_expert_layers), len(p.host_expert_layers))
        # the same layers as qwen35moe take the same placement (Qwen3.6-35B-A3B: 42.4 tokens/s where the ring
        # gave 32.8 and llama.cpp 37.2, experiment 138)
        same = dataclasses.replace(moe, architecture="qwen35moe")
        q = engine_placement(same, cards, 8192, ram_bytes=48 * GIB)
        self.assertEqual((q.ring_slots, q.chunk, q.host_expert_layers), (0, ownengine.STATE_CHUNK, p.host_expert_layers))
        self.assertEqual({k for k in engine_command(same, cards, 8192, placement=q).env if k.startswith("GPUE_")},
                         {"GPUE_SPLIT"})
        # a model with far more experts in RAM (Qwen3.8-Flash-Next: it read a long prompt three times as fast
        # with the ring) keeps the ring, of either type, but not the kernel that keeps a card awake (11.1
        # tokens/s without it where it gave 10.2, experiment 141), and its context stays at 8192 tokens by
        # itself (at 32768 a 4251-token prompt found no room for its graph)
        far = Device("RTX 4090 24GB", 24 * GIB, 820e9, reserve_bytes=2 * GIB, rpc="192.0.2.7:50052")
        for other in (dataclasses.replace(moe, layers=[dataclasses.replace(lp, expert_bytes=GIB) for lp in layers]),
                      dataclasses.replace(same, layers=[dataclasses.replace(lp, expert_bytes=GIB) for lp in layers])):
            kept = engine_placement(other, cards, 8192, ram_bytes=56 * GIB)
            self.assertEqual((kept.ring_slots, kept.chunk), (ownengine.RING_SLOTS, ownengine.CHUNK), other.architecture)
            self.assertIsNone(kept.gather)
            self.assertEqual({k: v for k, v in engine_command(other, cards, 8192, placement=kept).env.items()
                              if k.startswith("GPUE_")}, {"GPUE_PARK": "1", "GPUE_SPLIT": "auto"})
        # Layers whose experts differ in size (Qwen3.8-Flash-Next: 0.62 to 1.11 GiB, the later the larger): a
        # card keeps the smallest of its run, not the last, so more layers fit (41 in RAM where the last first
        # left 43, 11.7 tokens/s against 11.2, experiment 149)
        grows = dataclasses.replace(moe, layers=[dataclasses.replace(lp, expert_bytes=int((0.62 + 0.5 * i / len(layers)) * GIB))
                                                 for i, lp in enumerate(layers)])
        mixed = engine_placement(grows, cards, 8192, ram_bytes=56 * GIB)
        self.assertEqual(mixed.ring_slots, ownengine.RING_SLOTS)
        for card in mixed.cards:
            self.assertTrue(card.expert_layers)
            self.assertEqual(card.expert_layers, card.layers[:len(card.expert_layers)])
        last_first = 0  # how many layers the cards held when each kept the last of its run
        for card in mixed.cards:
            room = sum(grows.layers[il].expert_bytes for il in card.expert_layers)
            room += min(grows.layers[il].expert_bytes for il in card.layers if il not in card.expert_layers) - 1
            for il in reversed(card.layers):
                if grows.layers[il].expert_bytes > room:
                    break
                room -= grows.layers[il].expert_bytes
                last_first += 1
        self.assertLess(last_first, sum(len(card.expert_layers) for card in mixed.cards))
        # ... and of layers of one size the last, as before
        for card in kept.cards:
            self.assertEqual(card.expert_layers, card.layers[-len(card.expert_layers):])
            long = dataclasses.replace(other, max_context=262144)
            self.assertEqual(engine_placement(long, cards, 32768, ram_bytes=56 * GIB).host_expert_layers, kept.host_expert_layers)
            self.assertEqual(ownengine.auto_context(long, cards, ram_bytes=56 * GIB).context, 8192)
            # (with a card of another PC: not measured without the kernel)
            three = engine_placement(other, cards + [far], 8192, ram_bytes=56 * GIB, ring_slots=ownengine.RING_SLOTS)
            self.assertTrue(three.n_remote and three.host_expert_layers)
            self.assertIn("GPUE_AWAKE", engine_command(other, cards + [far], 8192, placement=three).env)
        # gpt-oss keeps the ring and the long chunks
        plain = ModelProfile("g", "gpt-oss", [LayerProfile(GIB // 64, GIB, 1024)] * 24, GIB // 4, GIB // 8,
                             n_expert=128, n_expert_used=4)
        kept = engine_placement(plain, cards, 8192, ram_bytes=64 * GIB)
        self.assertEqual((kept.ring_slots, kept.chunk), (ownengine.RING_SLOTS, ownengine.CHUNK))

    def test_the_block_that_guesses_one_token_ahead_goes_on_the_card_with_the_output(self) -> None:
        from gpuensemble_planner import ownengine
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        layers = [LayerProfile(int(0.06 * GIB), int(0.422 * GIB), 0 if (i + 1) % 4 else 2048,
                               2191524 if (i + 1) % 4 else 0) for i in range(40)] + [LayerProfile(0, 0, 0)]
        moe = ModelProfile("q", "qwen4exp", layers, GIB // 4, int(0.511 * GIB), n_expert=256, n_expert_used=8,
                           draft_layers=1, draft_bytes=int(0.9 * GIB))
        plain = engine_placement(moe, cards, 8192, ram_bytes=48 * GIB)
        p = engine_placement(moe, cards, 8192, ram_bytes=48 * GIB, draft=True)
        self.assertTrue(p.draft)
        self.assertFalse(plain.draft)
        self.assertEqual([c.layers for c in p.cards], [c.layers for c in plain.cards])
        # the block takes the room of experts on the last card: they stay in RAM
        self.assertEqual(p.cards[0].expert_layers, plain.cards[0].expert_layers)
        self.assertGreater(len(plain.cards[-1].expert_layers), len(p.cards[-1].expert_layers))
        self.assertGreaterEqual(p.cards[-1].weight_bytes - sum(layers[il].expert_bytes for il in p.cards[-1].expert_layers),
                                plain.cards[-1].weight_bytes
                                - sum(layers[il].expert_bytes for il in plain.cards[-1].expert_layers) + moe.draft_bytes)
        self.assertTrue(all(c.used_bytes <= c.capacity_bytes for c in p.cards))
        self.assertIn("--mtp", engine_command(moe, cards, 8192, placement=p).args)
        self.assertNotIn("--mtp", engine_command(moe, cards, 8192, placement=plain).args)
        self.assertTrue(ownengine.auto_context(moe, cards, ram_bytes=48 * GIB, draft=True).draft)
        # only a build that says so, and only a model that carries the block
        self.assertTrue(ownengine.can_draft(moe, {"qwen4exp", "mtp"}))
        self.assertFalse(ownengine.can_draft(moe, {"qwen4exp"}))
        self.assertFalse(ownengine.can_draft(moe, None))
        self.assertFalse(ownengine.can_draft(dataclasses.replace(moe, draft_bytes=0), {"mtp"}))
        self.assertFalse(ownengine.can_draft(dataclasses.replace(moe, architecture="qwen35moe"), {"mtp"}))

    def test_guesses_copied_from_the_text_where_the_build_can_and_the_block_is_not_used(self) -> None:
        from gpuensemble_planner import ownengine
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        layers = [LayerProfile(int(0.06 * GIB), int(0.422 * GIB), 0 if (i + 1) % 4 else 2048,
                               2191524 if (i + 1) % 4 else 0) for i in range(40)]
        moe = ModelProfile("q", "qwen4exp", layers, GIB // 4, int(0.511 * GIB), n_expert=256, n_expert_used=8)
        said = {"qwen4exp", "copy-draft", "two-guesses"}
        # only a build that says both words, and only the types it is measured with
        self.assertTrue(ownengine.can_copy(moe, said))
        self.assertFalse(ownengine.can_copy(moe, {"qwen4exp", "copy-draft"}))
        self.assertFalse(ownengine.can_copy(moe, None))
        for measured in ("qwen35moe", "qwen35", "gpt-oss"):  # (experiment 125)
            self.assertTrue(ownengine.can_copy(dataclasses.replace(moe, architecture=measured), said))
        self.assertTrue(ownengine.can_copy(GPT_OSS, said))
        for not_measured in ("qwen3", "qwen3moe"):
            self.assertFalse(ownengine.can_copy(dataclasses.replace(moe, architecture=not_measured), said))
        plain = engine_placement(moe, cards, 8192, ram_bytes=48 * GIB)
        p = engine_placement(moe, cards, 8192, ram_bytes=48 * GIB, copies=True)
        self.assertEqual((p.copies, plain.copies), (True, False))
        # the engine is told, with the numbers that were measured
        args = engine_command(moe, cards, 8192, placement=p).args
        self.assertEqual(args[args.index("--copy-draft") + 1], "3")
        self.assertEqual(args[args.index("--two-guesses") + 1], "0.9")
        for word in ("--copy-draft", "--two-guesses"):
            self.assertNotIn(word, engine_command(moe, cards, 8192, placement=plain).args)
        self.assertIn("guessed and checked together", " ".join(p.notes))
        # every recurrent state keeps one more copy on its card, and the cards still hold it all
        for with_copies, without in zip(p.cards, plain.cards):
            self.assertEqual(with_copies.layers, without.layers)
            self.assertEqual(with_copies.kv_bytes - without.kv_bytes,
                             sum(layers[il].state_bytes for il in without.layers))
            self.assertLessEqual(with_copies.used_bytes, with_copies.capacity_bytes)
        self.assertLessEqual(len(p.host_expert_layers), len(plain.host_expert_layers) + 1)
        self.assertTrue(ownengine.auto_context(moe, cards, ram_bytes=48 * GIB, copies=True).copies)
        # a model without recurrent layers has no state to copy: the same cards, and the engine is told
        flat = dataclasses.replace(moe, architecture="gpt-oss",
                                   layers=[LayerProfile(int(0.06 * GIB), int(0.422 * GIB), 2048) for _ in range(40)])
        oss = engine_placement(flat, cards, 8192, ram_bytes=48 * GIB, copies=True)
        oss_plain = engine_placement(flat, cards, 8192, ram_bytes=48 * GIB)
        self.assertTrue(oss.copies)
        self.assertEqual([(c.layers, c.kv_bytes) for c in oss.cards], [(c.layers, c.kv_bytes) for c in oss_plain.cards])
        self.assertIn("--copy-draft", engine_command(flat, cards, 8192, placement=oss).args)
        # not with most of the experts in RAM (gpt-oss-120b on two 8 GB cards): a wrong guess costs more
        # there, and that is not measured. The placement is the one without the copies.
        big = engine_placement(GPT_OSS, cards, 8192, ram_bytes=64 * GIB, copies=True)
        self.assertGreater(len(big.host_expert_layers), ownengine.COPY_MAX_HOST_SHARE * GPT_OSS.n_layers)
        self.assertFalse(big.copies)
        self.assertEqual(big, engine_placement(GPT_OSS, cards, 8192, ram_bytes=64 * GIB))
        self.assertNotIn("--copy-draft", engine_command(GPT_OSS, cards, 8192, placement=big).args)
        # not with a card of another PC either
        far = Device("RTX 4090 24GB", 24 * GIB, 820e9, reserve_bytes=2 * GIB, rpc="192.0.2.7:50052")
        three = engine_placement(flat, cards + [far], 8192, ram_bytes=48 * GIB, copies=True)
        self.assertGreater(three.n_remote, 0)
        self.assertFalse(three.copies)
        self.assertNotIn("--copy-draft", engine_command(flat, cards + [far], 8192, placement=three).args)
        # never together with the block that guesses one token ahead
        block = dataclasses.replace(moe, layers=layers + [LayerProfile(0, 0, 0)], draft_layers=1,
                                    draft_bytes=int(0.9 * GIB), draft_expert_bytes=int(0.83 * GIB))
        both = engine_placement(block, cards, 8192, ram_bytes=48 * GIB, draft=True, draft_host=True, copies=True)
        only = engine_placement(block, cards, 8192, ram_bytes=48 * GIB, draft=True, draft_host=True)
        self.assertEqual((both.draft, both.copies), (True, False))
        self.assertEqual([c.kv_bytes for c in both.cards], [c.kv_bytes for c in only.cards])
        args = engine_command(block, cards, 8192, placement=both).args
        self.assertIn("--mtp", args)
        self.assertNotIn("--copy-draft", args)
        self.assertNotIn("--two-guesses", args)

    def test_the_blocks_experts_stay_in_ram_when_the_cards_do_not_hold_all_of_the_models(self) -> None:
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        layers = [LayerProfile(int(0.06 * GIB), int(0.422 * GIB), 0 if (i + 1) % 4 else 2048,
                               2191524 if (i + 1) % 4 else 0) for i in range(40)] + [LayerProfile(0, 0, 0)]
        moe = ModelProfile("q", "qwen4exp", layers, GIB // 4, int(0.511 * GIB), n_expert=256, n_expert_used=8,
                           draft_layers=1, draft_bytes=int(0.9 * GIB), draft_expert_bytes=int(0.83 * GIB))
        plain = engine_placement(moe, cards, 8192, ram_bytes=48 * GIB)
        whole = engine_placement(moe, cards, 8192, ram_bytes=48 * GIB, draft=True)
        p = engine_placement(moe, cards, 8192, ram_bytes=48 * GIB, draft=True, draft_host=True)
        self.assertEqual((p.draft, p.draft_host, whole.draft_host, plain.draft_host), (True, True, False, False))
        # the cards keep more of the model's experts than with the whole block on the last card,
        self.assertGreater(len(p.cards[-1].expert_layers), len(whole.cards[-1].expert_layers))
        self.assertLessEqual(len(p.host_expert_layers), len(plain.host_expert_layers) + 1)
        # the block's experts are counted with what stays in RAM,
        self.assertEqual(p.host_expert_bytes,
                         sum(layers[il].expert_bytes for il in p.host_expert_layers) + moe.draft_expert_bytes)
        self.assertTrue(all(c.used_bytes <= c.capacity_bytes for c in p.cards))
        # and the engine is told
        args = engine_command(moe, cards, 8192, placement=p).args
        self.assertIn("--mtp", args)
        self.assertIn("--mtp-host-experts", args)
        self.assertNotIn("--mtp-host-experts", engine_command(moe, cards, 8192, placement=whole).args)
        self.assertIn("its experts stay in RAM", " ".join(p.notes))
        # RAM that cannot hold them beside the model's: no such placement
        from gpuensemble_planner import ownengine
        self.assertEqual((p.ring_slots, p.chunk), (0, ownengine.STATE_CHUNK))
        tight = p.host_expert_bytes + ownengine.HOST_BYTES_NO_RING - 1
        engine_placement(moe, cards, 8192, ram_bytes=tight + 1, ring_slots=0, short_chunks=True, draft=True, draft_host=True)
        with self.assertRaises(PlanError):
            engine_placement(moe, cards, 8192, ram_bytes=tight, ring_slots=0, short_chunks=True, draft=True, draft_host=True)
        # cards that hold every expert of the model and the block's beside them keep the block whole
        big = [Device("a", 24 * GIB, 900e9, llama_device="CUDA0"), Device("b", 24 * GIB, 900e9, llama_device="CUDA1")]
        roomy = engine_placement(moe, big, 8192, ram_bytes=48 * GIB, draft=True, draft_host=True)
        self.assertEqual((roomy.draft, roomy.draft_host, roomy.host_expert_layers), (True, False, []))
        self.assertEqual(roomy.cards[-1].weight_bytes,
                         engine_placement(moe, big, 8192, ram_bytes=48 * GIB, draft=True).cards[-1].weight_bytes)
        # a file whose block has no experts of its own: nothing to keep in RAM
        bare = dataclasses.replace(moe, draft_expert_bytes=0)
        self.assertFalse(engine_placement(bare, cards, 8192, ram_bytes=48 * GIB, draft=True, draft_host=True).draft_host)

    def test_a_model_with_experts_and_states_takes_a_run_of_layers_on_each_card(self) -> None:
        # (measured: Qwen3.6-35B-A3B generated 29.0 tokens/s in two runs against 24.7 in turn, experiment 80)
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        moe = ModelProfile("q", "qwen35moe", [LayerProfile(GIB // 64, GIB, 2048, 2451456)] * 25, GIB // 4, GIB // 8,
                           n_expert=128, n_expert_used=8)
        p = engine_placement(moe, cards, 4096, ram_bytes=64 * GIB)
        self.assertFalse(p.alternate)
        self.assertEqual([c.layers for c in p.cards], [list(range(13)), list(range(13, 25))])
        self.assertTrue(all(c.expert_layers for c in p.cards))  # both cards hold experts, the last layers of each run
        self.assertEqual(p.cards[0].expert_layers[-1], 12)
        cmd = engine_command(moe, cards, 4096, placement=p)
        self.assertNotIn("--alternate", cmd.args)
        self.assertEqual(cmd.args[cmd.args.index("--layers") + 1], "13,13")  # (the last count holds the output too)
        turn = ModelProfile("q", "qwen3moe", [LayerProfile(GIB // 64, GIB, 2048)] * 25, GIB // 4, GIB // 8,
                            n_expert=128, n_expert_used=8)
        self.assertTrue(engine_placement(turn, cards, 4096, ram_bytes=64 * GIB).alternate)

    def test_a_qwen3_model_with_experts_is_placed_as_gpt_oss_is(self) -> None:
        moe = ModelProfile("q", "qwen3moe", [LayerProfile(GIB // 64, GIB, 2048)] * 24, GIB // 4, GIB // 8,
                           n_expert=128, n_expert_used=8)
        cards = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        cmd = engine_command(moe, cards, 4096, placement=engine_placement(moe, cards, 4096, ram_bytes=64 * GIB))
        self.assertIn("--host-experts", cmd.args)
        self.assertTrue(cmd.cpu_expert_layers)

    def test_threads_stay_at_what_was_measured(self) -> None:
        devs, _ = load_rig(RIG)
        self.assertEqual(arg(engine_command(GPT_OSS, devs, 4096, threads=32), "-t"), "16")
        self.assertEqual(arg(engine_command(GPT_OSS, devs, 4096, threads=8), "-t"), "8")
        self.assertNotIn("-t", engine_command(GPT_OSS, devs, 4096).args)

    def test_ranges(self) -> None:
        self.assertEqual(_ranges([0, 1, 2, 5, 7, 8]), "0-2,5,7-8")
        self.assertEqual(_ranges([]), "")


class PlacementTest(unittest.TestCase):
    def test_what_each_card_of_the_development_pc_holds(self) -> None:
        devs, _ = load_rig(RIG)
        p = engine_placement(GPT_OSS, devs, 12288)
        small, large = p.cards
        self.assertEqual((small.llama_device, large.llama_device), ("CUDA1", "CUDA0"))
        self.assertEqual(small.layers, list(range(0, 36, 2)))
        self.assertEqual(large.layers, list(range(1, 36, 2)))
        self.assertEqual((small.expert_layers, large.expert_layers), ([32, 34], [31, 33, 35]))
        self.assertEqual(p.host_expert_layers, list(range(31)))
        self.assertEqual(p.host_expert_bytes, sum(GPT_OSS.layers[il].expert_bytes for il in range(31)))
        # the copies for generated tokens are on the card that computes their attention, and only there
        self.assertEqual(p.gather, 1)
        self.assertEqual(small.copy_bytes, 0)
        self.assertGreater(large.copy_bytes, 0)
        for share in p.cards:
            self.assertLessEqual(share.used_bytes, share.capacity_bytes)
            self.assertEqual(share.used_bytes, share.weight_bytes + share.kv_bytes + share.work_bytes + share.copy_bytes)
        # the output is counted with the last card
        self.assertEqual(large.weight_bytes, GPT_OSS.head_bytes + sum(
            GPT_OSS.layers[il].dense_bytes + (GPT_OSS.layers[il].expert_bytes if il in (31, 33, 35) else 0)
            for il in large.layers))

    def test_no_copies_without_the_room(self) -> None:
        devs, _ = load_rig(RIG)
        p = engine_placement(GPT_OSS, devs, 16384, make_room=False)
        self.assertIsNone(p.gather)
        self.assertEqual([share.copy_bytes for share in p.cards], [0, 0])

    def test_the_command_follows_the_placement(self) -> None:
        devs, _ = load_rig(RIG)
        p = engine_placement(GPT_OSS, devs, 12288)
        self.assertEqual(engine_command(GPT_OSS, devs, 12288, threads=16, placement=p).args,
                         engine_command(GPT_OSS, devs, 12288, threads=16).args)

    def test_the_table(self) -> None:
        devs, _ = load_rig(RIG)
        text = cli.format_placement(engine_placement(GPT_OSS, devs, 12288))
        self.assertIn("engine:  GPUEnsemble's own (experimental)   context: 12288 tokens   prompt chunk: 4096 tokens", text)
        rows = {line.split("  ")[0]: line for line in text.splitlines()}
        self.assertRegex(rows["RTX 2080 SUPER 8GB"], r"0, 2 \.\. 34 +2 of 18 .* 0\.0 +6\.\d/7\.0$")
        self.assertRegex(rows["RTX 2080 Ti 11GB"], r"1, 3 \.\. 35 +3 of 18 .* 0\.8 +9\.\d/9\.\d$")
        self.assertIn("experts in RAM: those of 31 layers (49.0 GiB)", text)
        self.assertIn("no speed estimate", text)
        self.assertIn("note: generated tokens compute their attention on RTX 2080 Ti 11GB", text)

    def test_the_table_for_one_card(self) -> None:
        text = cli.format_placement(engine_placement(GPT_OSS, [Device("big", 24 * GIB, 800e9, llama_device="CUDA0")], 8192))
        self.assertRegex(text, r"(?m)^big +0-35 +11 of 36 ")
        self.assertNotIn("compute their attention", text)


class AutoContextTest(unittest.TestCase):
    """The own engine's longest context with the placement of 8192 tokens (``up`` without --ctx)."""

    def setUp(self) -> None:
        devs, host = load_rig(RIG)
        small = next(d for d in devs if "SUPER" in d.name)
        self.two = [dataclasses.replace(small, llama_device="CUDA0"), dataclasses.replace(small, llama_device="CUDA1")]
        self.far = Device("RTX 4090 24GB", 24 * GIB, 820e9, reserve_bytes=2 * GIB, rpc="192.0.2.7:50052")
        self.ram = int(51.1 * GIB)  # what a PC with 64 GB keeps for weights

    def test_two_8_gb_cards_alone_stay_at_8192(self) -> None:
        # 16384 would leave a card no room for one of its layers of experts, and the PC's RAM none for it
        p = auto_context(GPT_OSS, self.two, ram_bytes=self.ram)
        self.assertEqual(p.context, 8192)
        self.assertEqual(p.ring_slots, 0)

    def test_with_the_card_on_another_pc_the_context_grows_with_the_same_placement(self) -> None:
        rig = self.two + [self.far]
        p = auto_context(GPT_OSS, rig, ram_bytes=self.ram)
        base = engine_placement(GPT_OSS, rig, 8192, ram_bytes=self.ram)
        self.assertEqual(p.context, 32768)  # the profile does not say the model's own limit: 32768 at most
        self.assertEqual(p.host_expert_layers, base.host_expert_layers)
        self.assertEqual([c.expert_layers for c in p.cards], [c.expert_layers for c in base.cards])
        self.assertEqual(p.gather, base.gather)
        for share in p.cards:
            self.assertLessEqual(share.used_bytes, share.capacity_bytes)

    def test_it_stops_before_an_expert_goes_back_to_ram(self) -> None:
        big = [Device("RTX 4090 24GB", 24 * GIB, 820e9, llama_device="CUDA0")]
        p = auto_context(GPT_OSS, big, ram_bytes=100 * GIB)
        self.assertEqual(p.context, 16384)  # 32768 would keep one more layer of experts in RAM
        self.assertEqual(len(p.host_expert_layers), len(engine_placement(GPT_OSS, big, 8192).host_expert_layers))

    def test_the_models_own_limit(self) -> None:
        rig = self.two + [self.far]
        short = dataclasses.replace(GPT_OSS, max_context=4096)
        self.assertEqual(auto_context(short, rig, ram_bytes=self.ram).context, 4096)
        # a model trained for more: 65536 would move experts, so 32768 again
        longer = dataclasses.replace(GPT_OSS, max_context=131072)
        self.assertEqual(auto_context(longer, rig, ram_bytes=self.ram).context, 32768)

    def test_refused_as_at_8192(self) -> None:
        with self.assertRaises(PlanError):
            auto_context(QWEN, self.two)


class UpWithOwnEngineTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = tmp.name
        env = {k: v for k, v in os.environ.items() if k != "GPUENSEMBLE_ENGINE_EXE"}
        env["GPUENSEMBLE_HOME"] = self.home
        patches = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(cli, "pull", side_effect=lambda entry, base=None: os.path.join(self.home, entry["id"] + ".gguf")),
            mock.patch.object(cli, "installed", return_value=None),
            mock.patch.object(cli, "setup", return_value=Install("b1", "cuda", "/opt/llama")),
            mock.patch.object(cli, "_load_model", return_value=GPT_OSS),
            mock.patch.object(cli, "run", return_value=0),
            mock.patch.object(cli.cardkick, "display_cards", return_value=[]),
            # the proxy with the chat page (and the handoff) takes the user's port; gpue-server listens behind it
            mock.patch.object(cli.handoff, "start_front", side_effect=self.fake_front),
            mock.patch.object(cli.handoff, "free_port", return_value=18080),
            mock.patch.object(cli, "engine_features", return_value={"park", "gen-threads", "count"}),
        ]
        self.fronts: list[dict] = []
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def fake_front(self, listen, backend_port, context, home, log=None, page=None, carry=True, root=True, model="",
                   setup=""):
        front = mock.Mock(handoff=None, foreign=None)
        self.fronts.append({"listen": listen, "backend_port": backend_port, "context": context, "page": page,
                            "carry": carry, "root": root, "front": front, "setup": setup})
        return front

    def up(self, *args: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            # (the rig file's PC with more RAM: as it is, the engine's placement leaves it too little free)
            code = cli.main(["up", "--rig", RIG, "--ram-gib", "56", "--yes", *args])
        return code, err.getvalue()

    def test_starts_gpue_server_with_its_own_placement(self) -> None:
        # (as off Windows, whatever runs the test: there the engine needs nothing of llama.cpp's)
        with mock.patch.object(cli, "engine_runtime_folders",
                               side_effect=lambda exe, ask: engine_runtime_folders(exe, ask, platform="linux")):
            code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        exe, command, path, extra = cli.run.call_args.args
        self.assertEqual(exe, "/opt/gpue/gpue-server")
        self.assertIn("--alternate", command.args)
        self.assertEqual(arg(command, "--host-experts"), "0-30")
        # nothing of llama-server's own options; it listens behind the proxy that has the user's port
        self.assertEqual(extra, ["--host", "127.0.0.1", "--port", "18080", "-a", "gpt-oss-120b"])
        self.assertEqual(cli.run.call_args.kwargs["public"], ("127.0.0.1", 8080))
        self.assertIn("beta", err)
        self.assertIn("starting gpue-server", err)
        # the proxy brings the chat page gpue-server does not have, and carries long chats on
        self.assertEqual(len(self.fronts), 1)
        self.assertEqual(self.fronts[0]["listen"], ("127.0.0.1", 8080))
        self.assertEqual(self.fronts[0]["context"], 12288)
        self.assertIn("<title>GPUEnsemble Chat</title>", self.fronts[0]["page"])
        self.assertTrue(self.fronts[0]["carry"])
        self.assertIn("chat at http://127.0.0.1:8080/chat", err)
        self.assertIn("long chats are carried on: past", err)
        cli.setup.assert_not_called()  # llama.cpp is not installed for it
        self.assertEqual(command.path_first, [])
        # the table is the engine's own placement, not llama.cpp's plan
        self.assertIn("engine:  GPUEnsemble's own", err)
        self.assertRegex(err, r"(?m)^RTX 2080 Ti 11GB +1, 3 \.\. 35 +3 of 18 ")
        self.assertNotIn("estimated generation speed", err)
        self.assertNotIn("experts on GPU", err)

    def test_without_ctx_the_engines_own_longest_context(self) -> None:
        with mock.patch.object(cli, "engine_auto_context", wraps=cli.engine_auto_context) as chosen:
            code, err = self.up("--model", "gpt-oss-120b", "--engine", "own", "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        chosen.assert_called_once()
        _, command, _, _ = cli.run.call_args.args
        context = int(arg(command, "-c"))
        self.assertGreaterEqual(context, 8192)
        self.assertIn(f"context: {context} tokens, the longest this PC holds", err)
        # given, it is used as before
        code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                            "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(arg(cli.run.call_args.args[1], "-c"), "12288")
        self.assertNotIn("the longest this PC holds", err)

    def test_on_windows_the_cuda_runtime_of_llama_cpp(self) -> None:
        with mock.patch.object(cli, "engine_runtime_folders",
                               side_effect=lambda exe, ask: engine_runtime_folders(exe, ask, platform="win32")):
            code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        cli.setup.assert_called_once()  # the zip's engine carries no cudart: llama.cpp's is used
        self.assertEqual(cli.run.call_args.args[1].path_first, ["/opt/llama"])

    def test_a_build_from_the_source_keeps_its_own_libraries_first(self) -> None:
        import tempfile
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as build:
            os.mkdir(os.path.join(build, "bin"))
            for name in ("ggml.dll", "ggml-base.dll"):
                open(os.path.join(build, "bin", name), "wb").close()
            exe = os.path.join(build, "gpue-server.exe")
            folders = engine_runtime_folders(exe, lambda: SimpleNamespace(folder="/opt/llama"), platform="win32")
            self.assertEqual(folders, [os.path.join(build, "bin"), "/opt/llama"])

    def test_generation_takes_the_cores_of_one_processor(self) -> None:
        devs, host = load_rig(RIG)
        self.assertNotIn("--gen-threads", engine_command(GPT_OSS, devs, 12288, threads=32).args)
        cmd = engine_command(GPT_OSS, devs, 12288, threads=32, gen_threads=8)
        self.assertEqual((arg(cmd, "-t"), arg(cmd, "--gen-threads")), ("16", "8"))
        # nothing to say when it is no fewer than the threads of everything else
        self.assertNotIn("--gen-threads", engine_command(GPT_OSS, devs, 12288, threads=6, gen_threads=6).args)

    def test_threads_can_be_given(self) -> None:
        code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--threads", "12")
        self.assertEqual(code, 0, err)
        self.assertEqual(arg(cli.run.call_args.args[1], "-t"), "12")
        code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--threads", "12", "--engine", "own",
                            "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(arg(cli.run.call_args.args[1], "-t"), "12")

    def test_auto_without_a_gpue_server_is_llama_cpp(self) -> None:
        code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "auto")
        self.assertEqual(code, 0, err)
        self.assertIn("llama-server", cli.run.call_args.args[0])
        self.assertNotIn("own engine", err)

    def test_auto_finds_the_gpue_server_in_the_home(self) -> None:
        os.makedirs(os.path.join(self.home, "engine"))
        exe = os.path.join(self.home, "engine", "gpue-server")
        open(exe, "w").close()
        code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "auto")
        self.assertEqual(code, 0, err)
        self.assertEqual(cli.run.call_args.args[0], exe)
        self.assertIn("starting gpue-server", err)

    def test_auto_leaves_a_model_the_engine_cannot_run_to_llama_cpp(self) -> None:
        with mock.patch.object(cli, "engine_placement", side_effect=cli.PlanError("the own engine would keep too much in RAM")):
            code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "auto",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertIn("llama-server", cli.run.call_args.args[0])
        self.assertIn("note: llama.cpp runs this model, not GPUEnsemble's own engine: the own engine would keep", err)
        self.assertIn("estimated generation speed", err)

    def test_own_still_stops_when_the_engine_cannot_run_the_model(self) -> None:
        with mock.patch.object(cli, "engine_placement", side_effect=cli.PlanError("no")):
            code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 1)
        cli.run.assert_not_called()

    def test_auto_starts_llama_cpp_when_the_engine_ends_before_it_is_ready(self) -> None:
        cli.run.side_effect = [1, 0]
        code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "auto",
                            "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertEqual([os.path.basename(c.args[0]).split(".")[0] for c in cli.run.call_args_list],
                         ["gpue-server", "llama-server"])
        self.assertIn("did not start (exit code 1); starting the model with llama.cpp", err)

    def test_own_does_not_fall_back(self) -> None:
        cli.run.side_effect = [1, 0]
        code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                            "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 1)
        self.assertEqual(cli.run.call_count, 1)

    def test_the_chat_page_stays_when_long_chats_are_not_carried_on(self) -> None:
        # --no-handoff, and a gpue-server from before it could count tokens (v0.1.2, v0.1.3) or that says nothing
        for features, args, why in (({"park", "count"}, ["--no-handoff"], None),
                                    ({"park", "gen-threads"}, [], "cannot count tokens"),
                                    (None, [], "cannot count tokens")):
            self.fronts.clear()
            with mock.patch.object(cli, "engine_features", return_value=features):
                code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                                    "--engine-exe", "/opt/gpue/gpue-server", *args)
            self.assertEqual(code, 0, err)
            self.assertEqual(len(self.fronts), 1)
            self.assertFalse(self.fronts[0]["carry"])
            self.assertIn("<title>GPUEnsemble Chat</title>", self.fronts[0]["page"])
            self.assertNotIn("long chats are carried on: past", err)
            if why:
                self.assertIn(why, err)
            else:
                self.assertNotIn("cannot count tokens", err)

    def test_other_languages_are_banned_only_where_the_engine_reads_logit_bias(self) -> None:
        from gpuensemble_planner import runaway
        for features, banned in (({"park", "count", "logit-bias"}, True), ({"park", "count"}, False)):
            self.fronts.clear()
            with mock.patch.object(cli, "engine_features", return_value=features):
                code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                                    "--engine-exe", "/opt/gpue/gpue-server")
            self.assertEqual(code, 0, err)
            self.assertEqual(isinstance(self.fronts[0]["front"].foreign, runaway.ForeignTokens), banned, features)

    def test_a_card_on_another_pc_needs_a_gpue_server_with_rpc(self) -> None:
        devs, host = load_rig(RIG)
        host = dataclasses.replace(host, ram_bytes=56 * GIB)  # (room for the placement without the far card)
        devs = devs + [Device("RTX 4090 24GB", 24 * GIB, 820e9, reserve_bytes=2 * GIB, rpc="192.0.2.7:50052")]
        for features, first, why in (({"rpc"}, "rpc:192.0.2.7:50052", None), ({"park"}, "CUDA1", "built without GGML_RPC"),
                                     (None, "CUDA1", "did not say what it can do")):
            with mock.patch.object(cli, "_hardware", return_value=(devs, host)), \
                    mock.patch.object(cli, "engine_features", return_value=features), \
                    mock.patch.object(cli, "_rpc_servers_up", return_value=True):
                code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                                    "--engine-exe", "/opt/gpue/gpue-server")
            self.assertEqual(code, 0, err)
            self.assertEqual(arg(cli.run.call_args.args[1], "--devices").split(",")[0], first)
            self.assertEqual("cards on other PCs unused" in err, why is not None)
            self.assertIn(why or "", err)

    def test_the_features_line(self) -> None:
        from gpuensemble_planner.ownengine import engine_features
        done = mock.Mock(returncode=0, stdout="gpue-server features: park rpc\n")
        self.assertEqual(engine_features("x", run=lambda *a, **k: done), {"park", "rpc"})
        old = mock.Mock(returncode=2, stdout="")
        self.assertIsNone(engine_features("x", run=lambda *a, **k: old))
        self.assertIsNone(engine_features(os.path.join(self.home, "nothing-here")))

    def test_the_features_question_finds_the_zips_dlls(self) -> None:
        # v0.1.2's draft asked without them: the zip's gpue-server could not start (0xC0000135), so the cards
        # on other PCs were left out and gpt-oss-120b went to llama.cpp on the development PC
        from gpuensemble_planner.ownengine import engine_features
        done = mock.Mock(returncode=0, stdout="gpue-server features: rpc\n")
        run = mock.Mock(return_value=done)
        self.assertEqual(engine_features("x", run=run, path_first=["E", "L"]), {"rpc"})
        path = run.call_args.kwargs["env"]["PATH"].split(os.pathsep)
        self.assertEqual(path[:2], ["E", "L"])
        engine_features("x", run=run)
        self.assertNotIn("env", run.call_args.kwargs)

    def test_up_asks_the_features_with_the_same_dll_folders(self) -> None:
        devs, host = load_rig(RIG)
        devs = devs + [Device("RTX 4090 24GB", 24 * GIB, 820e9, reserve_bytes=2 * GIB, rpc="192.0.2.7:50052")]
        with mock.patch.object(cli, "_hardware", return_value=(devs, host)), \
                mock.patch.object(cli, "engine_runtime_folders", return_value=["/zip/engine", "/opt/llama"]), \
                mock.patch.object(cli, "engine_features", return_value={"rpc"}) as features, \
                mock.patch.object(cli, "_rpc_servers_up", return_value=True):
            code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertEqual(features.call_args.kwargs["path_first"], ["/zip/engine", "/opt/llama"])
        self.assertEqual(cli.run.call_args.args[1].path_first, ["/zip/engine", "/opt/llama"])

    def test_monitor_gets_the_engines_placement(self) -> None:
        with mock.patch.object(monitor, "write_run", wraps=monitor.write_run) as write:
            code, err = self.up("--model", "gpt-oss-120b", "--ctx", "12288", "--engine", "own",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        info = write.call_args.args[0]
        self.assertEqual(info["engine"], "own")
        self.assertIsNone(info["seconds_per_token"])
        self.assertEqual([(s["gpu"], s["index"], s["first"], s["last"], s["count"], s["ram_experts"], s["generates"])
                          for s in info["stages"]],
                         [("RTX 2080 SUPER 8GB", 1, 0, 34, 18, 16, False), ("RTX 2080 Ti 11GB", 0, 1, 35, 18, 15, True)])

    def test_the_path_can_come_from_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {"GPUENSEMBLE_ENGINE_EXE": "/env/gpue-server"}):
            code, err = self.up("--model", "gpt-oss-120b", "--engine", "own")
        self.assertEqual(code, 0, err)
        self.assertEqual(cli.run.call_args.args[0], "/env/gpue-server")

    def test_without_a_path_it_says_what_is_missing(self) -> None:
        code, err = self.up("--model", "gpt-oss-120b", "--engine", "own")
        self.assertEqual(code, 1)
        self.assertIn("--engine-exe", err)
        cli.run.assert_not_called()

    def test_a_model_the_engine_cannot_run(self) -> None:
        llama = ModelProfile("l", "llama", [LayerProfile(GIB // 4, 0, 4096)] * 4, GIB // 4, GIB // 8)
        with mock.patch.object(cli, "_load_model", return_value=llama), \
                mock.patch.object(cli, "engine_features", return_value={"park", "count", "qwen3"}):
            code, err = self.up("--model", "qwen3-32b", "--engine", "own", "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 1)
        self.assertIn("Qwen4 models only (this one is llama)", err)
        cli.run.assert_not_called()

    DENSE = ModelProfile("q", "qwen3", [LayerProfile(GIB // 4, 0, 4096)] * 8, GIB // 4, GIB // 8)

    def test_a_qwen3_model_starts_when_asked_for(self) -> None:
        with mock.patch.object(cli, "_load_model", return_value=self.DENSE), \
                mock.patch.object(cli, "engine_features", return_value={"park", "count", "qwen3"}):
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "own",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertEqual(cli.run.call_args.args[0], "/opt/gpue/gpue-server")
        self.assertEqual(arg(cli.run.call_args.args[1], "--ring"), "0")

    def test_a_tokenizer_name_llama_cpp_does_not_know_needs_a_build_that_reads_it(self) -> None:
        import dataclasses
        qwen4 = dataclasses.replace(self.DENSE, tokenizer_pre="qwen4")
        for features, code in (({"park", "count", "qwen3"}, 1), ({"park", "count", "qwen3", "pre-alias"}, 0)):
            cli.run.reset_mock()
            with mock.patch.object(cli, "_load_model", return_value=qwen4), \
                    mock.patch.object(cli, "engine_features", return_value=features):
                got, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "own",
                                   "--engine-exe", "/opt/gpue/gpue-server")
            self.assertEqual(got, code, err)
            if code:
                self.assertIn("'qwen4' tokenizer name", err)
                cli.run.assert_not_called()

    def test_an_older_gpue_server_reads_gpt_oss_only(self) -> None:
        with mock.patch.object(cli, "_load_model", return_value=self.DENSE), \
                mock.patch.object(cli, "engine_features", return_value={"park", "count"}):
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "own",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 1)
        self.assertIn("older build that does not read qwen3 models", err)
        cli.run.assert_not_called()

    def test_a_qwen35_model_needs_a_build_that_says_so(self) -> None:
        hybrid = ModelProfile("h", "qwen35", [LayerProfile(GIB // 4, 0, 1024, 2451456)] * 8 + [LayerProfile(0, 0, 0)],
                              GIB // 4, GIB // 8)
        for words, code in (({"park", "count", "qwen3"}, 1), ({"park", "count", "qwen3", "qwen35"}, 0)):
            with mock.patch.object(cli, "_load_model", return_value=hybrid), \
                    mock.patch.object(cli, "engine_features", return_value=words):
                got, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "own",
                                   "--engine-exe", "/opt/gpue/gpue-server")
            self.assertEqual(got, code, err)
        self.assertNotIn("does not read", err)
        # the block at the end that only predicts tokens further ahead is not placed: 8 layers and the output
        self.assertEqual(sum(int(c) for c in arg(cli.run.call_args.args[1], "--layers").split(",")), 9)

    def test_up_generates_with_the_models_own_block_when_asked_and_the_build_can(self) -> None:
        layers = [LayerProfile(GIB // 16, GIB // 8, 0 if (i + 1) % 4 else 2048, 2191524 if (i + 1) % 4 else 0)
                  for i in range(8)] + [LayerProfile(0, 0, 0)]
        moe = ModelProfile("q", "qwen4exp", layers, GIB // 4, GIB // 8, n_expert=64, n_expert_used=8,
                           draft_layers=1, draft_bytes=GIB // 4)
        words = {"park", "count", "qwen3", "qwen35", "qwen4exp", "pre-alias"}
        # (a build that puts the whole block on a card: only when asked for, since with the block's room
        # taken from the cards prose was slower in experiment 107. And these cards hold every expert, where
        # the block is not measured yet: also only when asked for, whatever the build)
        for features, more, want in ((words | {"mtp"}, ["--mtp", "auto"], True), (words, ["--mtp", "auto"], False),
                                     (words | {"mtp"}, [], False), (words | {"mtp"}, ["--mtp", "off"], False),
                                     (words | {"mtp", "mtp-host"}, [], False),
                                     (words | {"mtp", "mtp-host"}, ["--mtp", "auto"], True)):
            cli.run.reset_mock()
            with mock.patch.object(cli, "_load_model", return_value=moe), \
                    mock.patch.object(cli, "engine_features", return_value=features):
                got, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "own",
                                   "--engine-exe", "/opt/gpue/gpue-server", *more)
            self.assertEqual(got, 0, err)
            self.assertEqual("--mtp" in cli.run.call_args.args[1].args, want, (features, more))
            self.assertNotIn("--mtp-host-experts", cli.run.call_args.args[1].args)
        # a build that can keeps the block's experts in RAM where the cards do not hold all of the model's own
        small = dataclasses.replace(moe, layers=[dataclasses.replace(lp, expert_bytes=3 * GIB) for lp in layers[:8]] + layers[8:],
                                    draft_bytes=3 * GIB + GIB // 8, draft_expert_bytes=3 * GIB)
        # ... and there the block is used without being asked for (experiment 110), unless --mtp off
        for features, more, block, in_ram in ((words | {"mtp", "mtp-host"}, ["--mtp", "auto"], True, True),
                                              (words | {"mtp"}, ["--mtp", "auto"], True, False),
                                              (words | {"mtp", "mtp-host"}, [], True, True),
                                              (words | {"mtp", "mtp-host"}, ["--mtp", "off"], False, False),
                                              (words | {"mtp"}, [], False, False)):
            cli.run.reset_mock()
            with mock.patch.object(cli, "_load_model", return_value=small), \
                    mock.patch.object(cli, "engine_features", return_value=features):
                got, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "own",
                                   "--engine-exe", "/opt/gpue/gpue-server", *more)
            self.assertEqual(got, 0, err)
            self.assertIn("--host-experts", cli.run.call_args.args[1].args)
            self.assertEqual("--mtp" in cli.run.call_args.args[1].args, block, (features, more))
            self.assertEqual("--mtp-host-experts" in cli.run.call_args.args[1].args, in_ram, (features, more))

    def test_up_has_the_engine_copy_guesses_from_the_text_unless_the_block_guesses(self) -> None:
        layers = [LayerProfile(GIB // 16, 3 * GIB, 0 if (i + 1) % 4 else 2048, 2191524 if (i + 1) % 4 else 0)
                  for i in range(8)]
        moe = ModelProfile("q", "qwen4exp", layers, GIB // 4, GIB // 8, n_expert=64, n_expert_used=8)
        block = dataclasses.replace(moe, layers=layers + [LayerProfile(0, 0, 0)], draft_layers=1,
                                    draft_bytes=3 * GIB + GIB // 8, draft_expert_bytes=3 * GIB)
        words = {"park", "count", "qwen3", "qwen35", "qwen4exp", "pre-alias", "mtp", "mtp-host"}
        copy = {"copy-draft", "two-guesses"}
        for model, features, more, copies, mtp in ((moe, words | copy, [], True, False),
                                                   (moe, words, [], False, False),            # an older build
                                                   (moe, words | {"copy-draft"}, [], False, False),
                                                   (block, words | copy, [], False, True),    # the block guesses
                                                   (block, words | copy, ["--mtp", "off"], True, False)):
            cli.run.reset_mock()
            with mock.patch.object(cli, "_load_model", return_value=model), \
                    mock.patch.object(cli, "engine_features", return_value=features):
                got, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "own",
                                   "--engine-exe", "/opt/gpue/gpue-server", *more)
            self.assertEqual(got, 0, err)
            args = cli.run.call_args.args[1].args
            self.assertEqual("--mtp" in args, mtp, (features, more))
            self.assertEqual("--copy-draft" in args, copies, (features, more))
            self.assertEqual("--two-guesses" in args, copies, (features, more))
        # the other kinds it is measured with (experiment 125) also get them; a kind not measured does not
        for kind, copies in (("qwen35moe", True), ("qwen3moe", False)):
            # (smaller experts, so that the cards hold most of them: see COPY_MAX_HOST_SHARE)
            other = dataclasses.replace(moe, architecture=kind, layers=[
                LayerProfile(GIB // 16, GIB, 0 if (i + 1) % 4 else 2048, 2191524 if (i + 1) % 4 else 0) for i in range(8)])
            cli.run.reset_mock()
            with mock.patch.object(cli, "_load_model", return_value=other), \
                    mock.patch.object(cli, "engine_features", return_value=words | copy):
                got, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "own",
                                   "--engine-exe", "/opt/gpue/gpue-server")
            self.assertEqual(got, 0, err)
            self.assertEqual("--copy-draft" in cli.run.call_args.args[1].args, copies, kind)

    def test_auto_keeps_llama_cpp_for_a_kind_of_model_not_checked_yet(self) -> None:
        # (what the app asks for: the own engine by itself only where it was measured on real cards)
        with mock.patch.object(cli, "_load_model", return_value=self.DENSE), \
                mock.patch.object(cli, "engine_features", return_value={"park", "count", "qwen3"}) as features:
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "auto",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertIn("llama-server", cli.run.call_args.args[0])
        self.assertNotIn("own engine", err)  # (a model of the list: nothing to say, as before)
        features.assert_not_called()

    HYBRID = ModelProfile("h", "qwen35", [LayerProfile(GIB // 4, 0, 1024, 2451456)] * 8 + [LayerProfile(0, 0, 0)],
                          GIB // 4, GIB // 8)

    def test_auto_takes_the_own_engine_for_a_qwen35_model(self) -> None:
        # (checked on real cards: Qwen3.5-9B gave llama.cpp's answers, experiment 74)
        with mock.patch.object(cli, "_load_model", return_value=self.HYBRID), \
                mock.patch.object(cli, "engine_features", return_value={"park", "count", "qwen3", "qwen35"}):
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "auto",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertEqual(cli.run.call_args.args[0], "/opt/gpue/gpue-server")

    def test_auto_leaves_a_qwen35_model_to_llama_cpp_with_an_older_gpue_server(self) -> None:
        with mock.patch.object(cli, "_load_model", return_value=self.HYBRID), \
                mock.patch.object(cli, "engine_features", return_value={"park", "count"}):
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "auto",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertIn("llama-server", cli.run.call_args.args[0])
        self.assertIn("older build that does not read qwen35 models", err)

    def test_what_auto_takes_and_whether_it_has_a_placement(self) -> None:
        from gpuensemble_planner import ownengine
        self.assertTrue(ownengine.runs("gpt-oss") and ownengine.runs("qwen35"))
        self.assertFalse(ownengine.runs("qwen3") or ownengine.runs("qwen35moe") or ownengine.runs("llama"))
        card = Device("RTX 2080 SUPER 8GB", 8 * GIB, 400e9, llama_device="CUDA0")
        small = Device("small", 2 * GIB, 400e9, llama_device="CUDA0")
        self.assertTrue(ownengine.fits(self.HYBRID, [card], 4096))
        self.assertFalse(ownengine.fits(self.HYBRID, [small], 4096))  # (a model without experts: cards only)

    QWEN4 = ModelProfile("q", "qwen4exp",
                         [LayerProfile(int(0.06 * GIB), int(0.422 * GIB), 0 if (i + 1) % 4 else 2048,
                                       2191524 if (i + 1) % 4 else 0) for i in range(40)],
                         GIB // 4, int(0.511 * GIB), n_expert=256, n_expert_used=8)

    def test_auto_takes_qwen4_only_in_the_placement_it_was_measured_in(self) -> None:
        from gpuensemble_planner import ownengine
        two = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        big = [Device("c", 24 * GIB, 900e9, llama_device="CUDA0"), Device("d", 24 * GIB, 900e9, llama_device="CUDA1")]
        # (measured on two 8 GB cards with part of the experts in RAM: faster than llama.cpp, experiments 110-112)
        p = engine_placement(self.QWEN4, two, 8192, ram_bytes=48 * GIB)
        self.assertTrue(ownengine.measured_shape(p))
        self.assertFalse(ownengine.runs("qwen4exp"))  # (the type alone does not say)
        self.assertTrue(ownengine.runs("qwen4exp", p))
        self.assertTrue(ownengine.takes(self.QWEN4, two, 8192, 48 * GIB))
        # cards that hold every expert: not measured
        roomy = engine_placement(self.QWEN4, big, 8192, ram_bytes=48 * GIB)
        self.assertEqual(roomy.host_expert_layers, [])
        self.assertFalse(ownengine.takes(self.QWEN4, big, 8192, 48 * GIB))
        # a qwen4exp model that leaves far more experts in RAM (Qwen3.8-Flash-Next, slower than llama.cpp) keeps the ring
        flash = dataclasses.replace(self.QWEN4, layers=[dataclasses.replace(lp, expert_bytes=GIB) for lp in self.QWEN4.layers])
        self.assertFalse(ownengine.takes(flash, two, 8192, 56 * GIB))
        # Qwen3.6-35B-A3B's type is taken in the same shape (faster than llama.cpp there, experiment 138), and
        # as little without the experts in RAM or with far more of them
        same = dataclasses.replace(self.QWEN4, architecture="qwen35moe")
        self.assertTrue(ownengine.runs("qwen35moe", p))
        self.assertTrue(ownengine.takes(same, two, 8192, 48 * GIB))
        self.assertFalse(ownengine.takes(same, big, 8192, 48 * GIB))
        self.assertFalse(ownengine.takes(dataclasses.replace(flash, architecture="qwen35moe"), two, 8192, 56 * GIB))
        # the same placement of another type is not taken (qwen3moe is not checked)
        self.assertFalse(ownengine.runs("qwen3moe", p))
        # no placement at all
        self.assertFalse(ownengine.takes(self.QWEN4, two, 8192, 2 * GIB))
        # (the types checked whatever the placement stay as they were)
        card = Device("RTX 2080 SUPER 8GB", 8 * GIB, 400e9, llama_device="CUDA0")
        self.assertTrue(ownengine.takes(self.HYBRID, [card], 4096))
        self.assertFalse(ownengine.takes(self.DENSE, [card], 4096))

    def test_a_longer_context_keeps_more_room_for_a_prompt_chunk(self) -> None:
        from gpuensemble_planner import ownengine
        two = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        # up to the prompt length the room was measured with: the flat number
        for context in (2048, 4096):
            p = engine_placement(self.QWEN4, two, context, ram_bytes=48 * GIB)
            self.assertEqual([c.work_bytes for c in p.cards], [ownengine.STATE_WORK_BYTES] * 2)
        # past it: the table of a 1024-token chunk (6 bytes a token and position) and a layer's keys and values
        p = engine_placement(self.QWEN4, two, 16384, ram_bytes=48 * GIB)
        more = (16384 - 4096) * (1024 * 6 + 2048)
        self.assertEqual([c.work_bytes for c in p.cards], [ownengine.STATE_WORK_BYTES + more] * 2)
        self.assertTrue(ownengine.measured_shape(p))
        # the block that guesses ahead, on the last card: its own keys and values and its graph of 256 positions
        block = dataclasses.replace(self.QWEN4, draft_layers=1, draft_bytes=int(0.9 * GIB),
                                    draft_expert_bytes=int(0.83 * GIB))
        at = {c: engine_placement(block, two, c, ram_bytes=48 * GIB, draft=True, draft_host=True) for c in (8192, 16384)}
        self.assertEqual(at[8192].cards[1].work_bytes - at[8192].cards[0].work_bytes, ownengine.DRAFT_WORK_BYTES)
        self.assertEqual(at[16384].cards[1].work_bytes - at[16384].cards[0].work_bytes,
                         ownengine.DRAFT_WORK_BYTES + 8192 * (256 * 6 + 2 * 2048))
        # (placements with the ring keep what they had: their chunks stream the experts instead)
        flash = dataclasses.replace(self.QWEN4, layers=[dataclasses.replace(lp, expert_bytes=GIB) for lp in self.QWEN4.layers])
        ring = [engine_placement(flash, two, c, ram_bytes=56 * GIB) for c in (4096, 16384)]
        self.assertTrue(all(p.ring_slots for p in ring))
        self.assertEqual(ring[0].cards[0].work_bytes, ring[1].cards[0].work_bytes)

    def test_auto_context_of_the_short_chunk_placement_may_leave_one_more_layer_in_ram(self) -> None:
        long = dataclasses.replace(self.QWEN4, max_context=262144)
        two = [Device("a", 8 * GIB, 300e9, llama_device="CUDA0"), Device("b", 8 * GIB, 300e9, llama_device="CUDA1")]
        base = engine_placement(long, two, 8192, ram_bytes=48 * GIB)
        # 16384 tokens cost one layer of experts (about 3 % of the speed, as llama.cpp's plan may lose): taken;
        # 32768 would cost a second
        self.assertEqual(len(engine_placement(long, two, 16384, ram_bytes=48 * GIB).host_expert_layers),
                         len(base.host_expert_layers) + 1)
        self.assertEqual(len(engine_placement(long, two, 32768, ram_bytes=48 * GIB).host_expert_layers),
                         len(base.host_expert_layers) + 2)
        p = auto_context(long, two, ram_bytes=48 * GIB)
        self.assertEqual((p.context, len(p.host_expert_layers)), (16384, len(base.host_expert_layers) + 1))
        self.assertGreaterEqual(set(p.host_expert_layers), set(base.host_expert_layers))
        # a card with 200 MiB less: 16384 would cost a layer on each card, so the context stays
        tight = [Device("a", 8 * GIB - 200 * 2**20, 300e9, llama_device="CUDA0"), two[1]]
        self.assertEqual(len(engine_placement(long, tight, 16384, ram_bytes=48 * GIB).host_expert_layers),
                         len(engine_placement(long, tight, 8192, ram_bytes=48 * GIB).host_expert_layers) + 2)
        self.assertEqual(auto_context(long, tight, ram_bytes=48 * GIB).context, 8192)
        # RAM that holds no further layer: the context stays too
        self.assertEqual(auto_context(long, two, ram_bytes=base.host_expert_bytes + HOST_BYTES_NO_RING).context, 8192)
        # the layer is for the step to 16384 only. Layers like Qwen3.6-35B-A3B's (three of them larger): the same
        # placement at 8192 and 16384, and 32768 would cost one layer (measured 5 % slower, experiment 153)
        even = dataclasses.replace(long, architecture="qwen35moe", layers=[
            dataclasses.replace(lp, expert_bytes=int((0.49 if il in (34, 38, 39) else 0.45) * GIB))
            for il, lp in enumerate(long.layers)])
        at = {c: engine_placement(even, two, c, ram_bytes=48 * GIB) for c in (8192, 16384, 32768)}
        self.assertEqual(at[16384].host_expert_layers, at[8192].host_expert_layers)
        self.assertEqual(len(at[32768].host_expert_layers), len(at[8192].host_expert_layers) + 1)
        self.assertGreater(set(at[32768].host_expert_layers), set(at[8192].host_expert_layers))
        p = auto_context(even, two, ram_bytes=48 * GIB)
        self.assertEqual((p.context, p.host_expert_layers), (16384, at[8192].host_expert_layers))

    def test_up_auto_starts_the_own_engine_for_qwen4_on_cards_that_leave_experts_in_ram(self) -> None:
        words = {"park", "count", "qwen3", "qwen35", "qwen4exp", "pre-alias", "mtp", "mtp-host"}
        small = dataclasses.replace(self.QWEN4, layers=[dataclasses.replace(lp, dense_bytes=GIB // 16, expert_bytes=3 * GIB)
                                                        for lp in self.QWEN4.layers[:8]])
        with mock.patch.object(cli, "_load_model", return_value=small), \
                mock.patch.object(cli, "engine_features", return_value=words):
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "auto",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertEqual(cli.run.call_args.args[0], "/opt/gpue/gpue-server")
        self.assertIn("--host-experts", cli.run.call_args.args[1].args)
        # an older build that does not read the type: llama.cpp, and it says why
        with mock.patch.object(cli, "_load_model", return_value=small), \
                mock.patch.object(cli, "engine_features", return_value={"park", "count", "qwen3", "qwen35"}):
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "auto",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertIn("llama-server", cli.run.call_args.args[0])
        # cards that hold every expert: llama.cpp, silently for a model of the list
        tiny = dataclasses.replace(small, layers=[dataclasses.replace(lp, expert_bytes=GIB // 8) for lp in small.layers])
        with mock.patch.object(cli, "_load_model", return_value=tiny), \
                mock.patch.object(cli, "engine_features", return_value=words):
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "auto",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertIn("llama-server", cli.run.call_args.args[0])
        self.assertNotIn("own engine", err)
        # ... and --engine own still runs it there
        with mock.patch.object(cli, "_load_model", return_value=tiny), \
                mock.patch.object(cli, "engine_features", return_value=words):
            code, err = self.up("--model", "qwen3-32b", "--ctx", "4096", "--engine", "own",
                                "--engine-exe", "/opt/gpue/gpue-server")
        self.assertEqual(code, 0, err)
        self.assertEqual(cli.run.call_args.args[0], "/opt/gpue/gpue-server")

    def test_llama_cpp_stays_the_default(self) -> None:
        code, err = self.up("--model", "gpt-oss-120b")
        self.assertEqual(code, 0, err)
        self.assertEqual(cli.run.call_args.args[0], os.path.join("/opt/llama", "llama-server"))
        self.assertIn("--metrics", cli.run.call_args.args[3])


class ZipEngineTest(unittest.TestCase):
    """The Windows zip carries gpue-server in engine/ beside its python folder (v0.1.2)."""

    def test_found_beside_the_zips_python(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "python"))
            os.makedirs(os.path.join(root, "engine"))
            os.makedirs(os.path.join(root, "data"))
            exe = os.path.join(root, "engine", "gpue-server.exe")
            open(exe, "w").close()
            python = os.path.join(root, "python", "python.exe")
            self.assertEqual(find_engine(os.path.join(root, "data"), executable=python), exe)
            # one put into the home by hand comes first
            os.makedirs(os.path.join(root, "data", "engine"))
            mine = os.path.join(root, "data", "engine", "gpue-server.exe")
            open(mine, "w").close()
            self.assertEqual(find_engine(os.path.join(root, "data"), executable=python), mine)

    def test_not_looked_for_beside_another_python(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "bin"))
            os.makedirs(os.path.join(root, "engine"))
            open(os.path.join(root, "engine", "gpue-server.exe"), "w").close()
            self.assertIsNone(find_engine(os.path.join(root, "home"), executable=os.path.join(root, "bin", "python")))

    def test_cpu_build_picked_by_the_processor(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            for sub in ("avx2", "avx"):
                os.makedirs(os.path.join(root, "engine", sub))
                open(os.path.join(root, "engine", sub, "gpue-server.exe"), "w").close()
            os.makedirs(os.path.join(root, "python"))
            python = os.path.join(root, "python", "python.exe")
            home = os.path.join(root, "data")
            self.assertEqual(find_engine(home, executable=python, avx2=True),
                             os.path.join(root, "engine", "avx2", "gpue-server.exe"))
            self.assertEqual(find_engine(home, executable=python, avx2=False),
                             os.path.join(root, "engine", "avx", "gpue-server.exe"))

    def test_dll_folders_on_the_path(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = os.path.join(root, "engine")
            os.makedirs(os.path.join(engine, "avx"))
            exe = os.path.join(engine, "avx", "gpue-server.exe")
            open(exe, "w").close()
            open(os.path.join(engine, "ggml-cuda.dll"), "w").close()
            inst = Install(tag="b12375", backend="cuda", folder=os.path.join(root, "llama"))
            ask = mock.Mock(return_value=inst)
            self.assertEqual(engine_runtime_folders(exe, ask, platform="win32"), [engine, inst.folder])
            self.assertEqual(engine_runtime_folders(exe, ask, platform="linux"), [])
            open(os.path.join(engine, "cudart64_12.dll"), "w").close()  # a build that carries its own runtime
            self.assertEqual(engine_runtime_folders(exe, ask, platform="win32"), [engine])
            ask.assert_called_once()
            # one built by hand, all in one folder with its runtime
            mine = os.path.join(root, "mine", "gpue-server.exe")
            os.makedirs(os.path.dirname(mine))
            open(mine, "w").close()
            open(os.path.join(root, "mine", "cudart64_12.dll"), "w").close()
            self.assertEqual(engine_runtime_folders(mine, ask, platform="win32"), [])


if __name__ == "__main__":
    unittest.main()


class MemberCommandTest(unittest.TestCase):
    """A Concerto member on the own engine (up --mode conductor --engine auto, 2026-12-17)."""

    CARD = [Device("RTX 4090", 22 * GIB, 820e9, llama_device="CUDA0")]

    def test_a_checked_type_gets_a_gpue_server_command(self) -> None:
        from gpuensemble_planner.ownengine import member_command
        gpt = ModelProfile.from_json_file(os.path.join(EXAMPLES, "gpt-oss-20b.json"))
        command = member_command(gpt, self.CARD, 8192, "/e/gpue-server", ["/e"], {"rpc"}, threads=8,
                                 ram_bytes=48 * GIB)
        self.assertEqual(arg(command, "--devices"), "CUDA0")
        self.assertEqual(arg(command, "-c"), "8192")
        self.assertEqual(command.path_first, ["/e"])

    def test_a_type_not_checked_is_left_to_llama_cpp(self) -> None:
        from gpuensemble_planner.ownengine import member_command
        with self.assertRaisesRegex(PlanError, "not checked|does not read"):
            member_command(QWEN, self.CARD, 8192, "/e/gpue-server", [], {"qwen3"})

    def test_cards_on_other_pcs_are_not_its_own(self) -> None:
        from gpuensemble_planner.ownengine import member_command
        gpt = ModelProfile.from_json_file(os.path.join(EXAMPLES, "gpt-oss-20b.json"))
        far = [Device("RTX 4090", 22 * GIB, 820e9, llama_device="RPC0", rpc="100.1.1.1:50052")]
        with self.assertRaisesRegex(PlanError, "this PC's cards only"):
            member_command(gpt, far, 8192, "/e/gpue-server", [], set())
