"""The chat page's model is told what it is and where it runs (handoff.setup_note / with_setup)."""

import unittest
from types import SimpleNamespace

from gpuensemble_planner import cli, handoff
from gpuensemble_planner.devices import GIB, Device


class SetupNoteTest(unittest.TestCase):
    def test_note_names_model_and_cards(self):
        note = handoff.setup_note("Qwen4-35B-A3B Q4_K_M", ["NVIDIA GeForce RTX 2080 SUPER"] * 2, 1)
        self.assertIn("You are Qwen4-35B-A3B Q4_K_M", note)
        self.assertIn("GPUEnsemble", note)
        self.assertIn("2 GPUs (NVIDIA GeForce RTX 2080 SUPER, NVIDIA GeForce RTX 2080 SUPER)", note)
        self.assertNotIn(" on 1 PCs", note)
        self.assertNotIn("PCs to run you", note)
        self.assertIn("on 2 PCs", handoff.setup_note("m", ["a", "b"], 2))
        self.assertIn("1 GPU (a)", handoff.setup_note("m", ["a"], 1))
        self.assertEqual(handoff.setup_note("", ["a"], 1), "")

    def test_only_the_page_request_without_system_gets_it(self):
        msgs = [{"role": "user", "content": "あなたは誰？"}]
        out = handoff.with_setup({"messages": msgs, handoff.SETUP_FIELD: True, "stream": True}, "NOTE")
        self.assertEqual(out["messages"][0], {"role": "system", "content": "NOTE"})
        self.assertEqual(out["messages"][1:], msgs)
        self.assertNotIn(handoff.SETUP_FIELD, out)
        self.assertTrue(out["stream"])
        own = [{"role": "system", "content": "mine"}, *msgs]
        out = handoff.with_setup({"messages": own, handoff.SETUP_FIELD: True}, "NOTE")
        self.assertEqual(out["messages"], own)  # a system message of the client's own stays alone
        out = handoff.with_setup({"messages": msgs, handoff.SETUP_FIELD: True}, "")
        self.assertEqual(out["messages"], msgs)  # nothing to tell

    def test_cards_running(self):
        devs = [Device("GPU0 NVIDIA GeForce RTX 2080 SUPER", 8 * GIB, 1e11),
                Device("GPU1 NVIDIA GeForce RTX 2080 SUPER", 8 * GIB, 1e11),
                Device("RTX 4090 (worker)", 24 * GIB, 1e12, rpc="100.1.2.3:50052"),
                Device("RAM of laptop", 32 * GIB, 1e10, rpc="100.1.2.4:50072", ram=True)]
        names, pcs = cli._cards_running(devs)
        self.assertEqual(names, ["NVIDIA GeForce RTX 2080 SUPER", "NVIDIA GeForce RTX 2080 SUPER", "RTX 4090 (worker)"])
        self.assertEqual(pcs, 2)
        plan = SimpleNamespace(stages=[SimpleNamespace(device=devs[0].name, n_layers=10),
                                       SimpleNamespace(device=devs[2].name, n_layers=0)])
        self.assertEqual(cli._cards_running(devs, plan), (["NVIDIA GeForce RTX 2080 SUPER"], 1))


if __name__ == "__main__":
    unittest.main()
