# SPDX-License-Identifier: Apache-2.0
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("evidence", ROOT / "script/verify_native_prefetch_loads.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def event(call, kind, requested, loaded):
    return {"ph": "X", "name": f"moe_offload/expert_load_evidence|backend=cpp|layer=2|kind={kind}"
            f"|rows=1|call={call}|requested={requested}|loaded={loaded}|evicted=8|bytes=128"}


class EvidenceTest(unittest.TestCase):
    def test_pairing_and_unused(self):
        stats, pairs = MODULE.analyze([event(1, "reactive", "0", "0"),
                                      event(2, "prefetch", "1,2", "1,2"),
                                      event(3, "reactive", "1,3", "3")])
        self.assertEqual(stats["useful"], 1)
        self.assertEqual(stats["unused_this_demand"], 1)
        self.assertEqual(stats["reactive_loaded"], 1)
        self.assertEqual(stats["unmatched_reactive"], 1)
        self.assertEqual(pairs[0]["useful"], [1])

    def test_missing_duplicate_and_reloaded_rejected(self):
        for events in ([], [event(1, "prefetch", "1", "1")] * 2,
                       [event(1, "prefetch", "1", "1"), event(2, "reactive", "1", "1")]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                MODULE.analyze(events)


if __name__ == "__main__":
    unittest.main()
