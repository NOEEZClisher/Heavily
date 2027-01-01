"""Numerical checks independent of the CLI's reporting layer."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from checkpoint import Checkpoint
from interventions import intervene, resolve
from study_stats import holm, inference, summarize


class StudyChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        save_file({"a.w": torch.arange(24.).reshape(4, 6), "a.bias": torch.ones(4)}, self.path / "a.safetensors")
        save_file({"b.w": torch.eye(4)}, self.path / "b.safetensors")
        self.index = self.path / "model.safetensors.index.json"
        self.mapping = {"a.w": "a.safetensors", "a.bias": "a.safetensors", "b.w": "b.safetensors"}
        self.index.write_text(json.dumps({"weight_map": self.mapping}))
        self.model = Checkpoint(self.index)
        self.w = {k:self.model.tensor(k) for k in self.mapping}

    def edits(self, *specs):
        return resolve({"candidates": [{"id":"x", "edits":list(specs)}]}, self.model, self.model)["x"]

    def test_shard_boundary(self):
        for path in ("../a.safetensors", "b.safetensors", "/outside", "absent.safetensors"):
            self.mapping["a.w"] = path
            self.index.write_text(json.dumps({"weight_map": self.mapping}))
            with self.assertRaises(ValueError):
                Checkpoint(self.index)

    def test_composition_rollback_and_stored_orientation(self):
        edits = self.edits({"op":"scale","prefix":"a.","factor":2},
                           {"op":"zero","tensor":"a.w","head":{"axis":1,"count":3,"index":1}},
                           {"op":"replace","tensor":"b.w","from":"b.w"})
        before = {k:t.clone() for k,t in self.w.items()}
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with intervene(self.w, edits, self.model) as audit:
                self.assertEqual(audit[2]["changed"], 8)
                self.assertTrue(torch.equal(self.w["a.bias"], before["a.bias"]*2))
                self.assertTrue(torch.equal(self.w["a.w"][:, :2], before["a.w"][:, :2]*2))
                self.assertEqual(self.w["a.w"][:,2:4].count_nonzero().item(), 0)
                raise RuntimeError("abort")
        for name in self.w:
            self.assertTrue(torch.equal(before[name], self.w[name]))

    def test_subspace_and_low_rank(self):
        drop = self.edits({"op":"project_out","tensor":"b.w","axis":0,"basis":[[1,1,0,0],[1,0,0,0]]})
        with intervene(self.w, drop):
            torch.testing.assert_close(self.w["b.w"], torch.diag(torch.tensor([0.,0.,1.,1.])))
        update = self.edits({"op":"low_rank","tensor":"b.w","left":[[1],[2],[0],[0]],
                             "right":[[0,1,0,0]],"factor":0.5})
        with intervene(self.w, update):
            self.assertEqual(self.w["b.w"][0,1].item(), 0.5)
            self.assertEqual(self.w["b.w"][1,1].item(), 2.)
        self.assertTrue(torch.equal(self.w["b.w"], torch.eye(4)))

    def test_bad_selectors_directions_and_rank(self):
        for bad in [{"op":"project_out","axis":1,"basis":[[1,0,0,0],[2,0,0,0]]},
                    {"op":"zero","head":{"axis":0,"count":3,"index":0}},
                    {"op":"low_rank","left":[[1]],"right":[[1]],"factor":1},
                    {"op":"scale","factor":float("inf")}, {"op":"set","index":[0,4],"value":0},
                    {"op":"scale","factor":0,"unknown":True}]:
            with self.assertRaises(ValueError):
                self.edits(dict(bad,tensor="b.w"))

    def test_statistics(self):
        self.assertEqual(inference([1.]*8,1)["p"], 2/256)
        self.assertEqual(inference([0.]*12,2)["p"], 1.)
        self.assertEqual(inference([-1.,1.]*5,2)["p"], 1.)
        self.assertEqual(inference([1.],3)["p"], None)
        self.assertEqual(inference(list(range(25)), 3), inference(list(range(25)), 3))
        self.assertEqual(holm({"a":.01, "b":.011, "c":.04}), {"a":.03, "b":.03, "c":.04})
        plan = {"seeds":[0,1],"unit":"panel","metric":"loss","direction":"min","candidates":[{"id":"x"}]}
        records = [{"seed":i,"results":{"x":{"metrics":{"loss":1},"items":{str(i):1}},
                                       "base":{"metrics":{"loss":3},"items":{str(i):3}}}} for i in range(2)]
        self.assertEqual(summarize(plan, records)["contrasts"]["x"]["mean"], 2)
        records[1]["results"] = records[0]["results"]
        with self.assertRaisesRegex(ValueError, "reused"):
            summarize(plan, records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
