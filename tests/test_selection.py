import json
import tempfile
import unittest
from pathlib import Path

from selection import collect, CANDIDATES
from evaluate import PANEL_SHA, score
from training.tree4_labels import CODES, IDS, sha


class TestSelection(unittest.TestCase):
    def test_best_and_digest(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            self.assertEqual(len(CANDIDATES), 23)
            for step, n, spl in [(400, 49, .5), (800, 50, .2), (1200, 50, .3), (1600, 50, .3)]:
                d = root / f"checkpoint-{step}"
                ev = d / "eval-128-lambda1-example"
                ev.mkdir(parents=True)
                ck = d / "nav2.pt"
                ck.write_text(str(step))
                metrics = dict(update=step, checkpoint_sha256=sha(ck), hfov=90, episodes=128,
                               primitive_action_budget=300, successes=n, sr=n/128, spl=spl,
                               panel_source_sha256=PANEL_SHA, gate_lambda=1, trace_verified=True)
                (ev / "summary.json").write_text(json.dumps(metrics))
            r = collect(root, 1)
            self.assertEqual(r["best"]["step"], 1200)
            self.assertFalse(r["complete"])
            self.assertIsNone(collect(root, 0)["best"])
            (root / "checkpoint-1200/nav2.pt").write_text("modified")
            self.assertEqual(collect(root, 1)["best"]["step"], 1600)

    def test_stuck_override_is_full_only(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            roll = root / "rollouts_0"
            roll.mkdir()
            info = dict(scene="scene", episode_id="1")
            trace = []
            for i in range(7):
                actions = [1] * 4 if i < 6 else [1, 1, 0]
                trace.append(dict(**info, tick=i, query=0, peak=int(IDS[0]), class_id=CODES.index("FFFF"),
                                  chosen="FFFF", chunk=[1] * 4, executed=actions, stop_score=.01,
                                  distances_before_action=[2.] * len(actions), num_images=min(i*4 or 1, 8)+1))
            r = dict(**info, steps=27, max_chunk=4, max_move=4, model_calls=7, stopped=True,
                     truncated=False, success=True, oracle_success=True, first_entry=0,
                     distance_to_goal=2., spl=.6, collisions=26, blocked_forward_steps=26,
                     forced_stop=True, override=True)
            (roll / "decisions.jsonl").write_text("\n".join(map(json.dumps, trace)))
            (roll / "results.jsonl").write_text(json.dumps(r))
            panel = [["scene", "1"]]
            self.assertEqual(score(root, panel, 400, full=True)["success_with_override"], 1)
            with self.assertRaises(AssertionError):
                score(root, panel, 400)
