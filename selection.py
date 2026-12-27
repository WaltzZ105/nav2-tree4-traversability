"""Select best 128-route checkpoint. No training, no extra GPU workers."""
import argparse
import json
from pathlib import Path
from evaluate import PANEL_SHA
from settings import atomic_json
from training.tree4_labels import sha

CANDIDATES = [*range(400, 9039, 400), 9039]


def collect(root, lam):
    scores = []
    missing = []
    for step in CANDIDATES:
        ck = root / f"checkpoint-{step}" / "nav2.pt"
        found = False
        if ck.is_file():
            for path in sorted(ck.parent.glob(f"eval-128-lambda{lam}-*/summary.json"),
                               key=lambda p: p.stat().st_mtime_ns):
                r = json.loads(path.read_bytes())
                if (r["trace_verified"] and r["episodes"] == 128 and r["update"] == step
                        and r["panel_source_sha256"] == PANEL_SHA and r["gate_lambda"] == lam
                        and r["primitive_action_budget"] == 300 and r["hfov"] == 90
                        and r["checkpoint_sha256"] == sha(ck)):
                    scores.append(dict(step=step, successes=r["successes"], sr=r["sr"], spl=r["spl"],
                                       sha256=r["checkpoint_sha256"], metrics=str(path.relative_to(root)),
                                       checkpoint=str(ck.relative_to(root))))
                    found = True
                    break
        if not found:
            missing.append(step)
    best = max(scores, key=lambda r: (r["successes"], r["spl"], -r["step"]), default=None)
    return dict(gate_lambda=lam, missing=missing, complete=not missing, best=best, candidates=scores)


if __name__ == "__main__":
    from job import name_job
    name_job()
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--lam", type=int, choices=[0, 1], default=1)
    a = ap.parse_args()
    r = collect(a.run, a.lam)
    atomic_json(a.run / f"selection-lambda{a.lam}.json", r)
    print(json.dumps(dict(best=r["best"], complete=r["complete"], missing=r["missing"])))
