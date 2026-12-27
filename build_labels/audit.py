"""Cross-check the original NPZ peaks against the independently replayed grid."""
import argparse
import io
import json
from collections import Counter
from pathlib import Path
import numpy as np
from training.tree4_labels import order, read_ref, LabelReader, IDS
from training.traversal import Lookup, null_slots
from build_labels.pack import describe


def audit(tree, schedule, plan, delta):
    labels = Lookup(delta)
    reader = LabelReader(tree)
    sequence = order(schedule)[null_slots()]
    route = np.load(plan / "routing.npy", allow_pickle=False)
    _, representatives, inverse = np.unique(route, return_index=True, return_inverse=True)
    if not np.array_equal(labels.index, labels.index[representatives][inverse.reshape(-1)]):
        raise ValueError("Draws sharing a node have inconsistent targets")
    zeros = Counter()
    for j in np.flatnonzero(~(labels.y > 0).any(1)[labels.index]):
        actions = [b["actions"] for b in reader.row(int(sequence[j]))["branches"]]
        zeros["moves" if any("F" in w for w in actions) else
              "has_stop" if any("S" in w for w in actions) else "turns"] += 1
    counts = Counter()
    density, mass = [], []
    for j in sorted(representatives, key=lambda k: sequence[k]):
        r = reader.row(int(sequence[j]))
        ref = r["labels_ref"]
        assert ref["member"] == "g%05d/n%04d.npz" % (r["geometry_id"], r["node_id"])
        with np.load(io.BytesIO(read_ref(reader.handle(tree / r["archive"]), ref)),
                     allow_pickle=False) as z:
            h = z["heatmap_target"].reshape(-1)[IDS].astype("f")
        k = labels.index[j]
        peak = (h == 1) & (IDS >= 37)
        counts["peaks"] += int(peak.sum())
        counts["blocked"] += int(((labels.y[k] == 0) & labels.mask[k] & peak).sum())
        counts["masked"] += int((~labels.mask[k] & peak).sum())
        density.append(int((h > .3).sum()))
        mass.append(float(h.sum()))
    print(json.dumps(dict(nodes=len(representatives), actual_nav_peaks=counts,
                          all_negative_draws=zeros, nav_gt03=describe(np.asarray(density)),
                          nav_sum=describe(np.asarray(mass))), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("tree", "schedule", "plan", "delta"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    audit(a.tree, a.schedule, a.plan, a.delta)
