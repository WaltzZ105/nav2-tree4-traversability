"""Publish only ternary outcome patterns and scheduled pattern indices."""
import argparse
import json
from pathlib import Path

import numpy as np
from training.traversal import (WORDS, VERSION, N_EMPTY, SEED, GRID_SHA, ORDER_SHA,
                                decode_patterns, delta, sha, geometry)


def describe(a):
    return dict(mean=float(a.mean()), p0_p05_p50_p95_p100=np.percentile(a, [0, 5, 50, 95, 100]).tolist())


def run(plan, results, dst):
    n = int((plan / "READY").read_text())
    assert n == int((results / "READY").read_text())
    route = np.load(plan / "routing.npy", allow_pickle=False)
    assert len(route) == N_EMPTY and np.array_equal(np.unique(route), np.arange(n))
    status = np.full((n, 40), 255, np.uint8)
    experts = []
    for shard in sorted(plan.glob("*.json")):
        nodes = json.loads(shard.read_bytes())
        raw = np.load(results / (shard.stem + ".npy"), allow_pickle=False)
        assert raw.shape == (len(nodes), 40) and raw.dtype == np.uint8 and raw.max() <= 5
        for (i, _, actions, _, _), flags in zip(nodes, raw):
            assert 0 <= i < n and status[i, 0] == 255
            status[i] = flags
            for word in actions:
                if "F" in word:
                    experts.append((i, WORDS.index(word.rstrip("SLR"))))
    assert status.max() <= 5
    i, w = np.array(experts).T
    states = np.array([1, 0, 0, 2, 2, 2], np.uint8)[status]
    patterns, inv = np.unique(states, axis=0, return_inverse=True)
    idx = inv.reshape(-1)[route].astype(np.int32)
    y, m = decode_patterns(patterns)
    owners, amplitude, _ = geometry()
    peaks = (owners * amplitude).argmax(axis=1)
    assert np.allclose(amplitude[peaks], 1)
    pi, pw = inv.reshape(-1)[i], peaks[w]
    stats = dict(nodes=n, empty_draws=len(route), patterns=len(patterns),
                 node_path_counts=np.bincount(status.ravel(), minlength=6).tolist(),
                 nodes_with_unknown=int((status >= 3).any(axis=1).sum()),
                 expert_path_counts=np.bincount(status[i, w], minlength=6).tolist(),
                 expert_peak_unknown=int((~m[pi, pw]).sum()),
                 expert_peak_blocked=int((m[pi, pw] & (y[pi, pw] == 0)).sum()),
                 draws_no_supervision=int((~m.any(1))[idx].sum()),
                 draws_no_positive=int((~(y > 0).any(1))[idx].sum()),
                 draws_valid_cells=describe(m.sum(1)[idx]),
                 draws_strong_cells=describe((y > .3).sum(1)[idx]),
                 draws_label_sum=describe(y.sum(1, dtype=np.float64)[idx]))
    print(json.dumps(stats))
    dst.mkdir(exist_ok=True)
    f = dst / "passability-v1.npz"
    np.savez_compressed(f, pattern_index=idx, states=patterns, schema=VERSION, grid=GRID_SHA,
                        order=ORDER_SHA, seed=SEED, words=np.asarray(WORDS))
    stats["sha256"] = sha(f)
    a, b = delta(f, stats["sha256"])
    assert np.array_equal(b[a], states[route])
    print(stats["sha256"], f.stat().st_size)
    (dst / "audit.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("plan", "results", "dst"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.plan, a.results, a.dst)
