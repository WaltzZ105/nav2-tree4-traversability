"""Select only scheduled empty-instruction observations from the pinned, unmodified tree."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from training.tree4_labels import order, sha, verify_root, ROWS
from training.traversal import null_slots, N_EMPTY


def select(tree, schedule, dst):
    sources = verify_root(tree)
    slots = null_slots()
    selected, positions = np.unique(order(schedule)[slots], return_inverse=True)
    offsets = 0
    records = {}
    identities = []
    for src in sources:
        manifest = tree / "indexes" / Path(src["manifest"]).name
        index = tree / "indexes" / Path(src["offsets"]).name
        if sha(manifest) != src["sha256"] or sha(index) != src["offsets_sha256"]:
            raise ValueError("Index checksum failed")
        at = np.load(index, allow_pickle=False)
        assert len(at) == src["count"]
        with manifest.open("rb") as stream:
            for i in selected[(selected >= offsets) & (selected < offsets + len(at))]:
                stream.seek(int(at[i - offsets]))
                row = json.loads(stream.readline())
                key = row["geometry_id"], row["node_id"]
                shard = Path(row["archive"]).parent.name
                record = [shard, row["tick"], row["history_action_ids"], row["branches"]]
                assert records.setdefault(key, record) == record
                identities.append(key)
        offsets += len(at)
    assert offsets == ROWS and len(identities) == len(selected)
    ids = {key: n for n, key in enumerate(sorted(records))}
    routing = np.asarray([ids[k] for k in identities], dtype=np.int32)[positions]
    assert len(routing) == N_EMPTY
    groups = defaultdict(dict)
    for (gid, nid), (shard, tick, history, branches) in records.items():
        groups[shard][gid, nid] = (tick, history, branches)
    dst.mkdir(parents=True, exist_ok=False)
    np.save(dst / "routing.npy", routing)
    total = 0
    for shard, group in sorted(groups.items()):
        trees = json.loads((tree / "shards" / shard / "traces.json").read_bytes())
        traces = {t["i"]: t for t in trees}
        plan = []
        for (gid, nid), (tick, hist, branches) in sorted(group.items()):
            prefix, pose = traces[gid]["nodes"][nid]
            assert len(prefix) == tick and hist == ["SFLR".index(a) for a in prefix[-16:]]
            plan.append([ids[gid, nid], pose, [b["actions"] for b in branches], gid, nid])
        (dst / (shard + ".json")).write_text(json.dumps(plan, separators=(",", ":")))
        total += len(plan)
    assert total == len(ids)
    print("selected", total, "nodes", len(groups), "shards",  len(selected), "unique rows", len(routing), "empty draws")
    (dst / "READY").write_text(str(total))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree", type=Path)
    p.add_argument("schedule", type=Path)
    p.add_argument("dst", type=Path)
    a = p.parse_args()
    select(a.tree, a.schedule, a.dst)
