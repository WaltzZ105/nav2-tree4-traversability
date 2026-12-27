"""Label the selected nodes with Habitat-Sim 0.2.4 using CPU, without rendering."""
import argparse
import ctypes
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import habitat_sim as hs
from training.traversal import WORDS, endpoint

ACT = {"F": "move_forward", "L": "turn_left", "R": "turn_right"}
END = {s: endpoint(s) for s in WORDS}
# Raw codes (private audit): clear, collision, short step, turn slip, endpoint drift, FOV.
CLEAR, HIT, SHORT, SLIP, DRIFT, OUTSIDE = range(6)


def setup(mesh, out):
    global sim, ag, navroot, target, current
    ctypes.CDLL(None).prctl(15, b"robotwin", 0, 0, 0)
    navroot, target, current = mesh, out, None
    conf = hs.SimulatorConfiguration()
    conf.scene_id = "NONE"
    conf.create_renderer = False
    conf.enable_physics = False
    ac = hs.agent.AgentConfiguration()
    ac.sensor_specifications = []
    for a, name in ACT.items():
        ac.action_space[name].actuation.amount = .25 if a == 'F' else 15.
    sim = hs.Simulator(hs.Configuration(conf, [ac]))
    ag = sim.get_agent(0)
    ag.controls.move_filter_fn = sim.step_filter


def load_scene(scene):
    global current
    if scene != current:
        path = navroot / scene / (scene + ".navmesh")
        if not path.exists() or not sim.pathfinder.load_nav_mesh(str(path)):
            raise RuntimeError("Missing training mesh: " + scene)
        current = scene


def probe(pose, reuse=True):
    p, q = pose
    if not np.isfinite(p+q).all() or abs(np.linalg.norm(q) - 1) > 1e-4:
        raise ValueError("Invalid start")
    origin = hs.AgentState()
    origin.position = np.asarray(p, dtype=np.float32)
    origin.rotation = hs.utils.common.quat_from_coeffs(q)
    angle = 2 * math.atan2(q[1], q[3])
    cs, sn = math.cos(angle), math.sin(angle)
    cache = {"": (origin, CLEAR)}
    def walk(s):
        if s in cache:
            return cache[s]
        prev, code = walk(s[:-1])
        if code:
            return None, code
        ag.set_state(prev, reset_sensors=False)
        hit = ag.act(ACT[s[-1]])
        state = ag.get_state()
        old, cur = prev.position, state.position
        if hit:
            code = HIT
        elif s[-1] == 'F' and math.dist(old, cur) < .01:
            code = SHORT
        elif s[-1] != 'F' and math.hypot(float(cur[0]-old[0]), float(cur[2]-old[2])) > .01:
            code = SLIP
        if reuse:
            cache[s] = state, code
        return state, code

    result = []
    for word in WORDS:
        state, code = walk(word)
        if code == CLEAR:
            dx, dz = float(state.position[0])-p[0], float(state.position[2])-p[2]
            x, y = cs*dx-sn*dz, -sn*dx-cs*dz
            if not math.isfinite(x+y) or math.dist((x, y), END[word]) > .01:
                code = DRIFT
            elif abs(math.degrees(math.atan2(x, y))) > 45.01:
                code = OUTSIDE
        result.append(code)
    return np.asarray(result, dtype=np.uint8)


def shard(path):
    out = target / (path.stem + ".npy")
    items = json.loads(path.read_bytes())
    scene, = {by_geo[int(row[-2])] for row in items}
    if not path.stem.startswith("fix") and scene != path.stem[:11]:
        raise ValueError("Scene / shard mismatch")
    load_scene(scene)
    if out.exists():
        got = np.load(out, allow_pickle=False)
        assert got.shape == (len(items), 40) and got.max() <= OUTSIDE
        return len(items), 0, 0
    rows = []
    retries = 0
    for j, (_, pose, _, _, _) in enumerate(items):
        flags = probe(pose)
        if j == 0 or np.any(flags >= SLIP):
            alt = probe(pose, False)
            if not np.array_equal(alt, flags):
                raise ValueError(("unstable replay", path.stem, j))
            retries += 1
        rows.append(flags)
    tmp = out.with_suffix(".pending")
    with tmp.open("wb") as f:
        np.save(f, np.stack(rows), allow_pickle=False)
    tmp.replace(out)
    return len(items), retries, int(np.sum(np.stack(rows) == CLEAR))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("meshes", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    expected = int((args.plan / "READY").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = sorted(args.plan.glob("*.json"))
    by_geo = {int(g): sc for sc, gs in json.loads(args.scenes.read_bytes()).items() for g in gs}
    t = time.monotonic()
    n = verified = 0
    with mp.get_context("fork").Pool(args.workers, setup, (args.meshes, args.out)) as pool:
        for j, (count, repeat, clear) in enumerate(pool.imap_unordered(shard, jobs), 1):
            n += count
            verified += repeat
            if j <= 3 or j % 20 == 0 or j == len(jobs):
                print("shards", j, len(jobs), "nodes", n, expected, "repeat", verified,
                      "seconds", round(time.monotonic() - t, 1), flush=True)
    if n != expected:
        raise ValueError((n, expected))
    (args.out / "READY").write_text(str(n))
