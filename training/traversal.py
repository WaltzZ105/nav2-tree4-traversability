"""Index and geometry shared by the offline builder, data audit and train workers."""
import hashlib
import itertools
import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

from training.tree4_labels import GRID_SHA, IDS, ORDER_SHA, ROWS, sha

VERSION = "tree4-q512-passability-40-v1"
BATCH = 320
STEPS = 9039
SEED = 20261225
N_EMPTY = 289231
WORDS = tuple("".join(w) + "F" for n in range(4) for w in itertools.product("FLR", repeat=n))
BLOCKED, CLEAR, UNKNOWN = 0, 1, 2


@lru_cache(maxsize=128)
def dropped(step):
    if not 0 <= step < STEPS:
        raise IndexError(step)
    size = min(BATCH, ROWS - BATCH * step)
    return frozenset(random.Random(SEED + step).sample(range(size), round(size / 10)))


def is_empty(slot):
    step, i = divmod(int(slot), BATCH)
    return i in dropped(step)


@lru_cache(maxsize=1)
def null_slots():
    a = np.fromiter((j * BATCH + k for j in range(STEPS) for k in sorted(dropped(j))), dtype=np.int32)
    if a.size != N_EMPTY or a[-1] >= ROWS:
        raise ValueError("Wrong instruction schedule")
    expected = "a44bd1b0d47ed0ef2beefdc4d3c8f2537eff2be3ab67a131370e352be9661f2c"
    if hashlib.sha256(a.astype("<i4").tobytes()).hexdigest() != expected:
        raise ValueError("Instruction dropout positions differ from released dataset")
    a.setflags(write=False)
    return a


def endpoint(word):
    x = y = yaw = 0
    for c in word:
        if c == "F":
            x += .25 * math.sin(math.radians(yaw))
            y += .25 * math.cos(math.radians(yaw))
        else:
            yaw += 15 if c == "R" else -15
    return x, y


@lru_cache(maxsize=1)
def geometry():
    """Compute owners BEFORE removing blocked paths. A tie needs just one clear path."""
    grid = np.arange(31 * 37)
    radius, bearing = grid // 37 * .05, (grid % 37 - 18) * 5
    points = [endpoint(w) for w in WORDS]
    logk = []
    for x, y in points:
        g = -.5 * (((radius - math.hypot(x, y)) / .1)**2 +
                   ((bearing - math.degrees(math.atan2(x, y))) / 5)**2)
        logk.append(g - g.max())
    logk = np.stack(logk)
    peak = logk.max(axis=0)
    if not set(np.flatnonzero(peak > math.log(.30))).issubset(IDS):
        raise ValueError("Q512 misses a high-mass ideal cell")
    owners = (peak - logk <= 1e-6)[:, IDS]
    return owners, np.exp(peak[IDS]).astype(np.float32), radius[IDS] > 0


def decode_patterns(states):
    """Return (T, M) with shape [unique patterns, 512]. Values on masked cells are zero."""
    if states.dtype != np.uint8 or states.ndim != 2 or states.shape[1] != 40 or np.any(states > UNKNOWN):
        raise ValueError("Invalid ternary outcome table")
    owners, amplitude, move = geometry()
    # At most 40 bits contribute to each sum. uint8 cannot overflow.
    owners = owners.astype(np.uint8)
    valid = ((states == CLEAR).astype(np.uint8) @ owners) > 0
    unknown = ((states == UNKNOWN).astype(np.uint8) @ owners) > 0
    mask = (valid | ~unknown) & move
    return (valid & mask) * amplitude, mask


def delta(path, digest):
    path = Path(path)
    if sha(path) != digest:
        raise ValueError("Unexpected or incomplete traversability dataset")
    with np.load(path, allow_pickle=False) as d:
        for key, val in (("schema", VERSION), ("grid", GRID_SHA), ("order", ORDER_SHA),
                         ("seed", SEED), ("words", list(WORDS))):
            if d[key].tolist() != val:
                raise ValueError("Delta mismatch: " + key)
        ids, states = d["pattern_index"], d["states"]
    if ids.shape != (N_EMPTY,) or ids.dtype != np.int32 or ids.min() < 0 or ids.max() >= len(states):
        raise ValueError("Invalid index into traversability table")
    return ids, states

FILE = "passability-v1.npz"
DATASET = "WaltzZ105/nav2-tree4-r2-traversability-20261227"
REVISION = "78f18262fb61ca8d91ad0f4bae6d1acf47de4973"
DIGEST = "3b11f358d3f7d66c1d869d87c4ebb1323b7115a4321f6ddf7279ce3205fcd3b8"


def data_path():
    import os
    return Path(os.getenv("NAV2_TRAVERSAL", Path(os.getenv("NAV2_DATA", "data")) / FILE)).resolve()


class Lookup:
    def __init__(self, path):
        self.index, states = delta(path, DIGEST)
        self.y, self.mask = decode_patterns(states)
        self.slots = null_slots()
        if not self.mask.any(1).all():
            raise ValueError("This version has no all-unknown row")

    def __call__(self, slot):
        i = self.slots.searchsorted(slot)
        if i == len(self.slots) or int(self.slots[i]) != slot:
            raise KeyError("Not a scheduled empty prompt")
        k = self.index[i]
        return self.y[k], self.mask[k]
