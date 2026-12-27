"""Keep each cached decision as one record. Pack only inside a fixed microbatch."""

import torch
import numpy as np
from training.traversal import Lookup, is_empty, data_path
from training.tree4_labels import LabelReader, channel, order, ROWS


class Scheduled:
    def __init__(self, source, schedule):
        if len(source) != ROWS:
            raise ValueError("Cached row count differs from r2. Do not drop long or broken rows.")
        self.source = source
        self.indices = order(schedule)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if index < 0:
            index += len(self.indices)
        if not 0 <= index < len(self.indices):
            raise IndexError(index)
        idx = int(self.indices[index])
        item = dict(self.source.encoded(idx, True) if is_empty(index) else self.source[max(idx, 0)])
        item['_slot'] = int(index)
        if item.get("channel") != channel(max(idx, 0)):
            raise ValueError(f"Dataset shuffled or substituted the encoded sample at {idx}")
        item["channel"] = channel(idx)
        return item


class TargetCollator:
    def __init__(self, pack, root):
        self.pack = pack
        self.labels = LabelReader(root)
        self.traversal = Lookup(data_path())

    def target(self, slot, src):
        empty = is_empty(slot)
        blank = np.zeros(512, dtype=bool)
        if empty:
            if src < 0:
                raise ValueError("Padding cannot be an empty prompt")
            y, valid = self.traversal(slot)
            row = dict(heat=y, mask=blank, trav_mask=valid, real=np.array(True),
                       action=np.zeros((512, 4, 4), dtype=np.float32))
        else:
            row = dict(self.labels(src), trav_mask=blank)
        row.update(null=np.array(empty), slot=np.array(slot, np.int64), src=np.array(src, np.int64))
        return row

    def __call__(self, rows):
        rows = [dict(r) for r in rows]
        keys = [r["channel"] for r in rows]
        slots = [r.pop('_slot') for r in rows]
        batch = self.pack(rows)
        if keys != batch.pop("channel", None) or len(keys) != len(batch["seq_lens"]):
            raise ValueError("ms-swift changed the correspondence of labels and hidden states")
        ids = [int(k.rsplit(":", 1)[-1]) for k in keys]
        if keys != [channel(i) for i in ids] or min(ids) < -1:
            raise ValueError("Bad Tree4 lookup key")
        targets = [self.target(slot, i) for slot, i in zip(slots, ids)]
        batch["nav2_targets"] = {
            k: torch.stack([torch.from_numpy(t[k]) for t in targets]) for k in targets[0]
        }
        # ms-swift rolls LM labels as part of prepare_batch. They are never fed to the model.
        batch["labels"] = torch.full_like(batch["input_ids"], -100)
        return batch


def verify_update(schedule, step, records):
    from training.traversal import dropped
    start = 320 * step
    expected = torch.tensor([[start + i, int(schedule[start + i]), int(i in dropped(step))]
                             for i in range(320)], dtype=torch.long)
    if records.shape != expected.shape or not torch.equal(records[records[:, 0].argsort()], expected):
        raise ValueError(f"Wrong slots, source rows or null prompts at update {step + 1}")
