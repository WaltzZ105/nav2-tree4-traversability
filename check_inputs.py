"""CPU check against real r2 labels and the installed SimpleVLN and Qwen templates."""

import os
from training.traversal import Lookup, data_path, dropped, is_empty
from training.memory import null_messages
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from index_data import check_upstream, expected, index_meta
from settings import RGB, MODEL, ORDER, TREE, INDEX
from training.tree4_labels import order, LabelReader, channel
from training.tree4_batch import Scheduled, TargetCollator, verify_update
from visual_tokens import CachedRows
from eval_server import compress_online


class Zeros:
    """Only used to compare prompt encodings. No weights and no cache required."""

    def read(self, fid, k):
        return torch.zeros(k, 2560, dtype=torch.bfloat16)


def check():
    Lookup(data_path())
    from swift.model import get_model_processor
    from swift.template.register import TEMPLATE_MAPPING
    from swift.template.templates.qwen import Qwen3_5Template

    check_upstream(Path(os.environ["SIMPLEVLN_ROOT"]))
    index_meta()
    data = LabelReader(TREE)
    ids = np.load(INDEX / "ids.npy", mmap_mode="r")
    names = np.load(INDEX / "names.npy", mmap_mode="r")
    seq = order(ORDER)
    probes = {}
    for i in np.unique(np.r_[0, seq[:960], seq[-320:]]):
        if i < 0:
            continue
        i = int(i)
        row = expected(data, i)
        paths = [str(RGB / "rgb" / names[t].decode()) for t in ids[i] if t >= 0]
        if row["images"] != paths:
            raise ValueError(f"Image mismatch at {i}")
        probes[len(paths)] = i
    assert set(probes) == {2, 5, 9}
    tail = [data(int(i)) for i in seq[-320:]]
    assert sum(int(y["real"]) for y in tail) == 152
    assert all(y["real"] or not y["mask"].any() for y in tail)
    print("PASS: historical prefixes, current images, 152 real + 168 masked", flush=True)

    _, processor = get_model_processor(str(MODEL), load_model=False, use_hf=True, model_type="qwen3_5")

    class Template(Qwen3_5Template):
        def _get_position_ids(self, inputs):
            return {}

    template = Template(
        processor,
        TEMPLATE_MAPPING["qwen3_5"],
        max_length=40960,
        max_pixels=1003520,
        padding_free=False,
        enable_thinking=False,
    )
    rows = CachedRows(template, Zeros())
    scheduled = Scheduled(rows, ORDER)
    for n, i in sorted(probes.items()):
        row = expected(data, i)
        images = []
        for f in row["images"]:
            with Image.open(f) as im:
                images.append(im.convert("RGB"))
        template.set_mode("train")
        template.use_megatron = True
        train = rows[i]
        template.set_mode("transformers")
        template.use_megatron = False
        batch = template.data_collator([template.encode(dict(images=images, messages=row["messages"]))])
        online, _ = compress_online(
            {k: v for k, v in batch.items() if torch.is_tensor(v)}, torch.zeros(n, 300, 2560)
        )
        assert online["input_ids"][0].tolist() == train["input_ids"], (
            online["input_ids"][0].tolist()[-22:],
            train["input_ids"][-22:],
        )
        assert torch.equal(train["image_grid_thw"], online["image_grid_thw"])
        current = train["pixel_values"][-3600:].view(1200, 1536)
        assert torch.equal(current, batch["pixel_values"][-1200:].to(torch.bfloat16))
        if "mm_token_type_ids" in online:
            assert torch.equal(online["mm_token_type_ids"][0] == 1, online["input_ids"][0] == 248056)
        print("PASS: prompt and grids", n, "images", len(train["input_ids"]), "tokens", flush=True)
        template.set_mode("train")
        template.use_megatron = True
        masked = rows.encoded(i, True)
        assert masked["input_ids"] != train["input_ids"]
        assert torch.equal(masked["pixel_values"], train["pixel_values"])
        template.set_mode("transformers")
        template.use_megatron = False
        blank = template.data_collator([template.encode(dict(images=images, messages=null_messages(n)))])
        expected_blank, _ = compress_online(
            {k: v for k, v in blank.items() if torch.is_tensor(v)}, torch.zeros(n, 300, 2560))
        assert expected_blank["input_ids"][0].tolist() == masked["input_ids"]
    template.set_mode("train")
    template.use_megatron = True
    collate = TargetCollator(template.data_collator, TREE)
    for step, want in [(0, [288, 32]), (9038, [137, 15])]:
        start = step * 320
        counts = [0, 0]
        audit = []
        for slot in range(start, start + 320):
            src = int(seq[slot])
            target = collate.target(slot, src)
            empty = bool(target["null"])
            assert bool(target["real"]) == (src >= 0)
            assert empty == is_empty(slot)
            assert target["mask"].any() == (src >= 0 and not empty)
            assert target["trav_mask"].any() == empty
            if src >= 0:
                counts[int(empty)] += 1
            audit.append([slot, src, int(empty)])
        verify_update(seq, step, torch.tensor(audit))
        assert counts == want
        slot = start + min(dropped(step))
        assert scheduled[slot]["input_ids"] == rows.encoded(int(seq[slot]), True)["input_ids"]
        print("PASS: update", step + 1, counts, "padding", 320 - sum(counts))
    # Exercise the channel/order contract using real Qwen-encoded samples.
    # The Megatron collator is covered by the separate GPU smoke run.
    def pack(items):
        return dict(channel=[r["channel"] for r in items], seq_lens=[len(r["input_ids"]) for r in items],
                    input_ids=torch.tensor([sum([r["input_ids"] for r in items], [])]))
    collate.pack = pack
    tail_start = 9038 * 320
    slots = [min(dropped(0)), next(i for i in range(320) if i not in dropped(0)),
             tail_start + min(dropped(9038)), tail_start + 152]
    targets = collate([scheduled[i] for i in slots])["nav2_targets"]
    assert targets["slot"].tolist() == slots
    assert targets["src"].tolist() == seq[slots].tolist()
    assert targets["mask"].any(1).tolist() == [False, True, False, False]
    assert targets["trav_mask"].any(1).tolist() == [True, False, True, False]
    print("PASS: mixed supervision and padding")
    assert scheduled[-1]["channel"] == channel(-1)
    assert scheduled[0]["channel"] == channel(int(seq[0]))


if __name__ == "__main__":
    from job import name_job
    name_job()
    check()
