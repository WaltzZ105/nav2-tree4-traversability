"""Inference from exported NAV2 adapters using the ms-swift Qwen3.5 visual template."""

import argparse
import socket
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch
from torch import nn

from rgb_transport import respond
from training.memory import null_messages
from training.traversal import DIGEST, VERSION
from settings import SCHEMA, model_id
from visual_tokens import pool, levels, grid_for
from training.tree4_head import Head, joint
from training.tree4_labels import POLICY, IDS, GRID_SHA, CODES


class WithLoRA(nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        if a.shape != (8, base.in_features) or b.shape != (base.out_features, 8):
            raise ValueError("Exported LoRA shape mismatch")
        self.base = base
        self.register_buffer("a", a.float())
        self.register_buffer("b", b.float())

    def forward(self, x):
        y = self.base(x)
        return y + (nn.functional.linear(nn.functional.linear(x.float(), self.a), self.b) * 2).to(y.dtype)


def decode(hm, ac, q=None):
    if q is None:
        q = int(hm[0].argmax())
    lp = joint(ac[0, q])
    if not (torch.isfinite(hm).all() and torch.isfinite(lp).all()):
        raise FloatingPointError("Invalid model prediction")
    j = int(lp.argmax())
    w = CODES[j]
    return dict(
        chosen=w,
        class_id=j,
        chunk=["SFLR".index(c) for c in w],
        query=q,
        peak=int(IDS[q]),
        peak_score=float(hm[0, q].sigmoid()),
        stop_score=float(lp.softmax(-1)[-1]),
    )


def decide(hm, ac, get_traversal, lam=1):
    """Re-rank moving chunks only. The callback runs at most once per decision."""
    if lam not in (0, 1) or hm.shape != (1, 512) or ac.shape != (1, 512, 4, 4):
        raise ValueError("Use one Q512 decision and lambda 0 or 1")
    base = decode(hm, ac)
    q0 = base["query"]
    original = base["chosen"]
    mobile = IDS[q0] >= 37 and "F" in original and "S" not in original
    trace = dict(original_query=q0, original_word=original, original_nav=base["peak_score"],
                 mobile=bool(mobile), gated=False, changed=False, gate_lambda=lam)
    if not lam or not mobile:
        return dict(**base, **trace)
    ht = get_traversal()
    if ht.shape != hm.shape or not torch.isfinite(ht).all() or not torch.isfinite(ac).all():
        raise FloatingPointError("Bad traversal or action logits")
    valid_codes = torch.tensor(["F" in w and "S" not in w for w in CODES], device=hm.device)
    valid = torch.as_tensor(IDS >= 37, device=hm.device) & valid_codes[joint(ac[0]).argmax(-1)]
    score = nn.functional.logsigmoid(hm[0].float()) + lam * nn.functional.logsigmoid(ht[0].float())
    score.masked_fill_(~valid, float("-inf"))
    q = q0 if score[q0] == score.max() else int(score.argmax())
    trace.update(gated=True, changed=q != q0, original_trav=float(ht[0, q0].float().sigmoid()),
                 chosen_trav=float(ht[0, q].float().sigmoid()), log_score=float(score[q]))
    return dict(**decode(hm, ac, q), **trace)


def compress_online(inputs, z):
    # Megatron's template allocates fewer placeholders at encode time. Here we
    # instead remove the surplus placeholders before native HF mRoPE indexing.
    plan = levels("recent4", len(z) - 1)
    ids = inputs["input_ids"]
    image_ids = (ids[0] == 248056).nonzero().view(len(z), 300)
    keep = torch.ones_like(ids[0], dtype=torch.bool)
    parts = []
    for i, k in enumerate(plan):
        keep[image_ids[i, k:]] = False
        parts.append(pool(z[i : i + 1], k)[0])
    inputs = {k: v[:, keep] if v.shape == ids.shape else v for k, v in inputs.items()}
    inputs["image_grid_thw"] = grid_for(plan).to(ids.device)
    return inputs, torch.cat(parts + [z[-1]])


def load(path, model_path, device, lam=1):
    from transformers import AutoModel
    from swift.model import get_model_processor
    from swift.template.register import TEMPLATE_MAPPING
    from swift.template.templates.qwen import Qwen3_5Template

    class Template(Qwen3_5Template):
        def _get_position_ids(self, inputs):
            return {}  # HF AutoModel computes native multimodal position IDs.

    ck = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    if ck["signature"].get("traversal") != VERSION or ck["signature"].get("delta_sha") != DIGEST:
        raise ValueError("Wrong training supervision. Use a traversability checkpoint.")
    if ck["signature"]["schema"] != SCHEMA or ck["signature"]["model"] != model_id(model_path):
        raise ValueError("Mismatched cache schema or base model")
    if (
        ck["policy"] != POLICY
        or ck["mapping"] != GRID_SHA
        or tuple(ck["codes"]) != CODES
        or ck["history_actions"]
        or ck["max_history_images"] != 8
        or ck["action_head"] != "4x4"
        or len(set(ck["targets"])) != 40
        or (ck["lora_rank"], ck["lora_alpha"]) != (8, 16)
    ):
        raise ValueError("Use a Tree4 SimpleVLN checkpoint")
    backbone = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True)
    for name in ck["targets"]:
        parent, attr = name.rsplit(".", 1)
        setattr(
            backbone.get_submodule(parent),
            attr,
            WithLoRA(
                backbone.get_submodule(name),
                ck["adapter"][name + ".lora_A"],
                ck["adapter"][name + ".lora_B"],
            ),
        )
    backbone.to(device).eval()
    projection = nn.Linear(2560, 2560, bias=False)
    projection.load_state_dict(ck["input_projection"])
    head = Head()
    head.load_state_dict(ck["head"])
    head.to(device).eval()
    projection.to(device).eval()
    _, processor = get_model_processor(str(model_path), load_model=False, use_hf=True, model_type="qwen3_5")
    template = Template(
        processor,
        TEMPLATE_MAPPING["qwen3_5"],
        max_length=40960,
        max_pixels=1003520,
        padding_free=False,
        enable_thinking=False,
    )
    template.set_mode("transformers")

    @torch.inference_mode()
    def forward(example, z=None):
        batch = template.data_collator([template.encode(example)])
        allowed = {"input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw"}
        inputs = {k: v.to(device) for k, v in batch.items() if k in allowed}
        visual = backbone.visual
        grid = inputs["image_grid_thw"]
        if grid.tolist() != [[1, 30, 40]] * len(example["images"]):
            raise ValueError("Evaluation resized an RGB observation")
        if z is None:
            z = visual(inputs["pixel_values"].to(visual.dtype), grid_thw=grid).pooler_output
        inputs, features = compress_online(inputs, z.reshape(len(grid), 300, 2560))
        with patch.object(visual, "forward", lambda *a, **kw: SimpleNamespace(pooler_output=features)):
            mem = backbone(**inputs, use_cache=False).last_hidden_state
        h, a = head(projection(mem.float()), inputs.get("attention_mask"))
        return h, a, z

    @torch.inference_mode()
    def predict(example):
        null_example = dict(images=list(example["images"]), messages=null_messages(len(example["images"])))
        hc, ac, z = forward(example)
        return decide(hc, ac, lambda: forward(null_example, z)[0], lam)

    return predict


if __name__ == "__main__":
    from job import name_job
    name_job()
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "checkpoint", "socket"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lam", type=int, choices=(0, 1), default=1)
    args = p.parse_args()
    predict = load(args.checkpoint, args.model, args.device, args.lam)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(args.socket))
        try:
            server.listen(1)
            conn, _ = server.accept()
            with conn, conn.makefile("rwb") as stream:
                respond(stream, predict)
        finally:
            args.socket.unlink(missing_ok=True)
