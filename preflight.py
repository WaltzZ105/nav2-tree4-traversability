"""Validate all training prerequisites once, before starting four workers."""

import json
import os
from training.traversal import Lookup, data_path
from pathlib import Path
from settings import SMOKE, CACHE, WORK, model_id
from index_data import index_meta
from feature_store import identity, validate


def main():
    Lookup(data_path())
    if not __debug__:
        raise RuntimeError("Python optimization disables required input assertions")
    if SMOKE and sum(index_meta()["lengths"]) * 5120 > 1_400_000_000:
        raise ValueError("Smoke index is too large")
    key = identity(model_id())
    if json.loads((CACHE / "ready.json").read_bytes()) != key:
        raise ValueError("Run cache verification for this index and model")
    for i, length in enumerate(index_meta()["lengths"]):
        validate(i, length, key)
    if os.environ["NAV2_EVAL"] == "1":
        from evaluate import check_sim

        check_sim()
    run = Path(os.environ["NAV2_RUN"])
    run.mkdir(parents=True, exist_ok=True)
    if (run / "resume.pt").exists() != (os.environ["NAV2_RESUME"] == "1"):
        raise ValueError(f"Resume flag and existing checkpoint disagree in {run}")
    # Swift requires a dataset identifier even when MegatronSft.run supplies a dataset.
    # This record is never read by the training sampler.
    marker = WORK / "dataset.jsonl"
    marker.write_text(json.dumps({"messages": [{"role": "user", "content": "Tree4"}]}) + "\n")
    print(key["model"])


if __name__ == "__main__":
    from job import name_job
    name_job()
    main()
