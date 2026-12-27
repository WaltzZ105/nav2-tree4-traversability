"""Fetch one immutable public artifact, verify before making it visible."""
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from training.traversal import DATASET, REVISION, FILE, Lookup, data_path, DIGEST


def main():
    target = data_path()
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{FILE}"
        with tempfile.TemporaryDirectory(dir=target.parent) as d:
            tmp = Path(d) / FILE
            with urllib.request.urlopen(url, timeout=90) as response, tmp.open("xb") as f:
                shutil.copyfileobj(response, f)
            Lookup(tmp)
            os.replace(tmp, target)
    labels = Lookup(target)
    print("PASS", target, DIGEST, len(labels.index), "draws,", len(labels.y), "patterns")


if __name__ == "__main__":
    from job import name_job
    name_job()
    main()
