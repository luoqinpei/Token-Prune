"""Measure the Figure 7 effect: change only the question, not the image."""

import argparse
import base64
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import torch

from benchmarks import table_path
from data import (
    ADAPTER,
    Example,
    decode_image,
    load_adapter,
    load_model,
    new_run,
    prepare,
)
from quietprune import Policy


def pairs():
    csv.field_size_limit(64 * 1024 * 1024)
    by_diagram = defaultdict(dict)
    with table_path("AI2D").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            by_diagram[row["image_path"]].setdefault(row["question"].strip(), row)
    for questions in by_diagram.values():
        if len(questions) < 2:
            continue
        first, second = list(questions.values())[:2]
        if first["image"] != second["image"]:
            raise ValueError("A paired diagram has different image bytes")
        image = decode_image(base64.b64decode(first["image"]))
        yield [Example(r["index"], [image], r["question"], "") for r in (first, second)]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="query-pairs")
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    model, processor = load_model(device, inverse=False)
    checkpoint = load_adapter(model, args.adapter)
    out = new_run(args.name)
    policies = {"quietprune": Policy(0.9), "saliency": Policy(0.9, guided=False)}
    changes = {name: [] for name in policies}
    with (out / "groups.jsonl").open("x") as log:
        for pair in pairs():
            batch = prepare(processor, pair, device, max_tiles=1)
            record = {"ids": [ex.key for ex in pair]}
            for name, policy in policies.items():
                _, indices = model.encode_images(batch, policy)
                left, right = indices.tolist()
                record[name] = [left, right]
                changes[name].append(len(set(left) - set(right)) / len(left))
            log.write(json.dumps(record) + "\n")
    summary = {
        "adapter": checkpoint,
        "pairs": len(changes["quietprune"]),
        "drop": policies["quietprune"].drop,
        "kept_groups": policies["quietprune"].counts(processor.image_seq_length)[-1],
        "metrics": {
            name: {
                "identical_masks": values.count(0),
                "mean_replaced_pct": 100 * mean(values),
                "median_replaced_pct": 100 * median(values),
            }
            for name, values in changes.items()
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
