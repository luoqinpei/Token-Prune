"""Train only the QuietPrune adapter with the frozen InternVL teacher."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from itertools import islice
from time import perf_counter

import torch
from safetensors.torch import save_file

from data import (
    MODEL,
    REVISION,
    SOURCES,
    load_model,
    new_run,
    prepare,
    training_examples,
)
from quietprune import BASELINE, TRAINING, distillation_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name", default="internvl3-1b", help="New directory name under runs/"
    )
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--answer-limit", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.samples, args.batch_size, args.answer_limit, args.lr) <= 0:
        parser.error(
            "sample count, batch size, answer limit and learning rate must be positive"
        )
    out = new_run(args.name)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, processor = load_model(device, inverse=not args.random_init)
    model.adapter.train()
    optimizer = torch.optim.AdamW(
        model.adapter.parameters(), lr=args.lr, weight_decay=0.01
    )
    config = {
        **vars(args),
        "model": MODEL,
        "revision": REVISION,
        "sources": SOURCES,
        "policy": asdict(TRAINING),
        "layers": model.stages,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "torch": torch.__version__,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    examples = training_examples(args.samples, args.seed)
    step = seen = 0
    sources = Counter()
    start = perf_counter()
    with (out / "train.jsonl").open("x", buffering=1) as log:
        while rows := list(islice(examples, args.batch_size)):
            batch = prepare(
                processor, rows, device, max_tiles=1, answer_limit=args.answer_limit
            )
            with torch.no_grad():
                teacher = model(batch, BASELINE)
            optimizer.zero_grad(set_to_none=True)
            student = model(batch, TRAINING)
            kl, ce = distillation_loss(student.logits, teacher.logits, batch.labels)
            loss = kl + ce
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step + 1}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.adapter.parameters(), max_norm=1.0, error_if_nonfinite=True
            )
            if step == 0 and norm.item() == 0:
                raise RuntimeError("No gradient reached the adapter")
            optimizer.step()
            step += 1
            seen += len(rows)
            sources.update(row.key.split(":")[0] for row in rows)
            stats = {
                "step": step,
                "seen": seen,
                "ce": ce.item(),
                "kl": kl.item(),
                "grad_norm": norm.item(),
                "target_tokens": len(batch.labels),
                "teacher_tokens": teacher.visual_tokens,
                "student_tokens": student.visual_tokens,
                "seconds": round(perf_counter() - start, 3),
            }
            del student, teacher, loss, kl, ce
            log.write(json.dumps({**stats, "ids": [row.key for row in rows]}) + "\n")
            if step == 1 or step % 100 == 0 or seen == args.samples:
                print(json.dumps(stats), flush=True)
            if step % 250 == 0 or seen == args.samples:
                save_file(
                    model.adapter.state_dict(),
                    out / "adapter.tmp",
                    metadata={
                        "model": MODEL,
                        "revision": REVISION,
                        "samples": str(seen),
                        "initialization": "random" if args.random_init else "inverse",
                    },
                )
                (out / "adapter.tmp").replace(out / "adapter.safetensors")
    if seen != args.samples:
        raise RuntimeError(f"Expected {args.samples} samples, trained on {seen}")
    summary = {
        "samples": seen,
        "steps": step,
        "by_source": sources,
        "seconds": round(perf_counter() - start, 3),
    }
    if device.type == "cuda":
        summary["peak_allocated_gib"] = round(
            torch.cuda.max_memory_allocated(device) / 2**30, 3
        )
    (out / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
