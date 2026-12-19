"""Paired, batch-one, eager-attention evaluation at a fixed LLM token budget."""

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from benchmarks import TABLES, accuracy, correct, examples
from data import ADAPTER, ROOT, load_adapter, load_model, new_run, prepare
from quietprune import BASELINE, Batch, Output, Policy, QuietPrune


def decode(model, tokenizer, output: Output, kind: str) -> str:
    """Greedy decoding from the measured prefill; never constrain logits to valid choices."""
    tokens = []
    cache = output.cache
    token = output.logits.argmax(-1).view(1, 1)
    limit = 12 if kind in ("choice", "yesno") else 64
    for step in range(limit):
        token_id = token.item()
        if token_id == tokenizer.eos_token_id:
            break
        tokens.append(token_id)
        if step == 0 and kind in ("choice", "yesno"):
            first = tokenizer.decode(tokens).strip()
            if (kind == "choice" and re.fullmatch("[A-I]", first)) or (
                kind == "yesno" and first.lower() in ("yes", "no")
            ):
                return first
        if step + 1 < limit:
            result = model.backbone(
                input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cache = result.past_key_values
            token = result.logits[:, -1:].argmax(-1)
    return tokenizer.decode(tokens, skip_special_tokens=True).strip()


def measure(model: QuietPrune, processor, batch: Batch, policy: Policy, kind: str):
    device = batch.pixels.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    output = model(batch, policy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (perf_counter() - start) * 1000
    expected = len(batch.pixels) * round(processor.image_seq_length * (1 - policy.drop))
    if (
        output.visual_tokens != expected
        or output.cache.get_seq_length() != len(batch.text_ids) + expected
    ):
        raise RuntimeError(
            "Actual visual or KV cache length does not match the pruning budget"
        )
    return {
        "visual_tokens": output.visual_tokens,
        "prefill_ms": latency_ms,
        "prediction": decode(model, processor.tokenizer, output, kind),
    }


def relative(metrics: dict):
    base = metrics["unpruned"]
    for values in metrics.values():
        values["relative_accuracy_pct"] = (
            100 * values["score"] / base["score"] if base["score"] else None
        )
        values["latency_reduction_pct"] = 100 * (
            1 - values["prefill_ms"] / base["prefill_ms"]
        )
        values["pruned_pct"] = 100 * (
            1 - values["visual_tokens"] / base["visual_tokens"]
        )
    return metrics


@torch.inference_mode()
def evaluate(name, processor, variants, args, log):
    device = torch.device(args.device)
    tile_cap = args.max_tiles or TABLES[name][2]
    methods = list(variants)
    hits = {method: {} for method in methods}
    times = {method: [] for method in methods}
    counts = {method: [] for method in methods}
    for i, (ex, kind) in enumerate(examples(name, args.limit, args.seed)):
        tiles = min(tile_cap, 64 // len(ex.images))
        batch = prepare(processor, [ex], device, max_tiles=tiles)
        if i == 0:
            for model, policy in variants.values():
                for _ in range(2):
                    model(batch, policy)
        record = {
            "dataset": name,
            "id": ex.key,
            "kind": kind,
            "tiles": len(batch.pixels),
        }
        # Rotate execution order to avoid always measuring one method first.
        offset = i % len(methods)
        for method in methods[offset:] + methods[:offset]:
            model, policy = variants[method]
            sample = measure(model, processor, batch, policy, kind)
            sample["correct"] = correct(sample["prediction"], ex.answer, kind)
            hits[method][ex.key] = sample["correct"]
            times[method].append(sample["prefill_ms"])
            counts[method].append(sample["visual_tokens"])
            record[method] = sample
        log.write(json.dumps(record) + "\n")
        if (i + 1) % 500 == 0:
            print(f"{name}: {i + 1} rows", flush=True)
    metrics = {
        method: {
            **accuracy(name, hits[method]),
            "prefill_ms": mean(times[method]),
            "visual_tokens": mean(counts[method]),
        }
        for method in methods
    }
    return {
        "rows": len(hits["unpruned"]),
        "tile_cap": tile_cap,
        "metrics": relative(metrics),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name", default="eval-50", help="New directory name under runs/"
    )
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--benchmarks", nargs="+", choices=TABLES, default=list(TABLES))
    parser.add_argument(
        "--drop", type=float, default=0.5, help="Fraction removed before the LLM"
    )
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument(
        "--ablations",
        dest="methods",
        action="store_const",
        const=["quietprune", "saliency", "no_aggregation"],
        help="Also run visual CLS and no-aggregation controls",
    )
    methods.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "quietprune",
            "saliency",
            "no_aggregation",
            "unstructured",
            "random_init",
        ],
        help="Pruned methods to pair with the unpruned baseline",
    )
    parser.set_defaults(methods=["quietprune"])
    parser.add_argument(
        "--random-adapter",
        type=Path,
        default=ROOT / "runs/random-init/adapter.safetensors",
    )
    parser.add_argument(
        "--limit", type=int, help="Maximum number of independent groups per benchmark"
    )
    parser.add_argument(
        "--max-tiles", type=int, help="Override benchmark-specific tile caps"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 0 < args.drop < 1 or any(
        x is not None and x < 1 for x in (args.limit, args.max_tiles)
    ):
        parser.error("drop must be in (0, 1); limits and tile counts must be positive")
    if len(set(args.benchmarks)) != len(args.benchmarks):
        parser.error("Each benchmark must occur only once")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Each method must occur only once")
    device = torch.device(args.device)
    model, processor = load_model(device, inverse=False)
    checkpoint = load_adapter(model, args.adapter)
    variants = {"unpruned": (model, BASELINE)}
    random_checkpoint = None
    for method in args.methods:
        policy = Policy(
            args.drop,
            guided=method != "saliency",
            aggregate=method != "no_aggregation",
            structured=method != "unstructured",
        )
        if method == "random_init":
            # Share the frozen backbone, but never swap the live adapter's weights.
            random_model = QuietPrune(model.backbone, inverse=False).eval()
            random_checkpoint = load_adapter(random_model, args.random_adapter)
            if (
                random_checkpoint.get("initialization") != "random"
                or random_checkpoint["samples"] != checkpoint["samples"]
            ):
                parser.error(
                    "The random-init control needs a matched, separately trained checkpoint"
                )
            variants[method] = (random_model, policy)
        else:
            variants[method] = (model, policy)
    out = new_run(args.name)
    config = {
        **vars(args),
        "adapter": checkpoint,
        "random_adapter": random_checkpoint,
        "policies": {k: asdict(policy) for k, (_, policy) in variants.items()},
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "torch": torch.__version__,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    results = {}
    with (out / "predictions.jsonl").open("x", buffering=1) as log:
        for name in args.benchmarks:
            results[name] = evaluate(name, processor, variants, args, log)
            print(name, json.dumps(results[name]), flush=True)
    macro = relative(
        {
            method: {
                metric: mean(
                    result["metrics"][method][metric] for result in results.values()
                )
                for metric in ("score", "prefill_ms", "visual_tokens")
            }
            for method in variants
        }
    )
    (out / "summary.json").write_text(
        json.dumps({"datasets": results, "macro": macro}, indent=2) + "\n"
    )
    print("Macro:", json.dumps(macro))


if __name__ == "__main__":
    main()
