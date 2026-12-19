"""Pinned inputs and prompt packing. No model code is downloaded from the Hub."""

import hashlib
import json
import random
from dataclasses import dataclass
from io import BytesIO
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors import safe_open
from transformers import AutoProcessor, InternVLForConditionalGeneration

from quietprune import Batch, QuietPrune

ROOT = Path(__file__).resolve().parent
HUB = ROOT / ".cache/huggingface/hub"
ADAPTER = ROOT / "runs/internvl3-1b/adapter.safetensors"
MODEL = "OpenGVLab/InternVL3-1B-hf"
REVISION = "014c0583a0d4bedf29fbe2dbff4f865eb998e171"
SOURCES = {
    "chartqa": (
        "HuggingFaceM4/ChartQA",
        "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
        "data/train-00000-of-00003-49492f364babfa44.parquet",
    ),
    "screenqa": (
        "bevaya/RICO-ScreenQA-Short",
        "d432b8e9e191447b4d04d99e2740838d7319dac5",
        "data/train-00000-of-00017.parquet",
    ),
    "sharegpt4v": (
        "lmms-lab/LLaVA-OneVision-Data",
        "7ca5e5bf8b2006d5dfa0549756198474f0897f63",
        "sharegpt4v(coco)/train-00000-of-00006.parquet",
    ),
    "llava": (
        "jxu124/llava_instruct_150k",
        "1d82c97950162ff270ec3f996984854c050d6df3",
        "data/train-00000-of-00001-24b65c3f2c8b9e1c.parquet",
    ),
    "synthdog": (
        "naver-clova-ix/synthdog-en",
        "471fb121de4f1806d7f0fd4dde685089c9cb2012",
        "data/train-00000-of-00084-26dbc51f3d0903b9.parquet",
    ),
    "multi_vqa": (
        "TIGER-Lab/Mantis-Instruct",
        "01a9edfe0bb8c2582431308c5b2645a9f4796939",
        "multi_vqa/train-00000-of-00001.parquet",
    ),
}


def new_run(name: str) -> Path:
    path = ROOT / "runs" / name
    if path.name != name or name in (".", ".."):
        raise ValueError("--name must be a single directory name")
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_model(device: torch.device, inverse: bool = True):
    path = snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=HUB,
        token=False,
        allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"],
    )
    processor = AutoProcessor.from_pretrained(
        path, use_fast=True, local_files_only=True
    )
    backbone = InternVLForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        attn_implementation="eager",
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    )
    # The tokenizer advertises 8192, but expanded image spans share the decoder's 32768 positions.
    processor.tokenizer.model_max_length = (
        backbone.config.text_config.max_position_embeddings
    )
    return QuietPrune(backbone, inverse=inverse).to(device).eval(), processor


def load_adapter(model: QuietPrune, path: Path):
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata()
        if (
            not metadata
            or metadata.get("model") != MODEL
            or metadata.get("revision") != REVISION
        ):
            raise ValueError("Adapter checkpoint does not match the pinned backbone")
        model.adapter.load_state_dict({k: file.get_tensor(k) for k in file.keys()})
    with path.open("rb") as f:
        return {**metadata, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def dataset_file(repo: str, revision: str, name: str) -> str:
    return hf_hub_download(
        repo, name, repo_type="dataset", revision=revision, token=False, cache_dir=HUB
    )


def decode_image(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")


@dataclass
class Example:
    key: str
    images: list[Image.Image]
    question: str
    answer: str


def first_turn(name: str, row: dict) -> tuple[str, str]:
    if name == "chartqa":
        return row["query"], row["label"][0]
    if name == "screenqa":
        return row["question"], row["ground_truth"][0]
    if name == "synthdog":
        text = json.loads(row["ground_truth"])["gt_parse"]["text_sequence"]
        return "Read the text in this image.", text
    if name == "sharegpt4v":
        user, assistant = row["conversations"][:2]
        return user["value"], assistant["value"]
    if name == "llava":
        question, answer = row["dialog"][0]
        return question, answer
    if name == "multi_vqa":
        user, assistant = row["conversation"][:2]
        return user["content"], assistant["content"]
    raise ValueError(f"Unknown training source: {name}")


def training_examples(count: int, seed: int):
    tables = {
        name: pq.read_table(dataset_file(*spec)) for name, spec in SOURCES.items()
    }
    # LLaVA's annotation shard has paths only. Join on the full COCO ID, not row order.
    coco = {key: i for i, key in enumerate(tables["sharegpt4v"]["id"].to_pylist())}
    llava = {}
    for i, path in enumerate(tables["llava"]["image_path"].to_pylist()):
        key = Path(path).stem.rsplit("_", 1)[-1]
        if key in coco:
            llava[i] = coco[key]
    if not llava:
        raise ValueError("No LLaVA annotations matched the COCO image shard")
    population = [
        (name, i)
        for name, table in tables.items()
        for i in (llava if name == "llava" else range(len(table)))
    ]
    selection = random.Random(seed).sample(population, count)
    repo, revision, _ = SOURCES["multi_vqa"]
    with ZipFile(dataset_file(repo, revision, "multi_vqa/train_images.zip")) as archive:
        for name, i in selection:
            row = tables[name].slice(i, 1).to_pylist()[0]
            question, answer = first_turn(name, row)
            if name == "multi_vqa":
                images = [
                    decode_image(archive.read(im["path"])) for im in row["images"]
                ]
            elif name == "llava":
                image = tables["sharegpt4v"]["image"][llava[i]].as_py()
                images = [decode_image(image["bytes"])]
            else:
                images = [decode_image(row["image"]["bytes"])]
            yield Example(f"{name}:{i}", images, question, answer)


def conversation(example: Example):
    parts = example.question.split("<image>")
    if len(parts) == 1:
        parts = [""] * len(example.images) + parts
    if len(parts) != len(example.images) + 1:
        raise ValueError(f"{example.key}: unmatched image markers")
    content = []
    for i, part in enumerate(parts):
        if i:
            content.append({"type": "image"})
        if part.strip():
            content.append({"type": "text", "text": part.strip()})
    return [{"role": "user", "content": content}]


def prepare(
    processor,
    examples: list[Example],
    device: torch.device,
    max_tiles: int,
    answer_limit: int = 0,
) -> Batch:
    """Use answer_limit=0 for inference: no reference answer is tokenized."""
    tokenizer = processor.tokenizer
    questions = [ex.question.replace("<image>", " ").strip() for ex in examples]
    if not all(questions):
        raise ValueError("Expected a non-empty question for every image")
    queries = tokenizer(
        questions, add_special_tokens=False, padding=True, return_tensors="pt"
    )
    prompts = processor.apply_chat_template(
        [conversation(ex) for ex in examples],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=prompts,
        images=[im for ex in examples for im in ex.images],
        max_patches=max_tiles,
        padding=True,
        return_tensors="pt",
    )
    words, owners, layout, labels, sizes = [], [], [], [], []
    for i, ex in enumerate(examples):
        ids = inputs.input_ids[i][inputs.attention_mask[i].bool()].tolist()
        segments = []
        start = len(words)
        for is_image, span in groupby(
            ids, key=lambda token: token == processor.image_token_id
        ):
            if not is_image:
                words.extend(span)
                continue
            tiles, remainder = divmod(len(list(span)), processor.image_seq_length)
            if remainder:
                raise ValueError(f"{ex.key}: partial image tile in the prompt")
            owners.extend([i] * tiles)
            segments.append((len(words) - start, tiles))
            start = len(words)
        if len(segments) != len(ex.images):
            raise ValueError(f"{ex.key}: processor did not preserve image spans")
        if answer_limit:
            if not ex.answer.strip():
                raise ValueError(f"{ex.key}: missing supervised answer")
            answer = tokenizer.encode(ex.answer, add_special_tokens=False)
            answer = (answer + [tokenizer.eos_token_id])[:answer_limit]
            words.extend(answer[:-1])
            labels.extend(answer)
            sizes.append(len(answer))
        else:
            sizes.append(1)
        segments.append((len(words) - start, 0))
        layout.append(segments)
    if len(owners) != len(inputs.pixel_values):
        raise ValueError("Processor returned inconsistent image span and tile counts")
    return Batch(
        pixels=inputs.pixel_values.to(
            device, torch.bfloat16 if device.type == "cuda" else torch.float32
        ),
        query_ids=queries.input_ids.to(device),
        query_mask=queries.attention_mask.to(device),
        tile_owner=torch.tensor(owners, device=device),
        text_ids=torch.tensor(words, device=device),
        layout=layout,
        output_sizes=sizes,
        labels=torch.tensor(labels, device=device) if answer_limit else None,
    )
