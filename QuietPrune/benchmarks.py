"""VLMEvalKit tables, InternVL prompts, and offline scoring for the six benchmarks."""

import ast
import base64
import csv
import hashlib
import random
import re
import string
from collections import defaultdict
from statistics import mean
from urllib.request import urlopen

from PIL import Image

from data import ROOT, Example, decode_image

# Object path, published VLMEvalKit MD5, InternVL tile cap before the thumbnail.
TABLES = {
    "MMBench": (
        "benchmarks/MMBench/MMBench_DEV_EN",
        "b6caf1133a01c6bb705cf753bb527ed8",
        6,
    ),
    "MMStar": ("VLMEval/MMStar", "e1ecd2140806c1b1bbf54b43372efb9e", 6),
    "MMMU": ("VLMEval/MMMU_DEV_VAL", "585e8ad75e73f75dcad265dfd0417d64", 12),
    "HallusionBench": ("VLMEval/HallusionBench", "0c23ac0dc9ef46832d7a24504f2a0c7c", 6),
    "AI2D": ("VLMEval/AI2D_TEST", "0f593e0d1c7df9a3d69bf1f947e71975", 6),
    "OCRBench": ("VLMEval/OCRBench", "e953d98a987cc6e26ef717b61260b778", 24),
}


def table_path(name: str):
    remote, checksum, _ = TABLES[name]
    path = ROOT / ".cache/vlmeval" / (remote.split("/")[-1] + ".tsv")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://opencompass.oss-cn-shanghai.aliyuncs.com/utils/{remote}.tsv"
        with urlopen(url, timeout=180) as response:
            contents = response.read()
        if hashlib.md5(contents, usedforsecurity=False).hexdigest() != checksum:
            raise ValueError(f"{url}: downloaded data does not match VLMEvalKit's MD5")
        path.write_bytes(contents)
    else:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != checksum:
                raise ValueError(
                    f"{path}: cached table does not match VLMEvalKit's MD5"
                )
    return path


def group_key(name: str, key: str):
    if name == "MMBench":
        return int(key) % 1_000_000
    if name == "HallusionBench":
        category, _, set_id, _, _ = key.rsplit("_", 4)
        return category, set_id
    return key


def prompt(name: str, row: dict, images: int) -> tuple[str, str]:
    question = row["question"].strip()
    if name == "HallusionBench":
        return (
            question
            + " Please answer yes or no. Answer the question using a single word or phrase.",
            "yesno",
        )
    if name == "OCRBench":
        kind = (
            "formula"
            if row["category"].startswith("Handwritten Mathematical")
            else "ocr"
        )
        return question + "\nAnswer the question using a single word or phrase.", kind
    if row.get("hint"):
        question = row["hint"] + "\n" + question
    choices = [f"{key}. {row[key]}" for key in string.ascii_uppercase if row.get(key)]
    if choices:
        question += "\n" + "\n".join(choices)
        question += "\nAnswer with the option's letter from the given choices directly."
    else:
        question += "\nAnswer the question directly."
    if name == "MMMU":
        if images == 1:
            question = question.replace("<image 1>", "").strip()
        else:
            question = re.sub(r"<image (\d+)>", r"<Image-\1>", question)
            question = (
                "".join(f"Image-{i + 1}: <image>\n" for i in range(images)) + question
            )
    return question, "choice" if choices else "open"


def examples(name: str, limit: int | None, seed: int):
    csv.field_size_limit(64 * 1024 * 1024)
    with table_path(name).open(encoding="utf-8", newline="") as f:
        rows = {
            row["index"]: row
            for row in csv.DictReader(f, delimiter="\t")
            if row["image"] and (name != "MMMU" or row["split"] == "validation")
        }
    groups = defaultdict(list)
    for key in rows:
        groups[group_key(name, key)].append(key)
    units = list(groups)
    random.Random(seed).shuffle(units)
    for unit in units[:limit]:
        for key in groups[unit]:
            row = rows[key]
            raw = row["image"]
            if raw in rows:
                raw = rows[raw]["image"]
            encoded = ast.literal_eval(raw) if raw.startswith("[") else [raw]
            images = [decode_image(base64.b64decode(s)) for s in encoded]
            if name == "MMMU":
                im = images[0]
                images[0] = im.resize(
                    (im.width * 2, im.height * 2), Image.Resampling.BILINEAR
                )
            question, kind = prompt(name, row, len(images))
            yield Example(key, images, question, row["answer"]), kind


def correct(prediction: str, answer: str, kind: str) -> bool:
    if kind == "choice":
        letters = re.findall(r"\b[A-I]\b", prediction.upper())
        return set(letters) == {answer}
    if kind == "yesno":
        words = re.findall(r"\b(?:yes|no)\b", prediction.lower())
        return set(words) == {answer.lower()}
    answers = ast.literal_eval(answer) if answer.startswith("[") else [answer]
    if kind == "formula":
        return any("".join(a.split()) in "".join(prediction.split()) for a in answers)
    text = prediction.strip().lower().replace("\n", " ")
    if kind == "ocr":
        return any(a.strip().lower().replace("\n", " ") in text for a in answers)
    if kind == "open":
        return any(text.rstrip(".") == a.strip().lower().rstrip(".") for a in answers)
    raise ValueError(f"Unknown answer type {kind}")


def accuracy(name: str, hits: dict[str, bool]) -> dict[str, float]:
    def all_correct(group):
        units = defaultdict(list)
        for key, hit in hits.items():
            units[group(key)].append(hit)
        return 100 * mean(all(values) for values in units.values())

    if name == "MMBench":
        return {"score": all_correct(lambda key: group_key(name, key))}
    score = 100 * mean(hits.values())
    if name == "HallusionBench":
        figures = all_correct(lambda key: (group_key(name, key), key.split("_")[-2]))
        questions = all_correct(lambda key: (group_key(name, key), key.split("_")[-1]))
        return {
            "score": mean([score, figures, questions]),
            "aAcc": score,
            "fAcc": figures,
            "qAcc": questions,
        }
    return {"score": score}
