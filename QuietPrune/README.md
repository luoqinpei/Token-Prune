# QuietPrune: independent InternVL3-1B reproduction

**Partial reproduction.** At 50% visual token pruning, prefill latency fell by
**42.48%** on one H100, close to the **42.1%** reported on an A100. The model
retained **96.56%** of its unpruned score versus **98.45%** in the paper.
Query guidance did not beat visual saliency in this run: **56.47 vs 57.04**.

This implements the InternVL3-1B experiment in Tables 1 and 2 of
[Gao et al., CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Gao_QuietPrune_Query-Guided_Early_Token_Pruning_for_Vision-Language_Models_CVPR_2026_paper.pdf)
from the paper and [supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Gao_QuietPrune_Query-Guided_Early_CVPR_2026_supplemental.pdf).
It is not the authors' code. The other backbones, competing pruning methods
and full pruning-rate sweep are outside this experiment.

## Results

Each pair below is **unpruned / QuietPrune**. Scores are on a 0-100 scale;
times are mean prefill milliseconds. The mean gives each benchmark equal
weight, not each row. Paper benchmark values are from Table 1; the more
precise paper mean scores are from Table 2.

| Benchmark | Rows | Paper score | Measured score | Paper ms (A100) | Measured ms (H100) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMBench | 4,329 | 69.1 / 67.0 | 72.51 / 72.16 | 85.2 / 55.1 | 54.28 / 36.41 |
| MMStar | 1,500 | 52.3 / 50.4 | 52.07 / 50.40 | 88.7 / 56.2 | 53.95 / 36.12 |
| MMMU | 900 | 41.3 / 39.1 | 41.00 / 41.44 | 174 / 94.6 | 111.67 / 55.92 |
| HallusionBench | 951 | 36.3 / 40.3 | 35.96 / 34.69 | 88.8 / 56.7 | 53.03 / 36.12 |
| AI2D | 3,088 | 69.8 / 69.0 | 69.43 / 67.71 | 83.3 / 52.8 | 53.06 / 38.13 |
| OCRBench | 1,000 | 79.7 / 77.3 | 79.90 / 72.40 | 230 / 119 | 147.42 / 69.61 |
| **Mean** | **11,768 total** | **58.08 / 57.18** | **58.48 / 56.47** | **125 / 72.4** | **78.90 / 45.39** |

**OCRBench accounted for 1.25 of the 2.01 points lost in the mean.** Pruning
changed 98 correct OCRBench answers to incorrect and 23 incorrect answers to
correct. The net loss was 7.50 points, versus 2.40 in the paper.

### Table 2 ablations

All pruned methods passed exactly 128 instead of 256 visual tokens per tile
to the decoder. Relative accuracy (RA) is 100 times the ratio of the two
unrounded mean scores. The last column compares each measured ablation with
the full method; positive values favor QuietPrune.

| Setting | Paper score | Measured score | Paper RA | Measured RA | Full minus ablation (points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unpruned | 58.08 | 58.48 | 100% | 100% | - |
| Unstructured | 47.16 | 56.14 | 81.20% | 96.00% | +0.33 |
| Visual saliency only | 54.79 | 57.04 | 94.34% | 97.54% | -0.57 |
| Random initialization, then trained | 55.29 | 55.16 | 95.20% | 94.33% | +1.31 |
| No aggregation | 56.89 | 56.45 | 97.95% | 96.53% | +0.02 |
| **QuietPrune** | **57.18** | **56.47** | **98.45%** | **96.56%** | - |

Inverse initialization helped in this run. The advantage of keeping intact
patch groups was much smaller than the paper's 10.02 points, and the paper's
2.39-point gain from query guidance did not appear. These are single-seed
comparisons, not estimates of variation across training runs.

**Does the question change which patches survive?** In a separate diagnostic
inspired by Figure 7, [query_pairs.py](query_pairs.py) took the first two
distinct questions for each of 732 byte-identical AI2D image pairs. At
nominal 90% pruning with one tile, 25 spatial groups and one summary survived.
Changing the question changed the guided mask for 572 pairs, replacing a
median of 1 group and a mean of 1.56 groups (6.25%). All 732 visual-only
masks stayed identical. This measures sensitivity to the question, not
whether the newly selected regions contain the answer.

## Run it

Run from this directory. The measured setup used Python 3.12.7, PyTorch
2.11.0+cu128, Transformers 4.55.4 and one NVIDIA H100 80 GB. Select an
available GPU with `CUDA_VISIBLE_DEVICES` before running on a shared host.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
export XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.cache/huggingface"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

The first run needs network access. [data.py](data.py) pins the public model,
training shards and revisions. [benchmarks.py](benchmarks.py) downloads the
VLMEvalKit tables from OpenCompass and checks their published MD5 sums.
Model, data and table caches occupied about 5.2 GiB under `.cache/` in the
reported run.
Once cached, `export HF_HUB_OFFLINE=1` disables Hub requests; the benchmark
TSVs must also be present in `.cache/vlmeval/` to work offline.

**Train and evaluate.** The repository includes [reference configurations
and results](results/), not trained weights. Train the main adapter first,
then evaluate the baseline, QuietPrune, visual saliency and no aggregation:

```bash
python train.py --name internvl3-1b
python evaluate.py --name eval-50 --drop 0.5 --ablations
```

**Remaining controls and paired questions.** The random initialization
control needs a second adapter trained on the same examples:

```bash
python train.py --name random-init --random-init
python evaluate.py --name controls-50 --drop 0.5 --methods unstructured random_init
python query_pairs.py --name query-pairs
```

For a small evaluation after training the main adapter:

```bash
python evaluate.py --name mmstar-check --benchmarks MMStar --limit 8 --max-tiles 1 --ablations
```

Each `--name` must be new under `runs/`. If you rename the training runs,
pass `--adapter runs/NAME/adapter.safetensors` to evaluation and the pair
diagnostic, and `--random-adapter runs/OTHER_NAME/adapter.safetensors` to
the controls.

`evaluate.py` always includes the unpruned baseline. Without `--methods`
or `--ablations` it compares only the baseline and QuietPrune. `--limit`
counts independent question groups per benchmark, not necessarily rows.
Changing `--drop` does not require retraining.

## Implementation choices

The paper does not fully specify pooling, summary projection, the training
sample IDs, optimization or the evaluation prompts. The following describes
this implementation, not additional claims about the authors' setup.

**Model and query.** [quietprune.py](quietprune.py) wraps the native
[OpenGVLab/InternVL3-1B-hf checkpoint](https://huggingface.co/OpenGVLab/InternVL3-1B-hf/tree/014c0583a0d4bedf29fbe2dbff4f865eb998e171).
The frozen backbone uses BF16 on CUDA. The FP32 adapter reverses the
projector with an inverse for the square linear layer (pseudoinverse on
inversion failure), a pseudoinverse for the rectangular layer, corresponding
inverse biases, GELU and an approximate inverse LayerNorm affine transform.
It averages the four 1,024-dimensional slices of each output and then the
non-padding query tokens. The resulting Q-CLS replaces the visual CLS in
each tile. The saliency control keeps the native visual CLS instead.

**Selection and aggregation.** A 448x448 tile gives a 32x32 patch grid.
After positional embedding, InternVL's pixel shuffle orders each 2x2 group.
At blocks 6, 12 and 18 of 24, selection runs between the attention residual
and the MLP. CLS-to-patch attention is averaged over heads and group members.
Top groups retain their original order, shortening the remaining ViT blocks
and the decoder input. A single summary carries the attention-weighted sum
of discarded patches, including the previous summary once at each later
stage. Its state is repeated across four slots for one projector input.
The unstructured control ranks individual patches in packed order and
regroups the survivors by fours. It and the no-aggregation control reuse
the main adapter at inference.

**Rate convention.** Supplement section 1 calls 79.4% a per-stage removal
rate for 50% overall pruning. Removing that much three times leaves only
`0.206^3 = 0.87%`; *retaining* 79.4% gives about 50%. Here `--drop p` is
the final fraction removed. Stage `i` targets
`round(256 * (1 - p)^(i/3))`, reserving one final slot for the summary.
At 50% the spatial counts are 203, 161 and 127, then 127 + 1 = 128
projected tokens. Without aggregation all 128 are spatial. Training removes
25% per stage, giving 192, 144 and 107 spatial groups plus a final summary.

**Training.** [train.py](train.py) optimizes only the 4,486,016 adapter
parameters. It aligns answer positions across the different prefix lengths
and minimizes `KL(teacher || student) + cross_entropy(student, answer)` at
temperature 1. The teacher is the same unpruned frozen model. Hard top-k
indices are not differentiated. Both runs used the same 10,000 ordered
source-row IDs, seed 42, batch size 8, 1,250 AdamW updates, learning rate
`1e-4`, weight decay 0.01 and gradient norm clipping at 1.0. Training used
the first turn, one tile per image and up to 64 target tokens including EOS
when it fit. The main training loop took 500 seconds and peaked at 34.81 GiB
allocated on the GPU.

The sample was drawn without replacement from a **subset** of the six
sources, not the full original mixture: LLaVA-Instruct 2,517, ChartQA 2,162,
ShareGPT4V 1,879, SynthDoG 1,371, Mantis MultiVQA 1,147 and ScreenQA-Short
924. LLaVA annotations were joined to ShareGPT4V's COCO images by full
COCO ID. Unique source rows need not have unique images.

**Evaluation.** [evaluate.py](evaluate.py) uses batch size 1, eager attention,
two warmups per method per benchmark and rotating method order. Synchronized
wall time covers the adapter when used, vision tower, selection, projection,
decoder prefill and first-token logits. It excludes CPU preparation and
subsequent decoding. Latency reduction is `100 * (1 - pruned_ms / base_ms)`
using the six-benchmark means from the same run. The controls repeated
the baseline with identical predictions on all 11,768 rows (77.78 ms vs
78.90 ms in the main run). Every inference checks visual token count and
decoder cache length.

We use [VLMEvalKit](https://github.com/open-compass/VLMEvalKit/tree/9ad0114b0645a31d84ff2c1f8022e4e00ec844f4)
data and InternVL-style prompts, but local greedy decoding and rule-based
scoring, not the complete toolkit or a remote judge. The default tile cap is
6 per image, 12 on MMMU (first image upscaled 2x) and 24 on OCRBench, before
thumbnails and subject to a multi-image limit. Scoring details:

- MMBench English dev: all rotations must be correct for each of 1,164 questions.
- MMStar and AI2D: match the selected option. MMMU validation uses option
  matching and normalized exact matching for 53 open questions.
- HallusionBench: image-containing rows only; mean of answer, all-correct
  figure and all-correct question accuracy (aAcc, fAcc, qAcc).
- OCRBench: normalized accepted-answer substring matching, ignoring
  whitespace for handwritten formulas.

## Recorded runs

The JSON files under `results/` record the reference runs. Evaluation configs
include adapter hashes. New runs write to `runs/`, which is ignored by Git.
That directory also contains the generated adapter weights, training steps and
sample IDs, per-example predictions and timing, and retained group IDs.

| Run | Artifacts |
| --- | --- |
| Inverse initialization | [Config](results/internvl3-1b/config.json), [summary](results/internvl3-1b/training.json) |
| Random initialization | [Config](results/random-init/config.json), [summary](results/random-init/training.json) |
| Baseline, QuietPrune, saliency, no aggregation | [Config](results/eval-50/config.json), [scores and timing](results/eval-50/summary.json) |
| Baseline, unstructured, random initialization | [Config](results/controls-50/config.json), [scores and timing](results/controls-50/summary.json) |
| AI2D paired questions | [Summary](results/query-pairs/summary.json) |
