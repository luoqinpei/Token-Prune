# Token-Prune

Experiments on reducing the number of visual tokens processed by vision-language
models. Each project has its own directory, dependencies, and run instructions.

## Projects

| Project | Experiment | Resources |
| --- | --- | --- |
| [QuietPrune](QuietPrune/) | Independent reproduction of query-guided pruning on InternVL3-1B across six benchmarks, with 50% fewer visual tokens at the decoder. | [Benchmark report](QuietPrune/README.md#results) and [recorded runs](QuietPrune/results/) |

## Getting started

Clone the repository and enter the project you want to run. For QuietPrune:

```bash
git clone https://github.com/luoqinpei/Token-Prune.git
cd Token-Prune/QuietPrune
```

Follow the [QuietPrune setup and training instructions](QuietPrune/README.md#run-it)
from that directory. Reading the recorded results requires no model download.
