# SpecFlow: Efficient Visual Token Selection for LLaVA

This repository contains the LLaVA-based implementation of **SpecFlow**, a
visual token selection method for efficient multimodal large language model
inference. The current code targets **LLaVA-1.5-7B** and uses a default visual
token budget of **192 tokens**.

SpecFlow estimates visual token importance by diffusing CLS-attention over a
kNN graph built from visual features, then allocates the token budget with a
quadtree-based spatial selection strategy and lightweight coreset sink tokens.

## Contents

- [Installation](#installation)
- [Dataset](#dataset)
- [Evaluation](#evaluation)
- [Implementation](#implementation)
- [Results](#results)
- [Acknowledgement](#acknowledgement)
- [Citation](#citation)
- [License](#license)

## Installation

This repository is built on top of [LLaVA](https://github.com/haotian-liu/LLaVA).
It currently provides the modified `llava/` package and evaluation `scripts/`.

1. Clone this repository.

```bash
git clone https://github.com/Lzy-dot/SpecFlow.git
cd SpecFlow
```

2. Prepare a LLaVA-compatible environment.

Follow the official LLaVA installation instructions, or create an equivalent
environment:

```bash
conda create -n llava python=3.10 -y
conda activate llava
pip install --upgrade pip
```

Install the dependencies required by LLaVA, including PyTorch, Transformers,
Accelerate, and the packages used by the official evaluation scripts. If you
already have a working LLaVA environment, you can use it directly.

3. Set the Hugging Face cache location if desired.

```bash
export HF_HOME=/path/to/hf_cache
export TRANSFORMERS_CACHE=/path/to/hf_cache
```

The evaluation scripts use:

```text
liuhaotian/llava-v1.5-7b
```

as the default model path. The checkpoint will be loaded from the local cache
when available, or downloaded by Hugging Face tools if network access is enabled.

## Dataset

We follow the benchmark layout used by LLaVA. Please prepare evaluation datasets
under `playground/data/eval/` with the following structure:

```text
SpecFlow/
└── playground/
    └── data/
        └── eval/
            ├── gqa/
            ├── llava-bench-in-the-wild/
            ├── mmbench/
            ├── mmbench_cn/
            ├── MM-vet/
            ├── MME/
            ├── pope/
            ├── qbench/
            ├── scienceqa/
            ├── seed_bench/
            ├── textvqa/
            ├── vizwiz/
            └── vqav2/
```

The exact files expected by each benchmark are shown in the corresponding shell
script under `scripts/v1_5/eval/`.

## Evaluation

All LLaVA-1.5 evaluation scripts are under:

```text
scripts/v1_5/eval/
```

The scripts have been configured for **LLaVA-1.5-7B**. For multi-GPU benchmarks,
the workload is split across the GPUs listed in `CUDA_VISIBLE_DEVICES`.

### ScienceQA

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/sqa.sh
```

Outputs are written to:

```text
playground/data/eval/scienceqa/answers/
```

### GQA

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/v1_5/eval/gqa.sh
```

The script generates per-chunk answers, merges them, converts them to the GQA
official format with `scripts/convert_gqa_for_eval.py`, and then runs the GQA
evaluation tool.

### MME

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/mme.sh
```

### Other Benchmarks

Available scripts include:

```text
gqa.sh
llavabench.sh
mmbench.sh
mmbench_cn.sh
mme.sh
mmvet.sh
pope.sh
qbench.sh
qbench_zh.sh
seed.sh
sqa.sh
textvqa.sh
vizwiz.sh
vqav2.sh
```

## Implementation

The main SpecFlow changes are implemented in:

- `llava/model/multimodal_encoder/clip_encoder.py`
  - enables CLIP attention extraction with `output_attentions=True`;
  - returns both visual features and visual attentions.

- `llava/model/llava_arch.py`
  - receives visual features and attentions;
  - computes token energy with `heat_flow_simple`;
  - prunes visual tokens with `prune_tokens_with_quadtree`;
  - uses `specflow_token_budget=192` by default.

- `llava/model/utils.py`
  - implements heat-flow token energy estimation;
  - implements quadtree token allocation;
  - implements optional coreset sink token construction.

The default token budget is set here:

```python
image_token_budget = getattr(self.config, "specflow_token_budget", 192)
```

To change the retained visual token count, set `specflow_token_budget` in the
model config or modify the default value in `llava/model/llava_arch.py`.

## Results

On ScienceQA with LLaVA-1.5-7B and the default 192-token SpecFlow setting, we
observed:

```text
Total: 4241
Correct: 2957
Accuracy: 69.72%
IMG-Accuracy: 68.62%
```

`Accuracy` is the overall ScienceQA accuracy. `IMG-Accuracy` is the accuracy on
the subset of ScienceQA samples that include images.

## Acknowledgement

This codebase is built on top of [LLaVA](https://github.com/haotian-liu/LLaVA).
We thank the LLaVA authors and contributors for releasing their code and
evaluation pipeline.

## Citation

If you use this repository, please cite the relevant LLaVA work. A SpecFlow
BibTeX entry will be added when available.

```bibtex
@misc{specflow2026,
  title  = {SpecFlow: Efficient Visual Token Selection for LLaVA},
  author = {Lzy-dot},
  year   = {2026},
  note   = {Code release}
}
```

## License

This repository is released under the Apache-2.0 license. See [LICENSE](LICENSE)
for details.
