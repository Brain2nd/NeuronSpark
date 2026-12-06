# NeuronSpark

[![arXiv](https://img.shields.io/badge/arXiv-2603.16148-b31b1b.svg)](https://arxiv.org/abs/2603.16148)
[![OpenReview](https://img.shields.io/badge/OpenReview-NeurIPS%202026%20submission-8c1b13.svg)](https://openreview.net/forum?id=P7pyNdvnfr)
![AAAI 2027](https://img.shields.io/badge/AAAI%202027-NeuronSpark--Vision-0b5cad.svg)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![SwanLab: 2B pre-training](https://img.shields.io/badge/SwanLab-2B%20pre--training%2C%20live-438440.svg)](https://swanlab.cn/@Brain2nd/ns-pretrain/runs/3wyvdeuf)
[![W&B: 2B pre-training](https://img.shields.io/badge/W%26B-2B%20pre--training%2C%20to%2031.5B%20tokens-FFBE00.svg)](https://forge.coreweave.com/wandb/brain2nd/ns-pretrain/runs/3wyvdeuf)

**Pre-training in progress.** A 2B-parameter NeuronSpark is being pre-trained from scratch on the open MiniCPM corpora
(one GPU, started 2026-11-02); the training curves are public on SwanLab:
https://swanlab.cn/@Brain2nd/ns-pretrain/runs/3wyvdeuf -- loss, learning rate, throughput and the
held-out losses per corpus, updated as it runs.  Until 2026-12-05 the run was logged to Weights & Biases, which is not
reachable from mainland China; that record stays public at
https://forge.coreweave.com/wandb/brain2nd/ns-pretrain/runs/3wyvdeuf (its first 31.5B tokens), and every value of it
was copied into the SwanLab run, which continues it under the same run id.  The trainer is [NeuronSpark-Trainer](https://github.com/Brain2nd/NeuronSpark-Trainer).

> **NeuronSpark: A Spiking Neural Network Language Model with Selective State Space Dynamics**\
> Zhengzheng Tang, Hao Zhu, Zhewei Chen, Dajiang Tao\
> Paper: https://arxiv.org/abs/2603.16148

> **NeuronSpark: Selective Spiking State Space Models with Adaptive Computation for Language Modeling**\
> Anonymous\
> NeurIPS 2026 submission: https://openreview.net/forum?id=P7pyNdvnfr

> **NeuronSpark-Vision: Parameter-Matched Spiking Visual Towers for Frozen Multimodal Models**\
> Zhengzheng Tang, Hao Zhu, Zhewei Chen, Dajiang Tao\
> Accepted at AAAI 2027 (Main Technical Track)

## About

NeuronSpark is a spiking language model built from neuron models.  Its dendritic neuron layers are populations of
neurons with dendritic compartments: every soma owns a set of compartments whose membrane potentials leak with an
input-dependent time constant and integrate each token's synaptic input, and the soma reads its dendrites out through a
bipolar soft threshold.  The membrane dynamics have the selective state-space form, which lets them run in parallel over
a sequence in training and one token at a time in decoding.  Every fourth layer is a hippocampal layer: an episodic
memory of past tokens, written through PLIF write-gate neurons and recalled by content, a copy pathway for verbatim
recall, a spiking feed-forward circuit of PLIF (parametric leaky integrate-and-fire) neurons and a product-key
associative memory.

This repository contains the NeuronSpark architecture and its GPU operators: the model code (configuration, layers and
an inference cache with CUDA-graph decoding), Triton and Gluon kernels for training, prefill and single-token decoding,
and benchmarks.

## Installation

```bash
pip install git+https://github.com/Brain2nd/NeuronSpark --extra-index-url https://download.pytorch.org/whl/cu130
```

From a clone of this repository, `pip install . --extra-index-url https://download.pytorch.org/whl/cu130` installs the
same (`-e .` for an editable install).  The extra index holds PyTorch 2.9.1 built for CUDA 13.0.  The package is pure
Python: nothing is compiled at installation, and every kernel is compiled by Triton the first time it is used.

Requirements:

- Linux and an NVIDIA B200 or an NVIDIA GB300 (see [Supported GPUs](#supported-gpus))
- Python ≥ 3.10
- PyTorch 2.9.1 (CUDA 13.0) and Triton 3.5.1, both installed by the command above

If the `ptxas` bundled with Triton does not know your GPU architecture (for example `sm_103a`), set `TRITON_PTXAS_PATH`
to the one in your CUDA toolkit.

### Supported GPUs

Two GPU models are supported: the **NVIDIA B200** and the **NVIDIA GB300**.  The operators are tuned and validated per
model, so each model has its own operator set:

| GPU | operator set | validated |
|---|---|---|
| NVIDIA B200 | `main`: 81 operators (`hf_kernels/b200`) | on a B200, with one GPU and with two (tensor-parallel inference) |
| NVIDIA GB300 | tag `gb300-operators-20261116`: 51 operators (`hf_kernels/gb300`) | on a GB300 |

The command above installs `main`, the B200's set.  On a GB300, install the tag (append `@gb300-operators-20261116` to
the repository URL): the same model and the same checkpoint format, with the GB300's operators.  The tag predates
loading by repository name; its `from_pretrained` takes a local checkpoint directory.  `main` has not been run on a
GB300, and no other GPU model is supported.  The speed tables under [Results](#results) were measured on a GB300 with
the tag's operators.

## Usage

### Pretrained model

```python
import torch
from neuronspark import NeuronSparkLMHeadModel, load_tokenizer

name = "Brain2nd/trunk_20261102T2245Z-backup"           # a repository on the Hugging Face Hub, or a local path
tokenizer = load_tokenizer(name)
model = NeuronSparkLMHeadModel.from_pretrained(name)    # fetched once, then read from the local cache

ids = tokenizer.encode("The capital of France is", add_special_tokens=False).ids
prompt = torch.tensor([ids], device="cuda")
out = model.generate(prompt, max_length=64)                                          # greedy
out = model.generate(prompt, max_length=64, top_k=50, top_p=0.9, temperature=0.8)    # sampling
print(tokenizer.decode(out[0].tolist()))
```

`from_pretrained` and `load_tokenizer` take a repository on the Hugging Face Hub (`"owner/name"`) or a local path.
What they find there is either a checkpoint directory (`config.json`, `model.safetensors`, `tokenizer.json`) or a
training line of [NeuronSpark-Trainer](https://github.com/Brain2nd/NeuronSpark-Trainer): its run directory, one of its
checkpoints, or its backup, whose newest checkpoint is loaded.  Only the files of the load are fetched.  The trainer
ends every document with the tokenizer's end token and adds no start token, hence `add_special_tokens=False`.

| checkpoint | parameters | trained on |
|---|---|---|
| `Brain2nd/trunk_20261102T2245Z-backup` | 2.04B (8.2 GB of weights) | the open MiniCPM pre-training corpora, 31.40B tokens on 2026-12-06: the public backup of the 2B pre-training line on one GB300, replaced by its newest checkpoint at every validation (every 2B tokens) |

### Generation

`generate` decodes with CUDA graphs.  `max_length` counts the prompt and the new tokens together.  A batch holds 1 to 32
prompts of equal length.

The inference cache can also be driven step by step:

```python
with torch.no_grad():
    cache = model.allocate_inference_cache(batch_size=1, max_seqlen=2048)
    logits = model(prompt, inference_params=cache, num_last_tokens=1).logits    # prefill
    token = logits[:, -1].argmax(-1, keepdim=True)
    logits = model(token, inference_params=cache).logits                       # one decode step
```

The dendritic-layer state in the cache is stored in bf16 by default.  To store it in fp32, pass
`dendritic_state_dtype="float32"` to `allocate_inference_cache` or `generate`, or
`inference_dendritic_state_dtype="float32"` to `from_pretrained`.  fp32 storage uses twice the memory.

### Operators

Every operator is a function of the installed package, next to its pure-PyTorch reference of the same signature:

```python
import torch
from neuronspark import ops

h = torch.randn(1024, 8, 2048, device="cuda")       # (T, B, D) fp32
gain = torch.ones(2048, device="cuda")
y = ops.KERNELS.dendritic_norm(h, gain, 1e-5)       # the kernel: the dendritic layer's pre-norm, bf16
r = ops.REFS.dendritic_norm(h, gain, 1e-5)          # its reference
```

`ops.op_names()` lists the operators and `ops.OPS[name]` gives an operator's arguments, shapes and the code paths that
use it; [Operator families](#operator-families) maps them to files.

### A new model

```python
import torch
from neuronspark import NeuronSparkConfig, NeuronSparkLMHeadModel
from neuronspark.utils.calibration import calibrate_fresh_model

config = NeuronSparkConfig()                                      # the default configuration
model = NeuronSparkLMHeadModel(config, device="cuda")

# launch calibration of a new model (neuron thresholds, product-key memories) on its first 64 training rows
first_rows = [torch.randint(0, config.vocab_size, (8, 1024), device="cuda") for _ in range(8)]
calibrate_fresh_model(model, first_rows)

ids = torch.randint(0, config.vocab_size, (8, 1024), device="cuda")  # (B, T); T % dendritic_chunk_size == 0
logits = model(ids).logits                                        # (B, T, V)

targets = torch.roll(ids, -1, dims=1)
targets[:, -1] = -100                                             # -100 is ignored
loss = model.loss(ids, targets).loss                              # cross entropy + copy-switch auxiliary loss
loss.backward()
```

To recompute the dendritic neuron layers in the backward pass, set `model.gradient_checkpointing = True` (or an
integer `k`: the first `k` dendritic neuron layers, as many as a memory budget needs); to recompute the hippocampal
layers as well (long rows), also set `model.hippocampal_checkpointing = True`.

### Checkpoints

`model.save_pretrained(path)` writes a checkpoint directory (`config.json` and `model.safetensors`).  A training line
becomes one with

```bash
python -m neuronspark.utils.hub runs/my-line release/
```

which writes `config.json` with every field, the line's newest weights byte for byte and its tokenizer; the source can
be anything `from_pretrained` takes.  The directory loads with `from_pretrained("release/")`; uploaded to the
Hugging Face Hub as it is, it loads with `from_pretrained("owner/name")`.

## Architecture

NeuronSpark stacks two kinds of layers in a fixed 3:1 pattern: three dendritic neuron layers, then one hippocampal
layer.  The readout is tied to the embedding.

| block | neural mechanism |
|---|---|
| **Dendritic neuron layer** | *synaptic input*: the normalised residual stream is projected onto the dendrites through a short causal synaptic filter (conv + SiLU); *dendritic integration*: each soma's compartments hold membrane potentials `V` that leak with an input-dependent time constant and integrate the input, `V_t = exp(Δt_t A) V_{t−1} + Δt_t x_t B_tᵀ`, and the soma reads `V_t C_t` (selective state-space dynamics, a chunked scan in training); *somatic release*: the somatic potential is normalised under a multiplicative gate and released through the bipolar soft threshold `max(n − θ, 0) − max(−n − θ, 0)` with a learned threshold θ; the release projects back onto the residual stream |
| **Hippocampal layer** (every fourth layer) | *episodic memory*: each token is written into memory slots through PLIF write-gate neurons, older traces decay under a gate, and the slots are recalled by content with position (RoPE) and induction biases, plus a value residual across hippocampal layers; *lexical read-out* of the token's hashed context; *copy pathway*: a copy gate for verbatim recall; *spiking feed-forward circuit* of PLIF neurons; *associative memory*: a product-key memory with top-k recall |
| **Model level** | hashed n-gram lexical memory, induction match matrices, copy-detector statistics, final RMSNorm, readout balance (low-rank logit corrections) |

The training loss is the token cross entropy plus a weighted copy-switch auxiliary loss.

Sizes and constants (depth, width, somata and compartments, heads, memory slots, n-gram orders, vocabulary, loss
weights) are configuration, not architecture: they are the fields of `NeuronSparkConfig`
(`neuronspark/models/config_neuronspark.py`), whose defaults are one configuration of the architecture.  Each GPU
operator states the shapes it supports in its docstring.

## Results

### Controlled comparison on BabyLM

NeuronSpark against a Transformer, Mamba-2 and RWKV-7 at three sizes, trained with one recipe in which only the
architecture differs:

- data: the BabyLM 2026 Strict corpus, tokenized with the Qwen3-VL tokenizer (vocabulary 151,669) and packed into
  1,024-token rows, in the same order for every model;
- training: one epoch, 19,904 updates of 8 rows (162.9M training tokens), AdamW (learning rate 3e-4, 1,000 warm-up
  updates, weight decay 0.1, gradient clipping 1.0), seed 2026;
- baselines: a Llama-style Transformer decoder and the flash-linear-attention implementations of Mamba-2 and RWKV-7,
  each with a tied embedding;
- metric: next-token cross entropy (nats) on a fixed set of 24 batches of the training stream (192 rows, 196,416
  target tokens; each row is seen once in the single epoch, the set is not a held-out split), perplexity = exp(loss).

| loss / perplexity | ~200M | ~500M | ~1.3B |
|---|---|---|---|
| Transformer | 3.0577 / 21.28 | 2.9796 / 19.68 | 2.9145 / 18.44 |
| Mamba-2 | 3.0513 / 21.14 | 2.9438 / 18.99 | 2.8738 / 17.70 |
| RWKV-7 | 2.9807 / 19.70 | 2.8877 / 17.95 | 2.8326 / 16.99 |
| **NeuronSpark** | **2.9420 / 18.95** | **2.8444 / 17.19** | **2.7751 / 16.04** |

Parameters: Transformer 199.6M / 501.4M / 1,312.0M; Mamba-2 199.6M / 501.1M / 1,312.3M; RWKV-7 199.6M / 501.6M /
1,312.2M; NeuronSpark 217.5M / 508.6M / 1,270.3M.

### Pre-training to 10B tokens

The 2B NeuronSpark of the pre-training run above against a Transformer of the same size, both trained once to 10B
tokens (61 times the training tokens of the BabyLM comparison) with one recipe in which only the architecture differs:

- data: the open MiniCPM pre-training corpora, a mixture of web text, code and mathematics from seven sources, with the
  same tokenizer, the same 4,096-token rows and the same order for both models;
- training: the same optimizer schedule (learning rate 3e-4), the same batch-size ramp (0.26M → 0.39M → 0.52M
  tokens per update) and the same seed; one update of the Transformer was skipped at 3.70B tokens for a non-finite
  gradient, none of NeuronSpark;
- baseline: a Llama-style Transformer decoder (width 2,560, 24 layers, 20 heads, SwiGLU hidden size 5,856, tied embedding),
  2,042.9M parameters against 2,042.6M of NeuronSpark (its product-key memories and lexical tables included);
- metric: cross entropy (nats per token) every 2B tokens on the same held-out rows of 15 sources, the seven training
  sources and eight sources never trained on; the mixture-weighted loss weights the training sources as the training
  mixture does.

NeuronSpark has the lower validation loss on each of the 15 sources at each of the five checkpoints, and the lower
cross entropy on each of the 3,144 training batches logged by both runs (every tenth update, the same batch for both
models), by 0.051 to 1.26 nats.

| validation loss | 2B | 4B | 6B | 8B | 10B | fitted asymptote E |
|---|---|---|---|---|---|---|
| Transformer, mean of the 7 training sources | 2.738 | 2.401 | 2.258 | 2.204 | 2.164 | 1.964 |
| **NeuronSpark**, mean of the 7 training sources | **2.573** | **2.320** | **2.198** | **2.150** | **2.116** | **1.880** |
| Transformer, mixture-weighted | 3.176 | 2.821 | 2.667 | 2.610 | 2.563 | 2.327 |
| **NeuronSpark**, mixture-weighted | **3.000** | **2.732** | **2.601** | **2.548** | **2.508** | **2.231** |

The fitted asymptote is E of L(D) = E + A·D^(−α), fitted to the five checkpoints of each curve (D = training tokens).
The Transformer has the higher E on the mean, on the mixture-weighted loss and on each of the 15 sources, and leaving
the same checkpoint out of both fits keeps this order in all five cases.  Fitted directly, the difference between the
two models levels off at 0.040 nats on the mean and 0.045 on the mixture-weighted loss, against 0.048 and 0.055
measured at 10B tokens.

| validation loss at 10B tokens | in the training mixture | Transformer | NeuronSpark | NeuronSpark − Transformer |
|---|---|---|---|---|
| Ultra-FineWeb, English | yes | 2.868 | **2.814** | −0.054 |
| Ultra-FineWeb, recent English | yes | 2.369 | **2.321** | −0.048 |
| Ultra-FineWeb, Chinese | yes | 3.226 | **3.153** | −0.073 |
| UltraData-Math L1 | yes | 2.483 | **2.434** | −0.049 |
| UltraData-Math L2 | yes | 2.223 | **2.183** | −0.040 |
| UltraData-Code L2 | yes | 0.811 | **0.772** | −0.039 |
| UltraData-Stack | yes | 1.165 | **1.132** | −0.033 |
| Ultra-FineWeb-L3, English question–answer rewrites | no | 2.365 | **2.341** | −0.024 |
| Ultra-FineWeb-L3, English style rewrites | no | 2.728 | **2.673** | −0.055 |
| Ultra-FineWeb-L3, Chinese question–answer rewrites | no | 2.867 | **2.824** | −0.043 |
| Ultra-FineWeb-L3, Chinese style rewrites | no | 3.385 | **3.305** | −0.080 |
| UltraX | no | 3.140 | **3.079** | −0.061 |
| UltraData-Math L3 | no | 1.193 | **1.161** | −0.032 |
| UltraData-Code L3 | no | 1.527 | **1.492** | −0.035 |
| InfLLM long-context mix | no | 2.019 | **1.986** | −0.033 |

The NeuronSpark side of this comparison is public: it is the first 10B tokens of the run above
(https://swanlab.cn/@Brain2nd/ns-pretrain/runs/3wyvdeuf; the same values on W&B: https://forge.coreweave.com/wandb/brain2nd/ns-pretrain/runs/3wyvdeuf), which logs the training loss and the
held-out loss of every source at every 2B checkpoint.

### Speed

1.3B-parameter models on one NVIDIA GB300.  NeuronSpark is measured with the operators of this repository in our
training stack and serving engine (the serving engine is not part of this repository).

**Inference.**  Online serving: requests with 1,024-token random prompts and 256 generated tokens, at concurrency 1, 8
and 32; output tokens per second.  Compared with: the 1.3B Transformer of the table above (a Hugging Face Llama
checkpoint) served by vLLM 0.30.0 on the same GPU with the same workload.

| output tok/s | concurrency 1 | concurrency 8 | concurrency 32 |
|---|---|---|---|
| Transformer 1.3B, served by vLLM | 517 | 3,864 | 10,401 |
| NeuronSpark 1.3B | 673.5 | 4,069.5 | 9,515.7 |
| NeuronSpark ÷ Transformer | 1.30× | 1.05× | 0.91× |

**Training.**  One step of 8 × 1,024 tokens (forward, backward, AdamW update), with and without activation
recomputation; tokens per second and time per step.  Compared with: the 1.3B Transformer with its fastest measured
stack: Hugging Face Llama, full-graph `torch.compile`, bf16 compute with fp32 master weights, Transformer Engine
FusedAdam.

| tok/s (ms / step) | with activation recomputation | without |
|---|---|---|
| Transformer 1.3B (`torch.compile` + TE FusedAdam) | 79,387 (103.1 ms) | 94,546 (86.6 ms) |
| NeuronSpark 1.3B | 67,882 (120.6 ms) | 77,164 (106.1 ms) |
| NeuronSpark ÷ Transformer | 0.86× | 0.82× |

The speed tables are updated with every operator improvement.

## Operator families

`neuronspark/ops` has one file per operator family.  Each family provides a public
function and a pure-PyTorch reference `*_ref` with the same signature.  Kernels are registered as `torch.library`
custom ops.  `neuronspark/ops/registry.py` lists every operator with its signature and the code paths that use it.
`NeuronSparkLMHeadModel(config, impl="ref")` builds the whole model on the references.

| family | file | used in |
|---|---|---|
| linear with fp32 weight gradient (few-feature decode products in one kernel) | `ops/linear.py`, `ops/triton/linear_small_n.py` | train, prefill, decode |
| dendritic integration (chunked scan) + somatic release | `ops/dendritic_combined.py`, `ops/triton/dendritic_{chunk,states,scan,glue,soma}.py`, `ops/gluon/dendritic_{chunk_states,dstates,dda,chunk_scan_fwd,chunk_scan_dx}.py` | train |
| dendritic integration, prefill | `ops/dendritic_prefill.py`, `ops/triton/dendritic_chunk.py`, `ops/gluon/dendritic_chunk_states.py` | prefill |
| synaptic filter (conv), norms, residual | `ops/triton/dendritic_{conv,prenorm,gated_norm,residual}.py` | train, prefill |
| dendritic neuron step | `ops/triton/dendritic_step.py` | decode |
| PLIF neurons | `ops/triton/plif.py`, `ops/gluon/plif_k1_bwd.py` | train, prefill |
| hippocampal recall (pool attention) | `ops/pool_read.py`, `ops/gluon/pool_read_{fwd,bwd,tile}.py`, `ops/triton/hippo_{heads,rope,norms,residual}.py` | train |
| hippocampal slot rings, extra queries | `ops/triton/pool_ring.py`, `ops/triton/xq_query.py` | prefill, decode |
| short conv | `ops/triton/short_conv.py` | train, prefill, decode |
| cumulative sums | `ops/triton/cumsum.py` | train, prefill |
| product-key memory | `ops/triton/pkm_{topk,read}.py` | train, prefill, decode |
| lexical read, copy statistics, value residual | `ops/triton/{lex_read,copy_stats,vr_mix}.py` | prefill |
| copy-switch loss | `ops/triton/copy_switch.py` | train |
| readout balance | `ops/triton/balance_add.py` | scoring, prefill, decode |
| readout balance + cross entropy | `ops/triton/lm_tail.py` | train |

## Hugging Face kernels

`hf_kernels/` holds every registered operator as a Hugging Face kernel package (the format of the `kernels`
library), so that an operator can be loaded and run without installing this repository:

```python
from pathlib import Path
from kernels import get_local_kernel

kernel = get_local_kernel(Path("hf_kernels/b200/pool_read"), trust_remote_code=True)
out = kernel.run(q, k, gv, cum, beta, qtok, ktok, orders, scale)               # the operator
ref = kernel._entrypoint.ref(q, k, gv, cum, beta, qtok, ktok, orders, scale)   # its pure-PyTorch reference
```

`hf_kernels/b200`: the 81 operators of `main`; `hf_kernels/gb300`: the 51 operators of tag
`gb300-operators-20261116`.  `hf_kernels/README.md` describes the packages; the `TABLE.md` of each set lists how
every package was checked on a B200.

## Correctness

Every kernel matches its reference implementation under one tolerance rule, the default rule of flashinfer-bench
(`neuronspark/utils/testing.py`): an element fails only if both its absolute and its relative error exceed `1e-2`, and a
tensor passes when no element fails.  The rule covers every output and every gradient, at the widths of both model
configurations (D = 1536 and D = 2048).

## Benchmarks

```bash
python benchmarks/benchmark_train_step.py
python benchmarks/benchmark_generation.py
```

The first script times a full training step (8 × 1024 tokens: forward, backward, optimizer).  The second times prefill
at batch 1 and 8, CUDA-graph decoding at batch 1, 8 and 32, and end-to-end generation.  Both run a fresh model of the
default configuration (calibrated on random rows); `--ckpt` loads a checkpoint instead (anything `from_pretrained`
takes).

## Citation

```bibtex
@article{tang2026neuronspark,
  title={NeuronSpark: A Spiking Neural Network Language Model with Selective State Space Dynamics},
  author={Tang, Zhengzheng and Zhu, Hao and Chen, Zhewei and Tao, Dajiang},
  journal={arXiv preprint arXiv:2603.16148},
  year={2026}
}

@misc{anonymous2026neuronspark,
  title={NeuronSpark: Selective Spiking State Space Models with Adaptive Computation for Language Modeling},
  author={Anonymous},
  year={2026},
  url={https://openreview.net/forum?id=P7pyNdvnfr}
}

@inproceedings{tang2027neuronsparkvision,
  title={NeuronSpark-Vision: Parameter-Matched Spiking Visual Towers for Frozen Multimodal Models},
  author={Tang, Zhengzheng and Zhu, Hao and Chen, Zhewei and Tao, Dajiang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

CC BY-NC-SA 4.0 (see `LICENSE`).  Third-party code is listed in `NOTICE`.
