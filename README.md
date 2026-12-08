# NeuronSpark

[![arXiv](https://img.shields.io/badge/arXiv-2603.16148-b31b1b.svg)](https://arxiv.org/abs/2603.16148)
[![OpenReview](https://img.shields.io/badge/OpenReview-NeurIPS%202026%20submission-8c1b13.svg)](https://openreview.net/forum?id=P7pyNdvnfr)
[![AAAI 2027](https://img.shields.io/badge/AAAI%202027-NeuronSpark--Vision-0b5cad.svg)](https://arxiv.org/abs/2612.06681)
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
> Accepted at AAAI 2027 (Main Technical Track)\
> Paper: https://arxiv.org/abs/2612.06681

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

The same command on every supported GPU: the package holds the operators of all of them, and an operator launches the
kernels of the GPU it is called on.  From a clone of this repository,
`pip install . --extra-index-url https://download.pytorch.org/whl/cu130` installs the same (`-e .` for an editable
install).  The extra index holds PyTorch 2.9.1 built for CUDA 13.0.  The package is pure Python: nothing is compiled at
installation, and every kernel is compiled by Triton the first time it is used.

Requirements:

- Linux and an NVIDIA B200, an NVIDIA GB300 or an NVIDIA GB10 (DGX Spark) (see [Supported GPUs](#supported-gpus))
- Python ≥ 3.10
- PyTorch 2.9.1 (CUDA 13.0) and Triton 3.5.1, both installed by the command above

The assembler.  Triton 3.5.1 bundles the `ptxas` of CUDA 12.8, which knows the B200 (`sm_100a`) and neither the GB300
(`sm_103a`) nor the GB10 (`sm_121a`).  On aarch64, the architecture of these two GPUs' hosts, the command above also
installs the `ptxas` of CUDA 13.5 (the `nvidia-cuda-nvcc` wheel), and the package names it as Triton's assembler when
it is imported: nothing has to be set.  A `TRITON_PTXAS_PATH` that is set is used instead (on the GB10 it must name
the `ptxas` of CUDA 13.1 or later).

### Supported GPUs

Three GPU models are supported: the **NVIDIA B200**, the **NVIDIA GB300** and the **NVIDIA GB10** (DGX Spark).  One
installation serves all three: every operator selects its kernels by the compute capability of the device it is called
on.

| GPU | compute capability | kernels | run on that GPU |
|---|---|---|---|
| NVIDIA B200 | 10.0 | Triton and Gluon kernels (TMA, tcgen05, tensor memory) | every operator against its reference, the modules and the models, with one GPU and with two (tensor-parallel inference) |
| NVIDIA GB300 | 10.3 | the same kernels as the B200 | the training operators, by the 2B pre-training run (since 2026-12-06); a training update, prefill, decode and generation of the 1.3B model (2026-12-08: the GB300's tables under [Speed](#speed)) |
| NVIDIA GB10 (DGX Spark) | 12.1 | the same Triton kernels; where an operator's kernel on the B200 needs tcgen05 or tensor memory, a Triton kernel of the same expressions; its own kernels for the products of `linear` | every operator against its reference, the modules and the models, with one GPU, from an installation by the command above |

The kernels of the GB10 were added beside those of the B200 and the GB300, and what these two execute did not change.
The functions on their path are the same statement for statement, but for arguments that default to the former
behaviour, device checks that pass there and the choice of a kernel by the GPU (one function call in a process whose
GPUs are all B200s or GB300s); and every kernel launched by the launch calibration, a training step, prefill and decode
is the same binary with the same arguments as before the addition (compiled for compute capability 10.0 and 10.3 on a
GB10 and compared launch by launch; one kernel takes one more constant and compiles to the same binary).  The runs the
table names for the B200 and the GB300 are of the commit before the addition, with the `ptxas` of CUDA 13.2 named in
`TRITON_PTXAS_PATH`; tensor-parallel inference on two GPUs has been run on B200s only.  With Triton's own `ptxas`
(what a B200 on an x86-64 host uses when `TRITON_PTXAS_PATH` is not set), the same kernels assemble for compute
capability 10.0 and hold, kernel by kernel, as many floating-point multiply and fused multiply-add instructions as with
the `ptxas` of CUDA 13.5 (compiled on a GB10, not run on a B200).

The tag `gb300-operators-20261116` keeps the operator set that was tuned and tested on a GB300 before (51 operators,
`hf_kernels/gb300`; its `from_pretrained` takes a local checkpoint directory).  No other GPU model is supported.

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

NeuronSpark against a Llama-style Transformer of the same size on the same GPU, with the operators of `main`: on B200s
and on a GB300.  In every table a ratio NeuronSpark ÷ Transformer above 1 means that NeuronSpark is the faster of the
two.

#### NVIDIA B200, with the operators of `main`

Four model sizes, on one B200 and on two B200s joined by NVLink (measured 2026-11-20 to 22): the ~200M, ~500M and
~1.3B models of the BabyLM comparison above and a 2B model with the layer widths and depth of the pre-training run and
that comparison's vocabulary, each against the Hugging Face Llama Transformer of its size (parameters: NeuronSpark
217.5M / 508.6M / 1,270.3M / 2,088.5M, Transformer 199.6M / 501.4M / 1,312.0M / 1,984.5M).  The training rows and the
prompts are 1,024-token rows of the BabyLM corpus, the same for both models.

**Training.**  One update of 1 to 32 rows of 1,024 tokens (forward, backward, gradient clipping, AdamW); tokens per
second.  NeuronSpark: the training step of [NeuronSpark-Trainer](https://github.com/Brain2nd/NeuronSpark-Trainer),
captured as a CUDA graph.  Transformer: the fastest stack measured at each size and batch size: full-graph
`torch.compile` (its default mode or `reduce-overhead`), bf16 compute with fp32 master weights, Transformer Engine
FusedAdam.  With activation recomputation, NeuronSpark recomputes its dendritic neuron layers in the backward pass and
the Transformer recomputes every layer.

One GPU; each cell is the faster of the model's two readings, with and without activation recomputation (NeuronSpark
2B at 32 rows fits in the GPU's memory only with it):

| tok/s | 1 row | 2 rows | 4 rows | 8 rows | 16 rows | 32 rows |
|---|---|---|---|---|---|---|
| Transformer 200M | 65,670 | 122,513 | 192,896 | 276,614 | 330,942 | 378,359 |
| NeuronSpark 200M | 54,543 | 91,243 | 139,811 | 188,742 | 225,422 | 239,338 |
| NeuronSpark ÷ Transformer | 0.83× | 0.74× | 0.72× | 0.68× | 0.68× | 0.63× |
| Transformer 500M | 50,747 | 89,645 | 135,728 | 184,076 | 203,532 | 218,706 |
| NeuronSpark 500M | 58,443 | 91,298 | 127,518 | 155,435 | 166,749 | 173,088 |
| NeuronSpark ÷ Transformer | 1.15× | 1.02× | 0.94× | 0.84× | 0.82× | 0.79× |
| Transformer 1.3B | 30,483 | 50,923 | 70,685 | 86,777 | 96,831 | 104,048 |
| NeuronSpark 1.3B | 32,898 | 50,052 | 65,324 | 73,657 | 78,866 | 81,536 |
| NeuronSpark ÷ Transformer | 1.08× | 0.98× | 0.92× | 0.85× | 0.81× | 0.78× |
| Transformer 2B | 17,249 | 32,530 | 45,208 | 61,298 | 67,517 | 71,692 |
| NeuronSpark 2B | 25,402 | 37,545 | 45,735 | 51,257 | 54,602 | 48,600 |
| NeuronSpark ÷ Transformer | 1.47× | 1.15× | 1.01× | 0.84× | 0.81× | 0.68× |

One GPU, both models with activation recomputation:

| tok/s | 1 row | 2 rows | 4 rows | 8 rows | 16 rows | 32 rows |
|---|---|---|---|---|---|---|
| Transformer 200M | 65,670 | 122,513 | 188,999 | 229,490 | 271,816 | 330,838 |
| NeuronSpark 200M | 51,065 | 84,450 | 127,330 | 168,777 | 201,144 | 213,538 |
| NeuronSpark ÷ Transformer | 0.78× | 0.69× | 0.67× | 0.74× | 0.74× | 0.65× |
| Transformer 500M | 50,747 | 87,775 | 127,869 | 159,282 | 174,372 | 188,052 |
| NeuronSpark 500M | 54,030 | 83,402 | 114,318 | 136,973 | 145,280 | 149,994 |
| NeuronSpark ÷ Transformer | 1.06× | 0.95× | 0.89× | 0.86× | 0.83× | 0.80× |
| Transformer 1.3B | 28,470 | 45,565 | 61,997 | 74,051 | 81,294 | 86,668 |
| NeuronSpark 1.3B | 30,413 | 45,497 | 57,868 | 63,930 | 68,041 | 70,668 |
| NeuronSpark ÷ Transformer | 1.07× | 1.00× | 0.93× | 0.86× | 0.84× | 0.82× |
| Transformer 2B | 17,249 | 32,415 | 42,810 | 51,747 | 56,188 | 59,346 |
| NeuronSpark 2B | 23,315 | 33,636 | 40,247 | 45,401 | 47,168 | 48,600 |
| NeuronSpark ÷ Transformer | 1.35× | 1.04× | 0.94× | 0.88× | 0.84× | 0.82× |

Two GPUs on one training job, with the header's rows on each GPU (NeuronSpark: the data-parallel step of
NeuronSpark-Trainer, the gradients summed across the GPUs inside the captured step; Transformer:
`DistributedDataParallel` under `torch.compile`); tokens per second of the two GPUs together, each cell the faster of
the readings taken (–: not measured):

| tok/s, both GPUs | 1 row per GPU | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Transformer 200M | 105,504 | – | – | 522,188 | – | 695,277 |
| NeuronSpark 200M | 103,689 | – | – | 369,013 | – | 468,250 |
| NeuronSpark ÷ Transformer | 0.98× | – | – | 0.71× | – | 0.67× |
| Transformer 500M | 79,789 | – | – | 328,381 | – | 403,225 |
| NeuronSpark 500M | 109,742 | – | – | 302,018 | – | 334,696 |
| NeuronSpark ÷ Transformer | 1.38× | – | – | 0.92× | – | 0.83× |
| Transformer 1.3B | 38,515 | 71,794 | 125,142 | 158,061 | 178,194 | 193,566 |
| NeuronSpark 1.3B | 62,377 | 96,191 | 125,814 | 142,021 | 153,468 | 158,880 |
| NeuronSpark ÷ Transformer | 1.62× | 1.34× | 1.01× | 0.90× | 0.86× | 0.82× |
| Transformer 2B | 30,279 | – | – | 111,585 | – | 136,254 |
| NeuronSpark 2B | 49,399 | – | – | 101,060 | – | 96,404 |
| NeuronSpark ÷ Transformer | 1.63× | – | – | 0.91× | – | 0.71× |

**Inference.**  Batches of 1,024-token prompts.  NeuronSpark: the generation path of this repository
(`neuronspark.utils.generation`: the prefill call and the single-token decode step, each captured as a CUDA graph).
Transformer: vLLM 0.30.0, its offline engine, on the same prompts.  Times in milliseconds; the ratio is the
Transformer's time over NeuronSpark's.

One GPU, the GPU time of one prefill call and of one decode step (NeuronSpark: CUDA events around the captured call;
Transformer: the union of the intervals of vLLM's kernels):

| ms | prefill, batch 1 | prefill, batch 8 | decode step, batch 1 | decode step, batch 8 | decode step, batch 32 |
|---|---|---|---|---|---|
| Transformer 200M | 1.534 | 5.519 | 0.872 | 0.954 | 1.179 |
| NeuronSpark 200M | 4.731 | 12.894 | 0.918 | 1.222 | 1.513 |
| NeuronSpark ÷ Transformer | 0.32× | 0.43× | 0.95× | 0.78× | 0.78× |
| Transformer 500M | 1.965 | 8.751 | 1.021 | 1.147 | 1.578 |
| NeuronSpark 500M | 4.125 | 14.665 | 0.785 | 1.086 | 1.406 |
| NeuronSpark ÷ Transformer | 0.48× | 0.60× | 1.30× | 1.06× | 1.12× |
| Transformer 1.3B | 4.392 | 21.604 | 1.810 | 1.828 | 2.781 |
| NeuronSpark 1.3B | 7.310 | 31.747 | 1.311 | 1.753 | 2.490 |
| NeuronSpark ÷ Transformer | 0.60× | 0.68× | 1.38× | 1.04× | 1.12× |
| Transformer 2B | 5.928 | 30.565 | 2.354 | 2.444 | 3.578 |
| NeuronSpark 2B | 9.066 | 46.257 | 1.613 | 2.140 | 3.102 |
| NeuronSpark ÷ Transformer | 0.65× | 0.66× | 1.46× | 1.14× | 1.15× |

One GPU, decoding end to end: the time per decode step (one token for every prompt of the batch) when the batch
generates 128 tokens per prompt (NeuronSpark: the whole generation call, its prefill included, over 128; Transformer:
vLLM's latency of 128 output tokens minus its latency of 1, over 127):

| ms per decode step | batch 1 | batch 8 | batch 32 |
|---|---|---|---|
| Transformer 200M | 2.442 | 2.818 | 3.248 |
| NeuronSpark 200M | 0.961 | 1.325 | 1.829 |
| NeuronSpark ÷ Transformer | 2.54× | 2.13× | 1.78× |
| Transformer 500M | 2.361 | 2.627 | 2.857 |
| NeuronSpark 500M | 0.818 | 1.201 | 1.811 |
| NeuronSpark ÷ Transformer | 2.89× | 2.19× | 1.58× |
| Transformer 1.3B | 1.892 | 2.677 | 3.745 |
| NeuronSpark 1.3B | 1.366 | 1.994 | 3.415 |
| NeuronSpark ÷ Transformer | 1.38× | 1.34× | 1.10× |
| Transformer 2B | 2.397 | 2.668 | 3.975 |
| NeuronSpark 2B | 1.683 | 2.490 | 4.491 |
| NeuronSpark ÷ Transformer | 1.42× | 1.07× | 0.88× |

Two GPUs, the GPU time of a batch on both (NeuronSpark: the faster of tensor-parallel inference across the two GPUs
and of half the batch on each GPU; Transformer: half the batch on each GPU):

| ms | prefill, batch 2 | prefill, batch 8 | decode step, batch 2 | decode step, batch 8 | decode step, batch 32 |
|---|---|---|---|---|---|
| Transformer 200M | 1.534 | 2.733 | 0.872 | 0.943 | 1.007 |
| NeuronSpark 200M | 4.731 | 8.110 | 0.918 | 1.227 | 1.524 |
| NeuronSpark ÷ Transformer | 0.32× | 0.34× | 0.95× | 0.77× | 0.66× |
| Transformer 500M | 1.965 | 4.370 | 1.021 | 1.106 | 1.294 |
| NeuronSpark 500M | 4.125 | 8.943 | 0.785 | 1.058 | 1.335 |
| NeuronSpark ÷ Transformer | 0.48× | 0.49× | 1.30× | 1.05× | 0.97× |
| Transformer 1.3B | 4.392 | 12.313 | 1.810 | 1.916 | 2.117 |
| NeuronSpark 1.3B | 7.310 | 17.479 | 1.311 | 1.692 | 2.166 |
| NeuronSpark ÷ Transformer | 0.60× | 0.70× | 1.38× | 1.13× | 0.98× |
| Transformer 2B | 5.928 | 18.139 | 2.354 | 2.570 | 2.832 |
| NeuronSpark 2B | 9.066 | 25.223 | 1.613 | 1.939 | 2.505 |
| NeuronSpark ÷ Transformer | 0.65× | 0.72× | 1.46× | 1.33× | 1.13× |

#### NVIDIA GB300, with the operators of `main`

1.3B-parameter models on one NVIDIA GB300.  NeuronSpark: the default configuration of this repository, measured on
2026-12-08 with the commit before the kernels of the GB10 were added beside these.  Transformer: the 1.3B Transformer
of the BabyLM comparison above (a Hugging Face Llama checkpoint), measured on the same GPU in October 2026; its rows
were not measured again.

**Inference.**  1,024-token random prompts and 256 generated tokens, 1, 8 and 32 prompts at a time; output tokens per
second.  NeuronSpark: one call of the generation path of this repository per batch
(`benchmarks/benchmark_generation.py`: the prefill call and the decode step captured as CUDA graphs; a decode step takes
1.304 / 1.773 / 2.437 ms at 1 / 8 / 32 prompts).  Transformer: served online by vLLM 0.30.0 with requests of the same
lengths at that concurrency.

| output tok/s | 1 prompt | 8 prompts | 32 prompts |
|---|---|---|---|
| Transformer 1.3B, served by vLLM | 517 | 3,864 | 10,401 |
| NeuronSpark 1.3B | 706.2 | 4,035.6 | 10,866.3 |
| NeuronSpark ÷ Transformer | 1.37× | 1.04× | 1.04× |

**Training.**  One update of 8 × 1,024 tokens (forward, backward, gradient clipping, AdamW), with and without
activation recomputation; tokens per second and time per update.  NeuronSpark: the training step of
[NeuronSpark-Trainer](https://github.com/Brain2nd/NeuronSpark-Trainer), captured as a CUDA graph; with activation
recomputation it recomputes its dendritic neuron layers in the backward pass.  Transformer: its fastest measured
stack: Hugging Face Llama, full-graph `torch.compile`, bf16 compute with fp32 master weights, Transformer Engine
FusedAdam.

| tok/s (ms / update) | with activation recomputation | without |
|---|---|---|
| Transformer 1.3B (`torch.compile` + TE FusedAdam) | 79,387 (103.1 ms) | 94,546 (86.6 ms) |
| NeuronSpark 1.3B | 71,977 (113.8 ms) | 81,820 (100.1 ms) |
| NeuronSpark ÷ Transformer | 0.91× | 0.87× |

The speed tables are updated with every operator improvement.

## Operator families

`neuronspark/ops` has one file per operator family.  Each family provides a public
function and a pure-PyTorch reference `*_ref` with the same signature.  Kernels are registered as `torch.library`
custom ops.  `neuronspark/ops/registry.py` lists every operator with its signature and the code paths that use it.
`NeuronSparkLMHeadModel(config, impl="ref")` builds the whole model on the references.

| family | file | used in |
|---|---|---|
| linear with fp32 weight gradient (few-feature decode products in one kernel; on the GB10 its bf16 products) | `ops/linear.py`, `ops/triton/{linear_small_n,wgrad,linear_gemm}.py` | train, prefill, decode |
| dendritic integration (chunked scan) + somatic release | `ops/dendritic_combined.py`, `ops/triton/dendritic_{chunk,states,scan,glue,soma}.py`, `ops/gluon/dendritic_{chunk_states,dstates,dda,chunk_scan_fwd,chunk_scan_dx}.py` | train |
| dendritic integration, prefill | `ops/dendritic_prefill.py`, `ops/triton/dendritic_chunk.py`, `ops/gluon/dendritic_chunk_states.py` | prefill |
| synaptic filter (conv), norms, residual | `ops/triton/dendritic_{conv,prenorm,gated_norm,residual}.py` | train, prefill |
| dendritic neuron step | `ops/triton/dendritic_step.py` | decode |
| PLIF neurons | `ops/triton/plif.py`, `ops/gluon/plif_k1_bwd.py` | train, prefill |
| hippocampal recall (pool attention) | `ops/pool_read.py`, `ops/gluon/pool_read_{fwd,bwd,tile}.py`, `ops/triton/pool_read.py`, `ops/triton/hippo_{heads,rope,norms,residual}.py` | train |
| hippocampal slot rings, extra queries | `ops/triton/pool_ring.py`, `ops/triton/xq_query.py` | prefill, decode |
| short conv | `ops/triton/short_conv.py` | train, prefill, decode |
| cumulative sums | `ops/triton/cumsum.py` | train, prefill |
| product-key memory | `ops/triton/pkm_{topk,read}.py` | train, prefill, decode |
| lexical read, copy statistics, value residual | `ops/triton/{lex_read,copy_stats,vr_mix}.py` | prefill |
| copy-switch loss | `ops/triton/copy_switch.py` | train |
| readout balance | `ops/triton/balance_add.py` | scoring, prefill, decode |
| readout balance + cross entropy | `ops/triton/lm_tail.py` | train |

The dendritic and recall kernels under `ops/gluon/` use tcgen05 and tensor memory (B200, GB300).  On the GB10 their
operators launch Triton kernels of the same expressions and rounding points: `ops/triton/dendritic_{states,scan}.py`
(the chunk states, the chunk scan and their backward) and `ops/triton/pool_read.py` (the recall and its backward).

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

`hf_kernels/b200`: the 81 operators of `main` with the kernels of the B200 and the GB300; `hf_kernels/gb300`: the 51
operators of tag `gb300-operators-20261116`.  `hf_kernels/README.md` describes the packages; the `TABLE.md` of each
set lists how every package was checked on a B200.  The kernels of the GB10 are in the `neuronspark` package only.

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
  year={2027},
  url={https://arxiv.org/abs/2612.06681}
}
```

## License

CC BY-NC-SA 4.0 (see `LICENSE`).  Third-party code is listed in `NOTICE`.
