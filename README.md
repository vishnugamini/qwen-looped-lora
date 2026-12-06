# LoRA with loops in Qwen3

PyTorch code for LoRA fine-tuning Qwen3-0.6B with repeated transformer layers.

The task is bAbI QA3, where the model reads a short story and answers a question that needs three supporting facts.

## What repeats

Layers 11 through 14 repeat before the model continues to layer 15. The rest of the model runs once. One loop is the ordinary model.

```text
layers 1–10 → [layers 11–14] × loops → layers 15–28 → answer
```

Each loop uses the same layer objects and the same LoRA adapters. Nothing is copied into a new set of weights. With two loops, the model applies 32 layers in total. With ten, it applies 64.

Qwen's original weights stay frozen. Only rank-8 LoRA matrices on the query and value projections in all 28 original layers are trained, about 1.15 million parameters. The adapter update is `2 × B(A(x))`. Gradients travel through every loop. The KV cache is disabled throughout training and evaluation.

## Run it

I ran training on an NVIDIA RTX PRO 6000 Blackwell with 96 GB of memory, using Python 3.12, PyTorch 2.15.0+cu132 and Transformers 5.25.1. CPU mode is available for checking the code. The commands below default to CUDA.

Create an environment, install the PyTorch build for your machine, then install the other dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0
pip install -r requirements.txt
python download_model.py
python prepare_babi.py
python -m unittest discover -s tests -v
```

The model download is pinned to a specific Qwen checkpoint. The data script downloads the existing bAbI archive, checks its checksum, and splits the official training set by story with seed 42. That gives 9,000 training examples and 1,000 validation examples. The original 1,000-example test set stays separate.

To check the full model's weight sharing, causal masking, frozen weights and adapter reload:

```bash
python run.py --mode verify --out runs/verification
```

Then train one ordinary model and one with two loops, one after the other:

```bash
python compare.py --loops 1 2 --out runs/comparison
python plot.py runs/comparison
```

For the complete sweep, use `--loops 1 2 3 4 5 6 7 8 9 10`. Each run starts from the same pretrained checkpoint and adapter initialization, sees the same examples in the same order, and trains for one epoch. Existing output directories are refused so a new run won't overwrite an old one.

You can also run a single configuration:

```bash
python run.py --mode epoch --loops 3 --out runs/three-loops
python run.py --mode eval --loops 3 \
  --adapter runs/three-loops/last-adapters.pt \
  --out runs/three-loops/validation.json
```

Use the same loop count when loading an adapter. These checkpoints contain the custom adapter tensors used by this runner, rather than a PEFT export. Training settings and data hashes are written to `config.json` beside each adapter.

## How the comparison works

The bAbI runs use batch size 8, so each epoch has 1,125 optimizer steps. AdamW uses a learning rate of 0.0001, no weight decay, and gradient clipping at 1. Loss covers the answer and end-of-answer token. Prompt tokens and padding don't contribute to it.

Evaluation uses Qwen's chat template with thinking disabled, greedy decoding, and an eight-token answer budget. Answers are compared after trimming whitespace and ignoring case. The final adapter is evaluated after the epoch. There isn't checkpoint selection within the epoch.

Matching examples, optimizer steps and trainable parameters doesn't match compute. More loops mean more work in both the forward and backward directions. Training timing excludes loading, tokenization and two warmup steps. The adapters and optimizer are reset after warmup.

`--mode bench --steps 20` measures batches across the range of sequence lengths, including the longest batch. `--grad-checkpoint` trades extra computation for less activation memory. To evaluate the original model without adapters, use `--mode eval --no-lora` with the loop count you want to check.
