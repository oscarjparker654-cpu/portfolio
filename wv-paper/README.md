# $W_V$ Experts: per-group value matrices in MoE language models

Paper: [paper.pdf](paper.pdf)

In a transformer every token uses the same value matrix $W_V$. This project gives each group of characters its own value matrix ("WVs") inside Mixture-of-Experts language models, and pays for them by removing a few experts, so every comparison has the same total weights and the same compute.

## Main results

Held-out loss, plain MoE vs. MoE + WVs (same weights, same data, same order):

| Comparison | Gain |
|---|---|
| Main model (~110M weights) | 1.0% |
| 2x wider / 2x deeper | 1.0% / 1.1% |
| 4x experts (WVs at 10%) | 1.3% |
| Small experts / 4x small experts | 1.6% / 1.8% |
| 1,024-token BPE | 1.0% |

- WVs were better in every comparison, from about 110M to 450M weights.
- The main WV model was about as good as a plain model with twice the experts.
- Fixed character groups worked better than letting a router choose the WV.
- The gain was smaller with a shared expert (0.55%) and with a 5,120-token vocabulary (0.35%, shorter run).

## Setup

Width 384, 9 layers, context 512, RoPE, QK-norm, top-2 MoE, AdamW, 135k steps (1.1B characters), bf16. Over 30 training runs on NVIDIA A100 GPUs on a university SLURM cluster.

## Who did what

- **Mine:** the WV idea, the first PyTorch implementation, and the first experiments with WVs on my own RTX 3070.
- **Done with an AI coding assistant (Claude):** the SLURM job scripts for the university cluster, and optimising my PyTorch training code so it ran efficiently for the larger A100 runs.
