# mla-moe-gpt

A small GPT built from scratch in PyTorch with DeepSeek-V2/V3 architecture ideas, trained on FineWeb, with LoRA/QLoRA fine-tuning and an eval harness.

## Architecture

- **Multi-head Latent Attention (MLA):** keys and values are compressed into a small latent with decoupled RoPE. The KV cache stores only the latent plus one shared RoPE key per token (~7x smaller than standard attention).
- **Absorbed decoding:** at generation time, attention runs directly on the cached latent without expanding K/V.
- **Mixture of Experts:** shared + fine-grained routed SwiGLU experts, sigmoid top-k routing, aux-loss-free load balancing.
- **Multi-token prediction:** extra training-only heads predicting further-ahead tokens.
- RMSNorm, SwiGLU, tied embeddings, document masking with flex attention.
- Muon optimizer, optional FP8 training, multi-GPU DDP on Modal.

| Preset | Params |
|---|---|
| `tiny` | ~16M |
| `125m` | ~116M |
| `125m-moe` | ~386M total, ~113M active per token |
| `350m` | ~350M |

## Results

`125m-moe` trained on FineWeb, checkpoint at step 4000:

| Metric | Value |
|---|---|
| Validation loss | 3.058 |
| HellaSwag acc | 0.290 |
| HellaSwag acc_norm | 0.302 |

## Decisions

- **MLA over standard attention:** much smaller KV cache at inference.
- **Aux-loss-free balancing:** a per-expert bias steers routing instead of an auxiliary loss term that competes with the main objective.
- **New features off by default:** MoE, MTP and FP8 are flags, so each can be turned on independently of the plain baseline.
- **Grouped GEMM for experts on CUDA:** all experts run in one kernel call per weight, with a simple looped fallback on CPU/MPS.
