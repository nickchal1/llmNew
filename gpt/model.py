"""
A modern small GPT:
  - Multi-head Latent Attention (MLA, from DeepSeek-V2) with decoupled RoPE
  - KV cache that stores only the compressed latent + one shared RoPE key per token
  - "absorbed" decoding: attention runs directly on the cached latent, never expanding K/V
  - RMSNorm, SwiGLU feed-forward, tied input/output embeddings
  - optional multi-token prediction (DeepSeek-V3) as an extra training signal
  - optional DeepSeek-V3 Mixture of Experts: shared + fine-grained routed experts, aux-loss-free balancing
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from muon import Muon

_compiled_flex_attention = None


USE_FLEX = None   # None = flex attention on CUDA, dense SDPA mask elsewhere; tests can force True


@torch.compiler.disable
def _doc_block_mask(doc):
    """
    sparse document mask for flex_attention. Built outside the compiled graph: Inductor can't lower a
    mask_mod that reads a tensor computed inside the same graph, so `doc` must arrive as a real tensor.
    """
    B, T = doc.shape
    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (doc[b, kv_idx] == doc[b, q_idx])
    return create_block_mask(mask_mod, B, None, T, T, device=doc.device)


def _flex(q, k, v, block_mask, scale):
    """flex_attention is only fast when compiled; compile it once, on first use"""
    global _compiled_flex_attention
    if _compiled_flex_attention is None:
        _compiled_flex_attention = torch.compile(flex_attention, dynamic=False)
    return _compiled_flex_attention(q, k, v, block_mask=block_mask, scale=scale)


@dataclass
class GPTConfig:
    vocab_size: int = 50304      # GPT-2's 50257 padded up to a multiple of 64 (faster matmuls)
    max_seq_len: int = 512
    n_layer: int = 8
    n_head: int = 8
    d_model: int = 512
    # MLA dimensions
    q_lora_rank: int = 256       # queries are compressed to this size, then expanded (0 = no compression)
    kv_lora_rank: int = 128      # keys/values are compressed to this size: this is what gets cached
    qk_nope_dim: int = 48        # per-head query/key dims without position info
    qk_rope_dim: int = 16        # per-head query/key dims that carry rotary position info
    v_dim: int = 64              # per-head value dims
    ffn_hidden: int = 0          # SwiGLU hidden size; 0 = ~8/3 * d_model rounded to a multiple of 64
    dropout: float = 0.0
    rope_theta: float = 10000.0
    doc_mask: bool = False       # training: tokens only attend within their own document (split at eot_token)
    eot_token: int = 50256       # GPT-2's <|endoftext|>
    # multi-token prediction (DeepSeek-V3): extra training-only modules predicting 2..mtp_depth+1 tokens ahead
    mtp_depth: int = 0
    mtp_weight: float = 0.3
    # Mixture of Experts (0 routed experts = dense SwiGLU everywhere)
    n_routed_experts: int = 0
    n_shared_experts: int = 1    # always-on experts every token goes through
    n_active_experts: int = 2    # routed experts chosen per token (top-k)
    moe_hidden: int = 0          # per-expert hidden size; 0 = split ffn_hidden over the active + shared experts
    n_dense_layers: int = 1      # the first layers keep a dense SwiGLU
    moe_bias_update_rate: float = 1e-3

    def __post_init__(self):
        if self.ffn_hidden == 0:
            self.ffn_hidden = 64 * round(8 * self.d_model / 3 / 64)
        if self.n_routed_experts > 0 and self.moe_hidden == 0:
            # active compute per token ~ one dense SwiGLU
            self.moe_hidden = 64 * max(1, round(self.ffn_hidden / (self.n_active_experts + self.n_shared_experts) / 64))


# qk head dim (nope + rope) equals v_dim so fused flash attention can be used
PRESETS = {
    # ~16M total, mostly embedding: for testing on a laptop
    "tiny": dict(n_layer=4, n_head=4, d_model=256, q_lora_rank=128, kv_lora_rank=64,
                 qk_nope_dim=48, qk_rope_dim=16, v_dim=64),
    # ~116M total (GPT-2 small scale)
    "125m": dict(n_layer=12, n_head=12, d_model=768, q_lora_rank=384, kv_lora_rank=256,
                 qk_nope_dim=48, qk_rope_dim=16, v_dim=64),
    # same attention as 125m; 32 experts of hidden 384, 4 routed + 1 shared active:
    # ~113M active params per token (like 125m), ~386M total
    "125m-moe": dict(n_layer=12, n_head=12, d_model=768, q_lora_rank=384, kv_lora_rank=256,
                     qk_nope_dim=48, qk_rope_dim=16, v_dim=64,
                     n_routed_experts=32, n_shared_experts=1, n_active_experts=4, n_dense_layers=1),
    # ~350M total (GPT-2 medium scale)
    "350m": dict(n_layer=24, n_head=16, d_model=1024, q_lora_rank=512, kv_lora_rank=256,
                 qk_nope_dim=48, qk_rope_dim=16, v_dim=64),
}


class RMSNorm(nn.Module):
    """LayerNorm without the mean subtraction or bias: cheaper, works as well"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight).to(dtype)


def precompute_rope(dim, max_seq_len, theta):
    """cos/sin tables for rotary position embeddings, shape (max_seq_len, dim // 2)"""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    angles = torch.outer(t, freqs)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """rotate pairs of dims by a position-dependent angle. x: (..., T, dim), cos/sin: (T, dim // 2)"""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class KVCache:
    """
    Per-layer cache for MLA. A standard transformer caches full K and V:
        2 * n_head * head_dim numbers per token per layer (1024 with these settings)
    MLA caches the compressed latent plus one shared RoPE key:
        kv_lora_rank + qk_rope_dim numbers per token per layer (144 here, ~7x smaller)
    """
    def __init__(self, cfg, batch_size, device, dtype):
        self.c_kv = torch.zeros(batch_size, cfg.max_seq_len, cfg.kv_lora_rank, device=device, dtype=dtype)
        self.k_rope = torch.zeros(batch_size, cfg.max_seq_len, cfg.qk_rope_dim, device=device, dtype=dtype)

    def update(self, start_pos, c_kv, k_rope):
        T = c_kv.shape[1]
        self.c_kv[:, start_pos:start_pos + T] = c_kv
        self.k_rope[:, start_pos:start_pos + T] = k_rope
        end = start_pos + T
        return self.c_kv[:, :end], self.k_rope[:, :end]


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.n_head
        self.qk_head_dim = cfg.qk_nope_dim + cfg.qk_rope_dim
        self.scale = self.qk_head_dim ** -0.5

        # queries: x -> (optional low-rank bottleneck) -> per-head [nope | rope] parts
        if cfg.q_lora_rank > 0:
            self.wq_a = nn.Linear(cfg.d_model, cfg.q_lora_rank, bias=False)
            self.q_norm = RMSNorm(cfg.q_lora_rank)
            self.wq_b = nn.Linear(cfg.q_lora_rank, H * self.qk_head_dim, bias=False)
        else:
            self.wq = nn.Linear(cfg.d_model, H * self.qk_head_dim, bias=False)

        # keys/values: x -> small latent c_kv (cached) and one shared rope key (cached)
        self.wkv_a = nn.Linear(cfg.d_model, cfg.kv_lora_rank + cfg.qk_rope_dim, bias=False)
        self.kv_norm = RMSNorm(cfg.kv_lora_rank)
        # latent -> per-head no-position keys and values (W_uk and W_uv stacked)
        self.wkv_b = nn.Linear(cfg.kv_lora_rank, H * (cfg.qk_nope_dim + cfg.v_dim), bias=False)

        self.wo = nn.Linear(H * cfg.v_dim, cfg.d_model, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def _queries(self, x):
        B, T, _ = x.shape
        q = self.wq_b(self.q_norm(self.wq_a(x))) if self.cfg.q_lora_rank > 0 else self.wq(x)
        q = q.view(B, T, self.cfg.n_head, self.qk_head_dim).transpose(1, 2)  # (B, H, T, qk_head_dim)
        return q.split([self.cfg.qk_nope_dim, self.cfg.qk_rope_dim], dim=-1)

    def forward(self, x, cos, sin, cache=None, start_pos=0, doc_mask=None):
        cfg = self.cfg
        B, T, _ = x.shape
        H = cfg.n_head

        q_nope, q_rope = self._queries(x)
        q_rope = apply_rope(q_rope, cos, sin)

        c_kv, k_rope = self.wkv_a(x).split([cfg.kv_lora_rank, cfg.qk_rope_dim], dim=-1)
        c_kv = self.kv_norm(c_kv)                    # (B, T, kv_lora_rank)
        k_rope = apply_rope(k_rope, cos, sin)        # (B, T, qk_rope_dim), shared by all heads

        if cache is not None:
            c_kv, k_rope = cache.update(start_pos, c_kv, k_rope)   # now covers all positions so far

        if cache is not None and T == 1:
            out = self._absorbed_attention(q_nope, q_rope, c_kv, k_rope)
        else:
            out = self._expanded_attention(q_nope, q_rope, c_kv, k_rope, start_pos, doc_mask)

        out = out.transpose(1, 2).reshape(B, T, H * cfg.v_dim)
        return self.resid_drop(self.wo(out))

    def _expanded_attention(self, q_nope, q_rope, c_kv, k_rope, start_pos, doc_mask=None):
        """training / prompt prefill: rebuild full per-head K and V from the latent, use fused attention"""
        cfg = self.cfg
        B, S, _ = c_kv.shape
        T = q_nope.shape[2]
        H = cfg.n_head

        kv = self.wkv_b(c_kv).view(B, S, H, cfg.qk_nope_dim + cfg.v_dim).transpose(1, 2)
        k_nope, v = kv.split([cfg.qk_nope_dim, cfg.v_dim], dim=-1)
        k_rope = k_rope.unsqueeze(1).expand(B, H, S, cfg.qk_rope_dim)

        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope], dim=-1)

        if isinstance(doc_mask, BlockMask):
            # CUDA: sparse block mask, fully masked blocks are skipped (flex_attention has no dropout)
            return _flex(q, k, v, doc_mask, self.scale)
        if doc_mask is not None:
            mask, is_causal = doc_mask, False        # dense (B, 1, T, T) fallback for CPU/MPS
        elif start_pos == 0:
            mask, is_causal = None, T > 1
        else:
            # new queries sit at positions start_pos..start_pos+T-1 and may see every key up to themselves
            q_pos = torch.arange(start_pos, start_pos + T, device=q.device)
            mask = torch.arange(S, device=q.device)[None, :] <= q_pos[:, None]
            is_causal = False
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=is_causal,
            dropout_p=cfg.dropout if self.training else 0.0, scale=self.scale)

    def _absorbed_attention(self, q_nope, q_rope, c_kv, k_rope):
        """
        single-token decoding straight from the cached latent.
        score_nope = q_nope . (W_uk c) = (W_uk^T q_nope) . c   -> fold W_uk into the query
        output     = W_uv (sum_s p_s c_s)                      -> apply W_uv after the weighted sum
        so per-head K and V for the whole history are never materialized.
        """
        cfg = self.cfg
        H = cfg.n_head
        w = self.wkv_b.weight.view(H, cfg.qk_nope_dim + cfg.v_dim, cfg.kv_lora_rank)
        w_uk, w_uv = w.split([cfg.qk_nope_dim, cfg.v_dim], dim=1)   # (H, nope, r), (H, v, r)

        q_latent = torch.einsum("bhtd,hdr->bhtr", q_nope, w_uk)     # query moved into latent space
        scores = (torch.einsum("bhtr,bsr->bhts", q_latent, c_kv)
                  + torch.einsum("bhtd,bsd->bhts", q_rope, k_rope)) * self.scale
        probs = F.softmax(scores.float(), dim=-1).type_as(c_kv)      # T == 1 and all keys are in the past: no mask
        ctx = torch.einsum("bhts,bsr->bhtr", probs, c_kv)            # weighted sum of latents
        return torch.einsum("bhtr,hvr->bhtv", ctx, w_uv)             # expand to values once


class SwiGLU(nn.Module):
    """gated feed-forward used by LLaMA/DeepSeek: silu(x W1) * (x W3), then W2"""
    def __init__(self, cfg: GPTConfig, hidden=None):
        super().__init__()
        hidden = hidden or cfg.ffn_hidden
        self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


GROUP_ALIGN = 16   # grouped GEMM wants each expert's row block to start on a multiple of 16 rows


class MoE(nn.Module):
    """
    DeepSeek-V3 feed-forward: shared expert(s) every token uses + many small routed experts, top-k per token.
    Routing: sigmoid affinity per expert; a per-expert bias (not learned by gradients) only affects which
    experts are picked. After each optimizer step the bias is nudged up for under-used experts and down
    for over-used ones, which balances load without an auxiliary loss.
    """
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        E, D, H = cfg.n_routed_experts, cfg.d_model, cfg.moe_hidden
        self.router = nn.Linear(D, E, bias=False)
        self.register_buffer("expert_bias", torch.zeros(E))
        self.register_buffer("expert_load", torch.zeros(E), persistent=False)  # tokens routed since last update
        # experts stacked into 3-D weights (expert, in, out) so they run as one grouped matmul
        self.w1 = nn.Parameter(torch.randn(E, D, H) * 0.02)
        self.w3 = nn.Parameter(torch.randn(E, D, H) * 0.02)
        self.w2 = nn.Parameter(torch.randn(E, H, D) * 0.02)
        self.shared = SwiGLU(cfg, cfg.n_shared_experts * H) if cfg.n_shared_experts > 0 else None
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        cfg = self.cfg
        shape = x.shape
        x = x.reshape(-1, shape[-1])                                    # (N, D)
        N, E, k = x.shape[0], cfg.n_routed_experts, cfg.n_active_experts

        scores = torch.sigmoid(self.router(x).float())                  # (N, E)
        _, idx = torch.topk(scores + self.expert_bias, k, dim=-1)       # bias only steers the choice
        gates = scores.gather(-1, idx)
        gates = gates / gates.sum(-1, keepdim=True)                     # (N, k)

        # sort the N*k (token, expert) pairs by expert so each expert's tokens are contiguous
        flat_idx = idx.flatten()
        order = flat_idx.argsort()
        token_ids = order // k
        counts = torch.zeros(E, device=x.device, dtype=torch.long).scatter_add_(0, flat_idx, torch.ones_like(flat_idx))
        if self.training:
            self.expert_load += counts.to(self.expert_load.dtype)

        xs = x[token_ids]                                               # (N*k, D)
        w1, w3, w2 = self.expert_weights(x.dtype)
        if x.is_cuda and hasattr(torch, "_grouped_mm"):
            ys = self._grouped_experts(xs, counts, flat_idx[order], w1, w3, w2)
        else:
            ys = self._looped_experts(xs, counts, w1, w3, w2)
        ys = ys * gates.flatten()[order].unsqueeze(-1).to(ys.dtype)

        out = torch.zeros_like(x).index_add_(0, token_ids, ys.to(x.dtype))   # sum each token's k experts
        out = self.drop(out)
        if self.shared is not None:
            out = out + self.shared(x)
        return out.view(shape)

    def expert_weights(self, dtype=None):
        """
        stacked (w1, w3, w2). Normally the parameters themselves; after QLoRA quantization (lora.py) they are
        frozen NF4 stores (w1_nf4, ...) dequantized on the fly
        """
        if hasattr(self, "w1_nf4"):
            return tuple(getattr(self, f"{n}_nf4").dequantize(dtype) for n in ("w1", "w3", "w2"))
        return self.w1, self.w3, self.w2

    def _looped_experts(self, xs, counts, w1, w3, w2):
        """reference path for CPU/MPS: one small matmul chain per expert"""
        outs, start = [], 0
        xs = xs.to(w1.dtype)
        for e, c in enumerate(counts.tolist()):
            seg = xs[start:start + c]
            outs.append((F.silu(seg @ w1[e]) * (seg @ w3[e])) @ w2[e])
            start += c
        return torch.cat(outs)

    def _grouped_experts(self, xs, counts, sorted_expert, w1, w3, w2):
        """
        all experts in one grouped GEMM per weight. Each expert's rows are padded to a multiple of
        GROUP_ALIGN inside a buffer of fixed size (N*k + E*GROUP_ALIGN), so shapes stay static for torch.compile.
        """
        E = self.cfg.n_routed_experts
        M = xs.shape[0]
        padded = (counts + GROUP_ALIGN - 1) // GROUP_ALIGN * GROUP_ALIGN
        padded_start = torch.cumsum(padded, 0) - padded
        start = torch.cumsum(counts, 0) - counts
        # destination row of each sorted pair: its expert's padded start + its rank within the expert
        rank = torch.arange(M, device=xs.device) - start[sorted_expert]
        dest = padded_start[sorted_expert] + rank
        offs = torch.cumsum(padded, 0).to(torch.int32)

        dtype = torch.bfloat16   # grouped GEMM kernels run in bf16
        buf = xs.new_zeros(M + E * GROUP_ALIGN, xs.shape[1], dtype=dtype)
        buf[dest] = xs.to(dtype)
        h = F.silu(torch._grouped_mm(buf, w1.to(dtype), offs=offs)) * torch._grouped_mm(buf, w3.to(dtype), offs=offs)
        y = torch._grouped_mm(h, w2.to(dtype), offs=offs)
        return y[dest]

    @torch.no_grad()
    def update_bias(self):
        """aux-loss-free balancing: raise the bias of under-loaded experts, lower over-loaded ones"""
        load = self.expert_load
        imbalance = load.max() / load.mean().clamp(min=1)
        self.expert_bias += self.cfg.moe_bias_update_rate * torch.sign(load.mean() - load)
        load.zero_()
        return imbalance


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_id=0):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = MultiHeadLatentAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        use_moe = cfg.n_routed_experts > 0 and layer_id >= cfg.n_dense_layers
        self.ffn = MoE(cfg) if use_moe else SwiGLU(cfg)

    def forward(self, x, cos, sin, cache=None, start_pos=0, doc_mask=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, start_pos, doc_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MTPModule(nn.Module):
    """
    one multi-token prediction depth: combine the previous depth's hidden state at position i
    with the embedding of the token k ahead, then one more block; the shared head predicts token k+1 ahead
    """
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.hidden_norm = RMSNorm(cfg.d_model)
        self.emb_norm = RMSNorm(cfg.d_model)
        self.proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.block = Block(cfg, layer_id=cfg.n_layer)   # past n_dense_layers: uses MoE when the model does

    def forward(self, h, emb, cos, sin, doc_mask=None):
        x = self.proj(torch.cat([self.hidden_norm(h), self.emb_norm(emb)], dim=-1))
        return self.block(x, cos, sin, doc_mask=doc_mask)


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight   # weight tying: same matrix reads and writes tokens
        self.mtp = nn.ModuleList([MTPModule(cfg) for _ in range(cfg.mtp_depth)])   # empty when mtp_depth=0
        self.last_losses = {}

        cos, sin = precompute_rope(cfg.qk_rope_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # scale down the layers that write into the residual stream so it doesn't grow with depth
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w2.weight") or name.endswith("ffn.w2"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self):
        """params used per token: routed experts count only k of n"""
        cfg = self.cfg
        # counted from the config, so this also works once the experts are quantized (no longer Parameters)
        per_moe = 3 * cfg.n_routed_experts * cfg.d_model * cfg.moe_hidden
        inactive = per_moe * sum(isinstance(m, MoE) for m in self.modules())
        return self.num_params() - inactive + inactive * cfg.n_active_experts // max(1, cfg.n_routed_experts)

    @torch.no_grad()
    def update_moe_bias(self):
        """call after each optimizer step; returns the mean max/mean expert load (1.0 = perfectly balanced)"""
        stats = [m.update_bias() for m in self.modules() if isinstance(m, MoE)]
        return torch.stack(stats).mean() if stats else None

    def forward(self, idx, targets=None, caches=None, start_pos=0):
        B, T = idx.shape
        assert start_pos + T <= self.cfg.max_seq_len, "sequence longer than max_seq_len"
        cos = self.rope_cos[start_pos:start_pos + T]
        sin = self.rope_sin[start_pos:start_pos + T]

        doc_mask = None
        if self.cfg.doc_mask and caches is None and start_pos == 0:
            doc_mask = self._doc_mask(idx)

        x = self.drop(self.tok_emb(idx))
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, caches[i] if caches is not None else None, start_pos, doc_mask)
        h = x   # pre-norm hidden state, fed to the MTP modules
        x = self.norm(x)

        if targets is None:
            return self.lm_head(x[:, -1:, :]), None   # inference only needs the last position
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.reshape(-1))

        # MTP only while training, so eval loss is always the plain next-token loss
        if self.mtp and self.training:
            mtp_losses = []
            for k, mtp in enumerate(self.mtp, start=1):
                L = T - k
                # targets[:, j] is token j+1: embed token i+k, predict token i+k+1
                mtp_mask = self._doc_mask(idx[:, :L]) if doc_mask is not None else None
                h = mtp(h[:, :L], self.tok_emb(targets[:, k - 1:k - 1 + L]), cos[:L], sin[:L], mtp_mask)
                mtp_logits = self.lm_head(self.norm(h))
                mtp_losses.append(F.cross_entropy(mtp_logits.reshape(-1, mtp_logits.size(-1)).float(),
                                                  targets[:, k:k + L].reshape(-1)))
            mtp_loss = torch.stack(mtp_losses).mean()
            self.last_losses = {"main": loss.detach(), "mtp": mtp_loss.detach()}
            loss = loss + self.cfg.mtp_weight * mtp_loss
        return logits, loss

    def _doc_mask(self, idx):
        """causal mask that also blocks attention across documents packed into one sequence"""
        B, T = idx.shape
        is_eot = (idx == self.cfg.eot_token).int()
        doc = torch.cumsum(is_eot, dim=1) - is_eot   # an eot token belongs to the document it ends
        if USE_FLEX if USE_FLEX is not None else idx.device.type == "cuda":
            return _doc_block_mask(doc)
        causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
        return (causal & (doc[:, :, None] == doc[:, None, :]))[:, None]   # (B, 1, T, T)

    def configure_optimizers(self, lr, weight_decay, betas, fused=False):
        """
        Muon for the matrices inside the transformer blocks (and MTP modules),
        AdamW for the embedding (tied with the output head) and the norm weights.
        MoE: stacked (expert, in, out) weights go to Muon, which orthogonalizes each expert's matrix separately;
        the router goes to AdamW, since it's a small classifier over experts (like the output head), not a hidden map.
        """
        matrices = [p for n, p in self.named_parameters()
                    if n.startswith(("blocks.", "mtp.")) and p.dim() >= 2 and ".router." not in n]
        embed = [self.tok_emb.weight] + [p for n, p in self.named_parameters() if ".router." in n]
        norms = [p for p in self.parameters() if p.dim() < 2]
        assert len(matrices) + len(embed) + len(norms) == len(list(self.parameters()))
        muon = Muon(matrices, lr=lr, weight_decay=weight_decay)
        # fused: one CUDA kernel updates all parameters instead of a loop of small ones
        adamw = torch.optim.AdamW([{"params": embed, "weight_decay": weight_decay},
                                   {"params": norms, "weight_decay": 0.0}],
                                  lr=lr, betas=betas, fused=fused)
        return [muon, adamw]

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, use_cache=True, stop_token=None):
        """
        with use_cache: run the prompt once (prefill), then feed one token at a time,
        reusing each layer's cached latents instead of recomputing the whole sequence.
        """
        B = idx.shape[0]
        max_new_tokens = min(max_new_tokens, self.cfg.max_seq_len - idx.shape[1])
        caches = None
        if use_cache:
            dtype = self.tok_emb.weight.dtype
            caches = [KVCache(self.cfg, B, idx.device, dtype) for _ in range(self.cfg.n_layer)]

        pos = 0
        x = idx
        for _ in range(max_new_tokens):
            if use_cache:
                logits, _ = self(x, caches=caches, start_pos=pos)
                pos += x.shape[1]
            else:
                logits, _ = self(idx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            next_tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
            x = next_tok
            if stop_token is not None and (next_tok == stop_token).all():
                break
        return idx
