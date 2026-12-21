"""
LoRA and QLoRA adapters for the MLA GPT. Pure PyTorch, no bitsandbytes/peft, so it runs on CUDA, MPS and CPU.

LoRA (Hu et al., 2021): freeze the base weight W and learn a low-rank update
    y = x W^T + (alpha / r) * x A^T B^T          A: (r, in) random init, B: (out, r) zeros
so the adapted model starts out identical to the base model.

QLoRA (Dettmers et al., 2023): same adapters, but the frozen base weights are stored in 4-bit NormalFloat (NF4)
with one absmax scale per 64 weights; the scales are themselves quantized to int8 ("double quantization").
Weights are dequantized on the fly inside each forward pass; gradients only flow into A and B.
Here every frozen linear inside the blocks is stored in NF4 and, by default, the stacked MoE expert weights too
(they are ~80% of the 125m-moe parameters). The tied embedding/lm_head, router and norms stay in full precision.

Typical use:
    model = load_model(ckpt_path, device, lora=LoRAConfig(r=16, quantize="nf4"))   # QLoRA
    ... train only [p for p in model.parameters() if p.requires_grad] ...
    save_adapter("adapter.pt", model, ...)                                        # a few MB
    model = load_model(ckpt_path, device, adapter="adapter.pt")                   # base + adapter
    merged = merge_lora(load_model(ckpt_path, "cpu", adapter="adapter.pt"))        # plain GPT checkpoint

Extending: targets are regexes over module names (e.g. "blocks.*.attn.wkv_b"), so new layers are picked up by name.
For another adapter type, subclass LoRALinear and override delta(); everything else (freezing, saving,
loading, merging) works on any module that exposes `lora_parameters()` and `delta_weight()`.
"""
import glob
import math
import os
import re
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GPT, GPTConfig, MoE

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- NF4 quantization

# the 16 NF4 levels: quantiles of a standard normal, rescaled to [-1, 1], with an exact zero (QLoRA, Appendix E)
NF4_LEVELS = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0])


class NF4Weight(nn.Module):
    """
    A frozen tensor stored as packed 4-bit NF4 codes (2 per byte) + blockwise absmax scales.
    Memory: 0.5 byte/weight + ~1/64 byte of int8 scale + 4/256/64 bytes of fp32 second-level scale
    ~= 0.52 bytes/weight vs 4 (fp32) or 2 (bf16).
    """
    def __init__(self, w: torch.Tensor, block_size=64, double_quant=True, dq_block_size=256):
        super().__init__()
        self.shape = tuple(w.shape)
        self.numel = w.numel()
        self.block_size = block_size
        self.double_quant = double_quant
        flat = w.detach().float().flatten()
        pad = (-flat.numel()) % (2 * block_size)
        blocks = F.pad(flat, (0, pad)).view(-1, block_size)
        absmax = blocks.abs().amax(dim=1).clamp(min=1e-12)
        levels = NF4_LEVELS.to(flat.device)
        # nearest level via the midpoints between levels (cheap, no (N, 16) distance matrix)
        codes = torch.bucketize(blocks / absmax[:, None], (levels[1:] + levels[:-1]) / 2).to(torch.uint8).flatten()
        self.register_buffer("packed", (codes[0::2] << 4) | codes[1::2], persistent=False)
        self.register_buffer("levels", levels, persistent=False)
        if double_quant:
            # second level: absmax - mean, int8 with one fp32 scale per dq_block_size scales
            mean = absmax.mean()
            c = absmax - mean
            pad2 = (-c.numel()) % dq_block_size
            cb = F.pad(c, (0, pad2)).view(-1, dq_block_size)
            s2 = (cb.abs().amax(dim=1) / 127).clamp(min=1e-12)
            self.register_buffer("absmax_q", torch.round(cb / s2[:, None]).to(torch.int8).flatten()[:c.numel()], persistent=False)
            self.register_buffer("absmax_scale", s2, persistent=False)
            self.register_buffer("absmax_mean", mean, persistent=False)
            self.dq_block_size = dq_block_size
        else:
            self.register_buffer("absmax", absmax, persistent=False)

    def _absmax(self):
        if not self.double_quant:
            return self.absmax
        n = self.absmax_q.numel()
        pad = (-n) % self.dq_block_size
        q = F.pad(self.absmax_q.float(), (0, pad)).view(-1, self.dq_block_size)
        return (q * self.absmax_scale[:, None]).flatten()[:n] + self.absmax_mean

    def dequantize(self, dtype=None):
        codes = torch.stack([self.packed >> 4, self.packed & 0xF], dim=-1).flatten().long()
        w = self.levels[codes].view(-1, self.block_size) * self._absmax()[:, None]
        w = w.flatten()[:self.numel].view(self.shape)
        return w.to(dtype) if dtype is not None else w

    def nbytes(self):
        return sum(b.numel() * b.element_size() for b in self.buffers())

    def extra_repr(self):
        return f"shape={self.shape}, block={self.block_size}, double_quant={self.double_quant}"


def _compute_dtype(x):
    """dtype matmuls will actually run in: the autocast dtype if autocast is on, else the input's dtype"""
    dev = x.device.type
    if torch.is_autocast_enabled(dev):
        return torch.get_autocast_dtype(dev)
    return x.dtype


# ---------------------------------------------------------------- LoRA layer

class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear (or an NF4 copy of its weight). r=0 means "frozen base only, no adapter",
    used to quantize layers that aren't LoRA targets under QLoRA.
    """
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0, quantize=None):
        super().__init__()
        assert base.bias is None, "the model's linears have no bias"
        self.in_features, self.out_features = base.in_features, base.out_features
        self.r = r
        self.scaling = alpha / r if r > 0 else 0.0
        self.merged = False
        if quantize == "nf4":
            self.base_nf4 = NF4Weight(base.weight)
            self.base = None
        else:
            self.base = base
            base.weight.requires_grad_(False)
        if r > 0:
            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=dev))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=dev))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))   # same as nn.Linear's default init
            self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def base_weight(self, dtype=None):
        if self.base is None:
            return self.base_nf4.dequantize(dtype)
        w = self.base.weight
        return w.to(dtype) if dtype is not None else w

    def lora_parameters(self):
        return [self.lora_A, self.lora_B] if self.r > 0 else []

    def delta_weight(self):
        """the full-rank update the adapter represents: (alpha / r) B A, shape (out, in)"""
        return (self.lora_B @ self.lora_A) * self.scaling

    @property
    def weight(self):
        """effective weight (base + update). MLA's absorbed decoding reads wkv_b.weight directly, so it must exist"""
        w = self.base_weight()
        if self.r > 0 and not self.merged:
            w = w + self.delta_weight().to(w.dtype)
        return w

    def forward(self, x):
        y = F.linear(x, self.base_weight(_compute_dtype(x)))
        if self.r > 0 and not self.merged:
            y = y + F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling
        return y

    def extra_repr(self):
        q = "nf4" if self.base is None else "full"
        return f"in={self.in_features}, out={self.out_features}, r={self.r}, scaling={self.scaling:g}, base={q}"


# ---------------------------------------------------------------- applying adapters

DEFAULT_TARGETS = (
    r"blocks\.\d+\.attn\.(wq_a|wq_b|wq|wkv_a|wkv_b|wo)",   # all MLA projections
    r"blocks\.\d+\.ffn\.(w1|w2|w3)",                       # dense SwiGLU layers
    r"blocks\.\d+\.ffn\.shared\.(w1|w2|w3)",               # the MoE shared expert
)
TARGET_PRESETS = {
    "all": DEFAULT_TARGETS,
    "attn": DEFAULT_TARGETS[:1],
    "kv": (r"blocks\.\d+\.attn\.(wkv_a|wkv_b)",),
    "qv": (r"blocks\.\d+\.attn\.(wq_b|wq|wkv_b)",),          # closest to the classic LoRA "q,v" choice under MLA
}


@dataclass
class LoRAConfig:
    r: int = 16
    alpha: float = 32
    dropout: float = 0.05
    targets: tuple = field(default_factory=lambda: DEFAULT_TARGETS)   # regexes, fully matched against module names
    quantize: str | None = None       # None = LoRA, "nf4" = QLoRA
    quantize_experts: bool = True     # under QLoRA, also store the routed MoE experts in NF4

    def __post_init__(self):
        if isinstance(self.targets, str):
            self.targets = TARGET_PRESETS.get(self.targets) or tuple(t for t in self.targets.split(",") if t)
        self.targets = tuple(self.targets)
        assert self.quantize in (None, "nf4"), f"unknown quantization {self.quantize!r}"


def _set_module(root, name, new):
    parent, _, child = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, child, new)


def apply_lora(model: GPT, cfg: LoRAConfig):
    """
    in place: freeze everything, wrap matching linears with LoRA adapters, and under QLoRA store the other
    frozen block linears (and MoE experts) in NF4. Returns the model.
    Quantization runs on whatever device the weights are on; for big models load to CPU first.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    pats = [re.compile(t) for t in cfg.targets]
    matched = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or not name.startswith("blocks."):
            continue
        if any(p.fullmatch(name) for p in pats):
            _set_module(model, name, LoRALinear(mod, cfg.r, cfg.alpha, cfg.dropout, cfg.quantize))
            matched.append(name)
        elif cfg.quantize and ".router" not in name:
            _set_module(model, name, LoRALinear(mod, r=0, quantize=cfg.quantize))   # frozen, 4-bit
    if not matched:
        raise ValueError(f"no linear layer matched LoRA targets {cfg.targets}")
    if cfg.quantize and cfg.quantize_experts:
        for mod in model.modules():
            if isinstance(mod, MoE):
                for n in ("w1", "w3", "w2"):
                    mod.add_module(f"{n}_nf4", NF4Weight(getattr(mod, n)))
                    del mod._parameters[n]
    model.lora_config = cfg
    return model


def lora_layers(model):
    return {n: m for n, m in model.named_modules() if hasattr(m, "lora_parameters") and m.lora_parameters()}


def lora_state_dict(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".lora_" in k}


def count_params(model):
    """(trainable, total) where quantized weights count by their original size"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters()) + sum(m.numel for m in model.modules() if isinstance(m, NF4Weight))
    return trainable, total


def model_bytes(model):
    """bytes held by parameters + quantized stores (what actually sits in memory)"""
    return (sum(p.numel() * p.element_size() for p in model.parameters())
            + sum(m.nbytes() for m in model.modules() if isinstance(m, NF4Weight)))


def save_adapter(path, model, base_ckpt=None, **meta):
    torch.save({"lora_config": asdict(model.lora_config), "base_config": asdict(model.cfg),
                "base_ckpt": base_ckpt, "adapter": lora_state_dict(model), **meta}, path + ".tmp")
    os.replace(path + ".tmp", path)


@torch.no_grad()
def merge_lora(model):
    """
    fold every adapter into its base weight and unwrap back to plain nn.Linear, so the result is an ordinary
    GPT whose state_dict loads with model.GPT (sample.py, hellaswag.py, train.py). Needs a full-precision base:
    for a QLoRA adapter, load the base with quantize=None and merge there (the usual QLoRA practice).
    """
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, LoRALinear):
            continue
        if mod.base is None:
            raise ValueError("can't merge into an NF4 base; reload the base without quantization and merge that")
        if mod.r > 0:
            mod.base.weight += mod.delta_weight().to(mod.base.weight.dtype)
        _set_module(model, name, mod.base)
    for p in model.parameters():
        p.requires_grad_(True)
    if hasattr(model, "lora_config"):
        del model.lora_config
    return model


# ---------------------------------------------------------------- loading

def latest_checkpoint():
    found = glob.glob(os.path.join(HERE, "..", "checkpoints", "*.pt"))
    if not found:
        raise SystemExit("no checkpoint in checkpoints/; pass --ckpt")
    return max(found, key=os.path.getmtime)


def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(ckpt_path=None, device=None, lora: LoRAConfig | None = None, adapter=None,
               quantize="keep", keep_mtp=False, max_seq_len=None):
    """
    Base checkpoint -> GPT, optionally with LoRA/QLoRA applied (lora=...) or a saved adapter loaded (adapter=path).
    quantize: "keep" uses the adapter's own setting; None/"nf4" overrides it (e.g. None to merge a QLoRA adapter).
    keep_mtp=False drops the multi-token-prediction module: it's training-only and its loss can't handle
    masked (-100) targets, which fine-tuning on prompt/completion pairs uses.
    Returns (model, info) where info has the base checkpoint's step/val loss.
    """
    device = device or default_device()
    ad = torch.load(adapter, map_location="cpu", weights_only=False) if adapter else None
    if ckpt_path is None:
        ckpt_path = ad["base_ckpt"] if ad and ad.get("base_ckpt") and os.path.exists(ad["base_ckpt"]) else latest_checkpoint()
    ckpt = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
    cfg_dict = dict(ckpt.get("config") or ckpt["base_config"])
    state = ckpt["model"]
    if not keep_mtp:
        cfg_dict["mtp_depth"] = 0
        state = {k: v for k, v in state.items() if not k.startswith("mtp.")}
    if max_seq_len:
        cfg_dict["max_seq_len"] = max_seq_len   # RoPE tables are buffers built from this, so it can change
    model = GPT(GPTConfig(**cfg_dict))
    model.load_state_dict(state)
    info = {"ckpt": os.path.abspath(ckpt_path), "iter": ckpt.get("iter"), "best_val": ckpt.get("best_val")}
    del ckpt, state

    if ad is not None:
        lc = dict(ad["lora_config"])
        if quantize != "keep":
            lc["quantize"] = quantize
        lora = LoRAConfig(**lc)
    if lora is not None:
        apply_lora(model, lora)   # on CPU: NF4 quantization of a ~400M model takes a few seconds
        if ad is not None:
            missing, unexpected = model.load_state_dict(ad["adapter"], strict=False)
            assert not unexpected, f"adapter has keys the model doesn't: {unexpected[:5]}"
            lost = [k for k in ad["adapter"] if k in missing]
            assert not lost, f"adapter keys not loaded: {lost[:5]}"
            info["adapter"] = os.path.abspath(adapter)
    return model.to(device), info
