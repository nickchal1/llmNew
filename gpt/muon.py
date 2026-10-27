"""
Muon: momentum + orthogonalized updates for 2-D weight matrices (Keller Jordan, 2024; Moonshot's Moonlight, 2025).
Instead of AdamW's per-element scaling, each matrix's update is replaced by the nearest orthogonal matrix
(via a few Newton-Schulz iterations), so every direction in the matrix gets a similar-sized step.
Uses Moonlight's scaling so the same lr and weight decay as AdamW work.
"""
import torch


@torch.no_grad()
def orthogonalize(G, steps=5):
    """approximate U V^T from G = U S V^T with a quintic Newton-Schulz iteration (runs fine in bf16)"""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=6e-4, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                      nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                update = orthogonalize(g, group["ns_steps"]).to(p.dtype)
                # Moonlight: match AdamW's typical update RMS (~0.2) so lr/wd transfer directly
                scale = 0.2 * max(p.size(-2), p.size(-1)) ** 0.5
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"] * scale)
