import torch

# 1. read the file
with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()
print("length of text:", len(text))
print(text[:200])

# 2. build the vocabulary
chars = sorted(set(text))
vocab_size = len(chars)
print("vocab:", "".join(chars))
print("vocab_size:", vocab_size)

# 3. lookup tables
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# 4. encode / decode
def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return "".join(itos[i] for i in ids)

print(encode("hii there"))
print(decode(encode("hii there")))

# 5. whole text as a tensor
data = torch.tensor(encode(text), dtype=torch.long)
print(data.shape, data.dtype)
print(data[:50])

# 6. train / validation split
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]
print("train:", len(train_data), "val:", len(val_data))

# ---------------- step 2: batches ----------------
block_size = 8   # context length
batch_size = 4   # chunks per batch
torch.manual_seed(1337)

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])  # shifted one to the right
    return x, y

xb, yb = get_batch("train")
print("x:", xb.shape, "y:", yb.shape)
print(xb)
print(yb)
print(repr(decode(xb[0].tolist())), "->", repr(decode(yb[0].tolist())))

# one chunk = block_size training examples
for t in range(block_size):
    context = xb[0, :t + 1]
    target = yb[0, t]
    print(f"{decode(context.tolist())!r:>12} -> {decode([target.item()])!r}")

# ---------------- step 3: bigram model ----------------
import torch.nn as nn
import torch.nn.functional as F

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # row i holds the scores (logits) for the character that comes after character i
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # (B, T, vocab_size)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            # cross_entropy wants (N, C) scores and (N,) targets
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]                  # only the last position matters
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = BigramLanguageModel(vocab_size)
logits, loss = model(xb, yb)
print("logits:", logits.shape)
print(f"loss before training: {loss.item():.3f} (expected ~{torch.log(torch.tensor(65.0)).item():.3f})")

start = torch.zeros((1, 1), dtype=torch.long)  # token 0 is '\n'
print("--- sample before training ---")
print(decode(model.generate(start, 200)[0].tolist()))

# training loop
batch_size = 32
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
for step in range(5000):
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step % 1000 == 0:
        print(f"step {step}: loss {loss.item():.3f}")
print(f"final loss: {loss.item():.3f}")

print("--- sample after training ---")
print(decode(model.generate(start, 300)[0].tolist()))

# ---------------- step 4: self-attention ----------------
block_size = 32   # longer context now that the model can use it
batch_size = 32
n_embd = 64       # size of each token's vector
n_head = 4
device = "mps" if torch.backends.mps.is_available() else "cpu"

class Head(nn.Module):
    """one head of causal self-attention"""
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)    # "what I contain"
        self.query = nn.Linear(n_embd, head_size, bias=False)  # "what I'm looking for"
        self.value = nn.Linear(n_embd, head_size, bias=False)  # "what I pass on"
        # lower-triangular matrix: position t may only look at positions <= t
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        # how much each position cares about each other position
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5   # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # hide the future
        wei = F.softmax(wei, dim=-1)  # each row sums to 1
        v = self.value(x)
        return wei @ v     # weighted average of values: (B, T, head_size)

class MultiHeadAttention(nn.Module):
    """several heads in parallel, outputs joined then projected"""
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)

class AttentionLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # attention has no sense of order on its own, so each position gets a vector too
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_heads = MultiHeadAttention(n_head, n_embd // n_head)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                          # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, n_embd)
        x = tok_emb + pos_emb
        x = self.sa_heads(x)
        logits = self.lm_head(x)                                           # (B, T, vocab_size)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]   # position table only has block_size entries
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

@torch.no_grad()
def estimate_loss(model, eval_iters=100):
    """average loss over many batches, for both splits"""
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X.to(device), Y.to(device))
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

print("\n=== step 4: attention model ===")
model = AttentionLanguageModel().to(device)
print("device:", device, "| params:", sum(p.numel() for p in model.parameters()))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
for step in range(5001):
    if step % 1000 == 0:
        l = estimate_loss(model)
        print(f"step {step}: train {l['train']:.3f} | val {l['val']:.3f}")
    xb, yb = get_batch("train")
    logits, loss = model(xb.to(device), yb.to(device))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print("--- sample ---")
start = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(start, 300)[0].tolist()))

# ---------------- step 5: full transformer ----------------
block_size = 128
batch_size = 64
n_embd = 192
n_head = 6
n_layer = 4
dropout = 0.1
max_iters = 5000
eval_interval = 500

class FeedForward(nn.Module):
    """per-token MLP: attention gathers information, this processes it"""
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """communication (attention) followed by computation (feed-forward)"""
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # residual connections: each sub-layer adds to x instead of replacing it
        x = x + self.drop(self.sa(self.ln1(x)))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(AttentionLanguageModel):
    """same embeddings and generate() as step 4, but with stacked blocks"""
    def __init__(self):
        nn.Module.__init__(self)
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.blocks(tok_emb + pos_emb)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

print("\n=== step 5: transformer ===")
model = GPTLanguageModel().to(device)
print("device:", device, "| params:", sum(p.numel() for p in model.parameters()))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
for step in range(max_iters + 1):
    if step % eval_interval == 0:
        l = estimate_loss(model, eval_iters=50)
        print(f"step {step}: train {l['train']:.3f} | val {l['val']:.3f}", flush=True)
    xb, yb = get_batch("train")
    logits, loss = model(xb.to(device), yb.to(device))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "model.pt")
model.eval()
print("--- sample ---")
start = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(start, 500)[0].tolist()))
