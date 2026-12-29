import tempfile
import hashlib, json, math, os, platform, random, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CheckFailed(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise CheckFailed("REQUIRED CHECK FAILED: " + message)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, writer):
    """One writer per path. Use local storage for atomic replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save_json(path, value):
    atomic_write(path, lambda f: f.write(json.dumps(value, indent=2, allow_nan=False).encode()))


def load_json(path):
    return json.loads(Path(path).read_text())


def save_torch(path, value):
    atomic_write(path, lambda f: torch.save(value, f))


def write_stage(run_dir, name, files, extra=None):
    run_dir = Path(run_dir)
    hashes = {str(f): sha256_file(run_dir / f) for f in files}
    save_json(run_dir / f"stage_{name}.json", {"stage": name, "status": "PASS", "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": hashes, **(extra or {})})
    print(f"STAGE '{name}': PASS ({len(hashes)} files hashed)")


def read_stage(run_dir, name):
    run_dir = Path(run_dir)
    path = run_dir / f"stage_{name}.json"
    require(path.exists(), f"stage '{name}' has not passed yet. Run the earlier notebook to the end with the same RUN_DIR.")
    stage = load_json(path)
    require(stage.get("status") == "PASS", f"stage '{name}' is not marked PASS.")
    for relative, expected in stage["files"].items():
        require((run_dir / relative).exists(), f"{relative} from stage '{name}' is missing.")
        require(sha256_file(run_dir / relative) == expected, f"{relative} changed after stage '{name}' passed.")
    return stage


def device_label(device):
    if torch.device(device).type == "cuda":
        return "GPU: " + torch.cuda.get_device_name(0)
    return "CPU"


def environment_info():
    info = {"python": platform.python_version(), "pytorch": torch.__version__, "cuda_build": torch.version.cuda, "platform": platform.platform(), "cpu_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        info.update(gpu=properties.name, vram_gib=round(properties.total_memory / 2**30, 2))
    return info


def rms(x, weight, eps=1e-6):
    scale = x.float().pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
    return (x.float() * scale).type_as(x) * weight


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return rms(x, self.weight)


def rotary(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1).type_as(x)


class Attention(nn.Module):
    """Grouped-query causal self-attention with an eager (readable) and an SDPA path."""

    def __init__(self, config):
        super().__init__()
        self.heads, self.kv_heads = config["heads"], config["kv_heads"]
        self.head_dim = config["width"] // self.heads
        self.dropout = config["dropout"]
        self.implementation = config["attention"]
        self.q = nn.Linear(config["width"], self.heads * self.head_dim, bias=False)
        self.k = nn.Linear(config["width"], self.kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(config["width"], self.kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(self.heads * self.head_dim, config["width"], bias=False)

    def forward(self, h, cos, sin, past=None):
        batch, length, _ = h.shape
        q = self.q(h).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        past_length = 0
        if past is not None:
            past_length = past[0].shape[2]
            k, v = torch.cat((past[0], k), dim=2), torch.cat((past[1], v), dim=2)
        present = (k, v)
        repeat = self.heads // self.kv_heads
        k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
        total = past_length + length
        dropout = self.dropout if self.training else 0.0
        if self.implementation == "eager":
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            allowed = torch.ones(length, total, dtype=torch.bool, device=h.device).tril(diagonal=past_length)
            weights = scores.masked_fill(~allowed, float("-inf")).softmax(-1)
            joined = F.dropout(weights, p=dropout) @ v
        elif past_length == 0:
            joined = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
        elif length == 1:
            joined = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        else:
            allowed = torch.ones(length, total, dtype=torch.bool, device=h.device).tril(diagonal=past_length)
            joined = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=dropout)
        return self.out(joined.transpose(1, 2).reshape(batch, length, -1)), present


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, ffn = config["width"], config["ffn"]
        self.norm1, self.norm2 = RMSNorm(width), RMSNorm(width)
        self.attention = Attention(config)
        self.gate = nn.Linear(width, ffn, bias=False)
        self.up = nn.Linear(width, ffn, bias=False)
        self.down = nn.Linear(ffn, width, bias=False)
        self.drop = nn.Dropout(config["dropout"])

    def forward(self, h, cos, sin, past=None):
        mixed, present = self.attention(self.norm1(h), cos, sin, past)
        h = h + self.drop(mixed)
        x = self.norm2(h)
        h = h + self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))
        return h, present


class MicroGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        require(config["width"] % config["heads"] == 0, "width must divide into heads")
        require(config["heads"] % config["kv_heads"] == 0, "heads must divide into kv_heads")
        self.config = dict(config)
        self.token = nn.Embedding(config["vocab_size"], config["width"])
        self.blocks = nn.ModuleList([Block(config) for _ in range(config["layers"])])
        self.norm = RMSNorm(config["width"])
        head_dim = config["width"] // config["heads"]
        frequencies = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        angles = torch.outer(torch.arange(config["block_size"]).float(), frequencies)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.apply(self._initialise)

    def _initialise(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_attention(self, implementation):
        require(implementation in ("eager", "sdpa"), "attention must be 'eager' or 'sdpa'")
        for block in self.blocks:
            block.attention.implementation = implementation

    def forward(self, ids, past=None, use_cache=False):
        length = ids.shape[1]
        start = 0 if past is None else past[0][0].shape[2]
        require(start + length <= self.config["block_size"], "input is longer than the context window")
        cos, sin = self.cos[start:start + length], self.sin[start:start + length]
        h = self.token(ids)
        presents = []
        for index, block in enumerate(self.blocks):
            h, present = block(h, cos, sin, None if past is None else past[index])
            if use_cache:
                presents.append(present)
        logits = F.linear(self.norm(h), self.token.weight)
        return (logits, presents) if use_cache else logits


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def language_loss(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))


class TokenSampler:
    """Non-overlapping blocks in a seeded epoch order. Its whole position is (epoch, cursor)."""

    def __init__(self, tokens, block_size, batch_size, seed):
        self.tokens, self.block_size, self.batch_size, self.seed = tokens, block_size, batch_size, seed
        self.blocks = (len(tokens) - 1) // block_size
        require(self.blocks >= batch_size, f"only {self.blocks} blocks for batch size {batch_size}; use more data")
        self.epoch, self.cursor, self._order_epoch, self._order = 0, 0, None, None

    def next_batch(self):
        if self.cursor + self.batch_size > self.blocks:
            self.epoch, self.cursor = self.epoch + 1, 0
        if self._order_epoch != self.epoch:
            self._order = np.random.default_rng([self.seed, self.epoch]).permutation(self.blocks)
            self._order_epoch = self.epoch
        starts = self._order[self.cursor:self.cursor + self.batch_size] * self.block_size
        self.cursor += self.batch_size
        x = torch.stack([self.tokens[s:s + self.block_size] for s in starts])
        y = torch.stack([self.tokens[s + 1:s + self.block_size + 1] for s in starts])
        return x.long(), y.long()

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state):
        require(state["epoch"] >= 0 and 0 <= state["cursor"] <= self.blocks, "invalid sampler state")
        self.epoch, self.cursor = state["epoch"], state["cursor"]
        self._order_epoch, self._order = None, None


def runtime_signature(device):
    return {**environment_info(), "device": str(device), "numpy": np.__version__,
            "pytorch": str(torch.__version__), "default_dtype": str(torch.get_default_dtype()),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "tf32": torch.backends.cuda.matmul.allow_tf32,
            "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cuda_devices": torch.cuda.device_count() if device.type == "cuda" else 0}


class Trainer:
    def __init__(self, model, tokens, settings, device):
        self.model, self.settings, self.device = model.to(device=device, dtype=torch.float32), dict(settings), torch.device(device)
        random.seed(settings["seed"])
        torch.manual_seed(settings["seed"])
        decay = [p for p in model.parameters() if p.dim() >= 2]
        plain = [p for p in model.parameters() if p.dim() < 2]
        self.optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": settings["weight_decay"]}, {"params": plain, "weight_decay": 0.0}], lr=settings["lr"], betas=(0.9, 0.95))
        self.use_scaler = settings["precision"] == "fp16" and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)
        self.sampler = TokenSampler(tokens, model.config["block_size"], settings["batch_size"], settings["seed"])
        # Preserve the original LR clock and budget based on attempted batches.
        self.step_number = self.successful_updates = self.skipped_updates = self.tokens_seen = 0
        self.history = []
        self.data_sha256 = hashlib.sha256(tokens.detach().cpu().contiguous().numpy()).hexdigest()
        self.optimizer.register_step_post_hook(self._updated)

    def _updated(self, optimizer, args, kwargs):
        # Standard AdamW only runs this hook when GradScaler lets the step execute.
        self.successful_updates += 1

    def contract(self):
        return {"config": self.model.config, "settings": self.settings,
                "attention": [b.attention.implementation for b in self.model.blocks],
                "runtime": runtime_signature(self.device), "code": sha256_file(__file__),
                "data": self.data_sha256, "lr_clock": "attempted_batches"}

    def learning_rate(self, step):
        s = self.settings
        if step < s["warmup"]:
            return s["lr"] * (step + 1) / s["warmup"]
        progress = min(1.0, (step - s["warmup"]) / max(1, s["max_steps"] - s["warmup"]))
        return s["lr"] * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))

    def autocast(self):
        kind = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(self.settings["precision"])
        return torch.autocast(self.device.type, dtype=kind or torch.float16, enabled=kind is not None and self.device.type == "cuda")

    def step(self):
        self.model.train()
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate(self.step_number)
        x, y = self.sampler.next_batch()
        x, y = x.to(self.device), y.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        with self.autocast():
            loss = language_loss(self.model, x, y)
        require(bool(torch.isfinite(loss)), f"loss is not finite at step {self.step_number}")
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.settings["clip"])
        require(self.use_scaler or bool(torch.isfinite(norm)), f"gradient norm is not finite at step {self.step_number}")
        before, scale = self.successful_updates, self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.step_number += 1
        self.optimizer.zero_grad(set_to_none=True)
        skipped = before == self.successful_updates
        self.skipped_updates += int(skipped)
        self.tokens_seen += y.numel()
        self.history.append(dict(attempt=self.step_number, successful=self.successful_updates,
                                 skipped=self.skipped_updates, skipped_this_step=skipped,
                                 tokens_seen=self.tokens_seen, loss=loss.item(), scale_before=scale,
                                 scale_after=self.scaler.get_scale(), lr=self.optimizer.param_groups[0]["lr"]))
        return self.history[-1]["loss"]

    def state_dict(self, identity):
        state = {"format_version": 2, "contract": self.contract(), "history": list(self.history),
                 "successful_updates": self.successful_updates, "skipped_updates": self.skipped_updates,
                 "tokens_seen": self.tokens_seen, "identity": identity, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(), "sampler": self.sampler.state_dict(), "step": self.step_number, "python_rng": random.getstate(), "torch_rng": torch.get_rng_state()}
        if self.device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state_all()
        return state

    def load_state_dict(self, state, identity):
        require(state.get("format_version") == 2, "legacy optimizer checkpoint: resume with original code")
        for key, expected in self.contract().items():
            require(state["contract"][key] == expected, f"resume mismatch in {key}")
        require(state["step"] == state["successful_updates"] + state["skipped_updates"] == len(state["history"]),
                "invalid checkpoint counters")
        require(state["identity"] == identity, "checkpoint belongs to a different config, data set or code version. Use a new RUN_DIR.")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.use_scaler:
            self.scaler.load_state_dict(state["scaler"])
        self.sampler.load_state_dict(state["sampler"])
        self.step_number = state["step"]
        self.successful_updates, self.skipped_updates = state["successful_updates"], state["skipped_updates"]
        self.tokens_seen, self.history = state["tokens_seen"], list(state["history"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda":
            require("cuda_rng" in state, "checkpoint has no GPU random state")
            torch.cuda.set_rng_state_all(state["cuda_rng"])


@torch.no_grad()
def mean_loss(model, tokens, block_size, batch_size, device, max_batches=None):
    """Token-weighted mean NLL over non-overlapping blocks, FP32."""
    model.eval()
    blocks = (len(tokens) - 1) // block_size
    require(blocks > 0, "evaluation split is smaller than one block")
    total, count = 0.0, 0
    for number, first in enumerate(range(0, blocks, batch_size)):
        if max_batches is not None and number >= max_batches:
            break
        starts = [i * block_size for i in range(first, min(first + batch_size, blocks))]
        x = torch.stack([tokens[s:s + block_size] for s in starts]).long().to(device)
        y = torch.stack([tokens[s + 1:s + block_size + 1] for s in starts]).long().to(device)
        total += language_loss(model, x, y).item() * y.numel()
        count += y.numel()
    return total / count, count


@torch.no_grad()
def generate(model, ids, new_tokens, stop_id=None, temperature=0.0, top_k=50, seed=0):
    model.eval()
    device = model.token.weight.device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    ids = list(ids)
    require(0 < len(ids) < model.config["block_size"], "prompt must be nonempty and shorter than the context")
    new_tokens = min(new_tokens, model.config["block_size"] - len(ids))
    logits, past = model(torch.tensor([ids], device=device), use_cache=True)
    produced = []
    for position in range(new_tokens):
        scores = logits[0, -1].float().cpu()
        if temperature <= 0:
            token = int(scores.argmax())
        else:
            values, indices = scores.topk(min(top_k, scores.numel()))
            token = int(indices[torch.multinomial((values / temperature).softmax(-1), 1, generator=generator)])
        produced.append(token)
        if token == stop_id or position == new_tokens - 1:
            break
        logits, past = model(torch.tensor([[token]], device=device), past=past, use_cache=True)
    return produced
