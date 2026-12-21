"""Multiscale cell histories, within-block attention and regional graph prediction."""

import math
import time

import torch
from torch import nn
from torch.nn import functional as F


# Positions in the training-time order of the 22 monthly fields.
GROUPS = {
    "water_vegetation": [0, 1, 2, 3, 4, 5, 6, 7, 18, 19],
    "atmosphere": [9, 10, 11, 12, 13, 14, 15, 16, 17, 21],
    "ignition_history": [8, 20],
}


class Attention(nn.Module):
    """Multi-head attention with a per-example mask of usable keys."""

    def __init__(self, d=192, heads=6, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.d = d
        self.drop = dropout
        self.qkv = nn.Linear(d, d * 3)
        self.out = nn.Linear(d, d)

    def forward(self, x, valid):
        batch, length, width = x.shape
        packed = self.qkv(x).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(
            q, k, v, attn_mask=valid[:, None, None, :],
            dropout_p=self.drop if self.training else 0,
        )
        return self.out(z.transpose(1, 2).reshape(batch, length, width))


class EncoderBlock(nn.Module):
    def __init__(self, d=192, heads=6, dropout=0.1):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, dropout)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        x = x + self.drop(self.attn(self.n1(x), valid))
        return x + self.drop(self.ff(self.n2(x)))


class GraphLayer(nn.Module):
    """Attend to the block itself and up to eight neighbours, with relative edge bias."""

    def __init__(self, d=192, heads=6, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.d = d
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.edge = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, heads))
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
                                nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, neighbours, edge):
        valid = neighbours >= 0
        ix = neighbours.clamp_min(0)
        h = self.norm(x)
        n, width = len(x), self.d // self.heads
        q = self.q(h).reshape(n, self.heads, width)
        k = self.k(h)[ix].reshape(n, 9, self.heads, width)
        v = self.v(h)[ix].reshape(n, 9, self.heads, width)
        scores = (q[:, None].float() * k.float()).sum(-1) / math.sqrt(width)
        scores = scores + self.edge(edge).float()
        scores = scores.masked_fill(~valid[:, :, None], -torch.inf)
        attention = scores.softmax(1).to(v.dtype)
        out = (attention[:, :, :, None] * v).sum(1).reshape(n, self.d)
        z = x + self.drop(self.out(out))
        return z + self.drop(self.ff(z))


class BlockFireModel(nn.Module):
    """Produce one raw fire occurrence logit per regional block fragment."""

    name = "Regional_Multiscale_CellToBlock_GraphTransformer_V1"

    def __init__(self, vocab_sizes, d=192, heads=6, layers=4, dropout=0.1):
        super().__init__()
        if len(vocab_sizes) != 3 or min(vocab_sizes) < 2:
            raise ValueError("Expected three vocabularies including missing and unseen codes")
        self.d = d
        self.views = (3, 6, 12, 24)
        self.timings = {}
        # Parameter names and construction order match the production initialisation.
        self.group = nn.ModuleDict({k: nn.Linear(len(ix) * 3, d) for k, ix in GROUPS.items()})
        self.categories = nn.ModuleList([nn.Embedding(n, 16) for n in vocab_sizes])
        self.static = nn.Sequential(nn.Linear(20 + 48, d), nn.GELU(), nn.LayerNorm(d))
        self.calendar = nn.Embedding(12, d)
        self.lag = nn.Embedding(24, d)
        self.target = nn.Embedding(12, d)
        self.no_observation = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.no_observation, std=0.02)
        self.temporal = nn.ModuleList([EncoderBlock(d, heads, dropout) for _ in range(layers)])
        self.readout = nn.Parameter(torch.randn(4, d) * 0.02)
        self.fusion = nn.Sequential(nn.Linear(d + 1, 64), nn.GELU(), nn.Linear(64, 1))
        self.cell_position = nn.Linear(2, d)
        self.cells = nn.ModuleList([EncoderBlock(d, heads, dropout) for _ in range(2)])
        self.pool_attention = nn.Linear(d, 1)
        self.block = nn.Sequential(nn.Linear(3 * d + 1, d), nn.GELU(), nn.LayerNorm(d))
        self.graph = nn.ModuleList([GraphLayer(d, heads, dropout) for _ in range(2)])
        self.classifier = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, 64),
                                        nn.GELU(), nn.Linear(64, 1))

    def encode_cells(self, b, trace=False):
        """Encode only geographic members. Keep real cells with missing observations."""
        member = b["member"]
        n, slots = member.shape
        where = member.reshape(-1).nonzero().squeeze(-1)

        def select(v):
            return v.reshape(n * slots, *v.shape[2:])[where]

        absolute = select(b["absolute"].transpose(1, 2))
        anomaly = select(b["anomaly"].transpose(1, 2))
        valid = select(b["valid"].transpose(1, 2))
        absolute = torch.where(valid, absolute, 0)
        anomaly = torch.where(valid, anomaly, 0)
        sv = select(b["numeric_valid"])
        sx = torch.where(sv, select(b["numeric"]), 0)
        cats = select(b["categories"])
        embeddings = [emb(cats[:, j]) for j, emb in enumerate(self.categories)]
        static = self.static(torch.cat([sx, sv.to(sx.dtype), *embeddings], -1))
        target = self.target(b["target"])
        branches, coverage = [], []

        for j, length in enumerate(self.views):
            a, z, v = absolute[:, -length:], anomaly[:, -length:], valid[:, -length:]
            tok = sum(self.group[k](torch.cat([a[:, :, ix], z[:, :, ix],
                                              v[:, :, ix].to(a.dtype)], -1))
                      for k, ix in GROUPS.items())
            lag = torch.arange(24 - length, 24, device=tok.device)
            tok = (tok + static[:, None] + self.calendar(b["calendar"][-length:])[None]
                   + self.lag(lag)[None] + target)
            observed = v.any(-1)
            safe = observed.clone()
            # A fully missing history needs one usable key for attention.
            safe[~safe.any(1), -1] = True
            tok = torch.where(observed[:, :, None], tok, static[:, None] + target + self.no_observation)
            for layer in self.temporal:
                tok = layer(tok, safe)
            attention = (tok.float() * self.readout[j].float()).sum(-1) / math.sqrt(self.d)
            attention = attention.masked_fill(~safe, -torch.inf).softmax(-1).to(tok.dtype)
            branches.append((tok * attention[:, :, None]).sum(1))
            coverage.append(v.float().mean((1, 2)))

        branch = torch.stack(branches, 1)
        cov = torch.stack(coverage, 1)
        fusion_input = torch.cat([branch, cov[:, :, None].to(branch.dtype)], -1)
        weights = self.fusion(fusion_input).squeeze(-1).float().softmax(1).to(branch.dtype)
        h = (branch * weights[:, :, None]).sum(1)
        padded = h.new_zeros((n * slots, self.d)).index_copy(0, where, h)
        info = (dict(branch=branch, fusion_weights=weights, coverage=cov, encoded_cells=len(where))
                if trace else None)
        return padded.reshape(n, slots, self.d), info

    def pool_blocks(self, h, b):
        """Combine attention, mean, maximum and eligible fraction across 16 cell slots."""
        mask = b["member"]
        h = h + self.cell_position(b["positions"])
        for layer in self.cells:
            h = layer(h, mask)
        w = self.pool_attention(h).squeeze(-1).float().masked_fill(~mask, -torch.inf)
        w = w.softmax(1).to(h.dtype)
        attended = (h * w[:, :, None]).sum(1)
        mean = (h * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
        maximum = h.masked_fill(~mask[:, :, None], -torch.inf).max(1).values
        fraction = (mask.sum(1) / 16).to(h.dtype)[:, None]
        return self.block(torch.cat([attended, mean, maximum, fraction], -1))

    def forward(self, b, neighbours, edge, trace=False, profile=False):
        def tick():
            if profile and b["absolute"].is_cuda:
                torch.cuda.synchronize()
            return time.perf_counter()

        start = tick()
        h, info = self.encode_cells(b, trace)
        t1 = tick()
        base = self.pool_blocks(h, b)
        t2 = tick()
        g = base
        for layer in self.graph:
            g = layer(g, neighbours, edge)
        t3 = tick()
        tc = self.target(b["target"]).expand(len(base), -1)
        # Preserve the FP32 classifier even during BF16 mixed-precision training.
        with torch.autocast(device_type=base.device.type, enabled=False):
            logits = self.classifier(torch.cat([base, g, tc], -1).float()).squeeze(-1)
        if profile:
            self.timings = dict(temporal=t1 - start, within_block=t2 - t1,
                                graph=t3 - t2, classifier=tick() - t3)
        if trace:
            info.update(cell=h, block=base, graph=g, logits=logits)
            return logits, info
        return logits


def tensor_batch(b, device, pin_memory=False):
    """Copy read-only views when needed and preserve the Step 6 numeric dtypes."""
    out = {}
    for k, v in b.items():
        value = v.copy() if hasattr(v, "flags") and not v.flags.writeable else v
        host = torch.as_tensor(value)
        if pin_memory and str(device).startswith("cuda"):
            host = host.contiguous().pin_memory()
        out[k] = host.to(device, non_blocking=pin_memory)
    return out


def predict_with_flags(model, b, neighbours, edge):
    """Report evidence availability without replacing scores or reading outcomes."""
    logits = model(b, neighbours, edge)
    dynamic = (b["valid"] & b["member"][:, None, :, None]).any(dim=(1, 2, 3))
    numeric = (b["numeric_valid"] & b["member"][:, :, None]).any(dim=(1, 2))
    categorical = ((b["categories"] > 0) & b["member"][:, :, None]).any(dim=(1, 2))
    local = dynamic | numeric | categorical
    context = local.clone()
    for _ in range(2):
        context = (context[neighbours.clamp_min(0)] & (neighbours >= 0)).any(1)
    return dict(logits=logits, no_local_evidence=~local, no_local_dynamic_evidence=~dynamic,
                any_input_evidence_within_two_hops=context)
