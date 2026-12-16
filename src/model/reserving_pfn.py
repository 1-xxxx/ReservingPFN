"""ReservingPFN: a prior-data fitted network for loss reserving (docs/phase3_model_design.md).

Inputs per triangle:
  tokens      (B, 55, 8) observed upper-triangle tokens (Phase 0 contract, extract_features /
              tokens_from_cumulative), ordered like UPPER_INDEX;
  rel_log_ep  (B, 10)    log(EP_i / mean EP), known at the valuation date;
  history     (B, H, d_hist) optional extra context tokens (off by default; Phase 4 ablation).
Output: logits (B, 10, K) for the queries AY 2..10 (r_i) and the total (r_total), to be read
by a BarDistribution with matching per-query borders.

Observed tokens attend only to context tokens (observed + history); query tokens attend to
everything. Hand-written attention (no fused kernels) so MPS and ONNX run the same graph.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from src.data.schedule_p import N_FEATURES, N_OBS, UPPER_INDEX

QUERY_AY = tuple(range(1, 10))  # 0-based AY index of the AY queries (AY 2..10); AY 1 has r = 0
N_QUERIES = len(QUERY_AY) + 1  # + total
QUERY_NAMES = tuple(f"r_ay{i + 1}" for i in QUERY_AY) + ("r_total",)
LR_COLS = slice(3, 8)  # loss-ratio feature columns of the observed tokens
TYPE_OBS, TYPE_AY_QUERY, TYPE_TOTAL_QUERY, TYPE_HISTORY = range(4)


@dataclass(frozen=True)
class PFNConfig:
    n_layers: int = 8
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 1024
    n_buckets: int = 200
    dropout: float = 0.0
    use_history: bool = False
    d_history: int = 18
    arch: str = "transformer"  # "mlp": same-prior MLP comparator (Phase 4, reviewer item P0-3)
    mlp_width: int = 1024
    mlp_blocks: int = 2

    @classmethod
    def from_dict(cls, d: dict) -> "PFNConfig":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def symlog(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


class _Block(nn.Module):
    def __init__(self, cfg: PFNConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        if d % h:
            raise ValueError("d_model must be divisible by n_heads")
        self.h, self.dh = h, d // h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, cfg.d_ff), nn.GELU(), nn.Linear(cfg.d_ff, d))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, bias: Tensor) -> Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, N, dh)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh)) + bias
        att = torch.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop(self.proj(y))
        return x + self.drop(self.ff(self.ln2(x)))


class ReservingPFN(nn.Module):
    def __init__(self, cfg: PFNConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.feat_proj = nn.Linear(N_FEATURES, d)
        self.ep_proj = nn.Linear(1, d)
        self.ay_emb = nn.Embedding(10, d)
        self.lag_emb = nn.Embedding(10, d)
        self.cal_emb = nn.Embedding(19, d)
        self.type_emb = nn.Embedding(4, d)
        self.hist_proj = nn.Linear(cfg.d_history, d) if cfg.use_history else None
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.n_buckets)
        idx = torch.as_tensor(UPPER_INDEX, dtype=torch.long)
        self.register_buffer("obs_ay", idx[:, 0].clone(), persistent=False)
        self.register_buffer("obs_lag", idx[:, 1].clone(), persistent=False)
        self.register_buffer("query_ay", torch.as_tensor(QUERY_AY, dtype=torch.long), persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _attention_bias(self, n_ctx: int, n_q: int, device) -> Tensor:
        n = n_ctx + n_q
        allowed = torch.ones(n, n, dtype=torch.bool, device=device)
        allowed[:n_ctx, n_ctx:] = False  # context tokens never see the queries
        return torch.zeros(n, n, device=device).masked_fill(~allowed, -1e9)

    def forward(self, tokens: Tensor, rel_log_ep: Tensor, history: Tensor | None = None,
                ay_mask: Tensor | None = None) -> Tensor:
        """ay_mask (B, 10) bool, True for observed accident years (Phase 4 cold-start extension). Tokens of
        unobserved accident years are hidden from every other token. None keeps the main model unchanged."""
        if tokens.shape[1:] != (N_OBS, N_FEATURES) or rel_log_ep.shape[1:] != (10,):
            raise ValueError("expected tokens (B, 55, 8) and rel_log_ep (B, 10)")
        b = tokens.shape[0]
        x = torch.cat([tokens[..., :3], symlog(tokens[..., LR_COLS])], dim=-1)
        ep_ay = self.ep_proj(rel_log_ep.unsqueeze(-1))  # (B, 10, d)
        obs = (self.feat_proj(x) + self.ay_emb(self.obs_ay) + self.lag_emb(self.obs_lag)
               + self.cal_emb(self.obs_ay + self.obs_lag) + self.type_emb.weight[TYPE_OBS] + ep_ay[:, self.obs_ay])
        ctx = [obs]
        if history is not None:
            if self.hist_proj is None:
                raise ValueError("history tokens given but use_history is False")
            ctx.append(self.hist_proj(history) + self.type_emb.weight[TYPE_HISTORY])
        q_ay = (self.ay_emb(self.query_ay) + self.type_emb.weight[TYPE_AY_QUERY]).unsqueeze(0) + ep_ay[:, self.query_ay]
        q_tot = self.type_emb.weight[TYPE_TOTAL_QUERY].view(1, 1, -1).expand(b, 1, -1)
        h = torch.cat(ctx + [q_ay, q_tot], dim=1)
        n_q = N_QUERIES
        bias = self._attention_bias(h.shape[1] - n_q, n_q, h.device)
        if ay_mask is not None:
            keys = torch.ones(b, h.shape[1], dtype=torch.bool, device=h.device)
            keys[:, :N_OBS] = ay_mask.to(h.device)[:, self.obs_ay]
            bias = bias.unsqueeze(0) + torch.zeros(b, 1, 1, h.shape[1], device=h.device).masked_fill(~keys[:, None, None, :], -1e9)
        for blk in self.blocks:
            h = blk(h, bias)
        return self.head(self.ln_f(h[:, -n_q:]))


REL_EP_CLIP = (1e-4, 1e4)  # safety clip of EP_i / mean EP before the log (Jingxi, Phase 3 review)


def relative_log_ep(ep: Tensor, ay_mask: Tensor | None = None) -> Tensor:
    """log(clip(EP_i / mean_i EP_i, 1e-4, 1e4)); ``ep`` (B, 10). With ay_mask, the mean runs over observed
    accident years only and unobserved ones get 0 (cold-start extension)."""
    ep = ep.to(torch.float32)
    if ay_mask is None:
        ratio = ep / ep.mean(dim=1, keepdim=True)
        return torch.log(ratio.clamp(*REL_EP_CLIP))
    m = ay_mask.to(ep.device)
    mean = (ep * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
    ratio = torch.where(m, ep, mean) / mean
    return torch.where(m, torch.log(ratio.clamp(*REL_EP_CLIP)), torch.zeros_like(ep))


def mask_tokens(tokens: Tensor, ay_mask: Tensor) -> Tensor:
    """Zero the features of observed-cell tokens whose accident year is not observed."""
    ay = torch.as_tensor(UPPER_INDEX[:, 0], dtype=torch.long, device=tokens.device)
    keep = ay_mask.to(tokens.device)[:, ay]
    return tokens * keep.unsqueeze(-1).to(tokens.dtype)


def targets(target_r: Tensor, target_r_total: Tensor) -> Tensor:
    """(B, 10) query targets in QUERY_NAMES order from a PriorBatch's (B, 10) r_i and (B,) r_total."""
    return torch.cat([target_r[:, list(QUERY_AY)], target_r_total.unsqueeze(1)], dim=1)


class MLPPFN(nn.Module):
    """Same-prior MLP comparator: the 55 observed-cell features (processed as in ReservingPFN) and the 10 relative
    log premiums are flattened into one vector; residual MLP blocks; the same bar-distribution head for all 10
    queries. No attention, no positional structure beyond the fixed input order."""

    def __init__(self, cfg: PFNConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.mlp_width
        self.inp = nn.Linear(N_OBS * N_FEATURES + 10, w)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))
                                    for _ in range(cfg.mlp_blocks))
        self.ln_f = nn.LayerNorm(w)
        self.head = nn.Linear(w, N_QUERIES * cfg.n_buckets)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, tokens: Tensor, rel_log_ep: Tensor, history: Tensor | None = None,
                ay_mask: Tensor | None = None) -> Tensor:
        if tokens.shape[1:] != (N_OBS, N_FEATURES) or rel_log_ep.shape[1:] != (10,):
            raise ValueError("expected tokens (B, 55, 8) and rel_log_ep (B, 10)")
        if history is not None or ay_mask is not None:
            raise ValueError("the MLP comparator takes neither history tokens nor accident-year masks")
        x = torch.cat([tokens[..., :3], symlog(tokens[..., LR_COLS])], dim=-1).flatten(1)
        h = self.inp(torch.cat([x, rel_log_ep], dim=1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(self.ln_f(h)).view(-1, N_QUERIES, self.cfg.n_buckets)


def build_model(cfg: PFNConfig) -> nn.Module:
    if cfg.arch == "transformer":
        return ReservingPFN(cfg)
    if cfg.arch == "mlp":
        return MLPPFN(cfg)
    raise ValueError(f"unknown arch {cfg.arch!r}")
