"""DeepTriangle-style neural reserving baseline (after Kuo 2019, Risks 7(3):97), adapted to
the Phase 0 contract and to the strict company split.

Training data: the observed (upper) triangles of the *validation* companies of all six
lines of one vintage. Test companies are never used for training, not even their upper
triangles, and no lower triangle of any company is used: the model only ever receives
:class:`ObservedTriangle` objects. Sequences are built as in Kuo (2019): for accident year a
and cut-off t, the input is the first t lags of [paid incremental LR, case reserve LR] and
the targets are the later lags that are still inside the upper triangle.

Architecture: line embedding + GRU encoder over the 10 lags (unobserved lags zero-filled and
flagged) + GRU decoder emitting, for each lag, a Gaussian mean and log-variance for the paid
incremental LR and for the case reserve LR (multi-task as in Kuo). Kuo's network gives a
point forecast only; the Gaussian head and a deep ensemble provide the predictive
distribution needed for CRPS and coverage (Lakshminarayanan et al. 2017).

Early stopping is time-consistent: a first fit holds out the latest calendar diagonal of
the peers' triangles as validation targets to pick the number of epochs; the final members
are refitted on all peer targets for that many epochs.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

from src.baselines.base import STATUS_OK, ReservePrediction, Timer, company_rng, require_observed
from src.data.schedule_p import LINES, N_AY, UPPER_MASK, ObservedTriangle, incurred_cum
from src.utils.device import DTYPE

N = N_AY
CAL = np.add.outer(np.arange(N), np.arange(N))  # 0-based calendar index a + d; upper: <= 9


def _lr_channels(obs: ObservedTriangle, incurred_definition: str) -> tuple[np.ndarray, np.ndarray]:
    ep = obs.ep_net[:, None]
    paid = obs.paid_cum / ep
    inc = np.array(paid, copy=True)
    inc[:, 1:] = paid[:, 1:] - paid[:, :-1]
    case = incurred_cum(obs, incurred_definition) / ep - paid
    return np.where(UPPER_MASK, inc, 0.0), np.where(UPPER_MASK, case, 0.0)


@dataclasses.dataclass
class SequenceSet:
    x: np.ndarray  # (S, 10, 3)  paid inc LR, case LR, observed flag
    y: np.ndarray  # (S, 10, 2)
    train_mask: np.ndarray  # (S, 10) targets used in the loss
    holdout_mask: np.ndarray  # (S, 10) latest-diagonal targets (early-stopping set)
    line: np.ndarray  # (S,)


def build_sequences(peers: list[ObservedTriangle], incurred_definition: str) -> SequenceSet:
    xs, ys, tm, hm, ls = [], [], [], [], []
    for obs in peers:
        paid, case = _lr_channels(require_observed(obs), incurred_definition)
        for a in range(N):
            n_obs = N - a
            for t in range(1, n_obs):  # at least one target inside the upper triangle
                x = np.zeros((N, 3))
                x[:t, 0], x[:t, 1], x[:t, 2] = paid[a, :t], case[a, :t], 1.0
                y = np.stack([paid[a], case[a]], axis=1)
                target = np.zeros(N, dtype=bool)
                target[t:n_obs] = True
                xs.append(x)
                ys.append(y)
                tm.append(target & (CAL[a] <= N - 2))
                hm.append(target & (CAL[a] == N - 1))
                ls.append(LINES.index(obs.line))
    return SequenceSet(np.array(xs), np.array(ys), np.array(tm), np.array(hm), np.array(ls))


class DeepTriangleNet(nn.Module):
    def __init__(self, hidden: int = 64, embed: int = 4, dropout: float = 0.1):
        super().__init__()
        self.line_embed = nn.Embedding(len(LINES), embed)
        self.encoder = nn.GRU(3 + embed, hidden, batch_first=True)
        self.lag_embed = nn.Embedding(N, 8)
        self.decoder = nn.GRU(hidden + 8, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 4)  # paid mean, paid log-var, case mean, case log-var

    def forward(self, x: torch.Tensor, line: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.line_embed(line)[:, None, :].expand(-1, N, -1)
        _, h = self.encoder(torch.cat([x, e], dim=-1))
        lags = self.lag_embed(torch.arange(N, device=x.device))[None].expand(x.shape[0], -1, -1)
        dec_in = torch.cat([h[-1][:, None, :].expand(-1, N, -1), lags], dim=-1)
        out, _ = self.decoder(self.drop(dec_in))
        o = self.head(self.drop(out))
        mean = o[..., [0, 2]]
        logvar = o[..., [1, 3]].clamp(-14.0, 4.0)
        return mean, logvar


def _nll(mean, logvar, y, mask):
    per = 0.5 * (logvar + (y - mean) ** 2 / torch.exp(logvar))  # (B, 10, 2)
    m = mask[..., None].to(per.dtype)
    return (per * m).sum() / (2.0 * m.sum().clamp_min(1.0))


@dataclasses.dataclass
class DeepTriangleConfig:
    hidden: int = 64
    embed: int = 4
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    max_epochs: int = 300
    patience: int = 25
    ensemble: int = 5
    n_samples: int = 4000
    incurred_definition: str = "case"


class DeepTriangle:
    name = "deep_triangle"

    def __init__(self, cfg: DeepTriangleConfig, device: torch.device, seed: int = 0):
        self.cfg, self.device, self.seed = cfg, device, seed
        self.members: list[DeepTriangleNet] = []
        self.peer_keys: tuple = ()
        self.best_epochs: list[int] = []
        self.train_seconds = float("nan")
        self.n_sequences = 0

    def _tensors(self, s: SequenceSet):
        t = lambda a, dt=DTYPE: torch.as_tensor(a, dtype=dt, device=self.device)  # noqa: E731
        return t(s.x), t(s.y), t(s.train_mask, torch.bool), t(s.holdout_mask, torch.bool), t(s.line, torch.long)

    def _train(self, data, member_seed: int, epochs: int | None):
        """epochs=None: early stopping on the latest diagonal; returns (model, best_epoch)."""
        x, y, tmask, hmask, line = data
        torch.manual_seed(member_seed)
        gen = torch.Generator().manual_seed(member_seed)
        model = DeepTriangleNet(self.cfg.hidden, self.cfg.embed, self.cfg.dropout).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        loss_mask = tmask if epochs is None else (tmask | hmask)
        n = x.shape[0]
        best, best_epoch, best_state, wait = float("inf"), 0, None, 0
        for epoch in range(1, (epochs or self.cfg.max_epochs) + 1):
            model.train()
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, self.cfg.batch_size):
                idx = perm[i:i + self.cfg.batch_size].to(self.device)
                mean, logvar = model(x[idx], line[idx])
                loss = _nll(mean, logvar, y[idx], loss_mask[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if epochs is None:
                model.eval()
                with torch.no_grad():
                    mean, logvar = model(x, line)
                    val = float(_nll(mean, logvar, y, hmask))
                if val < best - 1e-6:
                    best, best_epoch, wait = val, epoch, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    wait += 1
                    if wait >= self.cfg.patience:
                        break
        if epochs is None and best_state is not None:
            model.load_state_dict(best_state)
        return model.eval(), (best_epoch if epochs is None else epochs)

    def fit(self, peers: list[ObservedTriangle]) -> "DeepTriangle":
        peers = [require_observed(p) for p in peers]
        self.peer_keys = tuple(sorted((p.vintage, p.line, p.grcode) for p in peers))
        seqs = build_sequences(peers, self.cfg.incurred_definition)
        self.n_sequences = int(seqs.x.shape[0])
        data = self._tensors(seqs)
        with Timer() as timer:
            self.members, self.best_epochs = [], []
            for m in range(self.cfg.ensemble):
                _, best_epoch = self._train(data, self.seed * 1000 + m, None)
                final, _ = self._train(data, self.seed * 1000 + m, max(best_epoch, 1))
                self.members.append(final)
                self.best_epochs.append(best_epoch)
        self.train_seconds = timer.seconds
        return self

    def predict(self, obs: ObservedTriangle) -> ReservePrediction:
        obs = require_observed(obs)
        if not self.members:
            raise RuntimeError("DeepTriangle.fit must be called first")
        paid, case = _lr_channels(obs, self.cfg.incurred_definition)
        x = np.zeros((N, N, 3))
        for a in range(N):
            t = N - a
            x[a, :t, 0], x[a, :t, 1], x[a, :t, 2] = paid[a, :t], case[a, :t], 1.0
        xt = torch.as_tensor(x, dtype=DTYPE, device=self.device)
        lt = torch.full((N,), LINES.index(obs.line), dtype=torch.long, device=self.device)
        with torch.no_grad():
            outs = [m(xt, lt) for m in self.members]
        means = np.stack([o[0][..., 0].cpu().numpy() for o in outs]).astype(np.float64)  # (M, 10 AY, 10 lag)
        sds = np.stack([np.exp(0.5 * o[1][..., 0].cpu().numpy()) for o in outs]).astype(np.float64)
        future = ~UPPER_MASK  # lower cells: (a, d) with d > 9 - a
        ep = obs.ep_net
        ay_point = (means.mean(0) * future).sum(1) * ep
        rng = company_rng(self.seed, self.name, obs)
        member = rng.integers(0, len(self.members), size=self.cfg.n_samples)
        draws = means[member] + sds[member] * rng.standard_normal((self.cfg.n_samples, N, N))
        ay_samples = (draws * future[None]).sum(2) * ep[None, :]
        return ReservePrediction(self.name, obs.vintage, obs.line, obs.grcode, ay_point, float(ay_point.sum()),
                                 ay_samples.sum(1), STATUS_OK, f"ensemble={len(self.members)}; epochs={self.best_epochs}")
