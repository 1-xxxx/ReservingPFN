"""Mixture of actuarial priors: vectorised generator of synthetic paid + incurred triangles.

Design and notation: ``docs/phase2_prior_design.md``. Every sample is a full 10 x 10 square
(accident year i, development lag j, calendar year c = i + j - 1 in 1..19) of cumulative paid
and case-incurred loss ratios (amounts divided by the premium of their own accident year).
The upper triangle (i + j <= 11) becomes the 55 observed tokens, the lower triangle gives
the reserve targets r_i = Paid_{i,10} - Paid_{i,11-i} and r_total.

Sampling runs on the CPU with an explicit ``torch.Generator`` (Poisson and Gamma samplers
are most mature there) and in float32 throughout; the batch is moved to the training device
afterwards. There is no Python loop over samples: the only loops run over the fixed small
axes (19 calendar years, at most 3 large-loss slots).
"""

from __future__ import annotations

import dataclasses
import math

import torch

from src.prior_engine.features import tokens_from_cumulative

N_AY = 10
N_LAG = 10
N_CAL = N_AY + N_LAG - 1
DTYPE = torch.float32

FAMILIES = ("exponential", "weibull", "loglogistic")
NOISES = ("odp", "compound_poisson_gamma", "lognormal")
CASE_BASES = ("realized", "expected")
FLAG_NAMES = (
    "settlement_change",
    "inflation",
    "regime",
    "recovery",
    "no_case",
    "heavy",
    "ay_cat",
    "cal_shock",
    "artefact",
)

_I = torch.arange(1, N_AY + 1, dtype=DTYPE).view(1, N_AY, 1)  # accident year, 1-indexed
_J = torch.arange(1, N_LAG + 1, dtype=DTYPE).view(1, 1, N_LAG)  # development lag, 1-indexed
_CAL = (_I + _J - 1).long() - 1  # (1, 10, 10) calendar index, 0-indexed in 0..18
_LATEST = N_AY - torch.arange(N_AY)  # 1-indexed latest observed lag of AY i: 11 - i


@dataclasses.dataclass(frozen=True)
class PriorConfig:
    log10_claims_per_ay: tuple[float, float]
    log_ep1_k: tuple[float, float]
    ep_drift: tuple[float, float]
    ep_vol: tuple[float, float]
    ep_jump_prob: float
    ep_jump_size: float
    elr_log_mean: float
    elr_log_sd: float
    elr_bounds: tuple[float, float]
    elr_ar_rho: tuple[float, float]
    elr_ar_sd: tuple[float, float]
    family_probs: tuple[float, float, float]
    p10_tail: tuple[float, float]
    p1_range: tuple[float, float]
    p1_loguniform_prob: float
    p1_gap: float
    exp_p1_min: float
    settlement_change_prob: float
    settlement_kappa_sd: float
    noise_probs: tuple[float, float, float]
    cpg_alpha: tuple[float, float]
    ln_sigma0: tuple[float, float]
    ln_eta: tuple[float, float]
    inflation_prob: float
    infl_mean: tuple[float, float]
    infl_ar_rho: tuple[float, float]
    infl_ar_sd: tuple[float, float]
    regime_prob: float
    regime_enter: tuple[float, float]
    regime_stay: tuple[float, float]
    regime_shock: tuple[float, float]
    report_speed: tuple[float, float]
    case_bias_mean: tuple[float, float]
    case_ay_rho: tuple[float, float]
    case_ay_sd: tuple[float, float]
    case_cal_rho: tuple[float, float]
    case_cal_sd: tuple[float, float]
    case_lag_drift: tuple[float, float]
    case_noise_sd: tuple[float, float]
    no_case_prob: float
    recovery_prob: float
    recovery_cell_prob: tuple[float, float]
    recovery_max_frac: tuple[float, float]
    heavy_prob: float
    large_rate: tuple[float, float]
    large_max_per_ay: int
    gpd_xi: tuple[float, float]
    gpd_beta: tuple[float, float]
    large_cap: float
    large_report_mean: float
    large_settle_mean: tuple[float, float]
    large_case_sd: float
    ay_cat_prob: float
    ay_cat_xi: float
    ay_cat_beta: float
    cal_shock_prob: float
    cal_shock_log: tuple[float, float]
    artefact_prob: float
    artefact_max_rows: int
    artefact_max_lag: int
    # Paper revision ablation (docs/paper_revision_plan.md, registered before training). "realized": the frozen
    # Phase 2 prior, case reserves scale the realized future attritional payments. "expected": they scale the
    # expected outstanding amount on reported claims at the cell's own cost level instead, so they carry no
    # information about future process noise, future inflation or calendar shocks. Default keeps the frozen prior.
    case_basis: str = "realized"

    @classmethod
    def from_dict(cls, d: dict) -> "PriorConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        required = {f.name for f in dataclasses.fields(cls) if f.default is dataclasses.MISSING}
        unknown = set(d) - names
        missing = required - set(d)
        if unknown or missing:
            raise ValueError(f"prior config: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
        out = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        cfg = cls(**out)
        for name in ("family_probs", "noise_probs"):
            p = getattr(cfg, name)
            if len(p) != 3 or abs(sum(p) - 1.0) > 1e-3 or min(p) < 0:
                raise ValueError(f"{name} must be 3 probabilities summing to 1")
        if cfg.case_basis not in CASE_BASES:
            raise ValueError(f"case_basis must be one of {CASE_BASES}")
        return cfg

    def mechanism_off(self, *names: str) -> "PriorConfig":
        """Copy with whole mechanisms switched off (for ablations and tests)."""
        zero = {
            "settlement_change": {"settlement_change_prob": 0.0},
            "inflation": {"inflation_prob": 0.0},
            "regime": {"regime_prob": 0.0},
            "recovery": {"recovery_prob": 0.0},
            "heavy": {"heavy_prob": 0.0, "ay_cat_prob": 0.0, "cal_shock_prob": 0.0},
            "artefact": {"artefact_prob": 0.0},
        }
        changes: dict = {}
        for n in names:
            if n not in zero:
                raise ValueError(f"unknown mechanism {n!r}; choose from {sorted(zero)}")
            changes.update(zero[n])
        return dataclasses.replace(self, **changes)


@dataclasses.dataclass
class PriorBatch:
    """One batch of synthetic triangles; every tensor is float32 except ``family``/``noise``."""

    paid_cum: torch.Tensor  # (B, 10, 10) full square, loss ratio per EP_i
    incurred_cum: torch.Tensor  # (B, 10, 10) case incurred = paid + case reserves
    ep: torch.Tensor  # (B, 10) premium, USD thousands
    tokens: torch.Tensor  # (B, 55, 8) observed tokens, same columns as extract_features
    target_r: torch.Tensor  # (B, 10) r_i = Paid_{i,10} - Paid_{i,11-i}; r_1 = 0
    target_r_total: torch.Tensor  # (B,) sum_i R_i / sum_i EP_i
    flags: dict[str, torch.Tensor]  # (B,) bool per mechanism switch
    family: torch.Tensor  # (B,) int64 index into FAMILIES
    noise: torch.Tensor  # (B,) int64 index into NOISES
    params: dict[str, torch.Tensor]  # sampled scalars per triangle, for diagnostics

    def to(self, device: torch.device | str) -> "PriorBatch":
        mv = lambda t: t.to(device)  # noqa: E731
        return PriorBatch(
            paid_cum=mv(self.paid_cum), incurred_cum=mv(self.incurred_cum), ep=mv(self.ep),
            tokens=mv(self.tokens), target_r=mv(self.target_r), target_r_total=mv(self.target_r_total),
            flags={k: mv(v) for k, v in self.flags.items()}, family=mv(self.family), noise=mv(self.noise),
            params={k: mv(v) for k, v in self.params.items()},
        )

    def __len__(self) -> int:
        return int(self.paid_cum.shape[0])


# ---------------------------------------------------------------------------
# samplers
# ---------------------------------------------------------------------------


class _Rng:
    def __init__(self, gen: torch.Generator):
        self.g = gen

    def u(self, lo: float, hi: float, *shape: int) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(*shape, generator=self.g, dtype=DTYPE)

    def ur(self, rng: tuple[float, float], *shape: int) -> torch.Tensor:
        return self.u(rng[0], rng[1], *shape)

    def n(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=self.g, dtype=DTYPE)

    def bern(self, p: float | torch.Tensor, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=self.g, dtype=DTYPE) < p

    def cat(self, probs: tuple[float, ...], b: int) -> torch.Tensor:
        return torch.multinomial(torch.tensor(probs, dtype=DTYPE), b, replacement=True, generator=self.g)

    def poisson(self, rate: torch.Tensor) -> torch.Tensor:
        return torch.poisson(rate.clamp_min(0.0), generator=self.g)

    def gamma(self, shape: torch.Tensor) -> torch.Tensor:
        """Standard gamma; shape 0 gives 0."""
        pos = shape > 0
        x = torch._standard_gamma(torch.where(pos, shape, torch.ones_like(shape)), generator=self.g)
        return torch.where(pos, x, torch.zeros_like(x))

    def gpd(self, xi: torch.Tensor, beta: torch.Tensor, *shape: int) -> torch.Tensor:
        u = torch.rand(*shape, generator=self.g, dtype=DTYPE).clamp(1e-7, 1 - 1e-7)
        return beta / xi * ((1.0 - u).pow(-xi) - 1.0)


def _ar1(rng: _Rng, b: int, n: int, rho: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """Stationary AR(1) paths, shape (b, n); rho and sd are (b,)."""
    eps = rng.n(b, n)
    out = torch.empty(b, n, dtype=DTYPE)
    out[:, 0] = eps[:, 0] * sd / torch.sqrt((1.0 - rho**2).clamp_min(1e-4))
    for k in range(1, n):
        out[:, k] = rho * out[:, k - 1] + sd * eps[:, k]
    return out


# ---------------------------------------------------------------------------
# development patterns
# ---------------------------------------------------------------------------


def pattern_parameters(family: torch.Tensor, p1: torch.Tensor, p10: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(theta, omega) of each family from the anchors G(1) = p1 and G(10) = p10.

    exponential: G(t) = 1 - exp(-(t/theta)^omega) with omega = 1 (p10 is then implied by p1).
    Weibull    : same form, omega = ln[ln(1-p10)/ln(1-p1)] / ln 10.
    log-logistic: G(t) = 1 / (1 + (theta/t)^omega), omega = ln[odds(p10)/odds(p1)] / ln 10.
    """
    ln10 = math.log(10.0)
    a1 = -torch.log1p(-p1)
    a10 = -torch.log1p(-p10)
    w_weib = torch.log(a10 / a1) / ln10
    odds1 = p1 / (1.0 - p1)
    odds10 = p10 / (1.0 - p10)
    w_ll = torch.log(odds10 / odds1) / ln10
    omega = torch.where(family == 0, torch.ones_like(p1), torch.where(family == 1, w_weib, w_ll))
    theta_weib = a1.pow(-1.0 / omega)
    theta_ll = odds1.pow(-1.0 / omega)
    theta = torch.where(family == 2, theta_ll, theta_weib)
    return theta, omega


def pattern_cdf(family: torch.Tensor, theta: torch.Tensor, omega: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """G(t) for t >= 0; family/theta/omega broadcast against t."""
    t = t.clamp_min(0.0)
    z = (t / theta).pow(omega)
    g_weib = -torch.expm1(-z)
    g_ll = z / (1.0 + z)
    return torch.where(family == 2, g_ll, g_weib)


# ---------------------------------------------------------------------------
# the generator
# ---------------------------------------------------------------------------


def generate(cfg: PriorConfig, batch_size: int, gen: torch.Generator) -> PriorBatch:
    """Sample ``batch_size`` synthetic triangles (CPU, float32)."""
    b = int(batch_size)
    if b < 1:
        raise ValueError("batch_size must be >= 1")
    r = _Rng(gen)

    flags = {
        "settlement_change": r.bern(cfg.settlement_change_prob, b),
        "inflation": r.bern(cfg.inflation_prob, b),
        "regime": r.bern(cfg.regime_prob, b),
        "recovery": r.bern(cfg.recovery_prob, b),
        "no_case": r.bern(cfg.no_case_prob, b),
        "heavy": r.bern(cfg.heavy_prob, b),
        "ay_cat": r.bern(cfg.ay_cat_prob, b),
        "cal_shock": r.bern(cfg.cal_shock_prob, b),
        "artefact": r.bern(cfg.artefact_prob, b),
    }
    family = r.cat(cfg.family_probs, b)
    noise = r.cat(cfg.noise_probs, b)

    # ---- 3.1 size and premium --------------------------------------------------------
    n_claims = 10.0 ** r.ur(cfg.log10_claims_per_ay, b)  # per AY at AY-1 premium
    log_ep = torch.empty(b, N_AY, dtype=DTYPE)
    log_ep[:, 0] = r.ur(cfg.log_ep1_k, b)
    drift = r.ur(cfg.ep_drift, b)
    vol = r.ur(cfg.ep_vol, b)
    steps = drift[:, None] + vol[:, None] * r.n(b, N_AY - 1)
    jumps = r.bern(cfg.ep_jump_prob, b, N_AY - 1) * r.u(-cfg.ep_jump_size, cfg.ep_jump_size, b, N_AY - 1)
    log_ep[:, 1:] = log_ep[:, :1] + torch.cumsum(steps + jumps, dim=1)
    ep = torch.exp(log_ep)
    n_ay = n_claims[:, None] * ep / ep[:, :1]  # (b, 10) expected claims per AY

    # ---- 3.2 expected loss ratio -------------------------------------------------------
    log_elr = cfg.elr_log_mean + cfg.elr_log_sd * r.n(b)
    ay_cycle = _ar1(r, b, N_AY, r.ur(cfg.elr_ar_rho, b), r.ur(cfg.elr_ar_sd, b))
    elr = torch.exp(log_elr[:, None] + ay_cycle).clamp(*cfg.elr_bounds)  # (b, 10)
    cat_ay = torch.randint(0, N_AY, (b,), generator=gen)
    cat_jump = r.gpd(torch.full((b,), cfg.ay_cat_xi), torch.full((b,), cfg.ay_cat_beta), b).clamp_max(10.0)
    cat_mult = 1.0 + flags["ay_cat"].to(DTYPE)[:, None] * cat_jump[:, None] * torch.nn.functional.one_hot(cat_ay, N_AY).to(DTYPE)
    elr = elr * cat_mult

    # ---- 3.3 development pattern -------------------------------------------------------
    tail = torch.exp(r.u(math.log(cfg.p10_tail[0]), math.log(cfg.p10_tail[1]), b))
    p10 = 1.0 - tail
    hi = torch.clamp(p10 - cfg.p1_gap, max=cfg.p1_range[1])
    lo = torch.full_like(hi, cfg.p1_range[0])
    hi = torch.maximum(hi, lo * 1.01)
    u1 = torch.rand(b, generator=gen, dtype=DTYPE)
    p1_uniform = lo + (hi - lo) * u1
    p1_logu = torch.exp(torch.log(lo) + (torch.log(hi) - torch.log(lo)) * u1)
    p1 = torch.where(r.bern(cfg.p1_loguniform_prob, b), p1_logu, p1_uniform)
    p1 = torch.where(family == 0, p1.clamp_min(cfg.exp_p1_min), p1)
    theta, omega = pattern_parameters(family, p1, p10)
    kappa = flags["settlement_change"].to(DTYPE) * cfg.settlement_kappa_sd * r.n(b)
    speed = torch.exp(kappa[:, None, None] * (_I - 5.5))  # (b, 10, 1)
    fam3, th3, om3 = family.view(b, 1, 1), theta.view(b, 1, 1), omega.view(b, 1, 1)
    lags0 = torch.arange(0, N_LAG + 1, dtype=DTYPE).view(1, 1, N_LAG + 1)
    g_paid = pattern_cdf(fam3, th3, om3, lags0 * speed)  # (b, 10, 11): G_i(0..10)
    dg = g_paid[:, :, 1:] - g_paid[:, :, :-1]  # (b, 10, 10)
    g10 = g_paid[:, :, -1]  # (b, 10)

    # ---- 3.4 calendar-year inflation and regimes ---------------------------------------------
    infl_on = flags["inflation"].to(DTYPE)
    pi = infl_on[:, None] * (
        r.ur(cfg.infl_mean, b)[:, None] + _ar1(r, b, N_CAL, r.ur(cfg.infl_ar_rho, b), r.ur(cfg.infl_ar_sd, b))
    )
    enter, stay, shock = r.ur(cfg.regime_enter, b), r.ur(cfg.regime_stay, b), r.ur(cfg.regime_shock, b)
    state = torch.zeros(b, dtype=torch.bool)
    regime_path = torch.empty(b, N_CAL, dtype=DTYPE)
    u_reg = torch.rand(b, N_CAL, generator=gen, dtype=DTYPE)
    for k in range(N_CAL):
        state = torch.where(state, u_reg[:, k] < stay, u_reg[:, k] < enter)
        regime_path[:, k] = state.to(DTYPE)
    pi = pi + flags["regime"].to(DTYPE)[:, None] * regime_path * shock[:, None]
    s_cum = torch.cumsum(pi, dim=1)  # S_c, c = 0..18
    cal = _CAL.expand(b, -1, -1)
    s_at = torch.gather(s_cum, 1, cal.reshape(b, -1)).view(b, N_AY, N_LAG)
    infl = torch.exp(s_at - s_at[:, :, :1])  # inflation since the accident year; 1 at lag 1
    cal_pick = torch.randint(0, N_CAL, (b,), generator=gen)
    cal_jump = torch.exp(r.ur(cfg.cal_shock_log, b))
    cal_mult = torch.where(
        flags["cal_shock"][:, None, None] & (cal == cal_pick.view(b, 1, 1)),
        cal_jump.view(b, 1, 1), torch.ones(1, dtype=DTYPE),
    )

    # ---- 3.3 attritional payments with the chosen variance structure ---------------------------
    sev = elr / n_ay  # mean severity per claim, loss-ratio units, (b, 10)
    lam = n_ay[:, :, None] * dg  # expected payment counts
    counts = r.poisson(lam)
    mult = infl * cal_mult
    x_odp = counts * sev[:, :, None] * mult
    alpha = r.ur(cfg.cpg_alpha, b).view(b, 1, 1)
    x_cpg = r.gamma(counts * alpha) * (sev[:, :, None] / alpha) * mult
    mean = elr[:, :, None] * dg * mult
    sig = r.ur(cfg.ln_sigma0, b).view(b, 1, 1) * _J.pow(r.ur(cfg.ln_eta, b).view(b, 1, 1))
    x_ln = mean * torch.exp(sig * r.n(b, N_AY, N_LAG) - 0.5 * sig**2)
    nz = noise.view(b, 1, 1)
    x_att = torch.where(nz == 0, x_odp, torch.where(nz == 1, x_cpg, x_ln))

    # ---- 3.6 large losses ----------------------------------------------------------
    k_max = int(cfg.large_max_per_ay)
    heavy = flags["heavy"].to(DTYPE).view(b, 1, 1)
    rate = r.ur(cfg.large_rate, b).view(b, 1, 1)
    n_large = r.poisson(rate.expand(b, N_AY, 1)).clamp_max(k_max)  # (b, 10, 1)
    slot = torch.arange(k_max, dtype=DTYPE).view(1, 1, k_max)
    active = (slot < n_large) & (heavy > 0)  # (b, 10, K)
    xi = r.ur(cfg.gpd_xi, b).view(b, 1, 1)
    beta = r.ur(cfg.gpd_beta, b).view(b, 1, 1)
    size = r.gpd(xi, beta, b, N_AY, k_max).clamp_max(cfg.large_cap) * elr[:, :, None] * active
    rep = 1 + r.poisson(torch.full((b, N_AY, k_max), cfg.large_report_mean)).clamp_max(N_LAG - 1)
    settle_mean = r.ur(cfg.large_settle_mean, b).view(b, 1, 1).expand(b, N_AY, k_max)
    pay = rep + r.poisson(settle_mean)  # may exceed 10: paid in the tail
    lag = _J.view(1, 1, 1, N_LAG)
    infl_pay = torch.gather(infl, 2, (pay.clamp_max(N_LAG) - 1).long())  # (b, 10, K)
    paid_large_k = (lag == pay[..., None]).to(DTYPE) * (size * infl_pay)[..., None]  # (b, 10, K, 10)
    x_large = paid_large_k.sum(dim=2)
    a_large = torch.exp(cfg.large_case_sd * r.n(b, N_AY, k_max))
    case_large = (((lag >= rep[..., None]) & (lag < pay[..., None])).to(DTYPE) * (size * a_large)[..., None]).sum(dim=2)
    tail_large = (size * (pay > N_LAG)).sum(dim=2)  # (b, 10)

    # ---- 3.5 recoveries (negative paid increments) --------------------------------------------
    x = x_att + x_large
    p_before = torch.cumsum(x, dim=2) - x  # paid to the end of lag j-1
    rec_on = flags["recovery"].to(DTYPE).view(b, 1, 1)
    hit = r.bern(r.ur(cfg.recovery_cell_prob, b).view(b, 1, 1), b, N_AY, N_LAG)
    frac = torch.rand(b, N_AY, N_LAG, generator=gen, dtype=DTYPE) * r.ur(cfg.recovery_max_frac, b).view(b, 1, 1)
    rec = rec_on * hit * frac * p_before.clamp_min(0.0)
    rec[:, :, 0] = 0.0
    x = x - rec
    paid = torch.cumsum(x, dim=2)

    # ---- 3.5 case reserves and incurred ------------------------------------------------
    p_att = torch.cumsum(x_att, dim=2)
    tail_att = elr * (1.0 - g10) * infl[:, :, -1]
    future = (p_att[:, :, -1:] - p_att) + tail_att[:, :, None]  # realised + expected tail
    r_speed = r.ur(cfg.report_speed, b).view(b, 1, 1)
    g_rep = pattern_cdf(fam3, th3, om3, lags0[:, :, 1:] * speed * r_speed)  # H_i(j)
    g_j = g_paid[:, :, 1:]
    w = ((g_rep - g_j) / (1.0 - g_j).clamp_min(1e-6)).clamp(0.0, 1.0)
    if cfg.case_basis == "realized":
        true_os = w * future.clamp_min(0.0)
    elif cfg.case_basis == "expected":
        # E[outstanding on reported claims | AY parameters, cost level of the cell's calendar year]
        # = w * ELR_i * (1 - G_i(j)) * infl_ij = ELR_i * (H_i(j) - G_i(j)) * infl_ij; no random number is drawn here,
        # so the rest of the batch (paid, targets, every other draw) is identical to the realized basis
        true_os = w * elr[:, :, None] * (1.0 - g_j).clamp_min(0.0) * infl
    else:
        raise ValueError(f"case_basis must be one of {CASE_BASES}")
    bias = r.ur(cfg.case_bias_mean, b)
    b_ay = _ar1(r, b, N_AY, r.ur(cfg.case_ay_rho, b), r.ur(cfg.case_ay_sd, b))
    d_cal = _ar1(r, b, N_CAL, r.ur(cfg.case_cal_rho, b), r.ur(cfg.case_cal_sd, b))
    d_at = torch.gather(d_cal, 1, cal.reshape(b, -1)).view(b, N_AY, N_LAG)
    drift_lag = r.ur(cfg.case_lag_drift, b).view(b, 1, 1) * (_J - 1) / (N_LAG - 1)
    sd_case = torch.sqrt(r.ur(cfg.case_noise_sd, b).view(b, 1, 1) ** 2 + 1.0 / n_ay[:, :, None].clamp_min(1.0))
    log_a = bias.view(b, 1, 1) + b_ay[:, :, None] + d_at + drift_lag + sd_case * r.n(b, N_AY, N_LAG)
    # case reserves exist only while reported claims are still open: a small company can have
    # none left at late lags (as many real triangles do at lag 10)
    open_claims = r.poisson(n_ay[:, :, None] * (g_rep - g_j).clamp_min(0.0))
    case = torch.where(open_claims > 0, true_os * torch.exp(log_a), torch.zeros_like(true_os)) + case_large
    case = case * (~flags["no_case"]).to(DTYPE).view(b, 1, 1)
    incurred = paid + case

    # ---- 3.7 data-quality artefacts: early cells booked late as zero ----------------------------
    rows = torch.randint(1, cfg.artefact_max_rows + 1, (b, 1, 1), generator=gen)
    lags = torch.randint(1, cfg.artefact_max_lag + 1, (b, 1, 1), generator=gen)
    zero = flags["artefact"].view(b, 1, 1) & (_I < rows + 1) & (_J <= lags)
    paid = torch.where(zero, torch.zeros_like(paid), paid)
    incurred = torch.where(zero, torch.zeros_like(incurred), incurred)

    # ---- targets ----------------------------------------------------------------
    latest = torch.gather(paid, 2, (_LATEST - 1).view(1, N_AY, 1).expand(b, -1, -1)).squeeze(2)
    target_r = paid[:, :, -1] - latest
    target_r[:, 0] = 0.0
    target_total = (target_r * ep).sum(dim=1) / ep.sum(dim=1)

    params = {
        "n_claims": n_claims, "elr_mean": elr.mean(dim=1), "p1": p1, "p10": p10, "theta": theta,
        "omega": omega, "kappa": kappa, "infl_mean": pi.mean(dim=1), "report_speed": r_speed.view(b),
        "case_bias": bias, "large_rate": rate.view(b) * flags["heavy"].to(DTYPE),
    }
    out = PriorBatch(
        paid_cum=paid.contiguous(), incurred_cum=incurred.contiguous(), ep=ep,
        tokens=tokens_from_cumulative(paid, incurred), target_r=target_r, target_r_total=target_total,
        flags=flags, family=family, noise=noise, params=params,
    )
    return out
