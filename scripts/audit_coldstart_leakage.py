"""Leakage audit for the cold-start truncation (boundary 1; reviewer questions of 2026-12-16).

Uses validation companies only (R2). For every validation triangle and every k = 1..10 it builds a copy whose
dropped accident years (all but the latest k) are overwritten with wild values: paid, incurred, bulk and premium.
It then checks that nothing a method uses changes:
  1. extension-model logits (dropped years hidden as attention keys, features zeroed, relative premium from the
     retained years only);
  2. the observed-cell features of the retained years;
  3. the relative premium vector of the retained years;
  4. chain ladder with peer tail and BF (point, BF exposure, own-factor count);
  5. the target (reserve of the retained years over their premium), also when the dropped years' reserves change.
It also checks that the peers behind the comparators' factors and ELR are validation companies only, that none
is a test company, and that they are ObservedTriangle objects (upper triangle only). A positive control perturbs
one retained year and must change the logits. Writes reports/phase4/coldstart_leakage_audit.md and .json.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase4_coldstart import (N, comparator_points, load_coldstart_model, peer_factors, predict_k,  # noqa: E402
                                          retained_mask, retained_target, validation_peers)
from scripts.run_phase4_test import load_all  # noqa: E402
from src.baselines.bf import fit_bf_prior  # noqa: E402
from src.data.pipeline import Phase0Config  # noqa: E402
from src.data.schedule_p import LOWER_MASK, ObservedTriangle, extract_features  # noqa: E402
from src.model.reserving_pfn import relative_log_ep  # noqa: E402

CKPT = ROOT / "models/reservingpfn_coldstart.pt"
UPPER_AY = np.array([i for i in range(N) for j in range(N - i)])  # accident year of each of the 55 tokens


def perturb(o: ObservedTriangle, rows: np.ndarray, rng: np.random.Generator) -> ObservedTriangle:
    """Overwrite the upper-triangle cells and premium of the given accident years with wild finite values."""
    def wild(a: np.ndarray) -> np.ndarray:
        a = np.array(a, float, copy=True)
        for i in rows:
            cols = np.arange(N - i)
            a[i, cols] = rng.uniform(1e3, 1e6, size=cols.size) * (1 + np.arange(cols.size))
        a[LOWER_MASK] = np.nan
        return a
    ep = np.array(o.ep_net, float, copy=True)
    ep[rows] = rng.uniform(1e3, 1e7, size=len(rows))
    return dataclasses.replace(o, ep_net=ep, paid_cum=wild(o.paid_cum), incurred_total=wild(o.incurred_total),
                               bulk=wild(o.bulk) * 0.01)


def main() -> None:
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    split = pd.read_csv(ROOT / "data/splits/company_split.csv")
    test_codes = set(split.loc[split.split == "test", "grcode"].astype(int))
    val_codes = set(split.loc[split.split == "validation", "grcode"].astype(int))
    keep = (meta.split == "validation").to_numpy()
    vobs = [o for o, kk in zip(obs, keep) if kk]
    vmeta = meta[keep].reset_index(drop=True)
    assert set(vmeta.split) == {"validation"}  # R2
    model, _ = load_coldstart_model(CKPT)
    rng = np.random.default_rng(20261267)

    tok = torch.as_tensor(np.stack([extract_features(o) for o in vobs]), dtype=torch.float32)
    ep = torch.as_tensor(np.stack([o.ep_net for o in vobs]), dtype=torch.float32)
    # peers behind the comparators: validation companies only, upper triangles only
    peer_check = []
    priors = {}
    for v in vmeta.vintage.unique():
        for ln in vmeta.line.unique():
            lp = validation_peers(obs, meta, v, ln)
            codes = {int(p.grcode) for p in lp}
            peer_check.append({"vintage": v, "line": ln, "n_peers": len(lp), "all_validation": codes <= val_codes,
                               "any_test": bool(codes & test_codes),
                               "all_observed_triangles": all(isinstance(p, ObservedTriangle) for p in lp)})
            priors[(v, ln)] = (peer_factors(lp), fit_bf_prior(lp, ln))

    rows = []
    for k in range(1, N + 1):
        dropped = np.arange(0, N - k)
        pobs = [perturb(o, dropped, rng) for o in vobs]
        ptok = torch.as_tensor(np.stack([extract_features(o) for o in pobs]), dtype=torch.float32)
        pep = torch.as_tensor(np.stack([o.ep_net for o in pobs]), dtype=torch.float32)
        m = retained_mask(len(vobs), k)
        kept_tok = UPPER_AY >= N - k
        d_logit = float((predict_k(model, tok, ep, k) - predict_k(model, ptok, pep, k)).abs().max())
        d_feat = float((tok[:, kept_tok] - ptok[:, kept_tok]).abs().max())
        d_rel = float((relative_log_ep(ep, m) - relative_log_ep(pep, m)).abs().max())
        d_comp, d_target = 0.0, 0.0
        for o, po in zip(vobs, pobs):
            pf, prior = priors[(o.vintage, o.line)]
            a, b = comparator_points(o, k, pf, prior), comparator_points(po, k, pf, prior)
            d_comp = max(d_comp, *(abs(float(a[x]) - float(b[x])) for x in ("cl", "bf", "bf_exposure", "ep_k", "own_factors")))
            reserve = rng.uniform(0, 1e3, size=N)
            wild_res = reserve.copy()
            wild_res[dropped] = rng.uniform(1e5, 1e8, size=dropped.size)
            d_target = max(d_target, abs(retained_target(reserve, o.ep_net, k) - retained_target(wild_res, po.ep_net, k)))
        # positive control: perturb the oldest retained year; the logits must move
        ctrl = [perturb(o, np.array([N - k]), rng) for o in vobs]
        ctok = torch.as_tensor(np.stack([extract_features(o) for o in ctrl]), dtype=torch.float32)
        cep = torch.as_tensor(np.stack([o.ep_net for o in ctrl]), dtype=torch.float32)
        d_ctrl = float((predict_k(model, tok, ep, k) - predict_k(model, ctok, cep, k)).abs().max())
        rows.append({"k": k, "n_triangles": len(vobs), "max_diff_logits": d_logit, "max_diff_retained_features": d_feat,
                     "max_diff_rel_premium": d_rel, "max_diff_comparators": d_comp, "max_diff_target": d_target,
                     "positive_control_logit_change": d_ctrl})
    t = pd.DataFrame(rows)
    pc = pd.DataFrame(peer_check)
    ok = bool((t[["max_diff_logits", "max_diff_retained_features", "max_diff_rel_premium", "max_diff_comparators",
                  "max_diff_target"]].to_numpy() == 0).all() and (t.positive_control_logit_change > 1e-3).all()
              and pc.all_validation.all() and not pc.any_test.any() and pc.all_observed_triangles.all())
    out = ROOT / "reports/phase4"
    (out / "coldstart_leakage_audit.json").write_text(json.dumps({"passed": ok, "per_k": rows, "peers": peer_check},
                                                                  indent=2, default=str), encoding="utf-8")
    fmt = lambda df: "\n".join(["| " + " | ".join(df.columns) + " |", "|" + " --- |" * len(df.columns)] +
                               ["| " + " | ".join(f"{x:.3g}" if isinstance(x, float) else str(x) for x in r) + " |" for r in df.itertuples(index=False)])
    md = ["# 冷启动截断的泄露审计（验证集公司，测试集打开后应审稿意见增加）", "",
          "做法：把被截掉的事故年（除最近 k 个以外）的已付、已报案、IBNR 与保费全部改成离谱的数值，检查各方法用到的东西是否完全不变；"
          "再改动一个保留的事故年作为阳性对照，扩展模型的输出必须改变。", "",
          f"**结论：{'通过' if ok else '未通过'}。**", "", fmt(t), "",
          "比较方法所用同业（进展因子与 BF 的 ELR）：", "", fmt(pc), ""]
    (out / "coldstart_leakage_audit.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
