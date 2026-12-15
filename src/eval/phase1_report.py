"""Markdown report for Phase 1 (baselines), in Chinese, from the scored run.

Inputs are the outputs of scripts/run_phase1.py: the summary table (vintage x split x line x
method), the per-company metrics, side information (BF priors, DeepTriangle training) and
the run metadata. The report also reads the saved predictions (for negative-reserve shares)
and the observed upper triangles (for the negative-increment rate); it never reads targets
beyond the per-company metrics it is given.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.pipeline import Phase0Config, load_observed
from src.data.schedule_p import LINES, UPPER_MASK

ROOT = Path(__file__).resolve().parents[2]

METHOD_ORDER = ["mack", "odp_bootstrap", "bf", "bayes_csr", "deep_triangle"]
METHOD_LABEL = {
    "mack": "Mack CL",
    "odp_bootstrap": "ODP Bootstrap",
    "bf": "BF",
    "bayes_csr": "贝叶斯 CSR",
    "deep_triangle": "DeepTriangle",
}
LINE_CN = {
    "ppauto": "私人乘用车责任 (ppauto)",
    "comauto": "商业车责任 (comauto)",
    "wkcomp": "工伤 (wkcomp)",
    "medmal": "医疗责任-索赔发生制 (medmal)",
    "othliab": "其他责任-事故发生制 (othliab)",
    "prodliab": "产品责任-事故发生制 (prodliab)",
    "all": "全部险种合并",
}
VINTAGE_CN = {
    "cas_1988_1997": "主基准集 cas_1988_1997（事故年 1988–1997）",
    "cas_1998_2007": "跨年代时间外推基准集 cas_1998_2007（事故年 1998–2007）",
}
LEVEL_TAGS = [("75", "75%"), ("90", "90%"), ("95", "95%"), ("99_5", "99.5%")]


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join([" --- "] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _f(x, nd=4) -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _p(x, nd=1) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}%"


def _methods(df: pd.DataFrame) -> list[str]:
    return [m for m in METHOD_ORDER if m in set(df["method"])]


# ------------------------------------------------------------------ main metric tables
def metric_table(summary: pd.DataFrame, company: pd.DataFrame, vintage: str, split: str, line: str) -> str:
    s = summary[(summary["vintage"] == vintage) & (summary["split"] == split) & (summary["line"] == line)]
    c = company[(company["vintage"] == vintage) & (company["split"] == split)]
    if line != "all":
        c = c[c["line"] == line]
    header = ["方法", "n", "RRE 均值", "RRE 中位数", "偏差", "MdAPE", "CRPS"]
    header += [f"覆盖 {lab}" for _, lab in LEVEL_TAGS] + [f"宽度 {lab}" for _, lab in LEVEL_TAGS]
    header += ["秒/三角形", "警告/回退/失败"]
    rows = []
    for m in _methods(s):
        r = s[s["method"] == m].iloc[0]
        med_rre = float(c.loc[c["method"] == m, "rre"].median())
        row = [METHOD_LABEL[m], str(int(r["n"])), _f(r["rre"]), _f(med_rre), _f(r["bias"]), f"{r['mdape']:.1f}%",
               _f(r["crps"])]
        row += [_p(r[f"cover_{t}"]) for t, _ in LEVEL_TAGS]
        row += [_f(r[f"width_{t}"], 3) for t, _ in LEVEL_TAGS]
        row += [_f(r["seconds"], 2), f"{int(r['n_warning'])}/{int(r['n_fallback'])}/{int(r['n_failed'])}"]
        rows.append(row)
    return _table(header, rows)


def rank_table(summary: pd.DataFrame, vintage: str, split: str) -> str:
    """Per line, the method with the lowest mean RRE and the lowest mean CRPS (descriptive only)."""
    rows = []
    for line in list(LINES) + ["all"]:
        s = summary[(summary["vintage"] == vintage) & (summary["split"] == split) & (summary["line"] == line)]
        if s.empty:
            continue
        best_rre = s.loc[s["rre"].idxmin()]
        best_crps = s.loc[s["crps"].idxmin()]
        cov95 = s.set_index("method")["cover_95"]
        rows.append([LINE_CN[line], f"{METHOD_LABEL[best_rre['method']]} ({best_rre['rre']:.4f})",
                     f"{METHOD_LABEL[best_crps['method']]} ({best_crps['crps']:.4f})",
                     " / ".join(f"{METHOD_LABEL[m]} {_p(cov95[m], 0)}" for m in _methods(s))])
    return _table(["险种", "RRE 均值最低", "CRPS 最低", "95% 区间覆盖率（名义 95%）"], rows)


def worst_table(company: pd.DataFrame, vintage: str, split: str, k: int = 3) -> str:
    c = company[(company["vintage"] == vintage) & (company["split"] == split)]
    rows = []
    for m in _methods(c):
        x = c[c["method"] == m].nlargest(k, "rre")
        for _, r in x.iterrows():
            note = str(r.get("note", "") or "")
            note = note if len(note) <= 90 else note[:87] + "..."
            rows.append([METHOD_LABEL[m], r["line"], str(int(r["grcode"])), _f(r["true_reserve_lr"], 3),
                         _f(r["point_lr"], 3), _f(r["rre"], 3), r["status"], note.replace("|", "/")])
    return _table(["方法", "险种", "GRCODE", "真实准备金/保费", "点估计/保费", "RRE", "状态", "备注"], rows)


# ------------------------------------------------------------------ robustness / failure records
def status_table(company: pd.DataFrame, vintage: str) -> str:
    c = company[company["vintage"] == vintage]
    rows = []
    for m in _methods(c):
        x = c[c["method"] == m]
        n = len(x)
        cnt = x["status"].value_counts()
        rows.append([METHOD_LABEL[m], str(n)] + [f"{int(cnt.get(s, 0))} ({_p(cnt.get(s, 0) / n)})"
                                                 for s in ("ok", "warning", "fallback", "failed")])
    return _table(["方法", "三角形数（验证+测试）", "ok", "warning", "fallback", "failed"], rows)


def _count_note(notes: pd.Series, pattern: str) -> int:
    return int(notes.fillna("").str.contains(pattern, regex=True).sum())


def odp_table(company: pd.DataFrame, vintage: str) -> str:
    c = company[(company["vintage"] == vintage) & (company["method"] == "odp_bootstrap")]
    rows = []
    for line in list(LINES) + ["all"]:
        x = c if line == "all" else c[c["line"] == line]
        n = len(x)
        notes = x["note"].fillna("")
        rep = notes.str.extract(r"C: (\d+)/(\d+) replicates")
        rep_share = (rep[0].astype(float).sum() / (n * float(rep[1].dropna().iloc[0]))) if rep[0].notna().any() else 0.0
        rows.append([LINE_CN[line], str(n),
                     f"{_count_note(notes, r'(?:^|; )A:')} ({_p(_count_note(notes, r'(?:^|; )A:') / n)})",
                     f"{_count_note(notes, r'(?:^|; )B:')} ({_p(_count_note(notes, r'(?:^|; )B:') / n)})",
                     f"{_count_note(notes, r'(?:^|; )C:')} ({_p(_count_note(notes, r'(?:^|; )C:') / n)})",
                     _p(rep_share, 2),
                     f"{_count_note(notes, r'(?:^|; )D:')} ({_p(_count_note(notes, r'(?:^|; )D:') / n)})"])
    return _table(["险种", "三角形数", "A：拟合增量≤0", "B：数据列和≤0 因子置 1", "C：重抽样列和≤0",
                   "C 类重抽样占全部重抽样", "D：无法 bootstrap（点质量）"], rows)


def bayes_table(company: pd.DataFrame, vintage: str, cfg: dict) -> str:
    c = company[(company["vintage"] == vintage) & (company["method"] == "bayes_csr")]
    bc = cfg["methods"]["bayes_csr"]
    n_draws = bc["n_chains"] * bc["n_draws"]
    rows = []
    for line in list(LINES) + ["all"]:
        x = c if line == "all" else c[c["line"] == line]
        notes = x["note"].fillna("")
        rhat = notes.str.extract(r"rhat=([0-9.naninf]+)")[0].astype(float)
        ess = notes.str.extract(r"ess=([0-9.naninf]+)")[0].astype(float)
        div = notes.str.extract(r"divergent=(\d+)")[0].astype(float)
        excl = notes.str.extract(r"(\d+) upper cell\(s\) with paid <= 0")[0].astype(float).fillna(0)
        rows.append([LINE_CN[line], str(len(x)),
                     str(int((rhat > bc["rhat_max"]).sum())),
                     _f(float(np.nanmax(rhat)) if rhat.notna().any() else float("nan"), 3),
                     _f(float(np.nanmedian(ess)) if ess.notna().any() else float("nan"), 0),
                     _f(float(np.nanmin(ess)) if ess.notna().any() else float("nan"), 0),
                     str(int((div > bc["max_divergent_frac"] * n_draws).sum())),
                     _p(float(div.sum() / (n_draws * div.notna().sum())) if div.notna().any() else float("nan"), 2),
                     str(int((excl > 0).sum())),
                     str(int((x["status"] == "failed").sum()))])
    return _table(["险种", "三角形数", f"R-hat>{bc['rhat_max']}", "最大 R-hat", "ESS 中位数", "ESS 最小",
                   f"发散>{bc['max_divergent_frac']:.0%}", "发散转移总占比", "含 paid≤0 被剔除单元格", "失败"],
                  rows)


def mack_bf_table(company: pd.DataFrame, vintage: str) -> str:
    c = company[company["vintage"] == vintage]
    patterns = {
        "mack": [("reserve <= 0: normal", "准备金≤0，改用正态"), ("zero Mack variance", "方差为 0，点质量"),
                 ("factor\\(s\\) set to 1", "列和≤0，因子置 1"), ("sigma2", "σ² 外推/回归填补"),
                 ("non-finite Mack variance", "方差非有限（失败）")],
        "bf": [("ODP set-up failed", "ODP 设定失败：仅先验+CL 因子"), ("F<=0", "F≤0：该事故年 BF 准备金置 0"),
               ("replicates with a factor set to 1", "重抽样因子置 1")],
    }
    rows = []
    for m, pats in patterns.items():
        notes = c.loc[c["method"] == m, "note"].fillna("")
        n = len(notes)
        for pat, label in pats:
            k = _count_note(notes, pat)
            rows.append([METHOD_LABEL[m], label, f"{k} ({_p(k / n if n else float('nan'))})"])
    return _table(["方法", "回退原因（可多选）", "三角形数（占比）"], rows)


def upper_negative_increment_table(cfg: dict) -> str:
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / cfg["phase0_config"]).read_text(encoding="utf-8")), ROOT)
    rows = []
    for vintage in cfg["vintages"]:
        tot_n = tot_any = tot_cells = tot_neg = 0
        for line in LINES:
            z = load_observed(p0.processed_dir, vintage, line)
            cum = z["paid_cum"]
            inc = cum.copy()
            inc[:, :, 1:] = cum[:, :, 1:] - cum[:, :, :-1]
            neg = (inc < 0) & UPPER_MASK[None]
            n = cum.shape[0]
            any_neg = int(neg.any(axis=(1, 2)).sum())
            n_cells = int(n * UPPER_MASK.sum())
            rows.append([vintage, LINE_CN[line], str(n), f"{any_neg} ({_p(any_neg / n)})",
                         _p(neg.sum() / n_cells, 2)])
            tot_n, tot_any, tot_cells, tot_neg = tot_n + n, tot_any + any_neg, tot_cells + n_cells, tot_neg + int(neg.sum())
        rows.append([vintage, "**合计**", str(tot_n), f"{tot_any} ({_p(tot_any / tot_n)})", _p(tot_neg / tot_cells, 2)])
    return _table(["数据集", "险种", "三角形数", "上三角含负 paid 增量的三角形", "负增量单元格占比"], rows)


def negative_reserve_table(company: pd.DataFrame, run_dir: Path, vintage: str) -> str:
    c = company[company["vintage"] == vintage]
    rows = []
    for m in _methods(c):
        x = c[c["method"] == m]
        neg_point = int((x["point_lr"] < 0).sum())
        shares = []
        for line in LINES:
            f = run_dir / "predictions" / vintage / line / f"{m}.npz"
            if f.exists():
                with np.load(f) as z:
                    s = z["total_samples"]
                    shares.append(np.nanmean(np.where(np.isfinite(s), s < 0, np.nan), axis=1))
        share = float(np.mean(np.concatenate(shares))) if shares else float("nan")
        rows.append([METHOD_LABEL[m], str(len(x)), f"{neg_point} ({_p(neg_point / len(x))})", _p(share, 2)])
    return _table(["方法", "三角形数", "点估计 < 0", "预测抽样 < 0 的平均占比（未截断）"], rows)


def timing_table(company: pd.DataFrame, side: dict) -> str:
    rows = []
    for vintage in sorted(company["vintage"].unique()):
        c = company[company["vintage"] == vintage]
        for m in _methods(c):
            s = c.loc[c["method"] == m, "seconds"]
            extra = ""
            if m == "deep_triangle":
                extra = f"训练 {side['deep_triangle'][vintage]['train_seconds']:.0f} 秒（一次，按数据集）"
            rows.append([vintage, METHOD_LABEL[m], _f(s.mean(), 3), _f(s.median(), 3), _f(s.max(), 2),
                         _f(s.sum() / 60.0, 1), extra])
    return _table(["数据集", "方法", "均值（秒）", "中位数", "最大", "合计（分钟，单进程计）", "备注"], rows)


def bf_prior_table(side: dict) -> str:
    rows = []
    for vintage, pri in side["bf_priors"].items():
        for line in LINES:
            p = pri[line]
            rows.append([vintage, LINE_CN[line], _f(p["elr"], 4), _f(p["log_sd"], 3), str(p["n_peers"])])
    return _table(["数据集", "险种", "先验 ELR（验证集公司 CL 损失率中位数）", "log 标准差", "验证集公司数"], rows)


def deep_triangle_table(side: dict, cfg: dict) -> str:
    rows = []
    for vintage, d in side["deep_triangle"].items():
        rows.append([vintage, str(d["n_peers"]), str(d.get("n_sequences", "-")), ", ".join(map(str, d["best_epochs"])),
                     _f(d["train_seconds"], 1)])
    return _table(["数据集", "训练公司-险种（验证集）", "训练序列数", "各集成成员早停轮数", "训练秒数"], rows)


# ------------------------------------------------------------------ literature comparison
# Kuo (2019), DeepTriangle, arXiv:1804.09253, Table 1: MAPE of the ultimate paid loss at lag 10,
# 50 companies per line (Meyers 2015 subset), accident years 1988-1997. Models: Mack, bootstrap
# ODP, Meyers' CIT and LIT, AutoML, DeepTriangle (company embedding, trained on the same
# companies' upper triangles).
KUO_2019_MAPE = {
    "comauto": {"Mack": 0.060, "ODP": 0.217, "CIT": 0.052, "LIT": 0.052, "AutoML": 0.068, "DeepTriangle": 0.043},
    "othliab": {"Mack": 0.134, "ODP": 0.223, "CIT": 0.165, "LIT": 0.152, "AutoML": 0.142, "DeepTriangle": 0.109},
    "ppauto": {"Mack": 0.038, "ODP": 0.039, "CIT": 0.038, "LIT": 0.040, "AutoML": 0.036, "DeepTriangle": 0.025},
    "wkcomp": {"Mack": 0.053, "ODP": 0.105, "CIT": 0.054, "LIT": 0.054, "AutoML": 0.067, "DeepTriangle": 0.046},
}


def literature_table(company: pd.DataFrame, cfg: dict, vintage: str = "cas_1988_1997", split: str = "test") -> str:
    """MAPE of the ultimate paid loss, Kuo's (2019) definition: mean over companies of
    |UL_hat - UL| / UL with UL = paid to date + reserve (so |UL_hat - UL| = |R_hat - R|)."""
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / cfg["phase0_config"]).read_text(encoding="utf-8")), ROOT)
    c = company[(company["vintage"] == vintage) & (company["split"] == split)]
    rows = []
    for line in ("comauto", "othliab", "ppauto", "wkcomp"):
        z = load_observed(p0.processed_dir, vintage, line)
        latest = np.nansum(np.where(UPPER_MASK & (np.add.outer(np.arange(10), np.arange(10)) == 9),
                                    z["paid_cum"], 0.0), axis=(1, 2))
        ep = z["ep_net"].sum(axis=1)
        info = {int(g): (latest[k], ep[k]) for k, g in enumerate(z["grcode"])}
        x = c[c["line"] == line]
        ours = []
        for m in _methods(x):
            y = x[x["method"] == m]
            lat = np.array([info[int(g)][0] for g in y["grcode"]])
            ept = np.array([info[int(g)][1] for g in y["grcode"]])
            ul = lat + y["true_reserve"].to_numpy()
            err = (y["point_lr"].to_numpy() * ept - y["true_reserve"].to_numpy()) / np.where(ul > 0, ul, np.nan)
            ours.append(f"{METHOD_LABEL[m]} {np.nanmean(np.abs(err)):.3f}")
        n = int(x["grcode"].nunique())
        kuo = KUO_2019_MAPE[line]
        rows.append([LINE_CN[line], str(n), " / ".join(ours), " / ".join(f"{k} {v:.3f}" for k, v in kuo.items())])
    return _table(["险种", "本研究公司数", "本研究 MAPE（终极赔款口径）", "Kuo (2019) 表 1 MAPE（50 家公司子集）"], rows)


# ------------------------------------------------------------------ assembly
def render_phase1_report(summary: pd.DataFrame, company: pd.DataFrame, side: dict, cfg: dict, meta: dict) -> str:
    run_dir = ROOT / meta.get("run_dir", "")
    git = meta.get("git", {})
    env = meta.get("environment", {})
    out = ["# Phase 1 基准模型报告", ""]
    out += [
        f"- 运行目录：`{meta.get('run_dir', '-')}`；git 提交 `{git.get('commit', '-')}`"
        f"（工作区{'有' if git.get('dirty') else '无'}未提交改动）；开始时间（UTC）{meta.get('started_utc', '-')}",
        f"- 环境：Python {env.get('python', '-')}，numpy {env.get('numpy', '-')}，pandas {env.get('pandas', '-')}，"
        f"torch {env.get('torch', '-')}，设备 {env.get('auto_device', '-')}；随机种子 {cfg['seed']}",
        "- 本文件由 `scripts/run_phase1.py` 自动生成，数字与 `reports/phase1_baselines_summary.csv`、"
        "`reports/phase1_company_metrics.csv` 一致。",
        "",
        "## 0. 口径",
        "",
        "- **主报告只看测试集公司**（Phase 0 冻结的 85% 公司）。验证集公司（15%）的上三角是 BF 先验和 DeepTriangle "
        "的训练数据，其结果放在附录，不作为方法比较依据。任何方法、任何超参数都没有用测试集结果调过。",
        "- 所有模型只接收 `ObservedTriangle`（下三角为 NaN）；真值（下三角）只在全部预测落盘之后由评分函数读取。",
        "- 指标都在总准备金 R_total = Σ_{i=2..10} R_i 上、按保费归一化（除以 Σ_{i=1..10} EP_i），使不同规模公司可比：",
        "  - RRE = |R̂ − R| / ΣEP（相对准备金误差，表中给出公司均值和中位数）；偏差 = (R̂ − R) / ΣEP 的均值；",
        "  - MdAPE = |R̂ − R| / |R| 的公司中位数；CRPS 用预测抽样的无偏估计（归一化尺度）；",
        "  - 覆盖率 = 真值落入中心预测区间 [q_(1−l)/2, q_(1+l)/2] 的公司比例，名义水平 l = 75/90/95/99.5%；"
        "宽度 = 区间长度 / ΣEP 的均值。",
        "- 状态：ok；warning（按设计产出，但收敛诊断报警，仅贝叶斯 CSR 使用）；fallback（使用了文档化的回退）；"
        "failed（无可用分布，返回点质量，仍计入评分）。失败和回退的三角形**全部计入**指标，没有剔除。",
        "- Mack 与 ODP Bootstrap 的点估计都是链梯法准备金（ODP 的极大似然估计即链梯法，England & Verrall 2002），"
        "因此两者 RRE、偏差、MdAPE 相同，区别只在预测分布（CRPS、覆盖率、宽度）。",
        "",
    ]
    sec = 1
    for vintage in cfg["vintages"]:
        out += [f"## {sec}. {VINTAGE_CN.get(vintage, vintage)}：测试集公司", ""]
        out += [f"### {sec}.1 全部险种合并", "", metric_table(summary, company, vintage, "test", "all"), ""]
        out += [f"### {sec}.2 各险种最优方法（描述性）", "", rank_table(summary, vintage, "test"), ""]
        out += [f"### {sec}.3 分险种明细", ""]
        for line in LINES:
            out += [f"**{LINE_CN[line]}**", "", metric_table(summary, company, vintage, "test", line), ""]
        out += [f"### {sec}.4 每种方法 RRE 最大的 3 家测试集公司（异常值透明披露）", "",
                worst_table(company, vintage, "test"), ""]
        sec += 1

    out += [f"## {sec}. 稳健性与失败记录（验证集 + 测试集全部三角形）", ""]
    out += [f"### {sec}.1 各方法状态统计", ""]
    for vintage in cfg["vintages"]:
        out += [f"**{vintage}**", "", status_table(company, vintage), ""]
    out += [f"### {sec}.2 上三角负 paid 增量（数据本身的性质）", "", upper_negative_increment_table(cfg), ""]
    out += [f"### {sec}.3 ODP Bootstrap 回退类型", "",
            "A：拟合增量 m ≤ 0 的单元格用 sqrt(|m|) 计算残差（m = 0 的单元格不进残差池）；"
            "B：数据中某发展列的 CL 列和 ≤ 0，该因子置 1；C：某次重抽样的伪三角形列和 ≤ 0，该次该因子置 1；"
            "D：φ 非正/非有限或可用残差 < 2，无法形成 bootstrap 分布，返回链梯法点质量（failed）。"
            "未来增量的过程方差对负均值用符号镜像的 gamma 分布（Shapland 2016），**不做截断**。", ""]
    for vintage in cfg["vintages"]:
        out += [f"**{vintage}**", "", odp_table(company, vintage), ""]
    out += [f"### {sec}.4 负准备金（不截断）", ""]
    for vintage in cfg["vintages"]:
        out += [f"**{vintage}**", "", negative_reserve_table(company, run_dir, vintage), ""]
    out += [f"### {sec}.5 Mack 与 BF 的回退原因", ""]
    for vintage in cfg["vintages"]:
        out += [f"**{vintage}**", "", mack_bf_table(company, vintage), ""]
    out += [f"### {sec}.6 贝叶斯 CSR 收敛诊断", "",
            "R-hat 为秩归一化分裂 R-hat（Vehtari 等 2021，取 bulk 与 tail 的较大者），ESS 为 bulk ESS，"
            "均在 E[R_total | θ] 上计算；发散转移按 4 条链 × 1000 次抽样统计。", ""]
    for vintage in cfg["vintages"]:
        out += [f"**{vintage}**", "", bayes_table(company, vintage, cfg), ""]
    sec += 1

    out += [f"## {sec}. BF 先验与 DeepTriangle 训练信息", "", bf_prior_table(side), "", deep_triangle_table(side, cfg), ""]
    sec += 1
    out += [f"## {sec}. 与文献对照（防稻草人检查）", "",
            "按 Kuo (2019, arXiv:1804.09253, 表 1) 的口径计算：对每家公司，终极赔款 UL = 已付 + 准备金，"
            "MAPE = 公司平均 |UL̂ − UL| / UL。注意两者样本不同：Kuo 用 Meyers (2015) 挑选的每险种 50 家公司，"
            "本研究用 Phase 0 过滤后保留的全部测试集公司，因此只能比较量级；另外 Kuo 的 DeepTriangle "
            "带公司嵌入、在同一批公司的上三角上训练，而本研究的 DeepTriangle 只在验证集公司上训练、"
            "对测试集公司是零样本预测。Meyers (2015, CAS Monograph 1) 的结论是：在已付数据上 Mack 与 ODP "
            "Bootstrap 的预测分布偏高，CSR 模型的预测百分位最接近均匀分布。", "",
            literature_table(company, cfg), ""]
    sec += 1
    out += [f"## {sec}. 运行时间（每个三角形）", "", timing_table(company, side), "",
            f"每公司方法在 {cfg['n_workers']} 个进程上并行运行；表中秒数是单个三角形在其进程内的耗时。", ""]
    sec += 1
    out += [f"## 附录 A. 验证集公司结果（BF 先验与 DeepTriangle 的训练公司，不用于方法比较）", ""]
    for vintage in cfg["vintages"]:
        out += [f"**{vintage}，全部险种合并**", "", metric_table(summary, company, vintage, "validation", "all"), ""]
    return "\n".join(out).rstrip() + "\n"
