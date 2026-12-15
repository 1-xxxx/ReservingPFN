"""Markdown reports for Phase 0: data summary, exclusion list and manual-audit samples."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import schedule_p as sp
from src.data.pipeline import Phase0Config, Phase0Dataset
from src.data.schedule_p import (
    FEATURE_NAMES,
    LINE_LABELS,
    LOWER_MASK,
    RULE_EMPTY,
    RULE_EP,
    UPPER_INDEX,
    UPPER_MASK,
    incurred_cum,
    raw_file,
    upper_empty_rate,
)

EMPTY_THRESHOLDS = (0.0, 0.10, 0.25, 0.50, 0.75)


def _q(values: np.ndarray, qs=(0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)) -> list[float]:
    return [float(np.quantile(values, q)) for q in qs] if len(values) else [float("nan")] * len(qs)


def _fmt(x: float, nd: int = 0) -> str:
    if x != x:
        return "-"
    return f"{x:,.{nd}f}"


def _pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "-"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join([" --- "] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def funnel_table(ds: Phase0Dataset, cfg: Phase0Config, vintage: str) -> str:
    c = ds.companies[ds.companies["vintage"] == vintage]
    rows = []
    tot = dict(raw=0, f1=0, f2=0, kept=0, val=0, test=0)
    for line in cfg.lines:
        x = c[c["line"] == line]
        n = dict(
            raw=len(x),
            f1=int((x["exclusion_rule"] == RULE_EP).sum()),
            f2=int((x["exclusion_rule"] == RULE_EMPTY).sum()),
            kept=int((x["status"] == "retained").sum()),
            val=int((x["split"] == "validation").sum()),
            test=int((x["split"] == "test").sum()),
        )
        for k in tot:
            tot[k] += n[k]
        rows.append([line, str(n["raw"]), str(n["f1"]), str(n["f2"]), str(n["kept"]), _pct(n["kept"], n["raw"]),
                     str(n["val"]), str(n["test"]), _pct(n["val"], n["kept"])])
    rows.append(["**合计**", str(tot["raw"]), str(tot["f1"]), str(tot["f2"]), str(tot["kept"]), _pct(tot["kept"], tot["raw"]),
                 str(tot["val"]), str(tot["test"]), _pct(tot["val"], tot["kept"])])
    return _table(["险种", "原始公司数", "F1 剔除", "F2 剔除", "保留", "保留率", "验证折", "测试集", "验证占比"], rows)


def sensitivity_table(ds: Phase0Dataset, cfg: Phase0Config, vintage: str) -> str:
    c = ds.companies[(ds.companies["vintage"] == vintage) & (ds.companies["exclusion_rule"] != RULE_EP)]
    rows = []
    for line in cfg.lines:
        rate = c.loc[c["line"] == line, "upper_empty_rate"].to_numpy()
        rows.append([line, str(len(rate))] + [str(int((rate > t).sum())) for t in EMPTY_THRESHOLDS])
    hdr = ["险种", "通过 F1 的公司"] + [f"阈值 {int(t * 100)}% 时剔除" for t in EMPTY_THRESHOLDS]
    return _table(hdr, rows)


def premium_table(ds: Phase0Dataset, cfg: Phase0Config, vintage: str) -> str:
    rows = []
    for line in cfg.lines:
        obs = ds.observed[(vintage, line)]
        tot = np.array([o.ep_net.sum() for o in obs])
        rows.append([line, str(len(obs))] + [_fmt(v) for v in _q(tot)])
    return _table(["险种", "N", "最小", "P5", "P25", "中位数", "P75", "P95", "最大"], rows)


def increment_table(ds: Phase0Dataset, cfg: Phase0Config, vintage: str) -> str:
    later_lag = UPPER_MASK.copy()
    later_lag[:, 0] = False  # incremental cells with j >= 2 (45 cells)
    rows = []
    for line in cfg.lines:
        obs = ds.observed[(vintage, line)]
        n = len(obs)
        paid = np.stack([o.paid_cum for o in obs])
        case = np.stack([incurred_cum(o, cfg.incurred_definition) for o in obs])
        dp = np.full_like(paid, np.nan)
        dp[:, :, 1:] = paid[:, :, 1:] - paid[:, :, :-1]
        dc = np.full_like(case, np.nan)
        dc[:, :, 1:] = case[:, :, 1:] - case[:, :, :-1]
        neg_p = (dp < 0) & later_lag
        neg_c = (dc < 0) & later_lag
        neg_cum = (paid < 0) & UPPER_MASK
        neg_case_res = ((case - paid) < 0) & UPPER_MASK
        rows.append([
            line, str(n),
            _pct(int(neg_p.any(axis=(1, 2)).sum()), n),
            _pct(int(neg_p.sum()), n * int(later_lag.sum())),
            _pct(int(neg_c.any(axis=(1, 2)).sum()), n),
            _pct(int(neg_c.sum()), n * int(later_lag.sum())),
            str(int(neg_cum.any(axis=(1, 2)).sum())),
            str(int(neg_case_res.any(axis=(1, 2)).sum())),
        ])
    return _table(
        ["险种", "N", "含负已付增量的公司占比", "负已付增量格点占比", "含负案件已发生增量的公司占比", "负案件已发生增量格点占比",
         "累计已付为负的公司数", "案件准备金为负的公司数"],
        rows,
    )


def missing_table(ds: Phase0Dataset, cfg: Phase0Config, vintage: str) -> str:
    rows = []
    for line in cfg.lines:
        obs = ds.observed[(vintage, line)]
        tg = ds.targets[(vintage, line)]
        n = len(obs)
        absent_up = sum(int((np.isnan(o.paid_cum) & UPPER_MASK).sum()) for o in obs)
        rates = np.array([upper_empty_rate(o) for o in obs])
        low = np.stack([t.paid_cum_lower for t in tg])[:, LOWER_MASK]
        rows.append([
            line, str(n), str(absent_up), str(int((rates > 0).sum())), f"{100 * rates.mean():.2f}%",
            f"{100 * rates.max():.1f}%", str(int(np.isnan(low).sum())), str(int((low == 0).sum())),
        ])
    return _table(
        ["险种", "N", "上三角缺行格点", "上三角含空格点的公司", "上三角空格点均值", "上三角空格点最大",
         "下三角缺行格点", "下三角已付为 0 的格点"],
        rows,
    )


def target_table(ds: Phase0Dataset, cfg: Phase0Config, vintage: str) -> str:
    rows = []
    for line in cfg.lines:
        tg = ds.targets[(vintage, line)]
        r = np.array([t.reserve_total_lr for t in tg])
        R = np.stack([t.reserve for t in tg])
        q = _q(r, (0.1, 0.5, 0.9))
        rows.append([line, str(len(tg)), f"{q[0]:.3f}", f"{q[1]:.3f}", f"{q[2]:.3f}",
                     str(int((R.sum(1) < 0).sum())), str(int((R < 0).any(1).sum()))])
    return _table(["险种", "N", "r_total P10", "r_total 中位数", "r_total P90", "总准备金为负的公司", "含 R_i<0 的公司"], rows)


def premium_rule_year_table(ds: Phase0Dataset, cfg: Phase0Config, vintage: str) -> str:
    """For companies with exactly one accident year failing F1: which year it is.

    A spike on one accident year across many companies points to a defect in the source
    file rather than to the companies themselves.
    """
    first_ay = sp.VINTAGES[vintage]["first_ay"]
    c = ds.companies[(ds.companies["vintage"] == vintage) & (ds.companies["exclusion_rule"] == RULE_EP)]
    rows = []
    for line in cfg.lines:
        x = c[(c["line"] == line) & (c["n_ay_ep_nonpositive_or_missing"] == 1)]
        counts = {first_ay + k: 0 for k in range(10)}
        for ay in x["first_bad_ep_ay"]:
            counts[int(ay)] += 1
        rows.append([line, str(len(x))] + [str(v) for v in counts.values()])
    return _table(["险种", "只有 1 个事故年触发 F1 的公司"] + [str(first_ay + k) for k in range(10)], rows)


def split_table_md(ds: Phase0Dataset) -> str:
    vals = pd.Series(ds.split)
    n_val = int((vals == "validation").sum())
    n_test = int((vals == "test").sum())
    return _table(["GRCODE 总数", "验证折", "测试集", "验证占比"],
                  [[str(len(vals)), str(n_val), str(n_test), _pct(n_val, len(vals))]])


def render_summary(ds: Phase0Dataset, cfg: Phase0Config, run_info: dict, raw_hashes: dict[str, str]) -> str:
    L = []
    L.append("# Phase 0 数据摘要（自动生成）\n")
    L.append(f"- 生成时间（UTC）：{run_info['started_utc']}")
    L.append(f"- Git commit：`{run_info['git']['commit']}`（工作区有未提交改动：{run_info['git']['dirty']}）")
    L.append(f"- 配置文件：`configs/phase0_data.yaml`；运行记录：`{run_info['run_dir']}`")
    L.append(f"- 环境：Python {run_info['environment']['python']}，NumPy {run_info['environment']['numpy']}，"
             f"pandas {run_info['environment']['pandas']}，PyTorch {run_info['environment']['torch']}，"
             f"自动选择设备：{run_info['environment']['auto_device']}")
    L.append("- 金额单位：千美元（与 CAS 原始文件一致）\n")

    L.append("## 1. 口径")
    L.append("- 上三角（观测区）：i + j ≤ 11，共 55 格；下三角（真值区）：i + j > 11，共 45 格。i、j 从 1 开始。")
    L.append("- EP_i：事故年 i 的净已赚保费（`EarnedPremNet`，Schedule P Part 1）。")
    L.append("- 已付：`CumPaidLoss`（Part 3）。已发生（`incurred_definition: "
             f"{cfg.incurred_definition}`）：案件已发生 = Part 2 `IncurLoss` − Part 4 `BulkLoss`（Meyers 2012 的做法）。"
             "Part 2 原值包含公司自己计提的 bulk 与 IBNR，不作为默认口径。")
    L.append("- case_reserve_lr = incurred_cum_lr − paid_cum_lr；所有增量为同一事故年相邻进展期之差，第 1 期增量等于累计值。")
    L.append("- 目标：R_i = Paid_{i,10} − Paid_{i,11−i}（R_1 = 0），r_i = R_i / EP_i，"
             "r_total = Σ_{i=2..10} R_i / Σ_{i=1..10} EP_i。")
    L.append("- 归一化只有一种：第 i 行除以该行自己的 EP_i。没有任何跨格点、跨事故年或跨公司的均值、标准差、最大值缩放。\n")

    L.append("## 2. 过滤规则（按顺序执行，只读取上三角与保费）")
    L.append(f"- **F1** `{RULE_EP}`：任一事故年 EP_i ≤ {cfg.filters.ep_min_exclusive:g} 或缺失 → 剔除（AGENTS.md 指定）。")
    L.append(f"- **F2** `{RULE_EMPTY}`：55 个上三角格点中“空格点”占比 > {cfg.filters.upper_empty_rate_max:.0%} → 剔除。"
             "空格点 = 原始文件缺这一行，或累计已付、Part 2 已发生、bulk & IBNR 三者同时为 0。")
    L.append("- 剔除清单（逐家公司）：`reports/phase0_exclusions.csv`。\n")

    sec = 3
    for vintage in cfg.vintages:
        tag = "主数据集" if vintage == cfg.vintages[0] else "扩展数据集（用途待负责人决定）"
        L.append(f"## {sec}. {vintage}（{tag}）\n")
        L.append(f"### {sec}.1 过滤漏斗与公司划分")
        L.append(funnel_table(ds, cfg, vintage) + "\n")
        L.append(f"### {sec}.2 F2 阈值敏感性（通过 F1 后，不同阈值下会被剔除的公司数）")
        L.append(sensitivity_table(ds, cfg, vintage) + "\n")
        L.append(f"### {sec}.3 F1 触发年份（只有 1 个事故年保费非正或缺失的公司，按事故年计数）")
        L.append(premium_rule_year_table(ds, cfg, vintage) + "\n")
        L.append(f"### {sec}.4 保留公司的净已赚保费（10 个事故年合计，千美元）分位数")
        L.append(premium_table(ds, cfg, vintage) + "\n")
        L.append(f"### {sec}.5 负增量与非单调（保留公司，只看上三角，增量格点为 j ≥ 2 的 45 格）")
        L.append(increment_table(ds, cfg, vintage) + "\n")
        L.append(f"### {sec}.6 上 / 下三角缺失统计（保留公司；下三角只做描述，不参与任何过滤）")
        L.append(missing_table(ds, cfg, vintage) + "\n")
        L.append(f"### {sec}.7 目标描述（保留公司，验证折与测试集合并，仅作口径核对）")
        L.append(target_table(ds, cfg, vintage) + "\n")
        sec += 1

    L.append(f"## {sec}. 公司划分（按 GRCODE 全局划分，跨险种、跨数据集一致）")
    L.append(split_table_md(ds))
    L.append("\n划分文件：`data/splits/company_split.csv`（已冻结，重跑时如不一致会报错）。\n")

    L.append(f"## {sec + 1}. 原始文件 SHA-256")
    L.append(_table(["文件", "SHA-256"], [[f"`{k}`", f"`{v}`"] for k, v in sorted(raw_hashes.items())]))
    L.append("\n数据来源：CAS Loss Reserving Data Pulled from NAIC Schedule P "
             "(https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p)，"
             "1988–1997 版由 Meyers & Shi 整理（2011-09-01 更新），1998–2007 版由 S&P Global Market Intelligence 为 CAS 整理（2025-12 更新）。")
    return "\n".join(L) + "\n"


def exclusion_list(ds: Phase0Dataset) -> pd.DataFrame:
    cols = ["vintage", "line", "grcode", "grname", "exclusion_rule", "n_ay_ep_nonpositive_or_missing", "first_bad_ep_ay",
            "upper_cells_absent", "upper_cells_empty", "upper_empty_rate", "ep_net_total", "single"]
    x = ds.companies[ds.companies["status"] == "excluded"][cols].copy()
    x["upper_empty_rate"] = x["upper_empty_rate"].round(4)
    return x.sort_values(["vintage", "line", "exclusion_rule", "grcode"]).reset_index(drop=True)


def _matrix_md(a: np.ndarray, first_ay: int, nd: int = 0) -> str:
    hdr = ["AY \\ j"] + [str(j) for j in range(1, 11)]
    rows = []
    for i in range(10):
        rows.append([str(first_ay + i)] + [_fmt(a[i, j], nd) if UPPER_MASK[i, j] else "·" for j in range(10)])
    return _table(hdr, rows)


def render_audit_samples(ds: Phase0Dataset, cfg: Phase0Config, picks: list[tuple[str, str]], first_ay: int) -> str:
    """Three companies laid out for a manual check against the raw CSV."""
    L = ["# Phase 0 人工抽查样本（自动生成）\n",
         "每家公司选取该险种保留公司中保费合计处于中位数的一家（规则固定，非人工挑选）。"
         "请在原始 CSV 中按 GRCODE 筛选核对下列数字。矩阵中 `·` 为下三角（不进入任何特征）。\n"]
    for vintage, line in picks:
        obs = ds.observed[(vintage, line)]
        tg = ds.targets[(vintage, line)]
        totals = np.array([o.ep_net.sum() for o in obs])
        k = int(np.argsort(totals)[(len(totals) - 1) // 2])
        o, t = obs[k], tg[k]
        name = ds.companies.query("vintage == @vintage and line == @line and grcode == @o.grcode")["grname"].iloc[0]
        f = ds.features[(vintage, line)][k]
        case = incurred_cum(o, cfg.incurred_definition)
        L.append(f"## {line}：GRCODE {o.grcode}（{name}），划分 = {ds.split[o.grcode]}")
        L.append(f"原始文件：`{raw_file(cfg.raw_dir, vintage, line).relative_to(cfg.raw_dir.parent.parent).as_posix()}`；{LINE_LABELS[line]}\n")
        L.append("**EP_i（EarnedPremNet）**\n")
        L.append(_table([str(first_ay + i) for i in range(10)], [[_fmt(v) for v in o.ep_net]]) + "\n")
        L.append("**累计已付 Paid（CumPaidLoss），上三角**\n")
        L.append(_matrix_md(o.paid_cum, first_ay) + "\n")
        L.append("**案件已发生 = IncurLoss − BulkLoss，上三角**\n")
        L.append(_matrix_md(case, first_ay) + "\n")
        L.append("**特征核对：最新对角线（j = 11 − i）上的 token**\n")
        rows = []
        for i in range(10):
            j = 10 - i
            idx = int(np.where((UPPER_INDEX[:, 0] == i) & (UPPER_INDEX[:, 1] == j - 1))[0][0])
            paid, inc, ep = o.paid_cum[i, j - 1], case[i, j - 1], o.ep_net[i]
            rows.append([str(first_ay + i), str(j), _fmt(paid), _fmt(inc), _fmt(ep),
                         f"{paid / ep:.6f}", f"{f[idx, 4]:.6f}", f"{inc / ep:.6f}", f"{f[idx, 6]:.6f}",
                         f"{(inc - paid) / ep:.6f}", f"{f[idx, 7]:.6f}"])
        L.append(_table(["AY", "j", "Paid", "案件已发生", "EP", "Paid/EP 手算", "paid_cum_lr", "已发生/EP 手算",
                         "incurred_cum_lr", "(已发生−Paid)/EP 手算", "case_reserve_lr"], rows) + "\n")
        L.append("**下三角真实准备金 R_i = Paid_{i,10} − Paid_{i,11−i}**\n")
        rows = []
        for i in range(10):
            rows.append([str(first_ay + i), f"Paid[{i + 1},10] − Paid[{i + 1},{10 - i}]", _fmt(t.paid_ultimate[i]),
                         _fmt(t.paid_latest[i]), _fmt(t.reserve[i]), f"{t.reserve_lr[i]:.6f}"])
        L.append(_table(["AY", "公式", "Paid_{i,10}", "Paid_{i,11−i}", "R_i", "r_i = R_i/EP_i"], rows))
        L.append(f"\nr_total = {t.reserve_total:,.0f} / {o.ep_net.sum():,.0f} = {t.reserve_total_lr:.6f}\n")
        L.append(f"特征列顺序：{', '.join(FEATURE_NAMES)}\n")
    return "\n".join(L)
