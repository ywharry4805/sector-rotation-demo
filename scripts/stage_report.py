"""阶段汇报图表：用当前评估代码对 v1–v3 的缓存输出重新计算，不调用任何 API。

uv run --extra viz python scripts/stage_report.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

from sector_rotation.cli import catalog
from sector_rotation.config import CONFIG, PATHS
from sector_rotation.evaluation.consistency import STRATEGY_ALIAS, evaluate_report, mode
from sector_rotation.extraction.llm import load_runs
from sector_rotation.normalize.industry import load_map

OUT = Path("docs/stage_reports/2026-11-30")
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
VERSIONS = {"extract_v1": "v1", "extract_v2": "v2", "extract_v3": "v3"}
BLUE, LIGHT_BLUE, ORANGE, GREY = "#2F6FDE", "#9DB9EE", "#D9822B", "#B8C2CC"
MODEL_COLORS = {"deepseek": BLUE, "kimi": ORANGE, "qwen": "#2A9D8F"}
EMPTY_UNIVERSE = {"taxonomy": None, "size": None, "description": None}
# 同一组合在不同请求中的写法不同，仅用于汇报展示的归并


font_manager.fontManager.addfont(FONT)
plt.rcParams |= {"font.family": font_manager.FontProperties(fname=FONT).get_name(),
                 "axes.unicode_minus": False, "axes.spines.top": False,
                 "axes.spines.right": False, "figure.dpi": 150}


def evaluate_all(versions=VERSIONS, frame=None):
    """每个版本重新评估 frame（默认最近 10 篇）；v1 没有样本池字段，补空值后同口径比较。"""
    table = load_map(PATHS["industry_map"])
    cfg = CONFIG["consistency"]
    reports, consensus, runs, picks = [], [], [], []
    for version, label in versions.items():
        for row in (catalog().head(10) if frame is None else frame).itertuples():
            records = load_runs(PATHS["llm_output"], row.docid, version)
            for r in records:
                if r["parsed"] is not None:
                    r["parsed"].setdefault("universe", EMPTY_UNIVERSE)
            parsed = json.loads((PATHS["parsed_text"] / f"{row.docid}.json").read_text())
            report, agreed, run_picks = evaluate_report(row.docid, records, parsed, row.release_date, table,
                                                6, cfg["min_jaccard"], cfg["vote_share"])
            reports.append(report | {"version": label, "broker_name": row.broker})
            consensus.append(agreed.assign(version=label, consistent=report["consistent"]))
            picks.append(run_picks.assign(version=label, broker=row.broker, title=row.title,
                                          consistent=report["consistent"]))
            runs += [{"version": label, "docid": row.docid, "model": r["model_name"],
                      "run": r["run"], "ok": r["parsed"] is not None and r["finish_reason"] == "stop",
                      "tokens": r["usage"]["total_tokens"],
                      "reasoning": (r["usage"].get("completion_tokens_details") or {})
                      .get("reasoning_tokens") or 0, "created_at": r["created_at"]}
                     for r in records]
    return (pd.DataFrame(reports), pd.concat(consensus, ignore_index=True), pd.DataFrame(runs),
            pd.concat(picks, ignore_index=True))


def strategy_picks(picks):
    """每篇研报每个策略/组合的超配行业：至少一半请求（3/6）抽到才保留。"""
    picks = picks[picks.direction == "overweight"].assign(
        run_key=picks.model_name + picks.run.astype(str),
        strategy=picks.strategy.fillna("（单一组合）").str.replace(r"\s", "", regex=True)
        .str.replace(r"^\d+月", "", regex=True)
        .replace(STRATEGY_ALIAS))
    votes = picks.groupby(["version", "docid", "broker", "title", "consistent", "strategy",
                           "industry"],
                          as_index=False).agg(votes=("run_key", "nunique"),
                                              raw=("industry_raw", mode), rank=("rank", "median"),
                                              weight=("weight", "median"),
                                              code=("instrument_code", mode))
    return votes[votes.votes >= 3].sort_values(["docid", "strategy", "rank", "industry"],
                                               ascending=[False, True, True, True])


def markdown_table(votes):
    rows = []
    for (docid, broker, consistent, strategy), g in votes.groupby(
            ["docid", "broker", "consistent", "strategy"], sort=False):
        mapped = g[~g.industry.str.contains(":")].industry
        unmapped = g[g.industry.str.contains(":")].raw
        rows.append(f"| {broker} | {docid} | {'是' if consistent else '否'} | {strategy} | "
                    f"{'、'.join(mapped) or '—'} | {'、'.join(unmapped) or '—'} |")
    return "\n".join(["| 券商 | docid | 一致 | 策略/组合 | 超配申万一级 | 未映射名称（二级/指数/主题） |",
                      "|---|---|---|---|---|---|", *rows])


def fig_strategy_heatmap(votes):
    """券商×策略 推荐的申万一级行业矩阵，颜色深浅为抽到该行业的请求数。"""
    votes = votes[~votes.industry.str.contains(":")]
    votes = votes.assign(row=votes.broker + "·" + votes.strategy)
    grid = votes.pivot_table(index="row", columns="industry", values="votes", aggfunc="max")
    grid = grid[grid.notna().sum().sort_values(ascending=False).index]
    grid = grid.loc[votes.drop_duplicates("row").row]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.imshow(grid.fillna(0), cmap="Blues", vmin=0, vmax=6, aspect="auto")
    for (i, j), value in pd.DataFrame(grid.values).stack().items():
        ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8,
                color="white" if value >= 5 else "#1E2A3A")
    ax.set_xticks(range(grid.shape[1]), grid.columns, rotation=60, ha="right")
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("v3 各券商策略/组合超配的申万一级行业（格内数字：6 次请求中抽到的次数）")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_strategy_industries.png")


def label_bars(ax, bars, fmt="{:.0f}"):
    for bar in bars:
        if bar.get_height():
            ax.annotate(fmt.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2,
                        bar.get_y() + bar.get_height()), ha="center", va="bottom", fontsize=9,
                        xytext=(0, 2), textcoords="offset points")


def fig_versions(reports, runs):
    """一致研报数（区分有推荐/均无推荐）与各模型有效请求数。"""
    reports = reports.assign(has_picks=reports.is_rotation_share >= 0.5)
    count = reports[reports.consistent].groupby(["version", "has_picks"]).size().unstack(
        fill_value=0).reindex(VERSIONS.values(), fill_value=0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    x = range(len(count))
    a = left.bar(x, count[True], color=BLUE, label="有本期推荐且一致")
    b = left.bar(x, count[False], bottom=count[True], color=GREY, label="均判为无推荐的一致")
    label_bars(left, a)
    label_bars(left, b)
    left.set_xticks(x, count.index)
    left.set(title="一致性通过的研报数（共 10 篇）", ylim=(0, 10))
    left.legend(frameon=False, fontsize=9, loc="upper left")

    ok = runs.groupby(["version", "model"]).ok.agg(["sum", "size"]).reset_index()
    width = 0.38
    for i, version in enumerate(VERSIONS.values()):
        part = ok[ok.version == version].sort_values("model", key=lambda m: m != "deepseek")
        for j, item in enumerate(part.itertuples()):
            bar = right.bar(i + (j - 0.5) * width, item.sum, width, color=MODEL_COLORS[item.model],
                            label=item.model)
            label_bars(right, bar)
    handles, labels = right.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    right.legend(unique.values(), unique.keys(), frameon=False, fontsize=9, loc="upper center",
                 ncol=3)
    right.set_xticks(range(3), VERSIONS.values())
    right.set(title="有效请求数（每个模型 30 次）", ylim=(0, 37))
    fig.tight_layout()
    fig.savefig(OUT / "fig1_versions.png")


def fig_jaccard(reports):
    """v3 判为有推荐的研报，三个版本的行业集合 Jaccard。"""
    v3 = reports[reports.version == "v3"]
    docids = v3[v3.is_rotation_share >= 0.5].sort_values("jaccard").docid
    frame = reports[reports.docid.isin(docids)].pivot(index="docid", columns="version",
                                                       values="jaccard").loc[docids]
    names = reports.drop_duplicates("docid").set_index("docid").broker_name
    fig, ax = plt.subplots(figsize=(9, 4.6))
    height = 0.26
    for i, (version, color) in enumerate(zip(VERSIONS.values(), [GREY, ORANGE, BLUE])):
        y = [k + (1 - i) * height for k in range(len(frame))]
        bars = ax.barh(y, frame[version], height, color=color, label=version)
        for bar, value in zip(bars, frame[version]):
            ax.text(value + 0.01, bar.get_y() + height / 2, f"{value:.2f}", va="center", fontsize=8)
    ax.axvline(CONFIG["consistency"]["min_jaccard"], color="#4A5568", ls="--", lw=1)
    ax.text(CONFIG["consistency"]["min_jaccard"], len(frame) - 0.45, "阈值 0.8", fontsize=9,
            ha="center")
    ax.set_yticks(range(len(frame)), [f"{names[d]}\n{d}" for d in frame.index])
    ax.set(xlim=(0, 1.1), xlabel="超配行业集合两两 Jaccard 均值",
           title="有本期推荐的研报：各版本抽取一致性")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_jaccard.png")


def fig_industries(consensus):
    """v3 共识超配的申万一级行业被多少篇研报推荐，区分是否来自一致研报。"""
    picks = consensus[(consensus.version == "v3") & (consensus.direction == "overweight")
                      & ~consensus.industry.str.contains(":")]
    count = picks.groupby(["industry", "consistent"]).docid.nunique().unstack(fill_value=0)
    count = count.reindex(columns=[True, False], fill_value=0)
    count = count.loc[count.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(count.index, count[True], color=BLUE, label="来自一致研报")
    ax.barh(count.index, count[False], left=count[True], color=LIGHT_BLUE, label="来自未通过的研报")
    for y, total in enumerate(count.sum(axis=1)):
        ax.text(total + 0.05, y, str(total), va="center", fontsize=9)
    ax.set(xlabel="超配该行业的研报数", title="v3 共识超配行业（申万一级）", xticks=range(0, 6))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_industries.png")


def fig_tokens(runs):
    """各版本 token 消耗，推理 token 单独标出。"""
    total = runs.groupby(["version", "model"])[["tokens", "reasoning"]].sum().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.38
    for i, version in enumerate(VERSIONS.values()):
        part = total[total.version == version].sort_values("model", key=lambda m: m != "deepseek")
        for j, item in enumerate(part.itertuples()):
            x = i + (j - 0.5) * width
            ax.bar(x, (item.tokens - item.reasoning) / 1e4, width, color=MODEL_COLORS[item.model],
                   label=item.model)
            ax.bar(x, item.reasoning / 1e4, width, bottom=(item.tokens - item.reasoning) / 1e4,
                   color=MODEL_COLORS[item.model], alpha=0.35, hatch="//",
                   label="推理 token（浅色）")
            ax.text(x, item.tokens / 1e4 + 0.8, f"{item.tokens / 1e4:.1f}", ha="center", fontsize=8)
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), frameon=False, fontsize=9, loc="upper left")
    ax.set_xticks(range(3), VERSIONS.values())
    ax.set(ylabel="万 token", title="每轮 60 次请求的 token 消耗", ylim=(0, 72))
    fig.tight_layout()
    fig.savefig(OUT / "fig4_tokens.png")


FREQ = {"weekly": "周度", "monthly": "月度", "biweekly": "双周", "quarterly": "季度"}
TAXONOMY = {"citic_l1": "中信一级", "sw_l1": "申万一级", "sw_l2": "申万二级", "other": "自定义"}


def appendix(votes, out=OUT):
    """附录：研报信息（券商、外发日期、信号与调仓、样本池）与策略级标的；用当前评估结果（推理关闭）。"""
    reports = pd.read_csv(PATHS["evaluation"] / "report_consistency.csv", dtype={"docid": str})
    reports = reports.sort_values("release_time", ascending=False)
    info = pd.DataFrame({
        "券商": reports.broker, "研报名": reports.title, "docid": reports.docid, "外发日期": reports.release_date,
        "落款日": reports.doc_date, "数据截止日": reports.signal_date,
        "调仓频率": reports.rebalance_frequency.map(FREQ),
        "持有起始": reports.holding_start,
        "样本池": reports.universe_taxonomy.map(TAXONOMY) + reports.universe_size.map(
            lambda n: f"（{n:.0f} 个）" if pd.notna(n) else ""),
        "权重形式": reports.weight_type.map({"percent": "比例", "score": "打分",
                                             "rank_only": "排序", "none": "等权/未给出"}),
        "本期推荐": (reports.is_rotation_share >= 0.5).map({True: "有", False: "无"}),
        "一致": reports.consistent.map({True: "是", False: "否"})})

    # 只有研报给出比例或打分时才展示权重；其余研报里个别请求填的数值不可靠
    weighted = set(reports[reports.weight_type.isin(["percent", "score"])].docid)

    def original(row):
        raw = row.raw.replace(" ", "")
        extra = [str(row.code)] if pd.notna(row.code) else []
        extra += [f"{row.weight:g}"] if pd.notna(row.weight) and row.docid in weighted else []
        return f"{raw}（{'，'.join(extra)}）" if extra else raw

    targets = votes.assign(原文推荐=votes.apply(original, axis=1),
                           申万一级=votes.industry.where(~votes.industry.str.contains(":")))
    targets = targets.groupby(["docid", "broker", "strategy"], sort=False).agg(
        原文推荐=("原文推荐", "、".join),
        申万一级=("申万一级", lambda s: "、".join(s.dropna().drop_duplicates()))).reset_index()
    merged = info.merge(targets.drop(columns="broker"), on="docid", how="left")
    merged.to_csv(out / "appendix.csv", index=False)
    for frame in [info, targets]:
        frame = frame.fillna("—").astype(str)
        print("\n".join(["| " + " | ".join(frame.columns) + " |", "|---" * frame.shape[1] + "|",
                         *("| " + " | ".join(row) + " |" for row in frame.values)]))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    reports, consensus, runs, picks = evaluate_all()
    fig_versions(reports, runs)
    fig_jaccard(reports)
    fig_industries(consensus)
    fig_tokens(runs)
    votes = strategy_picks(picks[picks.version == "v3"])
    fig_strategy_heatmap(votes)
    votes.to_csv(OUT / "strategy_picks_v3.csv", index=False)
    print(markdown_table(votes))
    _, _, _, current = evaluate_all({CONFIG["extraction"]["prompt_version"]: "current"})
    appendix(strategy_picks(current))
    summary = reports.groupby("version").agg(
        consistent=("consistent", "sum"),
        with_picks=("is_rotation_share", lambda s: (s >= 0.5).sum()))
    summary["consistent_with_picks"] = reports[reports.consistent & (
        reports.is_rotation_share >= 0.5)].groupby("version").size()
    summary["valid_runs"] = runs.groupby("version").ok.sum()
    summary["tokens_10k"] = (runs.groupby("version").tokens.sum() / 1e4).round(1)
    print(summary.to_string())
    print(reports.pivot(index="docid", columns="version", values="jaccard").round(2).to_string())
