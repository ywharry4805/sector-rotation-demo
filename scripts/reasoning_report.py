"""实验报告：推理开启与关闭对比，以及目标区间内研报的可视化与看板数据；用缓存输出计算，不调用 API。

uv run --extra viz python scripts/reasoning_report.py                 # 2026-10-25 起已下载的全部研报
uv run --extra viz python scripts/reasoning_report.py --latest 10 --out docs/stage_reports/2026-11-30_reasoning
输出：--out 目录下的图、CSV 与 appendix.csv；看板数据 data/dashboard/*.csv。
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from stage_report import (
    BLUE,
    GREY,
    LIGHT_BLUE,
    MODEL_COLORS,
    appendix,
    evaluate_all,
    label_bars,
    strategy_picks,
)

from sector_rotation.cli import catalog
from sector_rotation.config import CONFIG

OUT = Path("docs/stage_reports/2026-12-02")
DASHBOARD = Path("data/dashboard")
MODES = {"extract_v3": "推理开启", "extract_v4": "推理关闭"}
COLORS = {"推理开启": GREY, "推理关闭": BLUE}
RUNS_PER_MODEL = CONFIG["extraction"]["runs_per_model"]
SIZE = 1.0  # 幻灯片用图缩小画布、字号不变，投影时字更大


def fs(width, height):
    return (width * SIZE, height * SIZE)


def fig_consistency(reports, runs):
    """一致研报数与有效请求数。"""
    total = reports.docid.nunique()
    per_model = total * RUNS_PER_MODEL
    reports = reports.assign(has_picks=reports.is_rotation_share >= 0.5)
    count = reports[reports.consistent].groupby(["version", "has_picks"]).size().unstack(
        fill_value=0).reindex(MODES.values(), fill_value=0).reindex(columns=[True, False],
                                                                    fill_value=0)
    fig, (left, right) = plt.subplots(1, 2, figsize=fs(10, 4))
    a = left.bar(count.index, count[True], color=BLUE, label="有本期推荐且一致")
    b = left.bar(count.index, count[False], bottom=count[True], color=GREY, label="均判为无推荐的一致")
    label_bars(left, a)
    label_bars(left, b)
    left.set(title=f"一致性通过的研报数（共 {total} 篇）", ylim=(0, total * 1.12))
    left.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)

    ok = runs.groupby(["version", "model"]).ok.sum().unstack().reindex(MODES.values())
    width = 0.38
    for j, model in enumerate(["deepseek", "qwen"]):
        bars = right.bar([i + (j - 0.5) * width for i in range(2)], ok[model], width,
                         color=MODEL_COLORS[model], label=model)
        label_bars(right, bars)
    right.set_xticks(range(2), ok.index)
    right.set(title=f"有效请求数（每个模型 {per_model} 次）", ylim=(0, per_model * 1.3))
    right.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_consistency.png")


def fig_jaccard(reports):
    """有推荐研报的 Jaccard：全部请求两两，及跨模型两两。"""
    docids = reports[(reports.version == "推理开启") & (reports.is_rotation_share >= 0.5)
                     ].sort_values("jaccard").docid
    names = reports.drop_duplicates("docid").set_index("docid").broker_name
    fig, axes = plt.subplots(1, 2, figsize=fs(11, max(4.6, 0.42 * len(docids))), sharey=True)
    for ax, column, title in zip(axes, ["jaccard", "jaccard_cross_model"],
                                 ["6 次请求两两 Jaccard 均值", "DeepSeek 与 Qwen 之间的 Jaccard 均值"]):
        frame = reports[reports.docid.isin(docids)].pivot(index="docid", columns="version",
                                                           values=column).loc[docids]
        height = 0.38
        for i, mode in enumerate(MODES.values()):
            y = [k + (0.5 - i) * height for k in range(len(frame))]
            bars = ax.barh(y, frame[mode], height, color=COLORS[mode], label=mode)
            for bar, value in zip(bars, frame[mode]):
                ax.text(value + 0.01, bar.get_y() + height / 2, f"{value:.2f}", va="center",
                        fontsize=8)
        ax.axvline(CONFIG["consistency"]["min_jaccard"], color="#4A5568", ls="--", lw=1)
        ax.set(xlim=(0, 1.15), title=title)
    axes[0].set_yticks(range(len(docids)), [f"{names[d]}\n{d}" for d in docids])
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_jaccard.png")


def fig_scatter(reports):
    """有推荐研报的 Jaccard：推理开启（横）对推理关闭（纵），点在对角线上方表示关闭后更一致。"""
    wide = reports[reports.is_rotation_share >= 0.5].pivot(
        index="docid", columns="version", values="jaccard")
    names = reports.drop_duplicates("docid").set_index("docid").broker_name
    fig, ax = plt.subplots(figsize=fs(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    ax.axhline(0.8, color="#4A5568", ls=":", lw=0.8)
    ax.axvline(0.8, color="#4A5568", ls=":", lw=0.8)
    ax.scatter(wide["推理开启"], wide["推理关闭"], s=70, color=BLUE, alpha=0.55, edgecolor="white")
    for docid, row in wide.iterrows():
        if abs(row["推理开启"] - row["推理关闭"]) > 0.25 or min(row) < 0.35:
            ax.annotate(names[docid], (row["推理开启"], row["推理关闭"]), fontsize=8,
                        xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="推理开启 Jaccard", ylabel="推理关闭 Jaccard", xlim=(0, 1.05), ylim=(0, 1.05),
           title=f"{len(wide)} 篇有推荐研报的 Jaccard（虚线：阈值 0.8）")
    fig.tight_layout()
    fig.savefig(OUT / "fig8_scatter.png")


def compare_picks(picks, by_strategy=False):
    """推荐（≥3/6 请求）在两种模式下的异同，只看申万一级。

    默认按（研报，行业）比较；同一组合在两种模式下策略名常写法不同，by_strategy=True 才按策略名比较。"""
    votes = strategy_picks(picks)
    votes = votes[~votes.industry.str.contains(":")]
    keys = ["docid", "broker", "industry"] + (["strategy"] if by_strategy else [])
    on = votes[votes.version == "推理开启"][keys]
    off = votes[votes.version == "推理关闭"][keys]
    both = on.drop_duplicates().merge(off.drop_duplicates(), how="outer", on=keys, indicator=True)
    both["status"] = both._merge.map({"both": "两种模式都有", "left_only": "仅推理开启",
                                      "right_only": "仅推理关闭"})
    return both.drop(columns="_merge")


def fig_picks(diff):
    """每个券商策略级推荐的重合情况。"""
    count = diff.groupby(["broker", "status"]).size().unstack(fill_value=0).reindex(
        columns=["两种模式都有", "仅推理开启", "仅推理关闭"], fill_value=0)
    count = count.loc[count.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=fs(8, max(4, 0.35 * len(count))))
    left = 0
    for status, color in zip(count.columns, [BLUE, GREY, LIGHT_BLUE]):
        ax.barh(count.index, count[status], left=left, color=color, label=status)
        left = left + count[status]
    for y, total in enumerate(count.sum(axis=1)):
        ax.text(total + 0.2, y, str(total), va="center", fontsize=9)
    ax.set(xlabel="研报 × 申万一级行业 条数", title="两种模式抽出的推荐是否相同")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_picks.png")


def latency(runs):
    """同一 (研报, 模型) 内第 2、3 次请求的落盘间隔即单次请求耗时（首次含上一个模型的等待，不用）。"""
    runs = runs.assign(created_at=pd.to_datetime(runs.created_at)).sort_values("created_at")
    runs["seconds"] = runs.groupby(["version", "docid", "model"]).created_at.diff().dt.total_seconds()
    return runs[runs.run > 1]


def cost(runs):
    """token 合计与单次请求耗时（秒，中位数）。"""
    table = runs.groupby(["version", "model"]).agg(
        tokens=("tokens", "sum"), reasoning=("reasoning", "sum"), requests=("tokens", "size"))
    table["seconds"] = latency(runs).groupby(["version", "model"]).seconds.median()
    return table.reindex(pd.MultiIndex.from_product([MODES.values(), ["deepseek", "qwen"]]))


def fig_cost(table):
    fig, (left, right) = plt.subplots(1, 2, figsize=fs(10, 4))
    width = 0.38
    for j, model in enumerate(["deepseek", "qwen"]):
        part = table.xs(model, level=1)
        x = [i + (j - 0.5) * width for i in range(2)]
        left.bar(x, (part.tokens - part.reasoning) / 1e4, width, color=MODEL_COLORS[model],
                 label=model)
        left.bar(x, part.reasoning / 1e4, width, bottom=(part.tokens - part.reasoning) / 1e4,
                 color=MODEL_COLORS[model], alpha=0.35, hatch="//", label="推理 token（浅色）")
        for xi, value in zip(x, part.tokens / 1e4):
            left.text(xi, value * 1.01 + 1, f"{value:.0f}", ha="center", fontsize=8)
        bars = right.bar(x, part.seconds, width, color=MODEL_COLORS[model], label=model)
        label_bars(right, bars, "{:.0f}")
    handles, labels = left.get_legend_handles_labels()
    left.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(),
                frameon=False, fontsize=9, loc="upper left")
    left.set_xticks(range(2), MODES.values())
    left.set(ylabel="万 token", title=f"每个模型 {int(table.requests.iloc[0])} 次请求的 token",
             ylim=(0, table.tokens.max() / 1e4 * 1.6))
    right.set_xticks(range(2), MODES.values())
    right.set(ylabel="秒", title="单次请求耗时（中位数）", ylim=(0, table.seconds.max() * 1.25))
    right.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_cost.png")


def fig_timeline(info):
    """按外发周统计研报数：有本期推荐 / 均判为无推荐。"""
    info = info.assign(week=pd.to_datetime(info.release_date).dt.to_period("W-SUN").dt.start_time)
    count = info.groupby(["week", "has_picks"]).size().unstack(fill_value=0).reindex(
        columns=[True, False], fill_value=0)
    fig, ax = plt.subplots(figsize=fs(9, 3.8))
    labels = [d.strftime("%m/%d") for d in count.index]
    a = ax.bar(labels, count[True], color=BLUE, label="有本期推荐")
    b = ax.bar(labels, count[False], bottom=count[True], color=GREY, label="均判为无推荐")
    label_bars(ax, a)
    for bar, base, extra in zip(b, count[True], count[False]):
        if extra:
            ax.text(bar.get_x() + bar.get_width() / 2, base + extra + 0.1, str(base + extra),
                    ha="center", fontsize=9)
    ax.set(ylabel="篇", xlabel="外发周（周一起）", title="各周外发的研报数（按外发日期）", ylim=(0, count.sum(axis=1).max() * 1.2))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_timeline.png")


def mapped_votes(votes, info):
    """推理关闭模式、已映射到申万一级的策略级推荐，附外发周。"""
    votes = votes[~votes.industry.str.contains(":")].merge(
        info[["docid", "release_date"]], on="docid")
    return votes.assign(week=pd.to_datetime(votes.release_date).dt.to_period("W-SUN").dt.start_time)


def fig_broker_industry(votes):
    """券商 × 申万一级：该券商有多少篇研报推荐了该行业。"""
    grid = votes.groupby(["broker", "industry"]).docid.nunique().unstack(fill_value=0)
    grid = grid.loc[grid.sum(axis=1).sort_values(ascending=False).index,
                    grid.sum().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=fs(12, max(4, 0.4 * len(grid) + 1.5)))
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(grid.values.max(), 3), aspect="auto")
    for (i, j), value in pd.DataFrame(grid.values).stack().items():
        if value:
            ax.text(j, i, str(value), ha="center", va="center", fontsize=8,
                    color="white" if value >= grid.values.max() * 0.6 else "#1E2A3A")
    ax.set_xticks(range(grid.shape[1]), grid.columns, rotation=60, ha="right")
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("各券商推荐超配各申万一级行业的研报篇数（推理关闭）")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_broker_industry.png")


def fig_industry(votes):
    """超配行业排名与周度热度。"""
    count = votes.groupby("industry").docid.nunique().sort_values()
    top = count.tail(15)
    weekly = votes.groupby(["industry", "week"]).docid.nunique().unstack(fill_value=0)
    weekly = weekly.loc[top.index[::-1]]
    fig, (left, right) = plt.subplots(1, 2, figsize=fs(12, 5.4), gridspec_kw={"width_ratios": [1, 1.3]})
    bars = left.barh(top.index, top.values, color=BLUE)
    for bar, value in zip(bars, top.values):
        left.text(value + 0.2, bar.get_y() + bar.get_height() / 2, str(value), va="center", fontsize=9)
    left.set(title="推荐超配的研报篇数（前 15 个行业）", xlim=(0, top.max() * 1.15))
    right.imshow(weekly, cmap="Blues", aspect="auto", vmin=0)
    for (i, j), value in pd.DataFrame(weekly.values).stack().items():
        if value:
            right.text(j, i, str(value), ha="center", va="center", fontsize=8,
                       color="white" if value >= weekly.values.max() * 0.6 else "#1E2A3A")
    right.set_xticks(range(weekly.shape[1]), [d.strftime("%m/%d") for d in weekly.columns])
    right.set_yticks(range(weekly.shape[0]), weekly.index)
    right.tick_params(length=0)
    for spine in right.spines.values():
        spine.set_visible(False)
    right.set_title("各周外发研报的推荐篇数（周一起）")
    fig.tight_layout()
    fig.savefig(OUT / "fig7_industry.png")


def export_dashboard(reports, runs, picks, info):
    """看板数据：两种模式的研报级指标、策略级推荐与请求记录。"""
    DASHBOARD.mkdir(parents=True, exist_ok=True)
    meta = info[["docid", "title", "release_date"]]
    reports.merge(meta, on="docid").drop(columns=["models", "rule_issues"], errors="ignore").to_csv(
        DASHBOARD / "reports.csv", index=False)
    strategy_picks(picks).merge(meta[["docid", "release_date"]], on="docid").to_csv(
        DASHBOARD / "picks.csv", index=False)
    latency(runs).to_csv(DASHBOARD / "latency.csv", index=False)
    runs.to_csv(DASHBOARD / "runs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-10-25", help="外发日期不早于")
    parser.add_argument("--latest", type=int, help="改为取最近 N 篇")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    frame = catalog()
    frame = frame.head(args.latest) if args.latest else frame[frame.release_time >= args.start].reset_index(drop=True)
    reports, consensus, runs, picks = evaluate_all(MODES, frame)
    diff = compare_picks(picks)
    table = cost(runs)
    diff.to_csv(OUT / "picks_diff.csv", index=False)
    compare_picks(picks, True).to_csv(OUT / "strategy_picks_diff.csv", index=False)
    reports.to_csv(OUT / "report_consistency.csv", index=False)
    current = reports[reports.version == MODES[CONFIG["extraction"]["prompt_version"]]]
    info = frame[["docid", "broker", "title", "release_date"]].merge(
        current[["docid", "is_rotation_share", "consistent"]], on="docid").assign(
        has_picks=lambda x: x.is_rotation_share >= 0.5)
    votes = mapped_votes(strategy_picks(picks[picks.version == "推理关闭"]), info)

    def draw(chart, heatmap):
        """chart、heatmap 为两类图的画布缩放比例。"""
        global SIZE
        SIZE = chart
        fig_consistency(reports, runs)
        fig_jaccard(reports)
        fig_scatter(reports)
        fig_picks(diff)
        fig_cost(table)
        fig_timeline(info)
        SIZE = heatmap
        fig_broker_industry(votes)
        fig_industry(votes)

    draw(1.0, 1.0)
    OUT = OUT / "slides"
    OUT.mkdir(exist_ok=True)
    draw(0.75, 0.62)
    OUT, SIZE = args.out, 1.0
    export_dashboard(reports, runs, picks, info)
    appendix(strategy_picks(picks[picks.version == "推理关闭"]), OUT)
    (DASHBOARD / "appendix.csv").write_bytes((OUT / "appendix.csv").read_bytes())

    print(reports.groupby("version").agg(consistent=("consistent", "sum"),
                                         with_picks=("is_rotation_share",
                                                     lambda s: (s >= 0.5).sum())).to_string())
    print(runs.groupby(["version", "model"]).ok.sum().to_string())
    print(table.round(1).to_string())
    print(diff.groupby("status").size().to_string())
    print(diff[diff.status != "两种模式都有"].to_string())
