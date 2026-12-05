"""看板的“策略归并”页：待复核清单、已归并列表（可撤销）与兜底检查。决定写回 configs/strategy_registry.csv。"""

import json

import duckdb
import streamlit as st

from ..backtest import matching
from ..config import PATHS
from .backtest import prepare, stamp, window

LABEL = {"auto": "自动归并", "confirmed": "人工确认", "pending": "待复核", "rejected": "人工否决"}


@st.cache_data
def titles():
    """docid -> (标题, 链接)；来自 reports 表。"""
    with duckdb.connect(str(PATHS["database"]), read_only=True) as con:
        return {d: (t, u) for d, t, u in con.sql("select docid, title, source_url from reports").fetchall()}


def excerpt(docid, name):
    """解析文本里策略名附近的原文；找不到就取首页开头。"""
    pages = json.loads((PATHS["parsed_text"] / f"{docid}.json").read_text())["pages"]
    text = "\n".join(p["text"] for p in pages)
    at = max(text.find(name), 0)
    return text[max(at - 200, 0):at + 500].strip()


def describe(picks, broker, series, name):
    """一个策略的概况与每篇研报的标题、链接、原文片段。"""
    g = picks[(picks.broker == broker) & (picks.series_raw == series) & (picks.strategy_raw == name)]
    if g.empty:
        st.text("（快照里没有，可能已被归并或排除）")
        return
    st.text(f"{g.docid.nunique()} 篇研报，{g.release_date.min():%m-%d} 至 {g.release_date.max():%m-%d}；"
            f"标的：{'、'.join(list(dict.fromkeys(g.raw.astype(str)))[:10])}")
    for docid, h in g.groupby("docid"):
        title, url = titles().get(docid, ("（无标题）", ""))
        st.markdown(f"- {h.release_date.iloc[0]:%Y-%m-%d}　[{title}]({url})")
        with st.expander("原文片段"):
            st.text(excerpt(docid, name))


def decide(registry, row, status):
    registry.loc[row.name, "status"] = status
    matching.save(registry)
    st.rerun()


def show():
    path = PATHS["backtest"] / "picks.csv"
    if not path.exists():
        st.info("还没有输入快照，先运行 `uv run --extra backtest rotation backtest`。")
        return
    registry = matching.load().reset_index(drop=True)
    key = stamp()
    picks = prepare(key)[4]
    counts = registry.status.value_counts()
    cols = st.columns(4)
    for col, status in zip(cols, ["pending", "auto", "confirmed", "rejected"]):
        col.metric(LABEL[status], int(counts.get(status, 0)))
    st.caption("同一个策略在不同期研报里可能被抽成不同的名字。程序自动归并有把握的，没把握的列在这里，由你决定；"
               "复核前按独立策略处理。新增研报后运行 `rotation backtest` 会产生新的待复核项。决定一次永久有效。")

    st.subheader("待复核")
    pending = registry[registry.status == "pending"]
    if pending.empty:
        st.success("没有待复核的归并。")
    for _, row in pending.iterrows():
        with st.container(border=True):
            st.markdown(f"**{row.broker}｜{row.series}｜{row.raw}**　→　建议并入　**{row.canonical_series}｜{row.canonical}**")
            st.caption(f"依据：{row.evidence}")
            st.markdown("**待并入**")
            describe(picks, row.broker, row.series, row.raw)
            st.markdown("**建议并入的**")
            describe(picks, row.broker, row.canonical_series, row.canonical)
            left, right, _ = st.columns([1, 1, 4])
            if left.button("合并", key=f"merge{row.name}", type="primary"):
                decide(registry, row, "confirmed")
            if right.button("保持独立", key=f"split{row.name}"):
                decide(registry, row, "rejected")

    st.subheader("已决定的归并")
    done = registry[registry.status != "pending"].assign(状态=lambda x: x.status.map(LABEL))
    st.dataframe(done[["broker", "series", "raw", "canonical_series", "canonical", "状态", "evidence"]]
                 .rename(columns={"broker": "券商", "series": "系列", "raw": "原文策略名", "canonical_series": "并入系列",
                                  "canonical": "并入策略", "evidence": "依据"}), width="stretch", hide_index=True)
    merged = registry[registry.status.isin(matching.DECIDED)]
    if not merged.empty:
        pick = st.selectbox("撤销一条归并（改为人工否决，该策略恢复独立）", merged.index,
                            format_func=lambda i: f"{merged.broker[i]}｜{merged.series[i]}｜{merged.raw[i]} → {merged.canonical[i]}")
        if st.button("撤销"):
            decide(registry, merged.loc[pick], "rejected")

    st.subheader("兜底检查")
    results = window(picks.release_date.min().date(), picks.release_date.max().date(), key)
    if not results:
        return
    signals = results["backtest_signals"]
    signals = signals[signals.variant == "全部研报"]
    per = signals.groupby("strategy_id").agg(信号数=("docid", "size"), 频率=("frequency", "first"),
                                              标的数=("n_picks", "sum"), 有行情=("n_covered", "sum"))
    per["覆盖率"] = (per.有行情 / per.标的数).round(2)
    once = per[(per.频率 == "weekly") & (per.信号数 == 1)]
    low = per[per.覆盖率 < 0.5]
    st.markdown(f"**周频策略只出现过 1 次**（{len(once)} 个）：可能是改名后没有并上，请留意。")
    st.dataframe(once[["信号数", "覆盖率"]], width="stretch")
    st.markdown(f"**标的覆盖率低于 50%**（{len(low)} 个）：曲线只反映一部分标的，可信度低。")
    st.dataframe(low[["信号数", "标的数", "有行情", "覆盖率"]], width="stretch")
