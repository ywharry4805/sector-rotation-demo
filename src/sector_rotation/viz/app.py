"""行业轮动研报实验看板：读取 scripts/export_dashboard.py（或 reasoning_report.py）导出的 data/dashboard/*.csv。

uv run --extra dashboard streamlit run src/sector_rotation/viz/app.py
"""

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from sector_rotation.analysis.series import complete_series
from sector_rotation.backtest import constituents
from sector_rotation.config import PATHS
from sector_rotation.viz.backtest import show as show_backtest
from sector_rotation.viz.matching_page import show as show_matching

DATA = Path("data/dashboard")
MODES = ["推理关闭", "推理开启"]

st.set_page_config(page_title="行业轮动研报看板", layout="wide")
shared = os.environ.get("DASHBOARD_READONLY") == "1"  # 分享模式只读：没有“策略归并”页，也没有下载
if shared:  # 表格自带的下载工具栏
    st.html("<style>[data-testid='stElementToolbar'] {display: none}</style>")


@st.cache_data
def load(name):
    return pd.read_csv(DATA / f"{name}.csv", dtype={"docid": str})


def week_label(dates):
    return pd.to_datetime(dates).dt.to_period("W-SUN").dt.start_time.dt.strftime("%m/%d 起")


reports, picks, appendix = load("reports"), load("picks"), load("appendix")
latency, runs = load("latency"), load("runs")
reports["外发周"] = week_label(reports.release_date)
picks["外发周"] = week_label(picks.release_date)


@st.cache_resource
def industry_mapping(stamp):
    return constituents.load()


path = constituents.cache_path()
mapping = (industry_mapping((path.stat().st_mtime, PATHS["industry_map"].stat().st_mtime))
           if path.exists() else None)
if mapping:  # 按成分股归属申万一级：一条推荐可能对应多个行业，也可能（宽基）不归任何行业
    taxonomy = reports.drop_duplicates("docid").set_index("docid").universe_taxonomy
    picks = constituents.split_industries(picks.assign(taxonomy=picks.docid.map(taxonomy)), mapping)
else:
    picks = picks[~picks.industry.str.contains(":")]

listing_path = PATHS["candidates"].with_name("series_reports.csv")
with st.sidebar:
    st.title("筛选")
    docids = None  # None 表示不限制（没有系列清单文件时）
    if listing_path.exists():  # 只展示系列清单内的研报
        listing = pd.read_csv(listing_path, dtype=str, keep_default_na=False)
        reports = reports[reports.docid.isin(listing.source_report_id)]
    all_dates = pd.to_datetime(reports.release_date).dt.date
    if listing_path.exists():
        if st.toggle(
                "只看完整系列", value=True,
                help="券商周报/月报清单里，每篇都已抽取进看板的系列；月报不能缺期，周报最多缺 2 周（国庆周不算）。"
                     "下载并抽取完新系列后自动纳入。关掉后显示清单内全部已进看板的研报"):
            listing = complete_series(listing, set(reports.docid))
            st.caption("；".join(f"{b}｜{s}（{len(g)} 篇）" for (b, s), g in listing.groupby(["券商", "系列"]))
                       or "目前没有完整的系列")
        docids = tuple(sorted(set(listing.source_report_id) & set(reports.docid)))
        reports, picks = reports[reports.docid.isin(docids)], picks[picks.docid.isin(docids)]
        if reports.empty:
            st.stop()
    modes = [m for m in MODES if m in set(reports.version)]  # 只导出当前版本时没有“推理开启”
    mode = st.radio("抽取模式", modes, help="推荐内容与一致性按所选模式展示")
    brokers = st.multiselect("券商", sorted(reports.broker_name.unique()))
    only_consistent = st.checkbox("只看一致性通过的研报")
    dates = pd.to_datetime(reports.release_date).dt.date
    first, last = all_dates.min(), all_dates.max()  # 开关系列筛选时日期范围保持不变
    span = st.date_input("外发日期范围", (first, last), first, last)
    if len(span) < 2:
        st.info("请选择结束日期")
        st.stop()

reports = reports[(dates >= span[0]) & (dates <= span[1])]
picks, appendix, latency, runs = (t[t.docid.isin(reports.docid)] for t in (picks, appendix, latency, runs))

current = reports[reports.version == mode].assign(has_picks=lambda x: x.is_rotation_share >= 0.5)
if brokers:
    current = current[current.broker_name.isin(brokers)]
if only_consistent:
    current = current[current.consistent]
chosen = picks[(picks.version == mode) & picks.docid.isin(current.docid)]

st.title("行业轮动研报实验看板")
st.caption(f"外发日期 {span[0]} 至 {span[1]}；"
           "推荐行业为各策略/组合在 6 次请求中至少 3 次抽到的申万一级超配行业。")

names = ["总览", "推荐行业", "研报明细", "抽取一致性", "推理对比", "回测"]
overview, industry, detail, consistency, cost, backtest, *matching = st.tabs(
    names if shared else names + ["策略归并"])

with overview:
    a, b, c, d, e = st.columns(5)
    a.metric("研报数", len(current))
    b.metric("券商数", current.broker_name.nunique())
    c.metric("有本期推荐", int(current.has_picks.sum()))
    d.metric("其中有申万一级行业", chosen.docid.nunique(),
             help="“有本期推荐”只看模型判断；没有映射到申万一级的（如 CTA 策略名）不计入这里")
    e.metric("一致性通过", int(current.consistent.sum()))
    left, right = st.columns(2)
    weekly = current.groupby(["外发周", "has_picks"]).size().reset_index(name="篇数")
    weekly["有本期推荐"] = weekly.has_picks.map({True: "有", False: "无"})
    left.plotly_chart(px.bar(weekly, x="外发周", y="篇数", color="有本期推荐", title="各周外发的研报数",
                             color_discrete_map={"有": "#2F6FDE", "无": "#B8C2CC"}),
                      width="stretch")
    by_broker = current.groupby(["broker_name", "has_picks"]).size().reset_index(name="篇数")
    by_broker["有本期推荐"] = by_broker.has_picks.map({True: "有", False: "无"})
    order = current.broker_name.value_counts().index.tolist()
    right.plotly_chart(px.bar(by_broker, y="broker_name", x="篇数", color="有本期推荐", orientation="h",
                              title="各券商研报数", color_discrete_map={"有": "#2F6FDE", "无": "#B8C2CC"},
                              category_orders={"broker_name": order[::-1]}).update_layout(
        yaxis_title=None), width="stretch")

with industry:
    if chosen.empty:
        st.info("当前筛选下没有推荐")
    else:
        rank = chosen.groupby("industry").docid.nunique().sort_values().tail(20).reset_index(name="研报篇数")
        left, right = st.columns([1, 1.4])
        left.plotly_chart(px.bar(rank, x="研报篇数", y="industry", orientation="h",
                                 title="推荐超配的研报篇数").update_layout(
            yaxis_title=None, height=60 + 30 * len(rank)).update_yaxes(dtick=1),
                          width="stretch")
        grid = chosen.groupby(["industry", "外发周"]).docid.nunique().unstack(fill_value=0)
        grid = grid.loc[rank.industry[::-1]]
        right.plotly_chart(px.imshow(grid, aspect="auto", color_continuous_scale="Blues",
                                     title="各周外发研报的推荐篇数", text_auto=True).update_layout(
            height=60 + 30 * len(grid)).update_yaxes(dtick=1),
                           width="stretch")
        matrix = chosen.groupby(["broker", "industry"]).docid.nunique().unstack(fill_value=0)
        st.plotly_chart(px.imshow(matrix, aspect="auto", color_continuous_scale="Blues", text_auto=True,
                                  title="券商 × 行业：推荐该行业的研报篇数").update_layout(
            height=100 + 30 * len(matrix)).update_xaxes(dtick=1).update_yaxes(dtick=1),
                        width="stretch")

with detail:
    st.subheader("研报信息与标的")
    table = appendix[appendix.docid.isin(current.docid)]
    keyword = st.text_input("搜索研报名或标的")
    if keyword:
        table = table[table.apply(lambda r: keyword in " ".join(map(str, r.values)), axis=1)]
    st.dataframe(table.drop(columns="docid"), width="stretch", hide_index=True)
    st.caption("标的列取自推理关闭模式；原文推荐括号内为 ETF/指数代码与权重，“→”表示映射到申万一级。")
    if not shared:
        st.download_button("下载 appendix.csv", appendix.to_csv(index=False).encode(), "appendix.csv")
    docid = st.selectbox("查看单篇研报的策略级推荐", current.docid,
                         format_func=lambda d: f"{d} {current.set_index('docid').title[d][:40]}")
    st.dataframe(chosen[chosen.docid == docid][["strategy", "industry", "raw", "rank", "weight", "code",
                                                 "votes"]], width="stretch", hide_index=True)

with consistency:
    if len(modes) == 2:
        wide = reports.pivot(index="docid", columns="version", values="jaccard").reset_index()
        wide = wide.merge(reports.drop_duplicates("docid")[["docid", "broker_name", "title"]], on="docid")
        wide = wide[wide.docid.isin(reports[(reports.is_rotation_share >= 0.5)].docid)]
        st.plotly_chart(px.scatter(wide, x="推理开启", y="推理关闭", color="broker_name", hover_name="title",
                                   title="有推荐研报的 Jaccard：两种模式对比",
                                   range_x=[0, 1.05], range_y=[0, 1.05]).add_shape(
            type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color="grey")),
            width="stretch")
    summary = reports.groupby("version").agg(研报数=("docid", "size"), 一致=("consistent", "sum"),
                                             有推荐=("is_rotation_share", lambda s: int((s >= 0.5).sum())))
    st.dataframe(summary, width="stretch")
    bad = current[~current.consistent][["broker_name", "title", "n_ok", "jaccard", "broker_agree",
                                          "date_agree"]]
    st.subheader(f"{mode}：未通过一致性的研报")
    st.dataframe(bad, width="stretch", hide_index=True)

with cost:
    usage = runs.groupby(["version", "model"]).agg(tokens=("tokens", "sum"), reasoning=("reasoning", "sum"),
                                                   请求数=("tokens", "size")).reset_index()
    usage["万 token"] = usage.tokens / 1e4
    secs = latency.groupby(["version", "model"]).seconds.median().reset_index(name="单次请求耗时中位数（秒）")
    left, right = st.columns(2)
    left.plotly_chart(px.bar(usage, x="version", y="万 token", color="model", barmode="group",
                             title="token 合计").update_layout(xaxis_title=None), width="stretch")
    right.plotly_chart(px.bar(secs, x="version", y="单次请求耗时中位数（秒）", color="model", barmode="group",
                              title="单次请求耗时").update_layout(xaxis_title=None),
                       width="stretch")
    st.dataframe(usage.merge(secs).round(1), width="stretch", hide_index=True)

with backtest:
    show_backtest(span, docids)

if not shared:
    with matching[0]:
        show_matching()
