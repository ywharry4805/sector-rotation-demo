"""看板的回测页：按左侧所选外发日期范围，用本地行情缓存现算（不需要 Tushare token）。

先运行 `uv run --extra backtest rotation backtest` 拉取行情并生成输入快照 data/backtest/picks.csv。
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ..backtest import constituents, matching
from ..backtest.excess import interval, summarize
from ..backtest.market import BENCHMARK, cached
from ..backtest.metrics import combine, metrics
from ..backtest.run import compute
from ..backtest.signals import FREQUENCY_GROUPS, by_frequency
from ..config import PATHS

COMBO, BENCH = "所选券商等权组合", BENCHMARK
PALETTE = px.colors.qualitative.Safe + px.colors.qualitative.Vivid
PERCENT = ["累计收益", "年化收益", "年化波动", "最大回撤", "平均单次换手", "累计换手"]


def stamp():
    """输入文件的修改时间；任何一个变化（重新回测、复核了归并）缓存就失效。"""
    files = [PATHS["backtest"] / "picks.csv", PATHS["market"] / "prices.parquet", PATHS["registry"],
             PATHS["factors"], constituents.cache_path(), PATHS["industry_map"]]
    return tuple(f.stat().st_mtime if f.exists() else 0 for f in files)


@st.cache_data
def prepare(stamp):
    """读本地行情缓存与输入快照；stamp 为文件修改时间，重新回测后自动失效。"""
    picks = pd.read_csv(PATHS["backtest"] / "picks.csv", parse_dates=["release_date"], dtype={"docid": str})
    exposure = pd.read_parquet(PATHS["factors"]) if PATHS["factors"].exists() else None
    return (*cached(), picks, exposure, constituents.load())


@st.cache_data
def window(start, end, stamp, frequency="全部", docids=None):
    """回测区间 = [start, end] 内的交易日；信号 = 该区间内外发的研报（docids 非空时只取其中这些）。"""
    calendar, names, open_, close, picks, exposure, mapping = prepare(stamp)
    days = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))]
    days = days.intersection(open_.index)
    inside = picks[(picks.release_date >= pd.Timestamp(start)) & (picks.release_date <= pd.Timestamp(end))]
    if docids is not None:
        inside = inside[inside.docid.isin(docids)]
    if not len(days) or inside.empty:
        return {}
    inside = by_frequency(matching.apply(inside, matching.load()), frequency)
    if inside.empty:
        return {}
    return compute(inside, names, calendar, open_.reindex(days), close.reindex(days), exposure, mapping)


def table(frame):
    """指标表：百分比列加 %，其余保留 2 位小数。"""
    out = frame.copy()
    for column in PERCENT:
        out[column] = out[column].map(lambda x: "—" if pd.isna(x) else f"{x:.2%}")
    for column in ["夏普比率", "卡尔玛比率"]:
        out[column] = out[column].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}")
    out["交易日数"] = out["交易日数"].astype(int)
    return out


def wide(nav, column):
    return nav.pivot(index="date", columns="entity", values=column)


def aggregate(nav, members, label):
    """把所选曲线等权合并成一条（每日再平衡，只计入已开始的成员），返回日度记录。"""
    parts = [wide(nav[nav.entity.isin(members)], c) for c in ["ret", "turnover", "active"]]
    out = combine(parts[0], parts[1], parts[2].astype(bool))
    return out.assign(entity=label, nav=(1 + out.ret.where(out.active, 0.0)).cumprod())


def first_active(frames):
    """各曲线（基准除外）中最早的开始日；没有则为 None。"""
    starts = [f.index[f.active][0] for n, f in frames.items() if n != BENCH and f.active.any()]
    return min(starts) if starts else None


def lines(frames, calendar, thin=False, highlight=()):
    """每条曲线从其开始日的前一个交易日收盘起，净值记为 1；基准按最早一条曲线的起点重新记为 1。"""
    fig = go.Figure()
    start = first_active(frames)
    for i, (name, f) in enumerate(frames.items()):
        if name == BENCH:
            if start is None:
                continue
            base = f.index[f.index < start]
            level = f.nav[base[-1]] if len(base) else 1.0
            nav = f.nav[f.index >= start] / level
            anchor = calendar[calendar < start][-1]
        else:
            nav = f.nav[f.active]
            if nav.empty:
                continue
            anchor = calendar[calendar < nav.index[0]][-1]
        nav = pd.concat([pd.Series([1.0], index=[anchor]), nav])
        bold = name in highlight
        fig.add_scatter(x=nav.index, y=nav, name=name, mode="lines",
                        line=dict(width=4 if bold else (1.2 if thin else 2.2),
                                  dash="dash" if name == BENCH else "solid",
                                  color="#222" if name == BENCH else PALETTE[i % len(PALETTE)]),
                        opacity=1 if bold or not thin else 0.45)
    fig.update_layout(hovermode="x unified", yaxis_title="净值（起点为 1）", xaxis_title=None, height=480,
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=30))
    fig.add_hline(y=1, line_color="#bbb", line_width=1)
    return fig


def stats(frames):
    """指标表；基准与最早一条曲线取同一个起点，便于比较。"""
    start = first_active(frames)
    rows = {}
    for name, f in frames.items():
        active = f.active & (f.index >= start) if name == BENCH and start is not None else f.active
        rows[name] = metrics(f.ret, active, f.turnover)
    return table(pd.DataFrame(rows).T.rename_axis("曲线"))


def show(span, docids=None):
    """span: 左侧所选的外发日期范围 (起, 止)；docids: 左侧限定的研报，None 为不限。"""
    path, prices = PATHS["backtest"] / "picks.csv", PATHS["market"] / "prices.parquet"
    if not path.exists() or not prices.exists():
        st.info("还没有回测数据，先运行 `uv run --extra backtest rotation backtest`。")
        return
    key = stamp()
    frequency = st.radio("调仓频率", ["全部", *FREQUENCY_GROUPS], horizontal=True,
                         help="按策略分：过半研报标周频的算周频，其余（月频、季频、未标明）算月频及其他。"
                              "下面的券商组合、共识、相似度和因子暴露都只用所选这组策略重新计算")
    exclude = st.toggle("排除一致性未通过的研报（及其策略信号）", help="打开后，一致性未通过的研报不产生信号；"
                        "下面所有净值、组合和共识都按剔除后重新回测的结果")
    results = window(span[0], span[1], key, frequency, docids)
    if not results:
        st.info("所选外发日期范围和调仓频率下没有可回测的研报或交易日，请调整。")
        return
    calendar = prepare(key)[0]
    variant = "仅一致性通过" if exclude else "全部研报"
    pick = {k: v[v.variant == variant] if "variant" in v else v for k, v in results.items()}
    nav, metric, holdings = pick["backtest_nav"], pick["backtest_metrics"], pick["backtest_holdings"]
    signals, consensus = pick["backtest_signals"], pick["backtest_consensus"]
    if nav.empty:
        st.info("所选范围内没有一致性通过的研报可回测。")
        return
    days = nav[nav.level == "benchmark"].date.nunique()
    st.caption(f"回测区间 {span[0]} 至 {span[1]}（随左侧外发日期范围变化）：信号为区间内外发的研报；外发日之后第一个交易日"
               f"开盘买入，周频持有 7 个自然日、月频持有到下月同日，收盘卖出，期间有新研报则调仓；无交易成本，闲置资金按现金。"
               f"区间仅 {days} 个交易日，年化类指标只作参考；每条曲线从其开始日的前一个交易日收盘起记为 1。")
    broker_tab, strategy_tab, excess_tab, consensus_tab, similarity_tab, factor_tab = st.tabs(
        ["券商组合", "单个策略", "单期超额", "共识策略", "券商相似度", "因子暴露"])
    bench = nav[nav.entity == BENCH].set_index("date")
    count = signals.assign(broker=signals.strategy_id.str.split("｜").str[0]).groupby("broker").docid.nunique()
    started = sorted(metric[(metric.level == "broker") & (metric.交易日数 > 0)].entity,
                     key=lambda b: -count.get(b, 0))  # 研报篇数多的券商排前面

    with broker_tab:
        picked = st.multiselect("选择券商（可多选）", started, default=started[:4], key=f"brokers_{frequency}")
        if picked:
            frames = {b: nav[(nav.level == "broker") & (nav.entity == b)].set_index("date") for b in picked}
            frames[COMBO] = aggregate(nav[nav.level == "broker"], picked, COMBO)
            frames[BENCH] = bench
            thin = st.checkbox("弱化单家券商曲线，突出组合", value=len(picked) > 6)
            st.plotly_chart(lines(frames, calendar, thin, [COMBO]), width="stretch")
            st.dataframe(stats(frames), width="stretch")
            who = st.selectbox("查看某家券商的策略", picked)
            strategies = nav[(nav.level == "strategy") & (nav.broker == who)].entity.unique()
            st.dataframe(metric[metric.entity.isin(strategies)][["entity", "交易日数", "累计收益", "最大回撤"]]
                         .assign(累计收益=lambda x: x.累计收益.map("{:.2%}".format),
                                 最大回撤=lambda x: x.最大回撤.map("{:.2%}".format)),
                         width="stretch", hide_index=True)
        else:
            st.info("请选择至少一家券商")

    with strategy_tab:
        brokers = sorted(nav[nav.level == "strategy"].broker.unique())
        who = st.selectbox("券商", brokers, key=f"strategy_broker_{frequency}")
        options = metric[(metric.level == "strategy") & (metric.broker == who) & (metric.交易日数 > 0)].entity
        chosen = st.multiselect("策略（券商｜系列研报｜策略）", options.tolist(), default=options.tolist())
        if chosen:
            frames = {s: nav[(nav.level == "strategy") & (nav.entity == s)].set_index("date") for s in chosen}
            label = f"{who}（所选策略等权）"
            if len(chosen) > 1:
                frames[label] = aggregate(nav[nav.level == "strategy"], chosen, label)
            frames[BENCH] = bench
            st.plotly_chart(lines(frames, calendar, highlight=[label]), width="stretch")
            st.dataframe(stats(frames), width="stretch")
            detail = holdings[holdings.strategy_id.isin(chosen)].merge(
                signals[["strategy_id", "docid", "frequency", "n_picks", "n_covered"]],
                on=["strategy_id", "docid"], how="left")
            detail["权重"] = detail.weight.map("{:.1%}".format)
            st.caption("持仓明细：每次调仓买入的标的与权重；标的覆盖率 = 取得行情的标的数 / 研报推荐的标的数。")
            st.dataframe(detail[["strategy_id", "docid", "buy_date", "sell_date", "inst_name", "ts_code", "权重",
                                 "frequency", "n_covered", "n_picks"]]
                         .rename(columns={"strategy_id": "策略", "buy_date": "买入日", "sell_date": "到期卖出日",
                                          "inst_name": "标的", "n_covered": "有行情标的数", "n_picks": "推荐标的数",
                                          "frequency": "频率"}), width="stretch", hide_index=True)

    with excess_tab:
        show_excess(pick["backtest_excess"])

    with consensus_tab:
        k = st.slider("top-k：每周取被最多券商推荐的 k 个申万一级行业", 1, 10, 5)
        name = f"共识Top{k}"
        frames = {name: nav[nav.entity == name].set_index("date"),
                  "全部券商等权": nav[nav.entity == "全部券商等权"].set_index("date"), BENCH: bench}
        st.plotly_chart(lines(frames, calendar, highlight=[name]), width="stretch")
        st.dataframe(stats(frames), width="stretch")
        st.caption("每个周一开盘调仓：一家券商对一个行业只记一票，各券商取仍在有效期内的策略；"
                   "同票数按券商内权重之和排序，并列的一并入选；等权持有一周。")
        picks = consensus[consensus.k == k]
        if not picks.empty:
            joined = picks.drop_duplicates("buy_date").set_index("buy_date").brokers
            st.caption("各期参与投票的券商数：" + "，".join(f"{d:%m-%d} {n} 家" for d, n in joined.items()))
            grid = picks.pivot(index="industry", columns="buy_date", values="votes").fillna(0)
            grid.columns = [c.strftime("%m-%d") for c in grid.columns]
            st.plotly_chart(px.imshow(grid, aspect="auto", color_continuous_scale="Blues", text_auto=True,
                                      title="每期入选行业及推荐券商数").update_layout(
                height=100 + 28 * len(grid)).update_xaxes(type="category").update_yaxes(dtick=1),
                width="stretch")
        every = metric[metric.level == "consensus"].set_index("entity")
        every = every.loc[[f"共识Top{i}" for i in range(1, 11) if f"共识Top{i}" in every.index]]
        st.dataframe(table(every.drop(columns=["variant", "level", "broker"])).rename_axis("曲线"), width="stretch")

    with similarity_tab:
        show_similarity(pick["backtest_similarity"], nav, days)
    with factor_tab:
        show_exposure(pick["backtest_exposure"], started)


def percent(frame):
    """超额汇总表：除期数外按百分比显示。"""
    out = frame.copy()
    for column in out.columns.drop("期数"):
        out[column] = out[column].map("{:.2%}".format)
    return out


def show_excess(excess):
    st.caption("每条信号单独算：持仓收益 − **同一持有期**的中证800全收益指数收益。买入日开盘进，到期日收盘出（到期前有新信号则在新买入日开盘出，"
               "到期日超出区间的算到区间末）。只看有持仓的时段，**不受空仓现金影响**，回答“选的行业有没有跑赢”。"
               "周频与月频持有期长短不同，混在一起的平均值只看方向，可用上面的“调仓频率”分开看；未扣交易成本。")
    if excess.empty:
        st.info("所选范围内没有可计算的信号。")
        return
    ci = interval(excess)
    columns = st.columns(4)
    columns[0].metric("信号期数", len(excess))
    columns[1].metric("平均单期超额", f"{excess.excess.mean():.2%}")
    columns[2].metric("跑赢比例（胜率）", f"{(excess.excess > 0).mean():.1%}")
    columns[3].metric("平均超额 95% 区间", "—" if ci is None else f"{ci[0]:.1%} ~ {ci[1]:.1%}")
    if ci is not None and ci[0] <= 0 <= ci[1]:
        st.caption("区间包含 0：以现有样本，分辨不出超额是正是负（按买入周整组重抽样；持有期有重叠，真实区间可能更宽）。")

    monthly = summarize(excess.assign(month=excess.buy_date.dt.strftime("%Y-%m")), "month")
    fig = px.bar(monthly.reset_index(), x="month", y="平均超额", hover_data=["期数", "跑赢比例", "同期基准"],
                 title="按买入月份的平均单期超额")
    st.plotly_chart(fig.update_layout(xaxis_title=None, yaxis_tickformat=".1%", height=320).update_xaxes(
        type="category"), width="stretch")
    st.dataframe(percent(monthly).rename_axis("买入月份"), width="stretch")

    minimum = st.slider("券商 / 策略至少有几期信号才列出", 1, 12, 4, help="期数太少时胜率和均值没有参考意义")
    for by, title in [("broker", "券商"), ("strategy_id", "策略（券商｜系列研报｜策略）")]:
        out = summarize(excess, by)
        out = out[out.期数 >= minimum].sort_values("平均超额", ascending=False)
        st.markdown(f"**按{title.split('（')[0]}**")
        if out.empty:
            st.info("没有满足最少期数的行，请调低上面的期数。")
        else:
            st.dataframe(percent(out).rename_axis(title), width="stretch")


def correlations(nav, minimum):
    """券商日收益的两两相关系数：只用两家都已有仓位的日子，少于 minimum 天的不算。"""
    brokers = nav[nav.level == "broker"]
    ret, active = wide(brokers, "ret"), wide(brokers, "active").astype(bool)
    out = pd.DataFrame(index=ret.columns, columns=ret.columns, dtype=float)
    for a in ret.columns:
        for b in ret.columns:
            both = active[a] & active[b]
            out.loc[a, b] = ret.loc[both, a].corr(ret.loc[both, b]) if a != b and both.sum() >= minimum else None
    return out


def show_similarity(sim, nav, days):
    st.caption("每个交易日，各券商仍有效策略两两比较。行业按成分股归属到申万一级（第一大行业占比不到 35% 的宽基/风格标的不计；其余标的中占比达 20% 的行业才算）。**重合倍数** = 实际重合行业数 / "
               "随机各选同样多个行业的期望重合数（31 个行业），大于 1 说明比随机更相似，比单看 Jaccard 更能排除“行业数多自然重合多”的影响。"
               "样本只有几周，聚类与结论仅用于跑通流程。")
    if sim.empty:
        st.info("所选区间内没有两家券商同时有仓位。")
        return
    minimum = st.slider("两家券商至少同时有仓位的天数", 1, max(days, 2), min(5, days))
    pairs = sim.groupby(["broker_a", "broker_b"]).agg(
        同时有仓位天数=("date", "size"), Jaccard=("jaccard", "mean"), 重合倍数=("lift", "mean"),
        平均重合行业数=("overlap", "mean")).reset_index()
    pairs = pairs[pairs.同时有仓位天数 >= minimum]
    choice = st.radio("矩阵指标", ["重合倍数", "Jaccard", "收益相关系数"], horizontal=True)
    if choice == "收益相关系数":
        matrix = correlations(nav, minimum).dropna(how="all").dropna(axis=1, how="all")
        scale, zmid = "RdBu", 0
    else:
        column = choice
        both = pd.concat([pairs.rename(columns={"broker_a": "x", "broker_b": "y"}),
                          pairs.rename(columns={"broker_a": "y", "broker_b": "x"})])
        matrix, scale, zmid = both.pivot(index="x", columns="y", values=column), "Blues", None
    if matrix.empty:
        st.info("没有满足最少天数的券商对，请调低上面的天数。")
    else:
        fig = px.imshow(matrix, color_continuous_scale=scale, color_continuous_midpoint=zmid, text_auto=".2f",
                        aspect="auto", title=f"券商两两{choice}（区间平均）")
        st.plotly_chart(fig.update_layout(height=120 + 38 * len(matrix)).update_xaxes(type="category")
                        .update_yaxes(type="category", dtick=1), width="stretch")
    st.dataframe(pairs.sort_values("重合倍数", ascending=False).round(2).rename(
        columns={"broker_a": "券商 A", "broker_b": "券商 B"}), width="stretch", hide_index=True)
    if not pairs.empty:
        left, right = st.columns(2)
        first = left.selectbox("券商 A", sorted(pairs.broker_a.unique()))
        second = right.selectbox("券商 B", sorted(pairs[pairs.broker_a == first].broker_b))
        one = sim[(sim.broker_a == first) & (sim.broker_b == second)].set_index("date")
        fig = go.Figure()
        fig.add_scatter(x=one.index, y=one.jaccard, name="Jaccard", mode="lines+markers")
        fig.add_scatter(x=one.index, y=one.lift, name="重合倍数", mode="lines+markers", yaxis="y2")
        fig.update_layout(height=320, hovermode="x unified", yaxis=dict(title="Jaccard", range=[0, 1.05]),
                          yaxis2=dict(title="重合倍数", overlaying="y", side="right", rangemode="tozero"),
                          legend=dict(orientation="h", y=-0.25), margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")


def show_exposure(expo, brokers):
    st.caption("轻量版 Barra 风格因子：规模、Beta、动量、估值（1/PB）、盈利（1/PE）、流动性、残差波动，由个股数据自建，"
               "截面做缩尾和市值加权标准化（0 为全市场市值加权平均，1 为一个标准差）；行业暴露取成分股总市值加权，用当前成分股。"
               "**主动暴露** = 组合暴露 − 申万 31 行业等权的暴露（因子页的参照仍是行业等权，不是中证800）。只覆盖申万/中信行业指数，ETF 与自建指数没有暴露，"
               "表中的覆盖率 = 取得暴露的持仓占比，暴露只在这部分上归一。样本只有几周，仅用于跑通流程。")
    if expo.empty:
        st.info("还没有因子暴露，先运行 `uv run --extra backtest rotation factors`（首次拉个股数据约 20 分钟），再重新运行回测。")
        return
    options = [e for e in expo[expo.level.isin(["broker", "consensus", "combo"])].entity.unique()]
    options = sorted(options, key=lambda e: (e not in brokers, brokers.index(e) if e in brokers else 0, e))
    missing = [b for b in brokers if b not in options]
    if missing:
        st.caption(f"没有因子暴露的券商（持仓全是 ETF 或自建指数）：{'、'.join(missing)}")
    chosen = st.multiselect("选择券商或共识策略", options, default=[b for b in brokers if b in options][:4])
    if not chosen:
        st.info("请选择至少一个")
        return
    frame = expo[expo.entity.isin(chosen) & (expo.level != "benchmark")]
    average = frame.groupby(["entity", "factor"]).agg(暴露=("value", "mean"), 主动暴露=("active_value", "mean"),
                                                      覆盖率=("coverage", "mean")).reset_index()
    order = list(dict.fromkeys(expo.factor))
    fig = px.bar(average, x="factor", y="主动暴露", color="entity", barmode="group", title="区间平均主动暴露（相对申万 31 行业等权）",
                 category_orders={"factor": order}).update_layout(xaxis_title=None, height=420,
                                                                  legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(average.pivot(index="entity", columns="factor", values="主动暴露")[order].round(2)
                 .assign(覆盖率=average.groupby("entity").覆盖率.mean().round(2)), width="stretch")
    factor = st.selectbox("看某个因子的主动暴露随时间变化", order)
    one = frame[frame.factor == factor]
    st.plotly_chart(px.line(one, x="date", y="active_value", color="entity", markers=True).update_layout(
        yaxis_title=f"{factor} 主动暴露", xaxis_title=None, height=360, legend=dict(orientation="h", y=-0.25)),
        width="stretch")
