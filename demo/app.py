"""展示看板：只读 demo/data/ 里的聚合结果，不需要密钥、研报原文或行情数据。

uv run --extra dashboard streamlit run demo/app.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "data"
BENCH, COMBO = "中证800全收益", "8家等权"


def load(name):
    return pd.read_csv(DATA / f"{name}.csv")


st.set_page_config(page_title="行业轮动研报追踪（展示版）", layout="wide")
st.title("券商行业轮动研报追踪（展示版）")
st.caption("8 家券商（缩写）的周报/月报系列，2026 年 5 月至 12 月。聚合结果，仅用于展示研究流程，不构成投资建议。")

reports, picks, nav, metrics, excess, similarity = map(
    load, ["reports", "industry_picks", "nav", "metrics", "excess", "similarity"])
backtest, signal, industry, overlap = st.tabs(["净值回测", "单期超额", "推荐行业", "券商相似度"])

with backtest:
    chosen = st.multiselect("曲线", sorted(nav.entity.unique()), default=[COMBO, BENCH])
    st.plotly_chart(px.line(nav[nav.entity.isin(chosen)], x="date", y="nav", color="entity"), width="stretch")
    table = metrics.copy()
    for column in ["累计收益", "年化波动", "最大回撤"]:
        table[column] = table[column].map("{:.2%}".format)
    st.dataframe(table.rename(columns={"entity": "曲线"}), hide_index=True, width="stretch")
    st.caption("研报外发后下一交易日开盘买入；周频持有 7 个自然日、月频持有一个月；未扣交易成本，闲置资金按现金。"
               "组合与基准的差异部分来自空仓时间，判断选行业能力请看“单期超额”。")

with signal:
    total = excess.iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("信号期数", int(total.信号期数))
    b.metric("平均单期超额", f"{total.平均单期超额:.2%}")
    c.metric("胜率", f"{total.胜率:.1%}")
    d.metric("95% 区间", f"{total.区间下限:.1%} ~ {total.区间上限:.1%}")
    st.caption("持仓收益减同一持有期的中证800全收益。区间包含 0：现有样本分辨不出超额是正是负。")
    table = excess.copy()
    for column in ["平均单期超额", "胜率", "区间下限", "区间上限"]:
        table[column] = table[column].map("{:.2%}".format)
    st.dataframe(table, hide_index=True, width="stretch")

with industry:
    broker = st.selectbox("券商", ["全部", *sorted(picks.broker.unique())])
    frame = picks if broker == "全部" else picks[picks.broker == broker]
    grid = frame.groupby(["industry", "month"]).reports.sum().unstack(fill_value=0)
    grid = grid.loc[grid.sum(axis=1).sort_values(ascending=False).index]
    st.plotly_chart(px.imshow(grid, aspect="auto", color_continuous_scale="Blues", text_auto=True,
                              title="各月推荐该申万一级行业的研报篇数").update_layout(height=100 + 24 * len(grid))
                    .update_xaxes(type="category").update_yaxes(dtick=1), width="stretch")
    st.dataframe(reports.groupby("broker")[["reports", "consistent"]].sum().rename(
        columns={"reports": "研报数", "consistent": "抽取一致性通过"}), width="stretch")

with overlap:
    metric = st.radio("指标", ["lift", "jaccard"], horizontal=True,
                      format_func={"lift": "重合倍数", "jaccard": "Jaccard"}.get)
    mirrored = pd.concat([similarity, similarity.rename(columns={"broker_a": "broker_b", "broker_b": "broker_a"})])
    st.plotly_chart(px.imshow(mirrored.pivot(index="broker_a", columns="broker_b", values=metric),
                              color_continuous_scale="Blues", text_auto=".2f", aspect="auto"), width="stretch")
    st.caption("每日各券商持有的申万一级行业两两比较后取区间平均。重合倍数 = 实际重合 / 随机重合期望，大于 1 表示比随机更相似。")
