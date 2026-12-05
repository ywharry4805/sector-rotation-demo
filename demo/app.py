"""展示看板：只读 demo/data/ 里的聚合结果，不需要密钥、研报原文或行情数据。中英文可切换（?lang=en / ?lang=zh）。

Showcase dashboard over the aggregated results in demo/data/; no API keys, source reports or market data needed.

uv run --extra dashboard streamlit run demo/app.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "data"
BENCH, COMBO = "中证800全收益", "8家等权"
LANGUAGES = {"en": "English", "zh": "中文"}

TEXT = {  # key: (English, 中文)
    "title": ("Broker Sector-Rotation Report Tracker (Demo)", "券商行业轮动研报追踪（展示版）"),
    "intro": ("Weekly and monthly report series from 8 brokers (abbreviated), May to December 2026. "
              "Aggregated results that illustrate a research pipeline; not investment advice.",
              "8 家券商（缩写）的周报/月报系列，2026 年 5 月至 12 月。聚合结果，仅用于展示研究流程，不构成投资建议。"),
    "tab_nav": ("NAV backtest", "净值回测"),
    "tab_excess": ("Per-period excess", "单期超额"),
    "tab_industry": ("Recommended sectors", "推荐行业"),
    "tab_overlap": ("Broker similarity", "券商相似度"),
    "curves": ("Curves", "曲线"),
    "curve": ("Curve", "曲线"),
    "date": ("Date", "日期"),
    "nav": ("NAV", "净值"),
    "days": ("Trading days", "交易日数"),
    "return": ("Cumulative return", "累计收益"),
    "volatility": ("Annualised volatility", "年化波动"),
    "drawdown": ("Max drawdown", "最大回撤"),
    "nav_note": ("Buy at the open of the first trading day after publication; weekly signals are held 7 calendar days, "
                 "monthly signals one month. No trading costs; idle money stays in cash. Part of the gap to the "
                 "benchmark comes from days out of the market, so judge sector selection on “Per-period excess”.",
                 "研报外发后下一交易日开盘买入；周频持有 7 个自然日、月频持有一个月；未扣交易成本，闲置资金按现金。"
                 "组合与基准的差异部分来自空仓时间，判断选行业能力请看“单期超额”。"),
    "signals": ("Signal periods", "信号期数"),
    "mean_excess": ("Mean excess per period", "平均单期超额"),
    "win_rate": ("Win rate", "胜率"),
    "interval": ("95% interval", "95% 区间"),
    "low": ("95% lower", "区间下限"),
    "high": ("95% upper", "区间上限"),
    "excess_note": ("Holding return minus the CSI 800 Total Return over the same holding period. The interval contains "
                    "0: this sample cannot tell whether the excess is positive or negative.",
                    "持仓收益减同一持有期的中证800全收益。区间包含 0：现有样本分辨不出超额是正是负。"),
    "broker": ("Broker", "券商"),
    "all": ("All", "全部"),
    "month": ("Month", "月份"),
    "industry": ("SW level-1 sector", "申万一级行业"),
    "reports": ("Reports", "研报数"),
    "consistent": ("Passed consistency check", "抽取一致性通过"),
    "grid_title": ("Reports recommending each SW level-1 sector, by month", "各月推荐该申万一级行业的研报篇数"),
    "metric": ("Metric", "指标"),
    "lift": ("Overlap lift", "重合倍数"),
    "overlap_note": ("Brokers' held SW level-1 sectors are compared pairwise each day, then averaged over the sample. "
                     "Lift = actual overlap / expected random overlap; above 1 means more alike than chance.",
                     "每日各券商持有的申万一级行业两两比较后取区间平均。"
                     "重合倍数 = 实际重合 / 随机重合期望，大于 1 表示比随机更相似。"),
}

VALUES_EN = {  # 数据文件里的中文取值 → 英文
    BENCH: "CSI 800 Total Return", COMBO: "8-broker equal weight", "8家合计": "All 8 brokers",
    "农林牧渔": "Agriculture", "基础化工": "Basic Chemicals", "钢铁": "Steel", "有色金属": "Non-ferrous Metals",
    "电子": "Electronics", "家用电器": "Home Appliances", "食品饮料": "Food & Beverage", "纺织服饰": "Textiles & Apparel",
    "轻工制造": "Light Manufacturing", "医药生物": "Pharma & Biotech", "公用事业": "Utilities", "交通运输": "Transportation",
    "房地产": "Real Estate", "商贸零售": "Retail & Trade", "社会服务": "Consumer Services", "综合": "Conglomerates",
    "建筑材料": "Building Materials", "建筑装饰": "Construction & Decoration", "电力设备": "Power Equipment",
    "国防军工": "Defense", "计算机": "Computers", "传媒": "Media", "通信": "Telecom", "银行": "Banks",
    "非银金融": "Non-bank Financials", "汽车": "Automobiles", "机械设备": "Machinery", "煤炭": "Coal",
    "石油石化": "Oil & Petrochemicals", "环保": "Environmental Protection", "美容护理": "Beauty Care",
}


def load(name):
    return pd.read_csv(DATA / f"{name}.csv")


st.set_page_config(page_title="Sector Rotation Tracker | 行业轮动研报追踪", layout="wide")
if "lang" not in st.session_state:
    asked = st.query_params.get("lang")
    st.session_state.lang = asked if asked in LANGUAGES else "en"
lang = st.radio("Language / 语言", list(LANGUAGES), format_func=LANGUAGES.get, key="lang", horizontal=True)
st.query_params["lang"] = lang


def t(key):
    return TEXT[key][lang == "zh"]


def value(name):
    return name if lang == "zh" else VALUES_EN.get(name, name)


def percent(frame, columns):
    return frame.assign(**{c: frame[c].map("{:.2%}".format) for c in columns})


st.title(t("title"))
st.caption(t("intro"))

reports, picks, nav, metrics, excess, similarity = map(
    load, ["reports", "industry_picks", "nav", "metrics", "excess", "similarity"])
backtest, signal, industry, overlap = st.tabs([t("tab_nav"), t("tab_excess"), t("tab_industry"), t("tab_overlap")])

with backtest:
    chosen = st.multiselect(t("curves"), sorted(nav.entity.unique()), default=[COMBO, BENCH], format_func=value)
    lines = nav[nav.entity.isin(chosen)].assign(entity=lambda x: x.entity.map(value))
    st.plotly_chart(px.line(lines, x="date", y="nav", color="entity",
                            labels={"date": t("date"), "nav": t("nav"), "entity": t("curve")}), width="stretch")
    table = percent(metrics, ["累计收益", "年化波动", "最大回撤"]).assign(entity=metrics.entity.map(value))
    st.dataframe(table.rename(columns={"entity": t("curve"), "交易日数": t("days"), "累计收益": t("return"),
                                       "年化波动": t("volatility"), "最大回撤": t("drawdown")}),
                 hide_index=True, width="stretch")
    st.caption(t("nav_note"))

with signal:
    total = excess.iloc[0]
    a, b, c, d = st.columns(4)
    a.metric(t("signals"), int(total.信号期数))
    b.metric(t("mean_excess"), f"{total.平均单期超额:.2%}")
    c.metric(t("win_rate"), f"{total.胜率:.1%}")
    d.metric(t("interval"), f"{total.区间下限:.1%} ~ {total.区间上限:.1%}")
    st.caption(t("excess_note"))
    table = percent(excess, ["平均单期超额", "胜率", "区间下限", "区间上限"]).assign(broker=excess.broker.map(value))
    st.dataframe(table.rename(columns={"broker": t("broker"), "信号期数": t("signals"), "平均单期超额": t("mean_excess"),
                                       "胜率": t("win_rate"), "区间下限": t("low"), "区间上限": t("high")}),
                 hide_index=True, width="stretch")

with industry:
    broker = st.selectbox(t("broker"), ["all", *sorted(picks.broker.unique())],
                          format_func=lambda b: t("all") if b == "all" else b)
    frame = picks if broker == "all" else picks[picks.broker == broker]
    grid = frame.groupby(["industry", "month"]).reports.sum().unstack(fill_value=0)
    grid = grid.loc[grid.sum(axis=1).sort_values(ascending=False).index].rename(index=value)
    st.plotly_chart(px.imshow(grid, aspect="auto", color_continuous_scale="Blues", text_auto=True,
                              title=t("grid_title"),
                              labels={"x": t("month"), "y": t("industry"), "color": t("reports")})
                    .update_layout(height=100 + 24 * len(grid))
                    .update_xaxes(type="category").update_yaxes(dtick=1), width="stretch")
    counts = reports.groupby("broker")[["reports", "consistent"]].sum().rename_axis(t("broker"))
    st.dataframe(counts.rename(columns={"reports": t("reports"), "consistent": t("consistent")}), width="stretch")

with overlap:
    names = {"lift": t("lift"), "jaccard": "Jaccard"}
    metric = st.radio(t("metric"), list(names), horizontal=True, format_func=names.get)
    mirrored = pd.concat([similarity, similarity.rename(columns={"broker_a": "broker_b", "broker_b": "broker_a"})])
    st.plotly_chart(px.imshow(mirrored.pivot(index="broker_a", columns="broker_b", values=metric),
                              color_continuous_scale="Blues", text_auto=".2f", aspect="auto",
                              labels={"x": t("broker"), "y": t("broker"), "color": names[metric]}), width="stretch")
    st.caption(t("overlap_note"))
