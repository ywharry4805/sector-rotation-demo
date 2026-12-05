"""每家券商的推荐频次、行业偏好、集中度（HHI）与相邻月 top-k 换手率。

输入为共识推荐（超配方向）与研报元数据（外发日期 release_date）；只统计申万一级（主题词与未映射名称不计入）。
同一券商同月多份研报取最新一份代表当月观点。
"""

import pandas as pd


def monthly_topk(picks, k):
    """每家券商每月最新研报的 top-k 行业集合；无排名时取全部推荐。"""
    latest = picks.sort_values("release_date").groupby(["broker", "month"]).docid.last()
    chosen = picks[picks.docid.isin(latest)]
    top = chosen.sort_values("rank", na_position="last").groupby(["broker", "month"]).head(k)
    return top.groupby(["broker", "month"]).industry.agg(frozenset)


def turnover(sets):
    """相邻月 1 - |A∩B| / max(|A|,|B|)，按券商取平均。"""
    rows = []
    for broker, group in sets.groupby(level="broker"):
        values = group.sort_index().tolist()
        rows += [{"broker": broker, "turnover": 1 - len(a & b) / max(len(a), len(b))}
                 for a, b in zip(values, values[1:])]
    return pd.DataFrame(rows, columns=["broker", "turnover"]).groupby("broker").turnover.mean()


def describe(reports, picks, k):
    """reports: docid, broker, release_date；picks: docid, industry, direction, rank。"""
    picks = picks[(picks.direction == "overweight") & ~picks.industry.str.contains(":")]
    picks = picks.merge(reports[["docid", "broker", "release_date"]])
    picks["month"] = pd.to_datetime(picks.release_date).dt.to_period("M")
    counts = picks.groupby(["broker", "industry"]).size()
    shares = counts / counts.groupby(level="broker").transform("sum")
    summary = pd.DataFrame({
        "n_reports": reports.groupby("broker").docid.nunique(),
        "n_months": picks.groupby("broker").month.nunique(),
        "n_picks": picks.groupby("broker").size(),
        "picks_per_report": picks.groupby("broker").size() / picks.groupby("broker").docid.nunique(),
        "hhi": (shares**2).groupby(level="broker").sum(),
        f"top{k}_turnover": turnover(monthly_topk(picks, k)),
        "top_industries": shares.groupby(level="broker", group_keys=False).nlargest(3).reset_index()
        .groupby("broker").industry.agg("、".join),
    })
    preference = shares.unstack(fill_value=0)
    return summary, preference
