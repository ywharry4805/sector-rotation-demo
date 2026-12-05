"""券商周报/月报系列（清单见 scripts/series_reports.py）的期数与完整性判断。"""

import re
from datetime import date

import pandas as pd

from ..config import CONFIG

START = CONFIG["series"]["start"]
ALLOWED_MISSING = {"周": 2, "月": 0}  # 一个系列最多缺几期仍算完整


def periods(dates, frequency):
    """周报按 ISO 周、月报按自然月；月末最后几天发的月报是下月那一期，因此整体后移 5 天再取月。"""
    if frequency == "周":
        return set(dates.dt.strftime("%G-W%V"))
    return set((dates + pd.offsets.Day(5)).dt.strftime("%Y-%m"))


def published(raw):
    return pd.to_datetime(raw.map(lambda x: "-".join(re.search(r"(\d{4})年(\d{2})月(\d{2})日", x).groups())))


def national_day_week(year):
    """中国大陆国庆周（10 月 4 日所在的 ISO 周），券商周报通常停发。"""
    return date(year, 10, 4).strftime("%G-W%V")


def expected(start, end):
    """[start, end] 内应有的期数；两端不完整的周/月、国庆周不算。"""
    days = pd.Series(pd.date_range(start, end))
    out = {f: set(sorted(periods(days, f))[1:-1]) for f in ("周", "月")}
    out["周"] -= {national_day_week(y) for y in days.dt.year.unique()}
    return out


def list_bounds(start, end, previous):
    """清单的日期范围：不窄于上一份清单（previous 为其外发日期），按默认参数重跑不会丢掉补过的历史研报。"""
    if len(previous):
        start, end = min(pd.Timestamp(start), previous.min().normalize()), max(pd.Timestamp(end), previous.max())
    return pd.Timestamp(start), pd.Timestamp(end)


def complete_series(listing, available, start=START):
    """listing 为 series_reports.csv；返回缺期不超过 ALLOWED_MISSING 且每篇都在 available（docid 集合）里的系列行。

    期数从 start 算到清单里最新一篇的外发日；早于 start 的研报不影响判断，但随完整系列一起返回。
    """
    published_on = published(listing.外发时间)
    want = expected(start, published_on.max())
    keep = [rows for _, rows in listing.groupby(["券商", "系列"])
            if rows[published_on[rows.index] >= pd.Timestamp(start)].source_report_id.isin(available).all()
            and len(want[rows.系列频率.iloc[0]] - periods(published_on[rows.index], rows.系列频率.iloc[0]))
            <= ALLOWED_MISSING[rows.系列频率.iloc[0]]]
    return pd.concat(keep) if keep else listing.iloc[:0]
