import pandas as pd

from sector_rotation.analysis.series import complete_series, expected, list_bounds, published


def listing(frequency, days):
    return pd.DataFrame({
        "券商": "甲", "系列": "报", "系列频率": frequency,
        "source_report_id": [str(i) for i in range(len(days))],
        "外发时间": [f"{d:%Y年%m月%d日} 10:00" for d in days],
    })


def test_national_day_week_is_not_expected():
    weeks = expected("2026-09-01", "2026-10-31")["周"]
    assert "2026-W40" not in weeks and {"2026-W39", "2026-W41"} <= weeks


def test_weekly_allows_two_missing_weeks():
    fridays = list(pd.date_range("2026-05-01", "2026-11-27", freq="W-FRI"))
    for dropped, kept in [(2, True), (3, False)]:
        table = listing("周", fridays[:5] + fridays[5 + dropped:])
        assert bool(len(complete_series(table, set(table.source_report_id)))) is kept


def test_monthly_allows_no_missing_month_and_needs_every_report():
    days = list(pd.date_range("2026-05-10", periods=7, freq="MS") + pd.Timedelta(days=9))
    table = listing("月", days)
    assert len(complete_series(table, set(table.source_report_id))) == len(days)
    assert complete_series(table, set(table.source_report_id[1:])).empty
    gap = listing("月", days[:3] + days[4:])
    assert complete_series(gap, set(gap.source_report_id)).empty


def test_list_never_narrows_and_old_history_does_not_break_completeness():
    old = published(pd.Series(["2024年03月02日 10:00", "2026-12-02".replace("-", "年", 1).replace("-", "月") + "日"]))
    first, last = list_bounds("2026-05-01", "2026-11-30", old)
    assert (first, last) == (pd.Timestamp("2024-03-02"), pd.Timestamp("2026-12-02"))

    days = list(pd.date_range("2026-05-10", periods=7, freq="MS") + pd.Timedelta(days=9))
    table = listing("月", [pd.Timestamp("2024-03-02"), *days])
    got = complete_series(table, set(table.source_report_id[1:]), start="2026-05-01")
    assert len(got) == len(table)  # 起始日之前那篇没处理，不影响系列完整
