import pandas as pd

from sector_rotation.backtest import matching


def picks(*reports):
    """reports: (docid, 外发日期, {策略名: [行业]})。"""
    rows = [{"broker": "券商", "series_raw": "周报", "strategy_raw": name, "docid": docid,
             "release_date": pd.Timestamp(date), "raw": industry, "industry": industry, "code": None,
             "frequency": "weekly"}
            for docid, date, strategies in reports for name, industries in strategies.items()
            for industry in industries]
    return pd.DataFrame(rows)


def run(frame, registry=None):
    registry = pd.DataFrame(columns=matching.COLUMNS) if registry is None else registry
    return matching.propose(frame, registry).set_index("raw")


def test_alternating_single_strategy_names_merge_by_overlapping_picks():
    out = run(picks(("1", "2026-11-02", {"（单一组合）": list("ABCDEF")}),
                    ("2", "2026-11-09", {"反转组合": list("ABCDEG")}),
                    ("3", "2026-11-16", {"（单一组合）": list("ABCDEF")})))
    assert out.loc["反转组合", "canonical"] == "（单一组合）" and out.loc["反转组合", "status"] == "auto"


def test_strategies_in_the_same_report_with_different_picks_never_merge():
    out = run(picks(("1", "2026-11-02", {"一级行业组合": list("ABC"), "二级行业组合": list("XYZ")}),
                    ("2", "2026-11-09", {"一级行业组合": list("ABD"), "二级行业组合": list("XYW")})))
    assert out.empty


def test_generic_suffix_difference_is_same_name_and_prefix_difference_needs_review():
    out = run(picks(("1", "2026-11-02", {"AI主题指数轮动模型": list("ABC"), "AI行业轮动模型": list("XYZ")}),
                    ("2", "2026-11-09", {"AI主题指数轮动": list("ABD"), "AI行业轮动模型": list("XYW")}),
                    ("3", "2026-11-16", {"行业轮动模型": list("PQR")})))
    assert out.loc["AI主题指数轮动", "status"] == "auto"  # 只差“模型”后缀
    assert out.loc["行业轮动模型", "status"] == "pending"  # 差一个内容词（AI），交给人复核


def test_rejected_pair_is_not_proposed_again_in_either_direction():
    frame = picks(("1", "2026-11-02", {"AI行业轮动模型": list("ABC"), "AI主题": list("XYZ")}),
                  ("2", "2026-11-09", {"行业轮动模型": list("PQR")}))
    assert "行业轮动模型" in run(frame).index
    rejected = pd.DataFrame([{"broker": "券商", "series": "周报", "raw": "行业轮动模型", "canonical_series": "周报",
                              "canonical": "AI行业轮动模型", "status": "rejected", "evidence": ""}])
    assert run(frame, rejected).empty


def test_apply_follows_chains_and_ignores_pending():
    frame = picks(("1", "2026-11-02", {"甲": list("AB"), "乙": list("CD"), "丙": list("EF")}))
    rows = pd.DataFrame([
        {"broker": "券商", "series": "周报", "raw": "甲", "canonical_series": "周报", "canonical": "乙",
         "status": "confirmed", "evidence": ""},
        {"broker": "券商", "series": "周报", "raw": "乙", "canonical_series": "周报", "canonical": "丁",
         "status": "auto", "evidence": ""},
        {"broker": "券商", "series": "周报", "raw": "丙", "canonical_series": "周报", "canonical": "丁",
         "status": "pending", "evidence": ""}])
    out = matching.apply(frame, rows)
    assert sorted(out.strategy.unique()) == ["丁", "丙"]  # 甲→乙→丁；待复核的丙保持独立
    assert out.strategy_id.iloc[0].startswith("券商｜周报｜")
