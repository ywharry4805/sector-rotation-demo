"""用当前评估结果更新看板数据 data/dashboard/（只含当前抽取版本；不调用 API，不改阶段报告）。

先运行 `rotation evaluate`，再运行：uv run --extra viz python scripts/export_dashboard.py
研报范围取 evaluation/report_consistency.csv。推理开启/关闭的对比报告仍用 reasoning_report.py。
"""

import contextlib
import io

import pandas as pd
from reasoning_report import DASHBOARD, MODES, export_dashboard
from stage_report import appendix, evaluate_all, strategy_picks

from sector_rotation.cli import catalog
from sector_rotation.config import CONFIG, PATHS

version = CONFIG["extraction"]["prompt_version"]
ids = pd.read_csv(PATHS["evaluation"] / "report_consistency.csv", dtype={"docid": str}).docid
frame = catalog().loc[ids].reset_index(drop=True)
reports, _, runs, picks = evaluate_all({version: MODES[version]}, frame)
export_dashboard(reports, runs, picks, frame[["docid", "title", "release_date"]])
with contextlib.redirect_stdout(io.StringIO()):  # appendix 会把整张表打印出来
    appendix(strategy_picks(picks), DASHBOARD)
print(f"看板数据已更新：{len(reports)} 篇，外发 {frame.release_date.min()} 至 {frame.release_date.max()}")
