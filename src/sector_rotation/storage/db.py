"""DuckDB 核心表。reports / picks / llm_runs 由落盘产物整表重建，后续阶段的表先建空结构。"""

import duckdb

LATER_TABLES = """
CREATE TABLE IF NOT EXISTS industry_returns (industry VARCHAR, trade_date DATE, ret DOUBLE);
CREATE TABLE IF NOT EXISTS factor_exposures (
    entity VARCHAR, entity_type VARCHAR, month DATE, factor VARCHAR, exposure DOUBLE);
CREATE TABLE IF NOT EXISTS backtest_results (
    strategy VARCHAR, trade_date DATE, ret DOUBLE, turnover DOUBLE, cost DOUBLE);
"""


def write(path, **frames):
    """frames: 表名 -> DataFrame，整表替换。"""
    with duckdb.connect(str(path)) as con:
        con.execute(LATER_TABLES)
        for name, frame in frames.items():
            con.register("frame", frame)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame")
            con.unregister("frame")


def read(path, sql):
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute(sql).df()
