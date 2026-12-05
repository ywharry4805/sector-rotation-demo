"""Excel 研报（如东方证券 ETF 行业轮动配置周报）转成与 PDF 解析相同结构的逐页文本：每个工作表一页。

信号都以文字写在单元格里（摘要、“本月关注”、近半年持仓），但每个表还带着几千行净值序列；
日期开头的行只保留序列右侧的统计块（跳过前 4 列），每页文本截到 MAX_SHEET 字。
把 45000–48000 的整数当作 Excel 日期序列号还原（报告里的持仓期标签是这样存的）。
"""

import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path

import openpyxl

MAX_SHEET = 8000
EPOCH = date(1899, 12, 30)


def cell_text(value):
    if isinstance(value, datetime):
        return f"{value:%Y-%m-%d}"
    if isinstance(value, int) and 45000 <= value <= 48000:
        return f"{EPOCH + timedelta(days=value):%Y-%m-%d}"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).strip()


def parse_xlsx(path):
    pages = []
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    for number, sheet in enumerate(workbook.worksheets, 1):
        lines = []
        for row in sheet.iter_rows(values_only=True):
            series = isinstance(row[0], datetime) if row else False
            cells = [cell_text(v) for v in (row[4:] if series else row) if v is not None]
            if any(cells):
                lines.append(" | ".join(c for c in cells if c))
        text = f"【{sheet.title.strip()}】\n" + "\n".join(lines)
        pages.append({"page": number, "text": text[:MAX_SHEET], "tables": [], "ocr": False})
    return {"docid": Path(path).stem, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "pages": pages}
