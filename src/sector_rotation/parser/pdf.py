"""PyMuPDF 逐页提取文本与表格；图片页（文本层不足）用 RapidOCR 识别。
"""

import hashlib
import json
from functools import cache
from pathlib import Path

import pymupdf

from .xlsx import parse_xlsx


@cache
def ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr_text(page):
    result, _ = ocr_engine()(page.get_pixmap(dpi=150).tobytes("png"))
    return "\n".join(item[1] for item in result or [])


def parse_pdf(path, ocr_min_chars):
    pages = []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, 1):
            text = page.get_text()
            ocr = len(text.strip()) < ocr_min_chars
            if ocr:
                text = ocr_text(page)
            tables = [] if ocr else [t.to_markdown() for t in page.find_tables().tables]
            pages.append({"page": number, "text": text, "tables": tables, "ocr": ocr})
    return {
        "docid": Path(path).stem,
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "pages": pages,
    }


def page_chars(page):
    return len(page["text"]) + sum(map(len, page["tables"]))


def locate_pages(parsed, keywords, max_chars):
    """首页（核心观点）必选，其余页按关键词命中次数从高到低补入，直到字数上限；按页码返回。"""
    pages = parsed["pages"]
    score = {p["page"]: sum(p["text"].count(k) for k in keywords) for p in pages}
    chosen, total = [], 0
    for page in sorted(pages, key=lambda p: (p["page"] != 1, -score[p["page"]], p["page"])):
        if page["page"] != 1 and (score[page["page"]] == 0 or total + page_chars(page) > max_chars):
            continue
        chosen.append(page["page"])
        total += page_chars(page)
    return sorted(chosen)


def section_text(parsed, pages):
    """按页拼接送入 LLM 的文本，页码标记供模型回填证据页码。"""
    by_page = {p["page"]: p for p in parsed["pages"]}
    return "\n\n".join(
        f"=== 第{n}页 ===\n{by_page[n]['text']}"
        + "".join(f"\n[表格]\n{t}" for t in by_page[n]["tables"])
        for n in pages
    )


def parse_to_disk(pdf_path, out_dir, ocr_min_chars):
    out = Path(out_dir) / f"{Path(pdf_path).stem}.json"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        parsed = parse_xlsx(pdf_path) if Path(pdf_path).suffix == ".xlsx" else parse_pdf(pdf_path, ocr_min_chars)
        out.write_text(json.dumps(parsed, ensure_ascii=False))
    return json.loads(out.read_text())
