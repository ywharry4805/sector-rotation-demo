"""DeepSeek / Qwen（Kimi 至 extract_v2）等 OpenAI 兼容接口多次请求；每次原始输出连同 prompt、模型版本与输入哈希落盘。"""

import hashlib
import json
from datetime import datetime
from pathlib import Path

from openai import OpenAI
from pydantic import ValidationError

from ..config import CONFIG, api_key
from .schema import Extraction


def build_prompt(version, title, text):
    template = Path(f"configs/prompts/{version}.md").read_text()
    schema = json.dumps(Extraction.model_json_schema(), ensure_ascii=False)
    return template.replace("{schema}", schema).replace("{title}", title).replace("{text}", text)


def run_path(root, docid, model_name, version, run):
    return Path(root) / docid / model_name / version / f"run{run}.json"


def extract(client, model_name, prompt, run, thinking=False):
    """单次请求；返回待落盘记录，JSON 不合 schema 时记录错误而非丢弃。"""
    cfg = CONFIG["extraction"]["models"][model_name]
    extra_body = None if thinking else cfg.get("extra_body")  # 配置里的 extra_body 即关闭推理
    response = client.chat.completions.create(
        model=cfg["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"],
        response_format={"type": "json_object"},
        extra_body=extra_body,
    )
    # Kimi 偶尔返回空 choices（无正文）；记为失败请求并保留完整响应。
    choice = response.choices[0] if response.choices else None
    content = choice.message.content if choice else None
    try:
        parsed, error = Extraction.model_validate_json(content or "").model_dump(mode="json"), None
    except ValidationError as e:
        parsed, error = None, str(e)
    return {
        "model_name": model_name,
        "model_version": response.model,
        "temperature": cfg["temperature"],
        "extra_body": extra_body,
        "run": run,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "finish_reason": choice.finish_reason if choice else "no_choices",
        "usage": response.usage.model_dump(),
        "created_at": datetime.now().isoformat(),
        "raw": content,
        "parsed": parsed,
        "error": error,
        "response": None if choice else response.model_dump(mode="json"),
    }


def extract_report(docid, title, text, input_sha256, model_names, runs, out_root, version=None,
                   thinking=False):
    """已缓存的 (模型, 版本, 第 i 次) 不重复请求；thinking=True 时不带关闭推理的参数。"""
    version = version or CONFIG["extraction"]["prompt_version"]
    prompt = build_prompt(version, title, text)
    for model_name in model_names:
        cfg = CONFIG["extraction"]["models"][model_name]
        client = OpenAI(api_key=api_key(model_name), base_url=cfg["base_url"])
        for run in range(1, runs + 1):
            path = run_path(out_root, docid, model_name, version, run)
            if path.exists():
                continue
            record = extract(client, model_name, prompt, run, thinking)
            record |= {"docid": docid, "prompt_version": version, "input_sha256": input_sha256}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False, indent=1))


def load_runs(out_root, docid, version):
    return [json.loads(p.read_text()) for p in sorted(Path(out_root, docid).glob(f"*/{version}/run*.json"))]
