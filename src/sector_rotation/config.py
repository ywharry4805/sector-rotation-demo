"""读取 configs/pipeline.toml；API key 从 .env 按配置的变量名读取。"""

import tomllib
from pathlib import Path

from dotenv import dotenv_values

CONFIG = tomllib.loads(Path("configs/pipeline.toml").read_text())
PATHS = {k: Path(v) for k, v in CONFIG["paths"].items()}


def api_key(model_name):
    return dotenv_values(".env")[CONFIG["extraction"]["models"][model_name]["api_key_env"]]
