# config.py
from pathlib import Path
import os, sys, yaml
from dotenv import load_dotenv

load_dotenv()  # 读取 .env

ROOT = Path(__file__).parent

# ---- 读取 models.yaml ----
with open(ROOT / "models.yaml", "r", encoding="utf-8") as f:
    _MODELS = yaml.safe_load(f)["models"]

# ---- 新增：模型配置加载函数 ----
def load_model_config(model_name: str):
    """根据名称从 models.yaml 加载并返回指定模型的配置。"""
    if model_name not in _MODELS:
        raise ValueError(f"未知模型: {model_name} (在 models.yaml 中未定义)")
    
    conf = _MODELS[model_name]
    conf["name"] = model_name # 将模型名称注入配置中，方便客户端使用
    return conf

# ---- 环境变量取默认模型 (保持不变) ----
ACTIVE_MODEL_NAME = os.getenv("DEFAULT_LLM_MODEL", "gemini_pro")

# ---- 全局模型配置 (保持向后兼容) ----
MODEL_CONF = load_model_config(ACTIVE_MODEL_NAME)

# ---- 解析 prompts 文件（支持拆分：prompts_main.yaml / prompts_retry.yaml；向下兼容 prompts.yaml） ----
def _resolve_prompts_file() -> Path:
    # 1) 环境变量优先（允许绝对/相对路径）
    env_path = os.getenv("PROMPTS_FILE")
    if env_path:
        p = Path(env_path)
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            return p
        raise FileNotFoundError(f"PROMPTS_FILE='{env_path}' 指向的文件不存在：{p}")

    # 2) 根据正在运行的脚本名自动选择（包含“retry”→ 用重试版）
    me = os.path.basename(sys.argv[0]).lower()
    if "retry" in me:
        candidates = ["prompts_retry.yaml", "prompts.yaml"]  # 后者为旧版回退
    else:
        candidates = ["prompts_main.yaml", "prompts.yaml"]   # 主脚本优先 main，再回退旧版

    for name in candidates:
        p = ROOT / name
        if p.exists():
            return p

    # 3) 全部找不到则给出清晰报错
    tried = ", ".join(str(ROOT / n) for n in candidates)
    raise FileNotFoundError(f"未找到可用的 prompts 文件。已尝试：{tried} 。"
                            f"可设置环境变量 PROMPTS_FILE 指定明确路径。")

PROMPTS_PATH = _resolve_prompts_file()

with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
    PROMPTS = yaml.safe_load(f)

# 可选：供日志/排查使用
IS_RETRY_SCRIPT = ("retry" in os.path.basename(sys.argv[0]).lower())
LOADED_PROMPTS_FILE = str(PROMPTS_PATH)

# ---- 全局常量 ----
MAX_TITLE_LEN = 30
MAX_CAPTION_LEN = 600