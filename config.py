"""全局配置：路径、模型参数、API Key（从环境变量读取）。"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_RAW = BASE_DIR / "online_shopping_10_cats.csv"
DATA_CLEANED = BASE_DIR / "data" / "processed" / "cleaned.csv"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
FIG_DIR = BASE_DIR / "figures"

# 仅当前机器存在 D 盘缓存时默认复用，避免把模型重复下到空间紧张的 C 盘
if os.path.isdir(r"D:\hf_cache"):
    os.environ.setdefault("HF_HOME", r"D:\hf_cache")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
if os.path.isdir(r"D:\tmp"):
    os.environ.setdefault("MPLCONFIGDIR", r"D:\tmp\matplotlib")

# 主题建模（首次运行会自动下载中文 embedding 模型）
EMBEDDING_MODEL = "shibing624/text2vec-base-chinese"
NR_TOPICS = 15
RANDOM_STATE = 42
TOPIC_SAMPLE = 8000      # 负评建模抽样量（CPU 环境下控制耗时）
TOPIC_MAX_CHARS = 120    # 每条评论仅取前 N 字，避免长评论拖慢编码

# 情感模型：snownlp（轻量）或后续替换为更强的中文情感模型
SENTIMENT_MODEL = "snownlp"


def _load_env_file(path):
    """从本地 .env 读取配置（仅当同名环境变量未设置时生效）。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env_file(BASE_DIR / ".env")

# LLM 改进建议（可选；不配置则跳过该模块）
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# 痛点分析口径：label == 0 为负向，label == 1 为正向
NEG_LABEL = 0
POS_LABEL = 1

try:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    # 云端只读文件系统等场景下忽略，不影响读取已有结果
    pass
