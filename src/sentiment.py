"""F2 情感分析：用 snownlp 打分并对照真实 label 计算准确率（评估指标之一）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from snownlp import SnowNLP
import config


def predict_score(text):
    try:
        return SnowNLP(text).sentiments  # 0~1，越大越正向
    except Exception:
        return 0.5


def run(df=None, sample_size=5000):
    """SnowNLP 为纯 Python，全量逐条较慢；默认抽样评估准确率即可。"""
    if df is None:
        df = pd.read_csv(config.DATA_CLEANED, encoding="utf-8-sig")

    sub = df.sample(n=min(sample_size, len(df)), random_state=config.RANDOM_STATE).copy()
    sub["pred_score"] = sub["review"].map(predict_score)
    sub["pred_label"] = (sub["pred_score"] >= 0.5).astype(int)
    sub["pred_correct"] = (sub["pred_label"] == sub["label"]).astype(int)

    acc = sub["pred_correct"].mean()
    print(f"=== 情感分析 ===\n抽样数: {len(sub)}\n与人工 label 一致率(准确率): {acc:.4f}")

    out = config.OUTPUT_DIR / "sentiment_result.csv"
    sub[["cat", "label", "review", "pred_score", "pred_label", "pred_correct"]].to_csv(
        out, index=False, encoding="utf-8-sig"
    )
    return sub, acc


if __name__ == "__main__":
    run()
