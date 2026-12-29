"""F1 数据加载与清洗：去重、去空、去噪、分词，并输出清洗报告。"""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jieba
import pandas as pd
import config

# 简易中文停用词（可按需扩充为停用词表文件）
STOPWORDS = set("的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 这个 那个 但是 因为 所以 如果 已经 可以 还是 也 很 太 在 有 我 你 他 它 不 啊 吧 呢 吗 呀".split())


def load_raw(path=config.DATA_RAW):
    # 该文件首条评论含 BOM，用 utf-8-sig 读取
    return pd.read_csv(path, encoding="utf-8-sig")


def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", "", text)          # 去 HTML 标签
    text = re.sub(r"[\u200b\ufeff]", "", text)   # 去零宽字符/BOM
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    words = jieba.lcut(text)
    return " ".join(w for w in words if len(w) > 1 and w not in STOPWORDS)


def run():
    df = load_raw()
    report = {"原始条数": len(df)}

    df = df.dropna(subset=["review", "label", "cat"]).copy()
    report["去空后"] = len(df)

    df["review"] = df["review"].map(clean_text)
    df = df[df["review"].str.len() >= 4]
    report["去短评后"] = len(df)

    df = df.drop_duplicates(subset=["review"])
    report["去重后"] = len(df)

    df["content_clean"] = df["review"].map(tokenize)
    df["sentiment"] = df["label"].map({config.POS_LABEL: "pos", config.NEG_LABEL: "neg"})

    config.DATA_CLEANED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATA_CLEANED, index=False, encoding="utf-8-sig")

    report["负评数"] = int((df["label"] == config.NEG_LABEL).sum())
    report["正评数"] = int((df["label"] == config.POS_LABEL).sum())
    report["品类数"] = int(df["cat"].nunique())

    print("=== 清洗报告 ===")
    for k, v in report.items():
        print(f"{k}: {v}")
    return df, report


if __name__ == "__main__":
    run()
