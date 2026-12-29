"""M1 情感模型对比实验：snownlp vs TF-IDF+LR vs text2vec+LR。

统一在 sentiment.py 抽样的 5000 条评估集上，用 5 折交叉验证计算
准确率 / 精确率 / 召回率 / F1，输出对比表与图。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # 必须在 matplotlib / HF 之前导入（设置缓存目录）
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def calc_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=config.POS_LABEL, zero_division=0
    )
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}


def plot_compare(res):
    cn = {"accuracy": "准确率", "precision": "精确率", "recall": "召回率", "f1": "F1"}
    data = res.set_index("scheme")[list(cn)].rename(columns=cn)
    ax = data.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("得分")
    ax.set_title("情感模型对比（5000 条评估集，5 折交叉验证）")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    plt.tight_layout()
    out = config.FIG_DIR / "model_compare.png"
    plt.savefig(out, dpi=120)
    plt.close()
    return out


def run():
    sent_file = config.OUTPUT_DIR / "sentiment_result.csv"
    if not sent_file.exists():
        raise SystemExit("缺少 output/sentiment_result.csv，请先运行 python src/sentiment.py")

    df = pd.read_csv(sent_file, encoding="utf-8-sig")
    y = df["label"].astype(int).values
    texts = df["review"].astype(str).tolist()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    results = []
    preds = {}

    # A: snownlp（已有预测结果）
    pred_a = df["pred_label"].astype(int).values
    preds["A"] = pred_a
    results.append({"scheme": "A snownlp", **calc_metrics(y, pred_a)})

    # B: TF-IDF 字符 n-gram + LogisticRegression
    tfidf = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(1, 3), max_features=50000, sublinear_tf=True
    )
    X_b = tfidf.fit_transform(texts)
    pred_b = cross_val_predict(LogisticRegression(max_iter=2000, C=5.0), X_b, y, cv=cv, n_jobs=1)
    preds["B"] = pred_b
    results.append({"scheme": "B TF-IDF+LR", **calc_metrics(y, pred_b)})

    # C: text2vec 语义向量 + LogisticRegression（复用已缓存的 embedding 模型）
    from sentence_transformers import SentenceTransformer

    try:
        st = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu", local_files_only=True)
    except Exception:
        st = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")

    short = [t[: config.TOPIC_MAX_CHARS] for t in texts]
    print("正在编码 5000 条文本（text2vec），CPU 约需 3~6 分钟 ...", flush=True)
    emb = st.encode(short, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    pred_c = cross_val_predict(
        LogisticRegression(max_iter=2000, C=5.0), emb, y, cv=cv, n_jobs=1
    )
    preds["C"] = pred_c
    results.append({"scheme": "C text2vec+LR", **calc_metrics(y, pred_c)})

    res = pd.DataFrame(results)
    print("=== 情感模型对比 ===")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    res.to_csv(config.OUTPUT_DIR / "model_compare.csv", index=False, encoding="utf-8-sig")

    plot_compare(res)

    # 最优方案混淆矩阵
    best_key = res.sort_values("f1", ascending=False).iloc[0]["scheme"][0]
    best_name = res.sort_values("f1", ascending=False).iloc[0]["scheme"]
    cm = confusion_matrix(y, preds[best_key], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["预测负向", "预测正向"])
    ax.set_yticklabels(["真实负向", "真实正向"])
    ax.set_title(f"最佳方案混淆矩阵：{best_name}")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "cm_best.png", dpi=120)
    plt.close()
    return res


if __name__ == "__main__":
    run()
