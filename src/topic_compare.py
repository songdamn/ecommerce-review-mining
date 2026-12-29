"""M3 主题模型对比：BERTopic vs LDA（同一份负评、相同主题数）。

指标：
- 主题多样性：各主题 top8 词去重数 / (主题数×8)，越高越不重复
- UMass 一致性：基于文档词共现的对数条件概率均值，越高主题越连贯
- 未归类/低置信比例：BERTopic 的 outlier(-1) 占比；LDA 中最大主题概率<0.3 的文档占比
"""
import math
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _coherence(topics_words, doc_sets):
    dfreq = Counter()
    for s in doc_sets:
        dfreq.update(s)
    scores = []
    for words in topics_words:
        ws = [w for w in dict.fromkeys(words) if w in dfreq]
        if len(ws) < 2:
            continue
        total = 0.0
        n_pairs = 0
        for i in range(1, len(ws)):
            for j in range(i):
                wi, wj = ws[i], ws[j]
                d_ij = sum(1 for d in doc_sets if wi in d and wj in d)
                total += math.log((d_ij + 1) / (dfreq[wj] + 1))
                n_pairs += 1
        if n_pairs:
            scores.append(total / n_pairs)
    return float(np.mean(scores)) if scores else 0.0


def _diversity(topics_words):
    all_words = [w for ws in topics_words for w in ws]
    return len(set(all_words)) / len(all_words) if all_words else 0.0


def run():
    raw = pd.read_csv(config.OUTPUT_DIR / "reviews_with_topic.csv", encoding="utf-8-sig")
    texts = raw["topic_text"].astype(str).tolist()
    doc_sets = [set(t.split()) for t in texts]

    # BERTopic 结果（由 topic.py 生成）
    kw = pd.read_csv(config.OUTPUT_DIR / "topic_keywords.csv", encoding="utf-8-sig")
    kw = kw[kw["topic"] != -1]
    bert_words = [[w.strip() for w in str(s).split(",") if w.strip()] for s in kw["keywords"]]
    k = len(bert_words)
    bert_outlier = float((raw["topic"] == -1).mean())

    # LDA 基线（同一份文本、相同主题数）
    vec = CountVectorizer(max_features=3000, min_df=5, max_df=0.5, token_pattern=r"(?u)\b\w+\b")
    X = vec.fit_transform(texts)
    vocab = vec.get_feature_names_out()
    lda = LatentDirichletAllocation(
        n_components=k, random_state=config.RANDOM_STATE, max_iter=10, learning_method="batch"
    )
    doc_topic = lda.fit_transform(X)
    lda_words = [
        [vocab[i] for i in comp.argsort()[::-1][:8]] for comp in lda.components_
    ]
    lda_low_conf = float((doc_topic.max(axis=1) < 0.3).mean())

    rows = [
        {
            "模型": "BERTopic",
            "主题数": k,
            "主题多样性": round(_diversity(bert_words), 4),
            "UMass一致性": round(_coherence(bert_words, doc_sets), 4),
            "未归类/低置信比例": round(bert_outlier, 4),
        },
        {
            "模型": "LDA",
            "主题数": k,
            "主题多样性": round(_diversity(lda_words), 4),
            "UMass一致性": round(_coherence(lda_words, doc_sets), 4),
            "未归类/低置信比例": round(lda_low_conf, 4),
        },
    ]
    res = pd.DataFrame(rows)
    print("=== 主题模型对比 ===")
    print(res.to_string(index=False))
    res.to_csv(config.OUTPUT_DIR / "topic_compare.csv", index=False, encoding="utf-8-sig")

    lda_df = pd.DataFrame(
        [{"topic": i, "keywords": ", ".join(ws)} for i, ws in enumerate(lda_words)]
    )
    lda_df.to_csv(config.OUTPUT_DIR / "lda_topics.csv", index=False, encoding="utf-8-sig")

    # 对比图
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    b1 = axes[0].bar(res["模型"], res["主题多样性"], color=["#4C78A8", "#F58518"])
    axes[0].set_title("主题多样性（越高越不重复）")
    axes[0].set_ylim(0, 1.1)
    axes[0].bar_label(b1, fmt="%.3f", fontsize=9)
    b2 = axes[1].bar(res["模型"], res["UMass一致性"], color=["#4C78A8", "#F58518"])
    axes[1].set_title("UMass 一致性（越高越连贯，负值）")
    axes[1].set_ylim(float(res["UMass一致性"].min()) * 1.15, 0)
    axes[1].bar_label(b2, fmt="%.3f", fontsize=9)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "topic_compare.png", dpi=120)
    plt.close()
    return res


if __name__ == "__main__":
    run()
