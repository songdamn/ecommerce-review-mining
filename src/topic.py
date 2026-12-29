"""F3 主题挖掘：BERTopic + 中文 embedding，重点对负评聚类定位痛点主题。

CPU 环境下直接编码 3 万条长评论极慢（数小时），故默认对负评抽样并截断文本，
几分钟内即可完成；如需全量可调大 config.TOPIC_SAMPLE。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
import config


def run(df=None, only_negative=True):
    if df is None:
        df = pd.read_csv(config.DATA_CLEANED, encoding="utf-8-sig")

    sub = df[df["label"] == config.NEG_LABEL] if only_negative else df.copy()

    # 抽样 + 截断，控制 CPU 耗时
    if len(sub) > config.TOPIC_SAMPLE:
        sub = sub.sample(n=config.TOPIC_SAMPLE, random_state=config.RANDOM_STATE)
    sub = sub.copy()
    sub["topic_text"] = sub["content_clean"].astype(str).str.slice(0, config.TOPIC_MAX_CHARS)
    sub = sub[sub["topic_text"].str.strip().str.len() > 0]
    texts = sub["topic_text"].tolist()

    print(f"主题建模样本数: {len(texts)}（每条约 {config.TOPIC_MAX_CHARS} 字）")
    try:
        # 优先离线读取本地缓存，避免国内直连 huggingface.co 超时重试
        st = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu", local_files_only=True)
    except Exception:
        st = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
    embeddings = st.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )

    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=config.RANDOM_STATE,
    )
    model = BERTopic(
        embedding_model=st,
        language="chinese",
        nr_topics=config.NR_TOPICS,
        umap_model=umap_model,
        verbose=True,
    )
    topics, _ = model.fit_transform(texts, embeddings=embeddings)

    info = model.get_topic_info()
    print("=== 主题概况（前 10）===")
    print(info.head(10).to_string())

    # 保存主题表与关键词表（不保存 embedding 权重，避免占空间）
    info.to_csv(config.OUTPUT_DIR / "topic_info.csv", index=False, encoding="utf-8-sig")
    kw_rows = [
        {"topic": tid, "keywords": ", ".join(w for w, _ in words[:8])}
        for tid, words in model.get_topics().items()
    ]
    pd.DataFrame(kw_rows).to_csv(
        config.OUTPUT_DIR / "topic_keywords.csv", index=False, encoding="utf-8-sig"
    )

    sub = sub.copy()
    sub["topic"] = topics
    sub.to_csv(config.OUTPUT_DIR / "reviews_with_topic.csv", index=False, encoding="utf-8-sig")
    return model, sub


if __name__ == "__main__":
    run()
