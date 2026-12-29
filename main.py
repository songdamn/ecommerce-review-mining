"""主入口：清洗 → 情感 → 模型对比 → 主题 → 痛点决策 → 主题对比 →（可选）LLM 建议。

默认跳过已生成的重步骤（evaluate / topic / topic_compare），节省重复耗时的 CPU 编码；
需要全部重跑时加 --force。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config
import clean
import sentiment
import evaluate
import topic
import analysis
import topic_compare
import advise


def _done(name):
    return (config.OUTPUT_DIR / name).exists()


def main():
    force = "--force" in sys.argv

    print("[1/7] 数据清洗 ...")
    df, _ = clean.run()
    print("\n[2/7] 情感分析 ...")
    sentiment.run(df)

    print("\n[3/7] 情感模型对比实验（snownlp vs TF-IDF+LR vs text2vec+LR）...")
    if force or not (_done("model_compare.csv") and (config.FIG_DIR / "model_compare.png").exists()):
        evaluate.run()
    else:
        print("已存在 output/model_compare.csv，跳过（加 --force 重跑）")

    print("\n[4/7] 主题建模 ...")
    if force or not (_done("reviews_with_topic.csv") and _done("topic_keywords.csv")):
        topic.run(df)
    else:
        print("已存在主题结果，跳过（加 --force 重跑）")

    print("\n[5/7] 痛点决策分析 v2 ...")
    analysis.run()

    print("\n[6/7] 主题模型对比（BERTopic vs LDA）...")
    if force or not _done("topic_compare.csv"):
        topic_compare.run()
    else:
        print("已存在 output/topic_compare.csv，跳过（加 --force 重跑）")

    print("\n[7/7] 证据化改进建议报告（DeepSeek，可选）...")
    advise.run()
    print("\n全部完成，结果见 output/ 与 figures/。运行 `streamlit run app.py` 查看看板。")


if __name__ == "__main__":
    main()
