"""F6 可视化看板（Streamlit）：情感对比、模型对比、品类负评率、痛点决策矩阵、主题对比。"""
import json
import pandas as pd
import streamlit as st
import config

st.set_page_config(page_title="电商评论挖掘决策看板", layout="wide")
st.title("电商评论情感与主题挖掘 · 商家改进决策看板")

out = config.OUTPUT_DIR
fig = config.FIG_DIR
if not config.DATA_CLEANED.exists():
    st.warning("请先运行 `python main.py` 生成分析结果。")
    st.stop()

# 1) 情感评估与模型对比
sent_file = out / "sentiment_result.csv"
if sent_file.exists():
    s = pd.read_csv(sent_file, encoding="utf-8-sig")
    c1, c2, c3 = st.columns(3)
    c1.metric("评估样本数", len(s))
    c2.metric("负评占比", f"{(s['label'] == config.NEG_LABEL).mean():.1%}")
    c3.metric("snownlp 准确率", f"{s['pred_correct'].mean():.2%}")

cmp_file = out / "model_compare.csv"
if cmp_file.exists():
    st.subheader("情感模型对比实验（5000 条，5 折交叉验证）")
    st.dataframe(pd.read_csv(cmp_file, encoding="utf-8-sig"), width="stretch")
    if (fig / "model_compare.png").exists():
        st.image(str(fig / "model_compare.png"))

# 2) 品类负评率
cat_file = out / "cat_stat.csv"
if cat_file.exists():
    st.subheader("各品类负评率")
    c = pd.read_csv(cat_file, encoding="utf-8-sig").sort_values("neg_rate", ascending=False)
    st.bar_chart(c.set_index("cat")["neg_rate"])

# 3) 痛点决策（v2）
pain_file = out / "pain_points_v2.csv"
if pain_file.exists():
    st.subheader("高频痛点 TOP-N（多维影响分 = 负评量 × 负面强度 × 品类权重）")
    p = pd.read_csv(pain_file, encoding="utf-8-sig")
    show_cols = [c for c in ["rank", "topic", "keywords", "neg_cnt", "neg_strength",
                             "cat_cov", "impact", "actionability", "quadrant"] if c in p.columns]
    st.dataframe(p[show_cols], width="stretch")
    col1, col2 = st.columns(2)
    if (fig / "decision_matrix.png").exists():
        col1.image(str(fig / "decision_matrix.png"), caption="痛点改进决策矩阵")
    if (fig / "cat_topic_heatmap.png").exists():
        col2.image(str(fig / "cat_topic_heatmap.png"), caption="品类 × 痛点主题分布")
    with st.expander("查看代表性差评证据"):
        for _, r in p.iterrows():
            st.markdown(f"**主题{r['topic']}｜{r.get('keywords', '')}**")
            for ev in str(r.get("evidence", "")).split(" || "):
                if ev:
                    st.write("- " + ev)

# 4) 主题模型对比
tc_file = out / "topic_compare.csv"
if tc_file.exists():
    st.subheader("主题模型对比（BERTopic vs LDA）")
    st.dataframe(pd.read_csv(tc_file, encoding="utf-8-sig"), width="stretch")
    if (fig / "topic_compare.png").exists():
        st.image(str(fig / "topic_compare.png"))

# 5) LLM 证据化改进建议报告（可选）
sug_file = out / "suggestions.json"
rep_file = out / "improvement_report.md"
if sug_file.exists() or rep_file.exists():
    st.subheader("LLM 证据化改进建议报告")
    payload = None
    if sug_file.exists():
        payload = json.loads(sug_file.read_text(encoding="utf-8"))
        v = payload.get("validation", {})
        c1, c2, c3 = st.columns(3)
        c1.metric("建议条数", len(payload.get("suggestions", [])))
        c2.metric("引用校验通过", f"{v.get('valid_quotes', 0)}/{v.get('total_quotes', 0)}")
        c3.metric("引用通过率", f"{v.get('pass_rate', 0):.1%}")
        with st.expander("查看结构化 JSON"):
            st.json(payload)
    if rep_file.exists():
        st.markdown(rep_file.read_text(encoding="utf-8"))
