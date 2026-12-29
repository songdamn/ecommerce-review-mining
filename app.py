"""Streamlit 应用：离线研究成果看板 + 上传评论诊断（商家自助，方案 A）。

- 页签 1「离线研究成果看板」：展示 M1~M4 离线流水线产出的图表与报告；
- 页签 2「上传评论诊断」：上传评论 CSV/XLSX → 清洗、snownlp 情感、jieba/TF-IDF 痛点 →
  （可选）DeepSeek 改进建议 → 下载诊断报告与整改清单。不依赖 torch / BERTopic。
"""
import json
from datetime import datetime

import pandas as pd
import streamlit as st

import config
from src.diagnose import detect_columns, diagnose_reviews, read_uploaded_file

st.set_page_config(page_title="电商评论挖掘与诊断", layout="wide")


def _secret(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:
        # 本地未配置 secrets.toml 时会抛异常，直接回退
        return default


@st.cache_data(show_spinner=False)
def _read_table(file_bytes, file_name):
    return read_uploaded_file(file_bytes, file_name)


# ---------------------------------------------------------------------------
# 页签 1：离线研究成果看板（原 app.py 内容）
# ---------------------------------------------------------------------------
def render_dashboard():
    out = config.OUTPUT_DIR
    fig = config.FIG_DIR
    if not config.DATA_CLEANED.exists():
        st.warning("请先在本机运行 `python main.py` 生成离线分析结果；上传评论诊断不受影响。")
        return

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


# ---------------------------------------------------------------------------
# 页签 2：上传评论诊断（商家自助）
# ---------------------------------------------------------------------------
def render_diagnosis_ui():
    st.caption(
        "上传评论文件 → 自动清洗、情感判定、痛点维度分析 →（可选）DeepSeek 改进建议 → "
        "下载诊断报告与整改清单。上传数据仅在本次会话内存中处理，不写入服务器磁盘。"
    )

    sample_path = config.BASE_DIR / "examples" / "sample_reviews.csv"
    with st.expander("没有现成文件？下载示例评论文件体验"):
        st.write("示例文件包含 `cat`（品类）与 `review`（评论）两列，共 240 条，可直接上传测试。")
        if sample_path.exists():
            st.download_button(
                "下载示例评论 CSV",
                data=sample_path.read_bytes(),
                file_name="sample_reviews.csv",
                mime="text/csv",
            )

    uploaded = st.file_uploader(
        "上传评论文件（支持 CSV / XLSX；需包含评论文本列，可选品类列与 label 情感标签列）",
        type=["csv", "xlsx"],
    )
    if uploaded is None:
        st.info("请上传评论文件，或先下载示例评论 CSV 体验。")
        return

    try:
        df = _read_table(uploaded.getvalue(), uploaded.name)
    except Exception as e:
        st.error(f"文件解析失败：{e}")
        return
    if df.empty:
        st.error("文件没有数据行。")
        return

    detected = detect_columns(df)
    cols = [str(c) for c in df.columns]
    st.caption(f"已读取 {uploaded.name}：{len(df)} 行 × {len(cols)} 列")

    c1, c2, c3 = st.columns(3)
    review_idx = cols.index(detected["review"]) if detected["review"] in cols else 0
    review_col = c1.selectbox("评论文本列", cols, index=review_idx)
    cat_opts = ["（无）"] + cols
    cat_col = c2.selectbox(
        "品类列（可选）", cat_opts,
        index=cat_opts.index(detected["cat"]) if detected["cat"] in cols else 0,
    )
    label_col = c3.selectbox(
        "情感标签列（可选，用于校验）", cat_opts,
        index=cat_opts.index(detected["label"]) if detected["label"] in cols else 0,
    )

    with st.expander("数据预览（前 10 行）"):
        st.dataframe(df.head(10), width="stretch")

    api_key = _secret("LLM_API_KEY") or config.LLM_API_KEY
    base_url = _secret("LLM_BASE_URL") or config.LLM_BASE_URL
    model = _secret("LLM_MODEL") or config.LLM_MODEL
    if _secret("LLM_API_KEY"):
        key_src = "Streamlit Secrets"
    elif config.LLM_API_KEY:
        key_src = "本地 .env"
    else:
        key_src = ""

    use_llm = st.checkbox(
        "使用 DeepSeek 基于真实差评证据生成改进建议（约 10~30 秒）",
        value=bool(api_key),
        disabled=not bool(api_key),
        help="需要配置 LLM_API_KEY；未配置时使用内置规则模板生成整改措施。",
    )
    if api_key:
        st.caption(f"LLM 建议已启用（Key 来源：{key_src}，模型：{model}），引用将由程序逐字校验。")
    else:
        st.caption("未检测到 LLM_API_KEY：将跳过 DeepSeek 建议，使用内置整改建议模板。")

    if st.button("开始诊断", type="primary"):
        with st.spinner("正在清洗评论、判定情感并提取痛点（首次运行需加载分词词典，请稍候）..."):
            try:
                res = diagnose_reviews(
                    df,
                    review_col=review_col,
                    cat_col="" if cat_col == "（无）" else cat_col,
                    label_col="" if label_col == "（无）" else label_col,
                    use_llm=use_llm,
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    file_name=uploaded.name,
                )
            except Exception as e:
                st.session_state.pop("diag", None)
                st.error(f"诊断失败：{e}")
            else:
                st.session_state["diag"] = {"result": res, "file_name": uploaded.name}

    saved = st.session_state.get("diag")
    if not saved:
        return
    st.caption(f"当前展示的诊断结果来自：{saved['file_name']}")
    render_diagnosis_result(saved["result"])


def render_diagnosis_result(res):
    st.divider()
    ov = res["overview"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("有效评论", ov["valid"])
    m2.metric("负评数", ov["neg_cnt"])
    m3.metric("负评率", f"{ov['neg_rate']:.1%}")
    m4.metric("snownlp 平均情感分", f"{ov['avg_score']:.3f}")
    if ov.get("agreement") is not None:
        st.caption(f"与上传 label 的一致率：{ov['agreement']:.1%}（snownlp 公开数据集准确率约 84%）")
    if ov.get("dropped"):
        st.caption(f"上传 {ov['uploaded']} 条，清洗去空/去短/去重后有效 {ov['valid']} 条。")
    if res.get("llm_error"):
        st.warning(f"LLM 建议未生成：{res['llm_error']}（整改措施已回退为内置规则模板）")

    pain = res["pain_points"]
    if pain.empty:
        st.info("未检测到负向评论，暂无需要整改的痛点。")
    else:
        st.subheader("痛点维度排行")
        show_cols = ["rank", "aspect", "neg_cnt", "neg_share", "neg_strength", "score",
                     "priority", "deadline", "keywords", "categories"]
        display = pain[[c for c in show_cols if c in pain.columns]].rename(columns={
            "rank": "排名", "aspect": "痛点维度", "neg_cnt": "负评数", "neg_share": "占负评比",
            "neg_strength": "负面强度", "score": "影响分(0-100)", "priority": "优先级",
            "deadline": "整改时限", "keywords": "高频词", "categories": "涉及品类",
        })
        st.dataframe(display, width="stretch", hide_index=True)
        st.bar_chart(pain.sort_values("score").set_index("aspect")["score"], horizontal=True)

        with st.expander("查看各维度真实差评证据与改进建议"):
            for _, r in pain.iterrows():
                priority = r.get("llm_priority") or r["priority"]
                st.markdown(f"**{int(r['rank'])}. {r['aspect']}（{priority}）｜{r['keywords']}**")
                st.write(f"- 建议措施：{r.get('llm_measure') or r['suggestion']}")
                for ev in str(r["evidence"]).split(" || "):
                    if ev.strip():
                        st.write(f"- 真实差评：{ev.strip()}")
                if r.get("llm_quotes"):
                    for q in r["llm_quotes"]:
                        st.write(f"- LLM 已校验引用：「{q}」")

        if res.get("top_keywords"):
            st.caption("差评高频词（TF-IDF）：" + "、".join(k["keyword"] for k in res["top_keywords"]))

    if res.get("uncovered"):
        u = res["uncovered"]
        st.info(
            f"未归类负评 {u['cnt']} 条（占负评 {u['share']:.1%}），高频词：{u['keywords'] or '—'}；"
            "这部分未命中现有痛点词典，可作为补充线索。"
        )

    cat_stats = res.get("cat_stats")
    if cat_stats is not None and not cat_stats.empty:
        st.subheader("各品类负评率")
        st.bar_chart(cat_stats.set_index("品类")["负评率"])

    if res.get("llm_used"):
        v = res["validation"]
        st.subheader("DeepSeek 改进建议与引用校验")
        v1, v2, v3 = st.columns(3)
        v1.metric("建议条数", len(pain))
        v2.metric("引用校验通过", f"{v['valid_quotes']}/{v['total_quotes']}")
        v3.metric("引用通过率", f"{v['pass_rate']:.1%}")
        st.caption("校验规则：LLM 摘录的引用必须是该维度真实差评证据的原文连续子串，否则剔除。")

    st.subheader("下载结果")
    now = datetime.now().strftime("%Y%m%d_%H%M")
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "下载诊断报告（Markdown）",
        data=res["report_md"].encode("utf-8"),
        file_name=f"评论诊断报告_{now}.md",
        mime="text/markdown",
    )
    d2.download_button(
        "下载整改清单（CSV）",
        data=res["checklist"].to_csv(index=False).encode("utf-8-sig"),
        file_name=f"整改清单_{now}.csv",
        mime="text/csv",
    )
    d3.download_button(
        "下载逐条情感明细（CSV）",
        data=res["reviews_scored"].to_csv(index=False).encode("utf-8-sig"),
        file_name=f"评论情感明细_{now}.csv",
        mime="text/csv",
    )
    with st.expander("预览诊断报告"):
        st.markdown(res["report_md"])


def main():
    st.title("电商评论挖掘与商家诊断系统")
    st.caption("离线研究（情感/主题/痛点/LLM 证据化建议） + 在线商家自助诊断（上传评论 → 诊断报告与整改清单）")
    tab_dash, tab_diag = st.tabs(["离线研究成果看板", "上传评论诊断（商家自助）"])
    with tab_dash:
        render_dashboard()
    with tab_diag:
        render_diagnosis_ui()


main()
