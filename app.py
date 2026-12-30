"""Streamlit 应用：左侧导航的多页面商家评论诊断与离线研究展示（方案 A）。

页面：
- 上传评论诊断：上传评论 CSV/XLSX → 清洗、snownlp 情感、jieba/TF-IDF 痛点 →
  （可选）DeepSeek 改进建议 → 下载诊断报告与整改清单；不依赖 torch / BERTopic；
- 数据概览 / 情感模型对比 / 痛点决策分析 / 主题模型对比 / LLM 改进报告：
  分页面展示离线流水线产出的 M1~M4 结果与图表。
"""
import html
import json
from datetime import datetime

import pandas as pd
import streamlit as st

import config
from src.diagnose import detect_columns, diagnose_reviews, read_uploaded_file

st.set_page_config(page_title="电商评论挖掘与商家诊断系统", layout="wide")

GLOBAL_CSS = """
<style>
:root { --ink:#0F172A; --muted:#64748B; --line:#E2E8F0; --brand:#2563EB; --brand-dark:#1D4ED8; --bg:#F5F7FB; }

.stApp { background: radial-gradient(1200px 420px at 50% -180px, #DBEAFE 0%, rgba(219,234,254,0) 70%), var(--bg); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1120px; padding: 1.4rem 2.2rem 3rem 2.2rem; }
footer { visibility: hidden; }

/* ============ 左侧导航栏 ============ */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #081A40 0%, #102C70 55%, #153A94 100%) !important;
                            border-right: none !important; }
[data-testid="stSidebar"] > div { background: transparent !important; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: 1.1rem 1rem 1rem; }
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { padding-bottom: 0.2rem; }
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebar"] [data-testid="stSidebarCollapsedControl"] button { color: #CBD5E1 !important; }
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover { background: rgba(255,255,255,.12) !important; }
.side-brand { display: flex; align-items: center; gap: 12px; padding: 4px 4px 16px;
              border-bottom: 1px solid rgba(255,255,255,.12); margin-bottom: 10px; }
.side-logo { width: 42px; height: 42px; border-radius: 12px; flex: none; display: flex; align-items: center;
             justify-content: center; font-weight: 800; font-size: 1.15rem; color: #fff;
             background: linear-gradient(135deg, #60A5FA, #2563EB); box-shadow: 0 8px 18px -8px rgba(37,99,235,.9); }
.side-name { font-weight: 800; font-size: 1.02rem; color: #fff; letter-spacing: .02em; }
.side-sub { font-size: .74rem; color: rgba(226,232,240,.66); margin-top: 2px; }
.nav-label { font-size: .7rem; letter-spacing: .14em; color: rgba(203,213,225,.62);
             padding: 12px 6px 5px; font-weight: 700; }
[data-testid="stSidebar"] .stButton { margin: 3px 0 !important; }
[data-testid="stSidebar"] .stButton > button { width: 100%; justify-content: flex-start !important; text-align: left !important;
    border-radius: 11px !important; padding: .55rem .85rem !important; min-height: 0 !important;
    font-weight: 600 !important; font-size: .9rem !important; background: rgba(255,255,255,.05) !important;
    color: #CBD5E1 !important; border: 1px solid rgba(255,255,255,.06) !important; box-shadow: none !important;
    transition: background .15s ease, color .15s ease, border-color .15s ease; }
[data-testid="stSidebar"] .stButton > button:hover { background: rgba(255,255,255,.12) !important;
    color: #fff !important; border-color: rgba(255,255,255,.18) !important; }
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #2563EB, #3B82F6) !important; color: #fff !important;
    border-color: rgba(255,255,255,.28) !important; box-shadow: 0 8px 18px -10px rgba(37,99,235,.95) !important; }
[data-testid="stSidebar"] .stButton > button p,
[data-testid="stSidebar"] .stButton > button span { color: inherit !important; font-weight: 600 !important; font-size: .9rem !important; }
.side-status { margin-top: 20px; padding: 12px 14px; border-radius: 14px; background: rgba(255,255,255,.06);
               border: 1px solid rgba(255,255,255,.1); font-size: .78rem; color: #CBD5E1; line-height: 1.95; }
.side-status .row { display: flex; align-items: center; gap: 8px; }
.side-status .dot { width: 7px; height: 7px; border-radius: 50%; background: #34D399;
                    box-shadow: 0 0 0 3px rgba(52,211,153,.18); flex: none; }
.side-status .dot.off { background: #FBBF24; box-shadow: 0 0 0 3px rgba(251,191,36,.18); }

/* ============ 页面头部 ============ */
.page-head { position: relative; overflow: hidden; border-radius: 18px; padding: 22px 28px 20px; margin-bottom: 16px;
             background: linear-gradient(135deg, #0B1F4B 0%, #173E9E 55%, #2563EB 100%); color: #fff;
             box-shadow: 0 14px 30px -20px rgba(23,62,158,.65); }
.page-head::after { content: ""; position: absolute; right: -60px; top: -80px; width: 230px; height: 230px;
                    border-radius: 50%; background: radial-gradient(circle, rgba(147,197,253,.40), rgba(147,197,253,0) 70%); }
.page-head .eyebrow { font-size: .74rem; letter-spacing: .12em; opacity: .78; margin-bottom: 6px; }
.page-head h1 { font-size: 1.62rem; margin: 0 0 6px; color: #fff; font-weight: 800; letter-spacing: .01em; line-height: 1.3; }
.page-head p { margin: 0; font-size: .9rem; color: rgba(255,255,255,.84); max-width: 840px; line-height: 1.65; }

/* ============ 分区标题 ============ */
.section-title { display: flex; align-items: center; gap: 10px; font-size: 1.06rem; font-weight: 700;
                 color: var(--ink); margin: 22px 0 8px; }
.section-title .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--brand);
                      box-shadow: 0 0 0 4px rgba(37,99,235,.14); flex: none; }
.section-sub { color: var(--muted); font-size: .86rem; margin: -2px 0 12px; }

/* ============ 卡片容器与指标 ============ */
[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border: 1px solid var(--line) !important;
    border-radius: 16px !important; box-shadow: 0 1px 2px rgba(15,23,42,.04); padding: 1.05rem 1.15rem; }
[data-testid="stMetric"] { background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFF 100%); border: 1px solid var(--line);
    border-radius: 16px; padding: 16px 18px; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
[data-testid="stMetricLabel"] p { color: #64748B !important; font-size: .82rem !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: var(--ink) !important; font-weight: 800 !important; }

/* ============ 按钮 ============ */
.stButton > button { border-radius: 12px; font-weight: 600; padding: .55rem 1.4rem; }
.stDownloadButton > button { border-radius: 12px; font-weight: 600; background: #fff; border: 1px solid #CBD5E1; }
.stDownloadButton > button:hover { border-color: var(--brand); color: var(--brand); background: #F8FAFF; }

/* ============ 上传框、折叠面板、提示条 ============ */
[data-testid="stFileUploaderDropzone"] { border: 1.5px dashed #B6C2D9 !important; border-radius: 14px !important;
    background: #F8FAFC !important; padding: 1.1rem 1rem !important; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--brand) !important; background: #F0F6FF !important; }
[data-testid="stExpander"] details { border: 1px solid var(--line) !important; border-radius: 12px !important; background: #fff; }
[data-testid="stExpander"] summary { font-weight: 600; color: #334155; }
[data-testid="stAlert"] { border-radius: 12px; border: 1px solid var(--line); }
[data-baseweb="select"] > div { border-radius: 10px !important; }

/* ============ 自定义小组件 ============ */
.pill { display: inline-block; padding: 3px 10px; margin: 3px 5px 3px 0; border-radius: 999px; font-size: .8rem;
        background: #EEF4FF; color: #1D4ED8; border: 1px solid #DBEAFE; }
.prio { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .76rem; font-weight: 700; }
.prio.high { background: #FEE2E2; color: #B91C1C; }
.prio.mid { background: #FEF3C7; color: #B45309; }
.prio.low { background: #E2E8F0; color: #475569; }
.hint-card { background: #F8FAFF; border: 1px solid #DBEAFE; border-radius: 14px; padding: 14px 16px;
             font-size: .86rem; color: #334155; line-height: 1.75; }
.hint-card b { color: #1D4ED8; }
.result-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
               margin: 28px 0 6px; }
.result-head h3 { margin: 0; font-size: 1.25rem; color: var(--ink); }
.file-chip { font-size: .78rem; color: #475569; background: #fff; border: 1px solid var(--line);
             border-radius: 999px; padding: 4px 12px; }
.evidence-item { background: #F8FAFC; border-left: 3px solid #93C5FD; border-radius: 0 10px 10px 0;
                 padding: 8px 12px; margin: 6px 0; font-size: .88rem; color: #334155; }
.kw-preview { color: #475569; font-size: .86rem; line-height: 1.9; }
.step-card { background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 18px 20px; height: 100%;
             box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.step-num { width: 34px; height: 34px; border-radius: 10px; background: #EEF4FF; color: #1D4ED8; font-weight: 800;
            display: flex; align-items: center; justify-content: center; font-size: .86rem; margin-bottom: 10px; }
.step-title { font-weight: 700; color: var(--ink); font-size: .98rem; margin-bottom: 6px; }
.step-desc { color: #64748B; font-size: .85rem; line-height: 1.7; }

/* ============ 小屏适配 ============ */
@media (max-width: 900px) {
  .block-container { padding-left: 1rem !important; padding-right: 1rem !important; padding-top: 1rem !important; }
  .page-head { padding: 18px 20px !important; }
  .page-head h1 { font-size: 1.35rem !important; }
}
</style>
"""

SIDE_BRAND = """
<div class="side-brand">
  <div class="side-logo">评</div>
  <div>
    <div class="side-name">评论诊断工作台</div>
    <div class="side-sub">电商评论挖掘与商家诊断</div>
  </div>
</div>
"""

OFFLINE_NAV = [
    ("overview", "数据概览"),
    ("sentiment", "情感模型对比"),
    ("pain", "痛点决策分析"),
    ("topic", "主题模型对比"),
    ("report", "LLM 改进报告"),
]


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def _page_head(eyebrow, title, desc):
    st.markdown(
        f'<div class="page-head"><div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1><p>{desc}</p></div>',
        unsafe_allow_html=True,
    )


def _section(title, sub=""):
    st.markdown(
        f'<div class="section-title"><span class="dot"></span>{title}</div>',
        unsafe_allow_html=True,
    )
    if sub:
        st.markdown(f'<div class="section-sub">{sub}</div>', unsafe_allow_html=True)


def _secret(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:
        # 本地未配置 secrets.toml 时会抛异常，直接回退
        return default


def _llm_config():
    key = _secret("LLM_API_KEY") or config.LLM_API_KEY
    base_url = _secret("LLM_BASE_URL") or config.LLM_BASE_URL
    model = _secret("LLM_MODEL") or config.LLM_MODEL
    if _secret("LLM_API_KEY"):
        src = "Streamlit Secrets"
    elif config.LLM_API_KEY:
        src = "本地 .env"
    else:
        src = ""
    return key, base_url, model, src


@st.cache_data(show_spinner=False)
def _read_table(file_bytes, file_name):
    return read_uploaded_file(file_bytes, file_name)


def _goto(page_key):
    st.session_state["nav_page"] = page_key
    st.rerun()


# ---------------------------------------------------------------------------
# 左侧导航栏
# ---------------------------------------------------------------------------
def _nav_btn(key, label):
    active = st.session_state.get("nav_page", "diagnose") == key
    if st.button(label, key=f"nav_{key}", type="primary" if active else "secondary", width="stretch"):
        if not active:
            _goto(key)


def render_sidebar():
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "diagnose"
    api_key, _, _, key_src = _llm_config()
    has_offline = config.DATA_CLEANED.exists()

    with st.sidebar:
        st.markdown(SIDE_BRAND, unsafe_allow_html=True)

        st.markdown('<div class="nav-label">在线诊断</div>', unsafe_allow_html=True)
        _nav_btn("diagnose", "上传评论诊断")

        st.markdown('<div class="nav-label">离线研究成果</div>', unsafe_allow_html=True)
        for key, label in OFFLINE_NAV:
            _nav_btn(key, label)

        off_cls = "" if has_offline else " off"
        off_text = "离线研究结果已生成" if has_offline else "离线研究结果未生成"
        llm_cls = "" if api_key else " off"
        llm_text = f"DeepSeek 已连接（{key_src}）" if api_key else "DeepSeek 未配置（用规则模板）"
        st.markdown(
            f'<div class="side-status">'
            f'<div class="row"><span class="dot{off_cls}"></span>{off_text}</div>'
            f'<div class="row"><span class="dot{llm_cls}"></span>{llm_text}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    return st.session_state["nav_page"]


# ---------------------------------------------------------------------------
# 页面 1：上传评论诊断（商家自助）
# ---------------------------------------------------------------------------
def page_diagnose():
    _page_head(
        "在线诊断",
        "上传评论诊断",
        "上传评论 CSV / Excel，自动完成清洗、情感判定、痛点维度分析，并可调用 DeepSeek 基于真实差评证据生成改进建议；"
        "结果可下载诊断报告、整改清单与情感明细。上传数据仅在本次会话内存中处理。",
    )

    sample_path = config.BASE_DIR / "examples" / "sample_reviews.csv"
    col_up, col_tip = st.columns([1.9, 1], gap="large")
    with col_up:
        uploaded = st.file_uploader(
            "上传评论文件（支持 CSV / XLSX）",
            type=["csv", "xlsx"],
            label_visibility="collapsed",
        )
    with col_tip:
        st.markdown(
            '<div class="hint-card">'
            "<b>文件要求</b><br>"
            "· 必含评论文本列（如 <code>review</code> / 评论 / 评价）<br>"
            "· 可选品类列（<code>cat</code> / 品类）与情感标签列（<code>label</code>）<br>"
            "· 单次最多分析 5000 条<br>"
            "<b>隐私说明</b><br>"
            "· 文件仅在会话内存中处理，不保存到服务器"
            "</div>",
            unsafe_allow_html=True,
        )
        if sample_path.exists():
            st.download_button(
                "下载示例评论 CSV（240 条）",
                data=sample_path.read_bytes(),
                file_name="sample_reviews.csv",
                mime="text/csv",
                width="stretch",
            )

    if uploaded is None:
        st.info("请上传评论文件，或先点击右侧“下载示例评论 CSV”体验。")
        saved = st.session_state.get("diag")
        if saved:
            render_diagnosis_result(saved["result"])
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

    _section("确认字段", "已自动识别列名，如不正确可在下拉框中调整。")
    with st.container(border=True):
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
            st.dataframe(df.head(10), width="stretch", hide_index=True)

    api_key, base_url, model, key_src = _llm_config()

    with st.container(border=True):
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

        if st.button("开始诊断", type="primary", width="stretch"):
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
                    st.toast("诊断完成，结果已生成")

    saved = st.session_state.get("diag")
    if not saved:
        return
    render_diagnosis_result(saved["result"])


def render_diagnosis_result(res):
    ov = res["overview"]
    pain = res["pain_points"]
    file_name = res["meta"].get("file_name") or "在线提交"

    st.markdown(
        f'<div class="result-head"><h3>诊断结果</h3>'
        f'<span class="file-chip">文件：{html.escape(str(file_name))}　·　生成于 {res["generated_at"]}</span></div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("有效评论", f"{ov['valid']:,}")
    m2.metric("负评数", f"{ov['neg_cnt']:,}")
    m3.metric("负评率", f"{ov['neg_rate']:.1%}")
    m4.metric("snownlp 平均情感分", f"{ov['avg_score']:.3f}")

    notes = []
    if ov.get("dropped"):
        notes.append(f"上传 {ov['uploaded']} 条，清洗去空/去短/去重后有效 {ov['valid']} 条")
    if ov.get("agreement") is not None:
        notes.append(f"与上传 label 的一致率 {ov['agreement']:.1%}（snownlp 公开数据集准确率约 84%）")
    if notes:
        st.caption("　｜　".join(notes))
    if res.get("llm_error"):
        st.warning(f"LLM 建议未生成：{res['llm_error']}（整改措施已回退为内置规则模板）")

    if res.get("llm_used"):
        v = res["validation"]
        v1, v2, v3 = st.columns(3)
        v1.metric("DeepSeek 建议条数", len(pain))
        v2.metric("引用校验通过", f"{v['valid_quotes']}/{v['total_quotes']}")
        v3.metric("引用通过率", f"{v['pass_rate']:.1%}")

    if pain.empty:
        st.info("未检测到负向评论，暂无需要整改的痛点。")
    else:
        _section(
            "痛点维度排行",
            "影响分 = 负评数 × 负面强度 × 品类权重，按最高分归一化到 0-100；"
            "≥60 高优先级（7 天内）、≥30 中（30 天内）、其余低（持续观察）。",
        )
        display = pd.DataFrame({
            "排名": pain["rank"],
            "痛点维度": pain["aspect"],
            "负评数": pain["neg_cnt"],
            "占负评比": pain["neg_share"].map(lambda x: f"{x:.1%}"),
            "负面强度": pain["neg_strength"],
            "影响分": pain["score"],
            "优先级": pain["priority"],
            "整改时限": pain["deadline"],
        })
        with st.container(border=True):
            st.dataframe(
                display,
                width="stretch",
                hide_index=True,
                column_config={
                    "排名": st.column_config.NumberColumn("排名", width="small"),
                    "负评数": st.column_config.NumberColumn("负评数", width="small"),
                    "负面强度": st.column_config.NumberColumn("负面强度", format="%.2f", width="small"),
                    "影响分": st.column_config.ProgressColumn(
                        "影响分(0-100)", min_value=0, max_value=100, format="%.1f"
                    ),
                },
            )

        c_chart, c_side = st.columns([1.65, 1], gap="large")
        with c_chart:
            with st.container(border=True):
                st.markdown("**各痛点维度影响分**")
                st.bar_chart(
                    pain.sort_values("score").set_index("aspect")["score"],
                    horizontal=True,
                    height=360,
                )
        with c_side:
            with st.container(border=True):
                st.markdown("**差评高频词（TF-IDF）**")
                if res.get("top_keywords"):
                    pills = "".join(
                        f'<span class="pill">{html.escape(str(k["keyword"]))}</span>'
                        for k in res["top_keywords"][:15]
                    )
                    st.markdown(pills, unsafe_allow_html=True)
                else:
                    st.caption("暂未提取到高频词")
            if res.get("uncovered"):
                u = res["uncovered"]
                st.markdown(
                    f'<div class="hint-card" style="margin-top:12px"><b>未归类负评</b>　'
                    f'{u["cnt"]} 条（占负评 {u["share"]:.1%}）<br>'
                    f'高频词：{html.escape(str(u["keywords"] or "—"))}<br>'
                    "未命中现有痛点词典，可作为补充线索。</div>",
                    unsafe_allow_html=True,
                )

        cat_stats = res.get("cat_stats")
        if cat_stats is not None and not cat_stats.empty:
            with st.container(border=True):
                st.markdown("**各品类负评率**")
                st.bar_chart(cat_stats.set_index("品类")["负评率"], height=260)

        with st.expander("查看各维度真实差评证据与改进建议"):
            for _, r in pain.iterrows():
                priority = r.get("llm_priority") or r["priority"]
                cls = {"高": "high", "中": "mid", "低": "low"}.get(priority, "low")
                deadline = r.get("llm_deadline") or r["deadline"]
                st.markdown(
                    f'<div style="margin-top:14px"><span class="prio {cls}">{priority}优先级</span>'
                    f'&nbsp;<b>{int(r["rank"])}. {html.escape(str(r["aspect"]))}</b>'
                    f'&nbsp;<span style="color:#64748B;font-size:.85rem">时限：{html.escape(str(deadline))}'
                    f'　·　{html.escape(str(r["keywords"]))}</span></div>',
                    unsafe_allow_html=True,
                )
                if r.get("llm_problem"):
                    st.write(f"**问题**：{r['llm_problem']}")
                if r.get("llm_impact"):
                    st.write(f"**影响**：{r['llm_impact']}")
                st.write(f"**涉及品类**：{r['categories']}")
                st.write(f"**建议措施**：{r.get('llm_measure') or r['suggestion']}")
                for ev in str(r["evidence"]).split(" || "):
                    if ev.strip():
                        st.markdown(
                            f'<div class="evidence-item">{html.escape(ev.strip())}</div>',
                            unsafe_allow_html=True,
                        )
                for q in r.get("llm_quotes") or []:
                    st.markdown(
                        f'<div class="evidence-item" style="border-left-color:#34D399">'
                        f'LLM 已校验引用：「{html.escape(str(q))}」</div>',
                        unsafe_allow_html=True,
                    )

    _section("下载结果", "整改清单为 CSV（UTF-8-SIG），可直接用 Excel 打开跟踪；报告为 Markdown，可粘贴到 Word 文档。")
    now = datetime.now().strftime("%Y%m%d_%H%M")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "下载诊断报告（Markdown）",
            data=res["report_md"].encode("utf-8"),
            file_name=f"评论诊断报告_{now}.md",
            mime="text/markdown",
            width="stretch",
            type="primary",
        )
    with d2:
        st.download_button(
            "下载整改清单（CSV）",
            data=res["checklist"].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"整改清单_{now}.csv",
            mime="text/csv",
            width="stretch",
        )
    with d3:
        st.download_button(
            "下载逐条情感明细（CSV）",
            data=res["reviews_scored"].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"评论情感明细_{now}.csv",
            mime="text/csv",
            width="stretch",
        )
    with st.expander("预览诊断报告"):
        st.markdown(res["report_md"])


# ---------------------------------------------------------------------------
# 页面 2：数据概览
# ---------------------------------------------------------------------------
def page_overview():
    _page_head(
        "离线研究成果 · 总览",
        "数据概览",
        "公开数据集上的离线研究成果一屏总览；想看哪一部分，直接从左侧导航进入对应页面，或先体验在线上传评论诊断。",
    )

    total = n_cats = 0
    best_scheme, best_acc = "—", None
    if config.DATA_CLEANED.exists():
        cleaned = pd.read_csv(config.DATA_CLEANED, encoding="utf-8-sig", usecols=["cat"])
        total, n_cats = len(cleaned), int(cleaned["cat"].nunique())
    cmp_file = config.OUTPUT_DIR / "model_compare.csv"
    if cmp_file.exists():
        mc = pd.read_csv(cmp_file, encoding="utf-8-sig")
        if not mc.empty and "accuracy" in mc.columns:
            best = mc.loc[mc["accuracy"].idxmax()]
            best_scheme, best_acc = str(best.get("scheme", "")), float(best["accuracy"])
    pass_rate, valid_q, total_q = None, 0, 0
    sug_file = config.OUTPUT_DIR / "suggestions.json"
    if sug_file.exists():
        payload = json.loads(sug_file.read_text(encoding="utf-8"))
        v = payload.get("validation", {})
        pass_rate = v.get("pass_rate")
        valid_q, total_q = v.get("valid_quotes", 0), v.get("total_quotes", 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("清洗后评论量", f"{total:,}" if total else "—")
    c2.metric("覆盖品类", f"{n_cats} 个" if n_cats else "—")
    c3.metric("最佳情感模型准确率", f"{best_acc:.2%}" if best_acc is not None else "—")
    c4.metric("LLM 引用校验通过率", f"{pass_rate:.1%}" if pass_rate is not None else "—")
    if best_scheme or total_q:
        st.caption(f"最佳情感模型：{best_scheme}　｜　LLM 引用校验：{valid_q}/{total_q} 通过")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### 在线商家评论诊断")
            st.write(
                "上传自己的评论 CSV / Excel，自动完成清洗、snownlp 情感判定、痛点维度分析和 "
                "DeepSeek 证据化改进建议，并下载诊断报告与整改清单。"
            )
            st.markdown(
                '<div class="kw-preview">支持 CSV / XLSX　·　自动识别列名　·　单次最多 5000 条　·　数据仅内存处理</div>',
                unsafe_allow_html=True,
            )
            if st.button("进入上传评论诊断", type="primary", key="goto_diag"):
                _goto("diagnose")
    with right:
        with st.container(border=True):
            st.markdown("#### 离线研究流水线")
            st.write(
                "基于公开中文电商评论数据集（62,774 条）完成全链路研究，产出模型对比、主题建模、痛点决策与证据化报告。"
            )
            st.markdown(
                '<div class="kw-preview">M1 情感模型对比　·　M2 痛点决策 v2　·　M3 BERTopic vs LDA　·　M4 DeepSeek 证据化报告</div>',
                unsafe_allow_html=True,
            )
            if st.button("查看情感模型对比", key="goto_sent"):
                _goto("sentiment")

    _section("三步完成一次评论诊断")
    step_cols = st.columns(3, gap="large")
    steps = [
        ("01", "上传评论文件", "支持 CSV / XLSX 并自动识别列名，可选品类列与情感标签列；也可以先下载示例文件体验。"),
        ("02", "自动诊断", "清洗去重 → snownlp 情感判定 → 痛点维度与影响分 → DeepSeek 基于真实差评证据生成建议。"),
        ("03", "下载与整改", "下载 Markdown 诊断报告、CSV 整改清单与逐条情感明细，用于跟踪整改前后变化。"),
    ]
    for col, (num, title, desc) in zip(step_cols, steps):
        with col:
            st.markdown(
                f'<div class="step-card"><div class="step-num">{num}</div>'
                f'<div class="step-title">{title}</div><div class="step-desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# 页面 3：情感模型对比（M1）
# ---------------------------------------------------------------------------
def page_sentiment():
    _page_head(
        "离线研究成果 · M1",
        "情感模型对比",
        "在 5000 条带人工标签的评估集上比较 snownlp、TF-IDF+LR 与 text2vec+LR 三种情感方案的 5 折交叉验证表现。",
    )
    out, fig = config.OUTPUT_DIR, config.FIG_DIR

    sent_file = out / "sentiment_result.csv"
    if sent_file.exists():
        s = pd.read_csv(sent_file, encoding="utf-8-sig")
        c1, c2, c3 = st.columns(3)
        c1.metric("评估样本数", f"{len(s):,}")
        c2.metric("负评占比", f"{(s['label'] == config.NEG_LABEL).mean():.1%}")
        c3.metric("snownlp 准确率", f"{s['pred_correct'].mean():.2%}")

    cmp_file = out / "model_compare.csv"
    if cmp_file.exists():
        _section("情感模型对比实验", "公开数据集评估集、5 折交叉验证")
        with st.container(border=True):
            st.dataframe(pd.read_csv(cmp_file, encoding="utf-8-sig"), width="stretch", hide_index=True)
        if (fig / "model_compare.png").exists():
            st.image(str(fig / "model_compare.png"))
    else:
        st.info("未找到模型对比结果，请先运行 `python main.py`。")

    cat_file = out / "cat_stat.csv"
    if cat_file.exists():
        _section("各品类负评率")
        c = pd.read_csv(cat_file, encoding="utf-8-sig").sort_values("neg_rate", ascending=False)
        with st.container(border=True):
            st.bar_chart(c.set_index("cat")["neg_rate"], height=300)


# ---------------------------------------------------------------------------
# 页面 4：痛点决策分析（M2）
# ---------------------------------------------------------------------------
def page_pain():
    _page_head(
        "离线研究成果 · M2",
        "痛点决策分析",
        "将 BERTopic 主题与多维影响分结合：影响分 = 负评量 × 负面强度 × 品类权重，并用可改进性评分构建 2×2 改进决策矩阵。",
    )
    out, fig = config.OUTPUT_DIR, config.FIG_DIR

    pain_file = out / "pain_points_v2.csv"
    if not pain_file.exists():
        st.info("未找到痛点决策结果，请先运行 `python main.py`。")
        return
    p = pd.read_csv(pain_file, encoding="utf-8-sig")

    _section("高频痛点 TOP-N", "影响分越高代表负评越多、情绪越负面、波及品类越广")
    show_cols = [c for c in ["rank", "topic", "keywords", "neg_cnt", "neg_strength",
                             "cat_cov", "impact", "actionability", "quadrant"] if c in p.columns]
    display = p[show_cols].rename(columns={
        "rank": "排名", "topic": "主题", "keywords": "关键词", "neg_cnt": "负评数",
        "neg_strength": "负面强度", "cat_cov": "覆盖品类", "impact": "影响分",
        "actionability": "可改进性", "quadrant": "建议象限",
    })
    with st.container(border=True):
        st.dataframe(display, width="stretch", hide_index=True)

    col1, col2 = st.columns(2, gap="large")
    if (fig / "decision_matrix.png").exists():
        with col1:
            with st.container(border=True):
                st.image(str(fig / "decision_matrix.png"), caption="痛点改进决策矩阵")
    if (fig / "cat_topic_heatmap.png").exists():
        with col2:
            with st.container(border=True):
                st.image(str(fig / "cat_topic_heatmap.png"), caption="品类 × 痛点主题分布")

    with st.expander("查看代表性差评证据"):
        for _, r in p.iterrows():
            st.markdown(f"**主题{r['topic']}｜{r.get('keywords', '')}**")
            for ev in str(r.get("evidence", "")).split(" || "):
                if ev:
                    st.write("- " + ev)


# ---------------------------------------------------------------------------
# 页面 5：主题模型对比（M3）
# ---------------------------------------------------------------------------
def page_topic():
    _page_head(
        "离线研究成果 · M3",
        "主题模型对比",
        "对比 BERTopic 与 LDA 两种主题建模方案的主题多样性、UMass 一致性以及未归类/低置信比例，说明系统选择 BERTopic 的依据。",
    )
    out, fig = config.OUTPUT_DIR, config.FIG_DIR

    tc_file = out / "topic_compare.csv"
    if tc_file.exists():
        _section("BERTopic vs LDA 指标对比")
        with st.container(border=True):
            st.dataframe(pd.read_csv(tc_file, encoding="utf-8-sig"), width="stretch", hide_index=True)
        if (fig / "topic_compare.png").exists():
            st.image(str(fig / "topic_compare.png"))
    else:
        st.info("未找到主题模型对比结果，请先运行 `python main.py`。")

    kw_file = out / "topic_keywords.csv"
    if kw_file.exists():
        _section("BERTopic 主题关键词", "主题 -1 为未归类离群评论；其余为主题编号及对应关键词")
        with st.container(border=True):
            st.dataframe(
                pd.read_csv(kw_file, encoding="utf-8-sig").rename(columns={"topic": "主题", "keywords": "关键词"}),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# 页面 6：LLM 改进报告（M4）
# ---------------------------------------------------------------------------
def page_report():
    _page_head(
        "离线研究成果 · M4",
        "LLM 改进报告",
        "将 TOP8 痛点及真实差评证据交给 DeepSeek 生成结构化建议，再由程序校验引用是否逐字出自真实证据，未通过则剔除。",
    )
    out = config.OUTPUT_DIR
    sug_file = out / "suggestions.json"
    rep_file = out / "improvement_report.md"

    if not sug_file.exists() and not rep_file.exists():
        st.info("未找到 LLM 改进报告，请在 `.env` 或环境变量配置 `LLM_API_KEY` 后运行 `python src/advise.py`。")
        return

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
        _section("证据化改进建议报告")
        with st.container(border=True):
            st.markdown(rep_file.read_text(encoding="utf-8"))


PAGES = {
    "diagnose": page_diagnose,
    "overview": page_overview,
    "sentiment": page_sentiment,
    "pain": page_pain,
    "topic": page_topic,
    "report": page_report,
}


def main():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    page = render_sidebar()
    PAGES.get(page, page_diagnose)()


main()
