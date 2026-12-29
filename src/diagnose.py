"""轻量评论诊断模块（方案 A）：上传评论 → 清洗 → snownlp 情感 → jieba/TF-IDF 痛点 → 诊断报告与整改清单。

不依赖 torch / bertopic / sentence-transformers，可在 Streamlit Community Cloud 免费实例运行。
- 输入：DataFrame（必须含评论文本列，可选品类列、情感标签列）
- 输出：结构化诊断结果（概览、痛点排行、真实证据、可选 DeepSeek 建议、Markdown 报告、整改清单）
"""
import io
import json
import logging
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jieba
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from snownlp import SnowNLP

import config

jieba.setLogLevel(logging.WARNING)

MAX_ROWS = 5000
SCORE_THRESHOLD = 0.5

# 列名自动识别（忽略大小写与首尾空格）
REVIEW_ALIASES = ["review", "评论", "评论内容", "评价", "评价内容", "内容", "评论正文", "content", "text", "comment"]
CAT_ALIASES = ["cat", "品类", "类别", "分类", "商品", "商品名称", "商品类目", "category", "product"]
LABEL_ALIASES = ["label", "标签", "情感标签", "情感", "sentiment"]

# 中文停用词（精简版，可按需扩充）
STOPWORDS = set(
    "的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 这个 那个 但是 因为 所以 如果 已经 "
    "可以 还是 也 很 太 在 有 我 你 他 它 不 啊 吧 呢 吗 呀 这 那 个 上 下 里 中 到 对 把 被 "
    "给 让 从 向 于 之 其 为 以 等 什么 怎么 这样 那样 一下 一直 非常 比较 感觉 觉得 就是 "
    "东西 商品 产品 购买 买了 收到 时候 以后 之后 不会 不能 不是 只是 有点 一点 真的 "
    "而且 不错 起来 还有 知道 现在 出来 只能 一样 其他 开始 然后 于是 其实 虽然 不过 可能 "
    "应该 需要 希望 发现 看到 一次 两次 方面 地方 好像 似乎 问题 麻烦 事情 情况 结果 原因 "
    "内容 评价 卖家 商家 买家 客户 直接 只有 如此 总体 整体 实在 很多 好多 许多 这些 那些 "
    "这种 那种".split()
)

# 电商评论痛点维度词典：关键词命中 + 规则模板整改建议（LLM 不可用时的兜底）
ASPECTS = [
    {
        "name": "质量做工",
        "keywords": ["质量", "做工", "材质", "面料", "料子", "粗糙", "劣质", "廉价", "假货", "山寨",
                     "开线", "线头", "掉色", "褪色", "起球", "变形", "缩水", "破损", "坏了", "断了",
                     "裂了", "裂纹", "开裂", "碎裂", "碎了", "漏水", "漏液", "漏气", "不结实", "偷工减料",
                     "瑕疵", "次品", "残次", "正版", "盗版", "翻新", "二手", "划痕", "磕碰", "生锈",
                     "掉漆", "脱胶", "不牢", "太次", "很次", "隔音", "噪音", "太吵"],
        "suggestion": "加强来料检验与出货抽检，建立次品批次追溯；详情页明确材质、工艺与执行标准，降低“低价低质”感知。",
    },
    {
        "name": "描述不符",
        "keywords": ["不符", "描述", "色差", "实物", "货不对板", "虚假", "夸大", "误导", "差别",
                     "不一样", "尺码", "偏小", "偏大", "与图", "和图片", "参数", "虚标", "有出入",
                     "差太多", "尺寸", "大小不", "不合适", "图文", "货不对版"],
        "suggestion": "核对详情页文案、主图与实物一致性，补充实拍图与尺码/参数表，删除夸大宣传用语。",
    },
    {
        "name": "物流配送",
        "keywords": ["物流", "快递", "发货", "配送", "送货", "迟迟", "延迟", "没收到", "不发货",
                     "运单", "签收", "太慢", "很慢", "好慢", "慢死", "慢吞吞", "等了", "好久", "不派送",
                     "还没到", "没送到", "未收到", "未到货", "没到货"],
        "suggestion": "优化发货时效与物流合作方，设置超时预警并主动同步物流单号；对延迟订单及时补偿说明。",
    },
    {
        "name": "客服售后",
        "keywords": ["客服", "售后", "态度", "不理", "敷衍", "推诿", "退货", "退款", "换货",
                     "保修", "维修", "不处理", "踢皮球", "联系不上", "不回", "不回复", "不给退",
                     "拒绝", "拖延", "态度差", "态度恶劣", "没人管"],
        "suggestion": "统一客服话术与响应时限（如 2 小时内首响），建立退换货快速通道与工单跟踪，明确售后责任边界。",
    },
    {
        "name": "价格促销",
        "keywords": ["价格", "太贵", "贵了", "好贵", "贵死", "涨价", "降价", "差价", "性价比", "优惠",
                     "不值", "坑钱", "坑人", "骗人", "乱收费", "价保", "不划算", "抢钱"],
        "suggestion": "复核定价与促销规则，做好价保说明；在详情页突出核心卖点与性价比依据，减少“不值”感知。",
    },
    {
        "name": "包装赠品",
        "keywords": ["包装", "礼盒", "压扁", "压坏", "挤压", "变形", "赠品", "少发", "漏发", "缺件",
                     "配件", "发票", "无赠品", "没赠品", "少件"],
        "suggestion": "升级易损品包装（加厚/缓冲/防漏），发货前按清单核对赠品与配件，减少漏发缺件。",
    },
    {
        "name": "气味异物",
        "keywords": ["味道", "异味", "刺鼻", "恶臭", "臭", "难闻", "怪味", "腥", "香精", "异物",
                     "头发", "脏", "卫生", "恶心", "霉", "灰尘", "有虫"],
        "suggestion": "加强生产与仓储环节卫生管理，增加异味/异物抽检频次，明确问题批次召回与退换责任。",
    },
    {
        "name": "使用效果",
        "keywords": ["效果", "没用", "无效", "不管用", "不好用", "难用", "过敏", "刺激", "不适",
                     "副作用", "鸡肋", "白买", "浪费", "不好吃", "难吃", "没效果", "没作用", "不舒服",
                     "刺痛", "红肿", "长痘", "头屑", "头皮屑", "掉发"],
        "suggestion": "完善使用说明与适用人群提示，做好效果预期管理；收集用户反馈迭代配方或产品设计。",
    },
    {
        "name": "耐用性",
        "keywords": ["用不了", "没几天", "不耐用", "不经用", "容易坏", "故障", "失灵", "卡顿",
                     "死机", "黑屏", "掉电", "耗电", "电池不耐", "寿命", "断触", "闪退", "很卡",
                     "太卡", "有点卡", "发热", "发烫", "重启", "充不进", "充不上", "续航", "老化"],
        "suggestion": "加强耐久性测试与关键部件质检，优化易损件供应商，明确质保条款与故障换新流程。",
    },
    {
        "name": "新鲜度保质期",
        "keywords": ["新鲜", "不新鲜", "坏果", "烂", "腐烂", "变质", "过期", "保质期", "临期",
                     "发霉", "干瘪", "口感", "不甜", "发软", "缺斤少两", "坏的", "烂掉"],
        "suggestion": "优化冷链与周转效率，按批次先进先出并设置临期预警，改进分拣与保鲜包装。",
    },
]

UNCOVERED_ASPECT = {
    "name": "其他综合体验",
    "suggestion": "梳理未归类负评的具体场景，将高频问题补充为新的痛点维度并纳入整改清单跟踪。",
}

TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z]")
VALID_TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")

LABEL_POS = {"1", "正", "正向", "正面", "好评", "pos", "positive", "正评"}
LABEL_NEG = {"0", "负", "负向", "负面", "差评", "neg", "negative", "负评"}


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def clean_text(text):
    text = "" if text is None else str(text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[\u200b\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    tokens = []
    for w in jieba.lcut(str(text)):
        w = w.strip()
        if len(w) < 2 or w in STOPWORDS:
            continue
        if not VALID_TOKEN_RE.fullmatch(w):
            continue
        tokens.append(w)
    return tokens


def score_text(text):
    try:
        return float(SnowNLP(str(text)[:300]).sentiments)
    except Exception:
        return 0.5


def read_uploaded_file(data: bytes, filename: str) -> pd.DataFrame:
    """解析上传的 CSV / Excel 文件（CSV 自动尝试 UTF-8、UTF-8-SIG、GB18030）。"""
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xls")):
        try:
            import openpyxl  # noqa: F401
        except ImportError as e:
            raise ValueError("读取 Excel 需要 openpyxl，请安装 openpyxl 或另存为 CSV 后上传。") from e
        return pd.read_excel(io.BytesIO(data))
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc)
        except (UnicodeDecodeError, pd.errors.ParserError) as e:
            last_err = e
        except pd.errors.EmptyDataError as e:
            raise ValueError("上传的文件为空。") from e
    raise ValueError(f"无法解析 CSV 文件（已尝试 UTF-8 / GB18030）：{last_err}")


def detect_columns(df: pd.DataFrame) -> dict:
    """自动识别评论列、品类列、标签列；无法识别时返回 None。"""
    cols = [str(c) for c in df.columns]
    lower_map = {c.strip().lower(): c for c in cols}

    def pick(aliases):
        for a in aliases:
            if a in cols:
                return a
            if a.lower() in lower_map:
                return lower_map[a.lower()]
        return None

    review = pick(REVIEW_ALIASES)
    if review is None:
        for c in cols:
            if df[c].dtype == object:
                review = c
                break
    return {"review": review, "cat": pick(CAT_ALIASES), "label": pick(LABEL_ALIASES)}


def _parse_label(v):
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    if s in LABEL_POS:
        return 1
    if s in LABEL_NEG:
        return 0
    try:
        f = float(s)
        if f in (0.0, 1.0):
            return int(f)
    except ValueError:
        pass
    return None


# ---------------------------------------------------------------------------
# 痛点提取
# ---------------------------------------------------------------------------
def _top_tfidf_keywords(token_lists, top_n=15):
    """TF-IDF 提取高频 1-2 元词组，输入为已分词的 token 列表。"""
    docs = [" ".join(t) for t in token_lists if t]
    if not docs:
        return []
    try:
        vec = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\S+",
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2 if len(docs) >= 10 else 1,
            max_features=3000,
        )
        matrix = vec.fit_transform(docs)
        scores = np.asarray(matrix.mean(axis=0)).ravel()
        names = vec.get_feature_names_out()
        order = np.argsort(-scores)[:top_n]
        return [{"keyword": str(names[i]), "score": round(float(scores[i]), 4)} for i in order]
    except ValueError:
        return []


def _frequent_words(texts, top_n=6):
    counter = Counter()
    for text in texts:
        counter.update(set(tokenize(text)))
    return [w for w, _ in counter.most_common(top_n)]


def _pick_evidence(rows, k=3):
    """按关键词命中数、负面程度、长度适中优先挑选真实差评证据。"""
    if not rows:
        return []

    def sort_key(r):
        n = len(r["review"])
        in_range = 10 <= n <= 120
        return (-r["hits"], r["score"], 0 if in_range else 1, -min(n, 160))

    picked = []
    for r in sorted(rows, key=sort_key):
        t = " ".join(str(r["review"]).split())
        if len(t) > 120:
            t = t[:118] + "…"
        if t and t not in picked:
            picked.append(t)
        if len(picked) >= k:
            break
    return picked


def _summarize_aspect(name, sub, hits_map, total_neg, cat_col, n_cats, fallback_suggestion):
    neg_cnt = len(sub)
    strength = float(1.0 - sub["pred_score"].mean()) if neg_cnt else 0.0
    if cat_col and sub[cat_col].notna().any():
        vc = sub[cat_col].astype(str).value_counts()
        cat_cov = int(len(vc))
        cat_weight = 0.5 + 0.5 * cat_cov / max(n_cats, 1)
        categories = "、".join(f"{k}({int(v)})" for k, v in vc.head(3).items())
    else:
        cat_cov = 0
        cat_weight = 1.0
        categories = "—"
    impact = float(neg_cnt * strength * cat_weight)
    evidence_rows = [
        {"review": r["review"], "score": r["pred_score"], "hits": hits_map.get(i, 1)}
        for i, r in sub.iterrows()
    ]
    return {
        "aspect": name,
        "neg_cnt": int(neg_cnt),
        "neg_share": round(neg_cnt / total_neg, 4) if total_neg else 0.0,
        "neg_strength": round(strength, 4),
        "cat_cov": cat_cov,
        "cat_weight": round(cat_weight, 3),
        "impact": impact,
        "keywords": "、".join(_frequent_words(sub["review"].tolist())),
        "categories": categories,
        "evidence": " || ".join(_pick_evidence(evidence_rows)),
        "suggestion": fallback_suggestion,
    }


def extract_pain_points(neg_df, cat_col=None, total_cats=1):
    """对负评做关键词维度匹配 + 影响分排序。

    返回 (痛点 DataFrame, 未归类负评信息 dict 或 None)。
    未归类负评不参与可执行痛点排序，避免“其他综合体验”因数量大掩盖具体问题；
    仅当所有负评都未命中词典时，才把“其他综合体验”作为唯一痛点输出。
    """
    empty_cols = [
        "rank", "aspect", "neg_cnt", "neg_share", "neg_strength", "cat_cov", "cat_weight",
        "impact", "score", "priority", "deadline", "keywords", "categories", "evidence", "suggestion",
    ]
    total_neg = len(neg_df)
    if total_neg == 0:
        return pd.DataFrame(columns=empty_cols), None

    records = list(neg_df[["review", "pred_score"]].itertuples(index=False, name=None))
    matched_any = np.zeros(total_neg, dtype=bool)
    rows = []

    for spec in ASPECTS:
        kw = spec["keywords"]
        hits_map = {}
        sub_idx = []
        for pos, (text, score) in enumerate(records):
            h = sum(text.count(w) for w in kw if w in text)
            if h > 0:
                matched_any[pos] = True
                sub_idx.append(neg_df.index[pos])
                hits_map[neg_df.index[pos]] = h
        if not sub_idx:
            continue
        sub = neg_df.loc[sub_idx]
        rows.append(_summarize_aspect(
            spec["name"], sub, hits_map, total_neg, cat_col, total_cats, spec["suggestion"]
        ))

    uncovered_pos = [i for i in range(total_neg) if not matched_any[i]]
    uncovered_info = None

    if not rows and uncovered_pos:
        # 全部未命中：把“其他综合体验”作为唯一维度输出
        sub = neg_df.iloc[uncovered_pos]
        hits_map = {idx: 1 for idx in sub.index}
        row = _summarize_aspect(
            UNCOVERED_ASPECT["name"], sub, hits_map, total_neg, cat_col, total_cats,
            UNCOVERED_ASPECT["suggestion"],
        )
        kw_list = [k["keyword"] for k in _top_tfidf_keywords([tokenize(t) for t in sub["review"]], top_n=6)]
        if kw_list:
            row["keywords"] = "、".join(kw_list)
        rows.append(row)
    elif uncovered_pos:
        sub = neg_df.iloc[uncovered_pos]
        kw_list = [k["keyword"] for k in _top_tfidf_keywords([tokenize(t) for t in sub["review"]], top_n=8)]
        top_ev = sub.sort_values("pred_score").head(2)["review"].tolist()
        uncovered_info = {
            "cnt": int(len(uncovered_pos)),
            "share": round(len(uncovered_pos) / total_neg, 4),
            "keywords": "、".join(kw_list),
            "evidence": [" ".join(str(t).split())[:120] for t in top_ev],
        }

    if not rows:
        return pd.DataFrame(columns=empty_cols), uncovered_info

    pain = pd.DataFrame(rows).sort_values(["impact", "neg_cnt"], ascending=False).reset_index(drop=True)
    max_impact = float(pain["impact"].max()) if len(pain) else 0.0
    pain["score"] = (pain["impact"] / max_impact * 100).round(1) if max_impact > 0 else 0.0
    pain["priority"] = pain["score"].map(lambda x: "高" if x >= 60 else ("中" if x >= 30 else "低"))
    pain["deadline"] = pain["priority"].map({"高": "7天内", "中": "30天内", "低": "持续观察"})
    pain.insert(0, "rank", range(1, len(pain) + 1))
    pain["impact"] = pain["impact"].round(2)
    return pain[empty_cols], uncovered_info


# ---------------------------------------------------------------------------
# LLM 改进建议（DeepSeek，可选）
# ---------------------------------------------------------------------------
def _norm_quote(s):
    return re.sub(r"\s+", "", str(s))


def _build_llm_prompt(pain):
    lines = []
    for _, r in pain.iterrows():
        ev = [e.strip() for e in str(r["evidence"]).split(" || ") if e.strip()]
        ev_lines = "\n".join(f"  证据{i + 1}: {e}" for i, e in enumerate(ev))
        lines.append(
            f"- 编号{int(r['rank'])}｜痛点维度: {r['aspect']}｜负评数: {int(r['neg_cnt'])}"
            f"｜占负评比: {r['neg_share']:.1%}｜负面强度: {r['neg_strength']}｜影响分(0-100): {r['score']}"
            f"｜优先级: {r['priority']}｜高频词: {r['keywords']}｜涉及品类: {r['categories']}\n{ev_lines}"
        )
    n = len(pain)
    return (
        "你是电商产品与运营顾问。下面是从上传的真实中文电商评论中诊断出的痛点维度及真实差评证据。\n"
        "请为每个痛点输出可执行的改进建议，只能基于给定内容，禁止编造数据、评论或文献。\n"
        "输出 JSON，格式：\n"
        '{"suggestions": [{"编号": 编号, "痛点维度": "", "问题": "", "影响": "", "建议措施": "", '
        '"优先级": "高/中/低", "整改时限": "立即/7天内/30天内", "evidence_quotes": [""]}]}\n'
        "要求：\n"
        f"1. 每个编号输出 1 条，共 {n} 条，“编号”与上面一一对应；\n"
        "2. evidence_quotes 必须逐字摘自该编号给出的“证据”原文，取 10~40 字原文片段（禁止改写、概括或杜撰），每条 1~2 句；\n"
        "3. 建议措施要具体可执行，用中文简洁表述。\n\n" + "\n".join(lines)
    )


def generate_llm_suggestions(pain, api_key, base_url=None, model=None, timeout=45):
    """调用 DeepSeek 生成建议并校验引用真实性；返回 (按编号映射的建议 dict, validation, error)。"""
    if pain is None or pain.empty:
        return {}, {"total_quotes": 0, "valid_quotes": 0, "pass_rate": 0.0}, "无痛点数据，跳过 LLM 建议"
    if not api_key:
        return {}, {"total_quotes": 0, "valid_quotes": 0, "pass_rate": 0.0}, "未配置 LLM_API_KEY"
    try:
        from openai import OpenAI
    except Exception as e:  # pragma: no cover
        return {}, {"total_quotes": 0, "valid_quotes": 0, "pass_rate": 0.0}, f"openai 未安装：{e}"

    model = model or config.LLM_MODEL
    base_url = base_url or config.LLM_BASE_URL
    try:
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=1)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": _build_llm_prompt(pain)}],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        result = json.loads(resp.choices[0].message.content)
    except Exception as e:
        return {}, {"total_quotes": 0, "valid_quotes": 0, "pass_rate": 0.0}, f"LLM 调用失败：{type(e).__name__}: {e}"

    raw_sugs = {}
    for s in result.get("suggestions", []) if isinstance(result, dict) else []:
        key = str(s.get("编号", s.get("rank", s.get("topic", "")))).strip()
        if key.lstrip("-").isdigit():
            raw_sugs[int(key)] = s

    merged = {}
    total = valid = 0
    for _, r in pain.iterrows():
        rank = int(r["rank"])
        s = raw_sugs.get(rank, {})
        pool = _norm_quote(str(r["evidence"]).replace(" || ", " "))
        quotes = s.get("evidence_quotes") or []
        if isinstance(quotes, str):
            quotes = [quotes]
        kept, bad = [], []
        for q in quotes:
            total += 1
            qn = _norm_quote(q)
            if len(qn) >= 6 and qn in pool:
                valid += 1
                kept.append(str(q).strip())
            else:
                bad.append(str(q).strip())
        merged[rank] = {
            "problem": str(s.get("问题", "") or "").strip(),
            "impact": str(s.get("影响", "") or "").strip(),
            "measure": str(s.get("建议措施", "") or "").strip(),
            "priority": str(s.get("优先级", "") or "").strip(),
            "deadline": str(s.get("整改时限", "") or "").strip(),
            "quotes": kept,
            "invalid_quotes": bad,
        }
    validation = {
        "total_quotes": total,
        "valid_quotes": valid,
        "pass_rate": round(valid / total, 4) if total else 0.0,
    }
    return merged, validation, None


def _merge_llm(pain, merged):
    pain = pain.copy()
    cols = {k: [] for k in (
        "llm_problem", "llm_impact", "llm_measure", "llm_priority", "llm_deadline",
        "llm_quotes", "llm_invalid_quotes",
    )}
    for _, r in pain.iterrows():
        s = merged.get(int(r["rank"]), {})
        cols["llm_problem"].append(s.get("problem", ""))
        cols["llm_impact"].append(s.get("impact", ""))
        cols["llm_measure"].append(s.get("measure", ""))
        cols["llm_priority"].append(s.get("priority", "") if s.get("priority") in ("高", "中", "低") else "")
        cols["llm_deadline"].append(s.get("deadline", ""))
        cols["llm_quotes"].append(s.get("quotes", []))
        cols["llm_invalid_quotes"].append(s.get("invalid_quotes", []))
    for k, v in cols.items():
        pain[k] = v
    return pain


# ---------------------------------------------------------------------------
# 报告与整改清单
# ---------------------------------------------------------------------------
def build_checklist(result) -> pd.DataFrame:
    pain = result["pain_points"]
    rows = []
    for _, r in pain.iterrows():
        priority = r.get("llm_priority") or r["priority"]
        deadline = r.get("llm_deadline") or r["deadline"]
        measure = r.get("llm_measure") or r["suggestion"]
        problem = r.get("llm_problem") or f"{r['aspect']}相关负评 {int(r['neg_cnt'])} 条，占全部负评 {r['neg_share']:.1%}"
        evidence = str(r["evidence"]).split(" || ")[0] if r["evidence"] else ""
        rows.append({
            "序号": int(r["rank"]),
            "优先级": priority,
            "整改时限": deadline,
            "痛点维度": r["aspect"],
            "涉及品类": r["categories"],
            "负评数": int(r["neg_cnt"]),
            "影响分(0-100)": float(r["score"]),
            "高频词": r["keywords"],
            "问题描述": problem,
            "整改措施": measure,
            "典型证据": evidence[:80],
            "完成状态": "待整改",
            "验证方式": "整改后回传新一批评论复测，对比该维度负评数与负面强度",
        })
    return pd.DataFrame(rows)


def _md_cell(s):
    return str(s).replace("|", "／").replace("\n", " ").strip()


def build_report_md(result) -> str:
    ov = result["overview"]
    pain = result["pain_points"]
    meta = result.get("meta", {})
    llm_error = result.get("llm_error")
    llm_used = bool(result.get("llm_used"))
    validation = result.get("validation", {})

    lines = [
        "# 电商评论诊断与整改建议报告",
        "",
        f"> 生成时间：{result['generated_at']}｜分析文件：{meta.get('file_name') or '在线提交'}｜"
        f"情感模型：snownlp｜痛点方法：关键词维度 + jieba/TF-IDF"
        + (f"｜LLM：{meta.get('llm_model')}" if llm_used else ""),
        "",
        "## 一、数据概览",
        "",
        f"- 上传评论：{ov['uploaded']} 条，清洗后有效：{ov['valid']} 条"
        + (f"（剔除空值/过短/重复后减少 {ov['dropped']} 条）" if ov["dropped"] else ""),
        f"- 负向评论：**{ov['neg_cnt']} 条**，负评率：**{ov['neg_rate']:.1%}**；"
        f"正向评论：{ov['pos_cnt']} 条；snownlp 平均情感分：{ov['avg_score']:.3f}",
    ]
    if ov.get("agreement") is not None:
        lines.append(f"- 与上传的 label 标签一致率：**{ov['agreement']:.1%}**（snownlp 在公开数据集上的准确率约 84%）")
    if ov.get("n_cats"):
        lines.append(f"- 涉及品类：{ov['n_cats']} 个")
    uncovered = result.get("uncovered")
    if uncovered:
        lines.append(
            f"- 未归类负评：{uncovered['cnt']} 条（占负评 {uncovered['share']:.1%}），"
            f"高频词：{uncovered['keywords'] or '—'}；这部分未命中现有痛点词典，可作为补充线索或用于扩充词典。"
        )
    if meta.get("truncated"):
        lines.append(f"- 注意：单次最多分析 {result['max_rows']} 条，已按前 {result['max_rows']} 条计算。")
    lines.append("")

    if pain.empty:
        lines += [
            "## 二、诊断结论",
            "",
            "未检测到负向评论，暂无需要整改的痛点。可上传包含更多差评的评论文件后重试。",
            "",
        ]
        return "\n".join(lines)

    lines += [
        "## 二、痛点维度排行（影响分 = 负评数 × 负面强度 × 品类权重，归一化到 0-100）",
        "",
        "| 排名 | 痛点维度 | 负评数 | 占负评比 | 负面强度 | 影响分 | 优先级 | 高频词 |",
        "|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for _, r in pain.iterrows():
        lines.append(
            f"| {int(r['rank'])} | {_md_cell(r['aspect'])} | {int(r['neg_cnt'])} | {r['neg_share']:.1%} | "
            f"{r['neg_strength']} | {r['score']} | {r['priority']} | {_md_cell(r['keywords'])} |"
        )
    lines.append("")

    if llm_used:
        lines += [
            "## 三、LLM 引用校验",
            "",
            f"- 引用总数：{validation.get('total_quotes', 0)}，通过校验（原文可溯源）：{validation.get('valid_quotes', 0)}，"
            f"通过率：**{validation.get('pass_rate', 0):.1%}**",
            "- 校验规则：LLM 摘录的 `evidence_quotes` 必须是对应维度真实差评证据的原文连续子串，否则视为无效并剔除。",
            "",
        ]
        sec = "四"
    else:
        if llm_error:
            lines += [f"> 说明：{llm_error}；以下整改措施为内置规则模板。", ""]
        sec = "三"

    lines += [f"## {sec}、分维度详情与改进建议", ""]
    for _, r in pain.iterrows():
        lines.append(f"### {int(r['rank'])}. {r['aspect']}（优先级：{r.get('llm_priority') or r['priority']}"
                     f"｜整改时限：{r.get('llm_deadline') or r['deadline']}）")
        lines.append("")
        lines.append(
            f"- **负评数**：{int(r['neg_cnt'])}（占负评 {r['neg_share']:.1%}）｜**负面强度**：{r['neg_strength']}"
            f"｜**影响分**：{r['score']}｜**涉及品类**：{r['categories']}"
        )
        lines.append(f"- **高频词**：{r['keywords']}")
        if r.get("llm_problem"):
            lines.append(f"- **问题**：{r['llm_problem']}")
        if r.get("llm_impact"):
            lines.append(f"- **影响**：{r['llm_impact']}")
        lines.append(f"- **建议措施**：{r.get('llm_measure') or r['suggestion']}")
        ev = [e.strip() for e in str(r["evidence"]).split(" || ") if e.strip()]
        if ev:
            lines.append("- **真实差评证据**：")
            for e in ev:
                lines.append(f"  > {e}")
        if r.get("llm_quotes"):
            lines.append("- **LLM 已校验引用**：")
            for q in r["llm_quotes"]:
                lines.append(f"  > 「{q}」")
        if r.get("llm_invalid_quotes"):
            lines.append(f"- **已剔除未通过校验的引用**：{len(r['llm_invalid_quotes'])} 条")
        lines.append("")

    checklist = result.get("checklist")
    if checklist is not None and not checklist.empty:
        lines += [
            "## 五、整改清单（可直接转 Excel 跟踪）",
            "",
            "| 序号 | 优先级 | 整改时限 | 痛点维度 | 整改措施 | 完成状态 |",
            "|---:|---|---|---|---|---|",
        ]
        for _, r in checklist.iterrows():
            lines.append(
                f"| {int(r['序号'])} | {_md_cell(r['优先级'])} | {_md_cell(r['整改时限'])} | "
                f"{_md_cell(r['痛点维度'])} | {_md_cell(r['整改措施'])} | {r['完成状态']} |"
            )
        lines.append("")

    lines += [
        "## 六、方法与局限",
        "",
        "- 情感判定：snownlp（公开数据集准确率约 84%），对反讽、中性评价可能误判，建议结合人工复核。",
        "- 痛点识别：基于关键词词典匹配的规则方法，再以 jieba 分词与 TF-IDF 提取高频词；词典未覆盖的问题会归入“其他综合体验”或未被识别。",
        "- 影响分：负评数 × 负面强度（1 − 平均情感分）× 品类权重（0.5 + 0.5 × 覆盖品类数/总品类数），再按最高分归一化到 0-100。",
        "- 整改措施：配置 DeepSeek 时由 LLM 基于统计与真实证据生成并校验引用；未配置时为内置规则模板，仅供参考。",
        "- 隐私：上传文件仅在本次会话内存中处理，不写入服务器磁盘，刷新或关闭会话后不保留。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def diagnose_reviews(df, review_col=None, cat_col=None, label_col=None,
                     use_llm=False, api_key="", base_url=None, model=None,
                     max_rows=MAX_ROWS, file_name=None):
    """对上传评论执行轻量诊断，返回结构化结果 dict（含报告 Markdown 与整改清单 DataFrame）。

    - review_col/cat_col/label_col 为 None 时自动识别；显式传 "" 表示不使用该列。
    - 数据全程在内存中处理，不落盘。
    """
    df = df.copy()
    detected = detect_columns(df)
    if review_col is None:
        review_col = detected["review"]
    if not review_col or review_col not in df.columns:
        raise ValueError("未找到评论文本列，请在上传页手动选择“评论列”。")
    if cat_col is None:
        cat_col = detected["cat"]
    if cat_col == "":
        cat_col = None
    if label_col is None:
        label_col = detected["label"]
    if label_col == "":
        label_col = None
    for c in (cat_col, label_col):
        if c and c not in df.columns:
            raise ValueError(f"列不存在：{c}")

    uploaded = len(df)
    work = pd.DataFrame({"review": df[review_col].map(clean_text)})
    if cat_col:
        work["cat"] = df[cat_col].astype(str).str.strip().replace({"nan": ""})
        work["cat"] = work["cat"].where(work["cat"] != "", None)
    if label_col:
        work["label"] = df[label_col].map(_parse_label)
    work = work[work["review"].str.len() >= 2].copy()
    work = work.drop_duplicates(subset=["review"]).reset_index(drop=True)

    truncated = False
    if max_rows and len(work) > max_rows:
        work = work.head(max_rows).reset_index(drop=True)
        truncated = True
    if work.empty:
        raise ValueError("未找到有效的评论文本（清洗后为空或全部重复）。")

    work["pred_score"] = work["review"].map(score_text)
    work["pred_label"] = (work["pred_score"] >= SCORE_THRESHOLD).astype(int)
    neg = work[work["pred_label"] == config.NEG_LABEL].copy()
    pos_cnt = int((work["pred_label"] == config.POS_LABEL).sum())

    has_cat = bool(cat_col) and work["cat"].notna().any()
    n_cats = int(work["cat"].nunique()) if has_cat else 0
    if has_cat:
        cat_stats = (
            work.groupby("cat")
            .agg(total=("pred_label", "count"), neg=("pred_label", lambda s: int((s == config.NEG_LABEL).sum())))
            .reset_index()
            .rename(columns={"cat": "品类"})
        )
        cat_stats["负评率"] = (cat_stats["neg"] / cat_stats["total"]).round(4)
        cat_stats = cat_stats.sort_values(["负评率", "neg"], ascending=False).reset_index(drop=True)
    else:
        cat_stats = pd.DataFrame(columns=["品类", "total", "neg", "负评率"])

    agreement = None
    if label_col and "label" in work.columns and work["label"].notna().any():
        valid_label = work[work["label"].notna()]
        if len(valid_label):
            agreement = float((valid_label["label"].astype(int) == valid_label["pred_label"]).mean())

    pain, uncovered = extract_pain_points(neg, cat_col="cat" if has_cat else None, total_cats=max(n_cats, 1))

    # 全局差评高频词（TF-IDF 1-2 gram）
    top_keywords = _top_tfidf_keywords([tokenize(t) for t in neg["review"]], top_n=15) if len(neg) else []

    llm_error = None
    llm_used = False
    validation = {"total_quotes": 0, "valid_quotes": 0, "pass_rate": 0.0}
    used_model = ""
    if use_llm and not pain.empty:
        merged, validation, llm_error = generate_llm_suggestions(pain, api_key, base_url, model)
        if merged and llm_error is None:
            pain = _merge_llm(pain, merged)
            llm_used = True
            used_model = model or config.LLM_MODEL
        elif llm_error:
            # 调用失败时补齐空 LLM 列，保持下游字段稳定
            pain = _merge_llm(pain, {})

    overview = {
        "uploaded": int(uploaded),
        "valid": int(len(work)),
        "dropped": int(uploaded - len(work)),
        "neg_cnt": int(len(neg)),
        "pos_cnt": pos_cnt,
        "neg_rate": round(len(neg) / len(work), 4),
        "avg_score": round(float(work["pred_score"].mean()), 4),
        "n_cats": n_cats,
        "agreement": round(agreement, 4) if agreement is not None else None,
    }
    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "max_rows": max_rows,
        "meta": {"file_name": file_name, "llm_model": used_model},
        "overview": overview,
        "cat_stats": cat_stats,
        "pain_points": pain,
        "uncovered": uncovered,
        "top_keywords": top_keywords,
        "llm_used": llm_used,
        "llm_error": llm_error,
        "validation": validation,
        "reviews_scored": work[["review"] + (["cat"] if has_cat else []) + ["pred_score", "pred_label"]],
    }
    result["checklist"] = build_checklist(result)
    result["report_md"] = build_report_md(result)
    return result


if __name__ == "__main__":
    # 命令行自测：python src/diagnose.py [评论CSV路径]
    path = sys.argv[1] if len(sys.argv) > 1 else str(config.BASE_DIR / "examples" / "sample_reviews.csv")
    demo_df = read_uploaded_file(Path(path).read_bytes(), Path(path).name)
    res = diagnose_reviews(demo_df, file_name=Path(path).name, use_llm=False)
    print(json.dumps(res["overview"], ensure_ascii=False, indent=2))
    print(res["pain_points"][["rank", "aspect", "neg_cnt", "neg_share", "neg_strength", "score", "priority", "keywords"]].to_string(index=False))
    print("\n未归类负评:", res.get("uncovered"))
    print("差评高频词:", "、".join(k["keyword"] for k in res["top_keywords"]))
