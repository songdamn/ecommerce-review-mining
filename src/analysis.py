"""F4 痛点决策分析 v2：多维影响分 + 可改进性 + 2×2 决策矩阵 + 真实差评证据。

影响分 = 负评量(neg_cnt) × 负面强度(neg_strength) × 品类权重(cat_weight)
  - 负面强度 = 1 - 主题内负评的 snownlp 平均情感分（越高负面越强）
  - 品类权重 = 0.5 + 0.5 × 覆盖品类数/10（波及品类越广影响越大）
可改进性(1~5)：人工评分（基于主题关键词判断商家能否快速改善），
可在 ACTIONABILITY 字典中按需调整。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 人工可改进性评分（1~5，5=商家通过品控/描述/服务即可快速改善）
ACTIONABILITY = {
    0: 4,   # 酒店 房间 服务 设施
    1: 5,   # 水果 新鲜 坏果
    2: 4,   # 手机 系统 电池
    3: 4,   # 洗发水 头皮屑
    4: 2,   # 蒙牛 抵制（品牌层面，单商家难改）
    5: 4,   # 屏幕 分辨率 颜色 尺码（描述不符/品控）
    6: 4,   # 衣服 面料 质量
    7: 3,   # 衣服 掉色 情绪化
    8: 2,   # 笼统评价
    9: 5,   # 赠品 吹风机 未兑现
    10: 3,  # 价格 性价比
    11: 4,  # 发票 物流
    12: 3,  # 酒店外宾服务
    13: 4,  # 掉色严重
}
DEFAULT_ACTIONABILITY = 3
TOTAL_CATS = 10


def _topic_strength(df):
    """负面强度 = 1 - 主题内负评 snownlp 平均情感分（结果缓存到 output/topic_strength.csv）。"""
    cache = config.OUTPUT_DIR / "topic_strength.csv"
    if cache.exists():
        t = pd.read_csv(cache, encoding="utf-8-sig")
        return dict(zip(t["topic"].astype(int), t["strength"]))

    from snownlp import SnowNLP

    def score(text):
        try:
            return SnowNLP(str(text)).sentiments
        except Exception:
            return 0.5

    rows = []
    for tid, g in df[df["topic"] != -1].groupby("topic"):
        s = g.sample(n=min(400, len(g)), random_state=config.RANDOM_STATE)["review"]
        mean_s = float(np.mean([score(x) for x in s]))
        rows.append({"topic": int(tid), "mean_score": mean_s, "strength": 1 - mean_s})
    out = pd.DataFrame(rows)
    out.to_csv(cache, index=False, encoding="utf-8-sig")
    return dict(zip(out["topic"], out["strength"]))


def _pick_evidence(g, keywords, k=3):
    """按主题关键词命中数挑选最具代表性的真实差评（同分取较长文本）。"""
    kws = [w.strip() for w in str(keywords).split(",") if w.strip()]
    texts = g["review"].astype(str).map(lambda x: " ".join(x.split()))
    texts = texts[(texts.str.len() >= 15) & (texts.str.len() <= 150)].drop_duplicates()
    if texts.empty:
        texts = g["review"].astype(str).map(lambda x: " ".join(x.split())).drop_duplicates()

    scored = pd.DataFrame({"review": texts.values})
    scored["hits"] = [sum(1 for w in kws if w in t) for t in scored["review"]]
    scored["len"] = scored["review"].str.len()
    scored = scored.sort_values(["hits", "len"], ascending=[False, False])
    picked = scored[scored["hits"] > 0]["review"].head(k).tolist()
    if len(picked) < k:
        picked += scored[scored["hits"] == 0]["review"].head(k - len(picked)).tolist()
    return picked


def _plot_decision_matrix(pain, med_impact):
    colors = {"优先改进": "#d62728", "长期规划": "#ff7f0e", "快速见效": "#2ca02c", "观察": "#7f7f7f"}
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.axvline(med_impact, color="#999", linestyle="--", lw=1)
    ax.axhline(3.5, color="#999", linestyle="--", lw=1)
    xmax = float(pain["impact"].max())
    for i, (_, r) in enumerate(pain.iterrows()):
        ax.scatter(r["impact"], r["actionability"], s=80,
                   color=colors.get(r["quadrant"], "#333"), alpha=0.9, zorder=3)
        dy = 8 if i % 2 == 0 else -14
        ha = "right" if r["impact"] > 0.75 * xmax else "left"
        dx = -6 if ha == "right" else 6
        ax.annotate(f"主题{r['topic']}", (r["impact"], r["actionability"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=9, ha=ha)
    ax.text(0.02, 0.96, "快速见效", transform=ax.transAxes, ha="left", va="top",
            color="#2ca02c", fontsize=11, weight="bold")
    ax.text(0.98, 0.96, "优先改进", transform=ax.transAxes, ha="right", va="top",
            color="#d62728", fontsize=11, weight="bold")
    ax.text(0.02, 0.04, "观察", transform=ax.transAxes, ha="left", va="bottom",
            color="#7f7f7f", fontsize=11, weight="bold")
    ax.text(0.98, 0.04, "长期规划", transform=ax.transAxes, ha="right", va="bottom",
            color="#ff7f0e", fontsize=11, weight="bold")
    ax.set_xlim(-xmax * 0.04, xmax * 1.08)
    ax.set_ylim(1.5, 5.4)
    ax.set_xlabel("影响分（负评量 × 负面强度 × 品类权重）")
    ax.set_ylabel("可改进性（1~5，人工评分）")
    ax.set_title("痛点改进决策矩阵")
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "decision_matrix.png", dpi=120)
    plt.close()


def _plot_heatmap(df):
    ct = pd.crosstab(df["cat"], df["topic"])
    ct_norm = ct.div(ct.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(ct_norm.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(ct_norm.columns)))
    ax.set_xticklabels([f"T{c}" for c in ct_norm.columns], fontsize=8)
    ax.set_yticks(range(len(ct_norm.index)))
    ax.set_yticklabels(ct_norm.index, fontsize=9)
    ax.set_title("品类 × 痛点主题分布（行归一化比例）")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "cat_topic_heatmap.png", dpi=120)
    plt.close()


def run(top_n=10):
    raw = pd.read_csv(config.OUTPUT_DIR / "reviews_with_topic.csv", encoding="utf-8-sig")
    strength = _topic_strength(raw)
    df = raw[raw["topic"] != -1].copy()
    total_neg = len(df)

    kw = pd.read_csv(config.OUTPUT_DIR / "topic_keywords.csv", encoding="utf-8-sig")
    kw_map = dict(zip(kw["topic"].astype(int), kw["keywords"].fillna("")))

    rows = []
    for tid, g in df.groupby("topic"):
        tid = int(tid)
        neg_cnt = len(g)
        stg = float(strength.get(tid, 0.5))
        cat_cov = int(g["cat"].nunique())
        cat_weight = 0.5 + 0.5 * cat_cov / TOTAL_CATS
        impact = neg_cnt * stg * cat_weight
        rows.append({
            "topic": tid,
            "keywords": kw_map.get(tid, ""),
            "neg_cnt": neg_cnt,
            "neg_share": round(neg_cnt / total_neg, 4),
            "neg_strength": round(stg, 4),
            "cat_cov": cat_cov,
            "cat_weight": round(cat_weight, 3),
            "impact": round(impact, 2),
            "actionability": ACTIONABILITY.get(tid, DEFAULT_ACTIONABILITY),
            "evidence": " || ".join(_pick_evidence(g, kw_map.get(tid, ""))),
        })

    pain = pd.DataFrame(rows).sort_values("impact", ascending=False).head(top_n).reset_index(drop=True)
    pain.insert(0, "rank", range(1, len(pain) + 1))
    med_impact = float(pain["impact"].median())
    pain["quadrant"] = pain.apply(
        lambda r: ("优先改进" if r["impact"] >= med_impact else "快速见效")
        if r["actionability"] >= 4
        else ("长期规划" if r["impact"] >= med_impact else "观察"),
        axis=1,
    )

    cols = ["rank", "topic", "neg_cnt", "neg_strength", "cat_cov", "impact", "actionability", "quadrant", "keywords"]
    print("=== 痛点 TOP-N（v2 多维影响分）===")
    print(pain[cols].to_string(index=False))
    pain.to_csv(config.OUTPUT_DIR / "pain_points_v2.csv", index=False, encoding="utf-8-sig")

    # 品类负评率
    cleaned = pd.read_csv(config.DATA_CLEANED, encoding="utf-8-sig")
    cat_stat = (
        cleaned.groupby("cat")
        .agg(total=("label", "count"),
             neg=("label", lambda s: int((s == config.NEG_LABEL).sum())))
        .reset_index()
    )
    cat_stat["neg_rate"] = cat_stat["neg"] / cat_stat["total"]
    cat_stat = cat_stat.sort_values("neg_rate", ascending=False)
    cat_stat.to_csv(config.OUTPUT_DIR / "cat_stat.csv", index=False, encoding="utf-8-sig")
    print("\n=== 品类负评率 ===")
    print(cat_stat.to_string(index=False))

    _plot_decision_matrix(pain, med_impact)
    _plot_heatmap(df)
    return pain, cat_stat


if __name__ == "__main__":
    run()
