"""F5/M4 证据化改进建议报告：调用 LLM 生成结构化改进建议，校验引用证据，输出 JSON + Markdown 报告。

- 输入：output/pain_points_v2.csv（含真实差评证据）、topic_keywords.csv、reviews_with_topic.csv
- 输出：output/suggestions.json、output/improvement_report.md
- 需在 .env 或环境变量配置 LLM_API_KEY；未配置则跳过。
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from openai import OpenAI
import config


def _evidence_list(row):
    return [e.strip() for e in str(row.get("evidence", "")).split(" || ") if e.strip()]


def _norm(s):
    return re.sub(r"\s+", "", str(s))


def load_context():
    pain = pd.read_csv(config.OUTPUT_DIR / "pain_points_v2.csv", encoding="utf-8-sig").head(8)
    kw = pd.read_csv(config.OUTPUT_DIR / "topic_keywords.csv", encoding="utf-8-sig")
    kw_map = dict(zip(kw["topic"].astype(int), kw["keywords"].fillna("")))
    raw = pd.read_csv(config.OUTPUT_DIR / "reviews_with_topic.csv", encoding="utf-8-sig")
    raw = raw[raw["topic"] != -1]
    cat_map = raw.groupby("topic")["cat"].agg(lambda s: s.value_counts().idxmax()).to_dict()
    return pain, kw_map, {int(k): v for k, v in cat_map.items()}


def build_prompt(pain, kw_map, cat_map):
    lines = []
    for _, row in pain.iterrows():
        tid = int(row["topic"])
        ev = _evidence_list(row)
        ev_lines = "\n".join(f"  证据{i + 1}: {e}" for i, e in enumerate(ev))
        lines.append(
            f"- 主题{tid}｜主要品类: {cat_map.get(tid, '未知')}｜关键词: {kw_map.get(tid, '')}"
            f"｜负评数: {int(row['neg_cnt'])}｜影响分: {row['impact']}｜可改进性(1~5): {row['actionability']}｜建议象限: {row['quadrant']}\n{ev_lines}"
        )
    return (
        "你是电商产品与运营顾问。下面是从真实中文电商差评中挖掘出的痛点主题及对应真实差评证据。\n"
        "请为每个痛点输出可执行的改进建议，只能基于给定内容，禁止编造数据、评论或文献。\n"
        "输出 JSON，格式：\n"
        '{"suggestions": [{"topic": 编号, "品类": "", "问题": "", "影响": "", "建议措施": "", "优先级": "高/中/低", '
        '"evidence_quotes": [""]}]}\n'
        "要求：\n"
        "1. 每个主题输出 1 条，共 8 条，topic 与上面编号一一对应；\n"
        "2. evidence_quotes 必须逐字摘自该主题给出的“证据”原文，取 10~40 字原文片段（禁止改写、概括或杜撰），每主题 1~2 条；\n"
        "3. 建议措施要具体可执行，用中文简洁表述。\n\n" + "\n".join(lines)
    )


def validate_and_merge(pain, result, kw_map, cat_map):
    """合并 LLM 结果与真实痛点统计，并校验引用是否来自对应主题的真实证据。"""
    raw_sugs = {}
    for s in result.get("suggestions", []):
        tid_raw = str(s.get("topic", ""))
        if tid_raw.lstrip("-").isdigit():
            raw_sugs[int(tid_raw)] = s

    merged = []
    total = valid = 0
    for _, row in pain.iterrows():
        tid = int(row["topic"])
        s = raw_sugs.get(tid, {})
        pool = _norm(" ".join(_evidence_list(row)))
        quotes = s.get("evidence_quotes") or []
        if isinstance(quotes, str):
            quotes = [quotes]
        kept, bad = [], []
        for q in quotes:
            total += 1
            qn = _norm(q)
            if len(qn) >= 6 and qn in pool:
                valid += 1
                kept.append(q)
            else:
                bad.append(q)
        merged.append({
            "rank": int(row["rank"]),
            "topic": tid,
            "品类": s.get("品类") or cat_map.get(tid, "未知"),
            "关键词": kw_map.get(tid, ""),
            "负评数": int(row["neg_cnt"]),
            "影响分": float(row["impact"]),
            "可改进性": int(row["actionability"]),
            "象限": str(row["quadrant"]),
            "问题": s.get("问题", ""),
            "影响": s.get("影响", ""),
            "建议措施": s.get("建议措施", ""),
            "优先级": s.get("优先级", ""),
            "evidence_quotes": kept,
            "invalid_quotes": bad,
        })
    validation = {
        "total_quotes": total,
        "valid_quotes": valid,
        "pass_rate": round(valid / total, 4) if total else 0.0,
    }
    return merged, validation


def build_report_md(merged, validation, model):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# 电商差评改进建议报告（证据化）",
        "",
        f"> 生成时间：{now}｜模型：{model}（DeepSeek）｜方法：真实差评主题挖掘 → LLM 生成建议 → 程序校验引用真实性",
        "",
        "## 一、引用校验结果",
        "",
        f"- 引用总数：{validation['total_quotes']}，通过校验（原文可溯源）：{validation['valid_quotes']}，"
        f"通过率：**{validation['pass_rate']:.1%}**",
        "- 校验规则：LLM 摘录的 `evidence_quotes` 必须是对应主题真实差评证据的原文连续子串，否则视为无效并剔除。",
        "",
        "## 二、改进建议总览",
        "",
        "| 排名 | 优先级 | 品类 | 主题 | 问题 | 建议措施 |",
        "|---:|---|---|---:|---|---|",
    ]
    for s in merged:
        problem = str(s["问题"]).replace("|", "／").replace("\n", " ")
        measure = str(s["建议措施"]).replace("|", "／").replace("\n", " ")
        lines.append(f"| {s['rank']} | {s['优先级']} | {s['品类']} | T{s['topic']} | {problem} | {measure} |")

    lines += ["", "## 三、分品类详细建议", ""]
    groups = {}
    for s in merged:
        groups.setdefault(s["品类"], []).append(s)
    for cat, items in groups.items():
        lines.append(f"### 品类：{cat}")
        lines.append("")
        for s in sorted(items, key=lambda x: x["rank"]):
            lines.append(f"#### T{s['topic']}（{s['关键词']}）")
            lines.append("")
            lines.append(
                f"- **优先级**：{s['优先级']}｜**象限**：{s['象限']}｜**负评数**：{s['负评数']}｜"
                f"**影响分**：{s['影响分']}｜**可改进性**：{s['可改进性']}"
            )
            lines.append(f"- **问题**：{s['问题']}")
            lines.append(f"- **影响**：{s['影响']}")
            lines.append(f"- **建议措施**：{s['建议措施']}")
            if s["evidence_quotes"]:
                lines.append("- **证据引用（已校验）**：")
                for q in s["evidence_quotes"]:
                    lines.append(f"  > 「{q}」")
            if s["invalid_quotes"]:
                lines.append(f"- **已剔除未通过校验的引用**：{len(s['invalid_quotes'])} 条")
            lines.append("")

    lines += [
        "## 四、说明",
        "",
        "- 以上建议由大模型基于真实差评挖掘结果生成，引用经程序校验；所有痛点统计来自 `output/pain_points_v2.csv`。",
        "- 局限性：LLM 可能对个别原因的归因不够准确；可改进性为人工评分；样本为 8000 条负评抽样。",
        "",
    ]
    return "\n".join(lines)


def run():
    if not config.LLM_API_KEY:
        print("未配置 LLM_API_KEY，跳过改进建议生成。")
        return None
    try:
        pain, kw_map, cat_map = load_context()
    except FileNotFoundError as e:
        print("缺少前置结果，请先运行 topic 与 analysis：", e)
        return None

    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": build_prompt(pain, kw_map, cat_map)}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    result = json.loads(resp.choices[0].message.content)
    merged, validation = validate_and_merge(pain, result, kw_map, cat_map)

    payload = {
        "model": config.LLM_MODEL,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "validation": validation,
        "suggestions": merged,
    }
    with open(config.OUTPUT_DIR / "suggestions.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    report = build_report_md(merged, validation, config.LLM_MODEL)
    (config.OUTPUT_DIR / "improvement_report.md").write_text(report, encoding="utf-8")

    print("=== 证据化改进建议 ===")
    for s in merged:
        print(
            f"T{s['topic']} [{s['优先级']}] {s['品类']}：{str(s['问题'])[:34]}｜校验通过引用 {len(s['evidence_quotes'])} 条"
        )
    print(f"引用校验: {validation['valid_quotes']}/{validation['total_quotes']} 通过（{validation['pass_rate']:.1%}）")
    print("已生成 output/suggestions.json 与 output/improvement_report.md")
    return payload


if __name__ == "__main__":
    run()
