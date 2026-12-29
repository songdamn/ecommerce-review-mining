"""F5 改进建议生成：基于真实痛点调用 LLM，输出「问题→影响→建议」JSON。

需先配置环境变量 LLM_API_KEY；未配置时跳过，不影响其他模块运行。
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from openai import OpenAI
import config


def build_prompt(pain, kw_map):
    lines = []
    for _, row in pain.iterrows():
        tid = int(row["topic"])
        keywords = kw_map.get(tid, str(row.get("keywords", "")))
        evidence = [e for e in str(row.get("evidence", "")).split(" || ") if e]
        proof = "；".join(e[:80] for e in evidence[:2]) or str(row.get("example", ""))[:120]
        lines.append(
            f"- 主题{tid}｜关键词: {keywords}｜负评数: {row['neg_cnt']}｜代表评论: {proof}"
        )
    return (
        "你是电商产品与运营顾问。下面是从真实用户差评中挖掘出的高频痛点主题，"
        "请为每个痛点输出可执行的改进建议。\n"
        "要求：只能基于给定内容，禁止虚构数据或评论；输出 JSON，格式：\n"
        '{"suggestions": [{"topic": 编号, "问题": "", "影响": "", "建议措施": "", "优先级": "高/中/低"}]}\n\n'
        + "\n".join(lines)
    )


def run():
    if not config.LLM_API_KEY:
        print("未配置 LLM_API_KEY，跳过改进建议生成。")
        return None

    pain_file = config.OUTPUT_DIR / "pain_points_v2.csv"
    kw_file = config.OUTPUT_DIR / "topic_keywords.csv"
    if not pain_file.exists() or not kw_file.exists():
        print("缺少痛点/关键词结果，请先运行 analysis 与 topic。")
        return None

    pain = pd.read_csv(pain_file, encoding="utf-8-sig").head(8)
    kw = pd.read_csv(kw_file, encoding="utf-8-sig")
    kw_map = dict(zip(kw["topic"].astype(int), kw["keywords"].fillna("")))

    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": build_prompt(pain, kw_map)}],
        response_format={"type": "json_object"},
    )
    result = json.loads(resp.choices[0].message.content)
    with open(config.OUTPUT_DIR / "suggestions.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("=== 改进建议 ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    run()
