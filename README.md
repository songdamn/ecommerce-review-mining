# 电商评论大规模情感与主题挖掘决策系统

基于公开中文电商评论数据集（`online_shopping_10_cats.csv`，62,774 条、10 个品类、自带情感标注），完成「清洗 → 情感 → 主题 → 痛点 → 改进建议」全链路，输出面向商家改善产品与服务的决策清单。

## 一、目录结构

```
D:\大数据2实习\
├── online_shopping_10_cats.csv   # 原始数据集（已下载）
├── 需求文档.md                    # 需求文档
├── config.py                     # 全局配置（路径/模型/API Key）
├── main.py                       # 主入口，一键跑通分析流程
├── app.py                        # Streamlit 可视化看板
├── requirements.txt              # Python 依赖
├── src/
│   ├── clean.py                  # F1 清洗 + 清洗报告
│   ├── sentiment.py              # F2 情感分析 + 准确率评估
│   ├── evaluate.py               # M1 情感模型对比实验（snownlp vs TF-IDF+LR vs text2vec+LR）
│   ├── topic.py                  # F3 BERTopic 主题建模
│   ├── analysis.py               # M2 痛点决策分析 v2（多维影响分 + 决策矩阵 + 证据）
│   ├── topic_compare.py          # M3 主题模型对比（BERTopic vs LDA）
│   └── advise.py                 # F5 LLM 改进建议（可选）
├── data/processed/cleaned.csv    # 清洗后数据（运行生成）
├── output/                       # 各阶段结果 csv/json（运行生成）
└── figures/                      # 结果图表 png（运行生成）
```

## 二、环境配置

### 1. Python 版本（重要）
**推荐 Python 3.10 或 3.11**。本机当前为 3.13，部分依赖（`bertopic`、`sentence-transformers` 及其 torch/umap/hdbscan 依赖）在 3.13 上可能存在兼容问题；若安装报错，请改用 3.10/3.11 虚拟环境。

```bash
# 用 conda 建 3.10 环境（推荐）
conda create -n review python=3.10 -y
conda activate review
# 或使用 venv（需已安装 Python 3.10/3.11）
python -m venv .venv
.venv\Scripts\activate
```

### 2. 安装依赖
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 首次运行下载模型（需联网）
- **中文 embedding 模型**：`shibing624/text2vec-base-chinese`（约 220MB），由 `sentence-transformers` 在首次运行 `topic.py` 时自动从 Hugging Face 下载。若下载慢，可先手动下载或设置镜像 `HF_ENDPOINT=https://hf-mirror.com`。
- **snownlp**：纯 Python，无需额外模型文件。

### 4. LLM 改进建议（可选，F5）
两种配置方式，二选一（不配置则跳过该模块、其余功能不受影响）：

**方式 A：项目根目录 `.env`（已配置，推荐）** —— `config.py` 会自动读取
```ini
LLM_API_KEY=你的DeepSeek_API_Key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```
`.env` 已在 `.gitignore` 中排除，**不会被提交到仓库**。

**方式 B：环境变量**
```bash
# Windows PowerShell
$env:LLM_API_KEY="你的DeepSeek_API_Key"
$env:LLM_BASE_URL="https://api.deepseek.com"
$env:LLM_MODEL="deepseek-chat"
```
> 安全提醒：Key 只放 `.env` 或环境变量，不要写进代码或提交到仓库；如曾泄露请到 DeepSeek 控制台重新生成。

## 三、运行方式

```bash
# 一键跑通全流程
python main.py

# 或分模块单独运行
python src/clean.py
python src/sentiment.py
python src/evaluate.py        # M1 情感模型对比（约 5~7 分钟，需 text2vec 模型）
python src/topic.py           # 主题建模（约 4~5 分钟）
python src/analysis.py        # M2 痛点决策 v2（首次含 snownlp 负面强度计算，约 1 分钟，之后走缓存）
python src/topic_compare.py   # M3 主题模型对比
python src/advise.py          # 可选：LLM 改进建议

# 启动可视化看板
streamlit run app.py
```

> 若模型缓存不在 D 盘（`D:\hf_cache` 不存在），`config.py` 不会覆盖 `HF_HOME`，请自行设置 `HF_HOME` 与 `HF_ENDPOINT=https://hf-mirror.com`。

## 四、数据集说明
- 来源：GitHub `SophonPlus/ChineseNlpCorpus` → `online_shopping_10_cats`
- 字段：`cat`（品类）、`label`（1=正向 / 0=负向）、`review`（评论文本）
- 规模：62,774 条；正评 31,728 / 负评 31,046；10 个品类
- 许可：学术研究用途，请勿商用

## 五、数据与需求文档的适配
原始需求文档按「评分 + 时间」字段设计，本数据集实际为「cat/label/review」三字段，故：
- 情感分析：直接用自带 `label` 作真值与模型预测比对（比弱监督更严谨）；
- 痛点分析：按「主题 / 品类」统计负评数与占比（v2 已升级为多维影响分，见下节）；
- 「月度趋势」改为「品类负评率对比」。

## 六、增强实验与关键结果（M1/M2/M3/M4）

### M1 情感模型对比（`src/evaluate.py`，5000 条评估集、5 折交叉验证）
| 方案 | 准确率 | 精确率 | 召回率 | F1 |
|---|---|---|---|---|
| A snownlp | 0.8408 | 0.8618 | 0.8177 | 0.8392 |
| B TF-IDF + LogisticRegression | 0.9130 | 0.9212 | 0.9063 | 0.9137 |
| C text2vec + LogisticRegression | **0.9250** | **0.9284** | **0.9236** | **0.9260** |

产出：`output/model_compare.csv`、`figures/model_compare.png`、`figures/cm_best.png`

### M2 痛点决策模型 v2（`src/analysis.py`）
- 影响分 = 负评量 × 负面强度 × 品类权重：
  - 负面强度 = 1 − 主题内负评的 snownlp 平均情感分（抽样缓存于 `output/topic_strength.csv`）
  - 品类权重 = 0.5 + 0.5 × 覆盖品类数 / 10
- 可改进性（1~5）为人工评分（`analysis.py` 中 `ACTIONABILITY` 字典，可按需调整）
- 2×2 决策矩阵：高影响×高可改进 = **优先改进**（酒店服务、手机系统电池、水果新鲜度、洗发水等）
- 每个痛点绑定 3 条真实代表性差评证据（按主题关键词命中数挑选）
- 产出：`output/pain_points_v2.csv`、`figures/decision_matrix.png`、`figures/cat_topic_heatmap.png`

### M3 主题模型对比（`src/topic_compare.py`）
| 模型 | 主题数 | 主题多样性 | UMass 一致性 | 未归类/低置信比例 |
|---|---|---|---|---|
| BERTopic | 14 | **0.8839** | −2.9406 | 0.2399（离群 -1 占比） |
| LDA | 14 | 0.8482 | **−2.8578** | 0.0161（最大主题概率<0.3 占比） |

结论：BERTopic 主题词更不重复且能直接输出代表评论/离群检测，便于后续证据化分析；
LDA 覆盖全部文档、一致性略高。两者一致性接近，本系统选 BERTopic 以支撑「证据化痛点」链路，
并把 BERTopic 离群率高（约 24%）作为局限在报告反思中讨论。
产出：`output/topic_compare.csv`、`output/lda_topics.csv`、`figures/topic_compare.png`

### M4 证据化 LLM 改进报告（`src/advise.py`，DeepSeek）
- 将 TOP8 痛点及其真实差评证据交给 DeepSeek，要求输出结构化建议，并**逐字摘录真实差评原文**作为引用；
- 程序校验 `evidence_quotes` 必须是对应主题真实证据的连续子串，不通过则剔除；
- 输出：`output/suggestions.json`（含 validation 统计）、`output/improvement_report.md`（按品类分组的改进建议报告）
- 实测：8 条建议，**引用校验 16/16 通过（100%）**；看板底部展示校验通过率与完整报告
- 配置：项目根目录 `.env` 中放 `LLM_API_KEY`（已在 `.gitignore` 中排除），或使用环境变量

## 七、待办（后续迭代）
- [ ] 按 `需求文档.md` 更新字段与分析口径
- [ ] M5 看板交互增强（品类筛选、问答）
- [ ] 撰写实践报告（PDF，套用群文件封面）并附本仓库链接与 AI 使用说明
