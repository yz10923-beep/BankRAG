# BankRAG: resume bullets and interview notes

All numbers below come from runs recorded in README.md. The test split was run once,
after all changes.

## 简历（中文）

**BankRAG：基于 LangGraph 的银行年报多跳分析问答系统**（Python · LangGraph · DeepSeek · bge-small-zh · BM25）
- 面向4家上市银行2025年报（约1,300页）构建分析助手，处理跨报告对比、依赖前一步结果的多步查询、多数计算和多轮追问。用 LangGraph 编排规划、并行检索（Send）、确定性计算器、数字核对和人工审批（interrupt + checkpointer）。在单次检索无法回答的测试集上，准确率从线性 RAG 的 47% 提升到 95%（符号检验 p=0.004），证据覆盖率从 48% 提升到 90%。
- 自建评测体系：用40条经脚本校验的指标事实自动生成48道多跳题的标准答案，并划分 dev/test，test 只跑一次。LLM 判分器先通过 oracle/null/wrong 校验再使用；用 evidence_recall 区分“没检索到”和“读错了”。实测 DeepSeek 自身的随机波动（±3题），以免把噪声误读为提升。
- 基于 trace 逐节点定位错误，修复3个根因：表格年份列误读（结构化列头校验）、单位混淆（计算结果带单位传递）、跨页表格丢失表头（续表识别，并修复解析器占位列名导致的表头识别 bug）。dev 准确率从 24/29 提升到 28/29，无回退。
- 检索层：表格转 Markdown 的 PDF 解析（去脚注上标、保留本集团/本行口径标签），章节与表格感知分块，jieba BM25 + 本地 bge 向量的混合检索（RRF），加 LLM 列表式重排，单跳 recall@5 从 0.65 提升到 0.84。

## Resume (English)

**BankRAG: multi-hop analyst QA over Chinese bank annual reports** (Python, LangGraph, DeepSeek, bge-small-zh, BM25)
- Built a LangGraph workflow for questions a single retrieval can't answer: cross-report
  comparisons, dependent lookups, multi-figure arithmetic and follow-up turns. Nodes cover
  planning, parallel per-report extraction (Send), a deterministic calculator, number
  verification and human approval (interrupt + checkpointer). On a held-out test set,
  accuracy rose from 47% to 95% against linear RAG (sign test p = 0.004), and evidence
  coverage from 48% to 90%.
- Designed the evaluation: 48 multi-hop questions whose gold answers are computed from 40
  script-verified facts, with a dev/test split and test run once. The LLM judges were
  validated with oracle, null and wrong checks before use. An evidence-recall metric
  separates retrieval misses from misreads, and measuring the model's run-to-run noise
  (about ±3 questions) kept noise from being reported as gains.
- Used node-level traces to fix 3 root causes: wrong-year table reads (a structured
  column check), unit errors (units carried through calculations), and table headers lost
  at page breaks (plus a parser-placeholder header bug). Dev went from 24/29 to 28/29 with
  no regressions.

## Interview talking points (2-minute version)

1. **Problem.** In a bank, analyst questions span reports and steps: "四家里净利润增速最快
   的那家，不良率多少". Measured: one search's top 5 holds 30% of the evidence these
   questions need, so a linear RAG can't answer them no matter how good its generator is.
2. **Design.**
   - The LLM plans and reads; code does arithmetic, ranking and checking.
   - The planner emits JSON (lookups and expressions), not prose, so every step is
     checkable and testable with a scripted fake.
   - Parallel branches keep the latency of a 9-lookup question at about one lookup.
3. **Why LangGraph, and when not.** A while loop was the same size for a simple retry. The
   framework paid off once the graph needed parallel fan-out with reducers, per-thread
   memory, and an `interrupt` a reviewer can resume hours later. Cost is the trade-off:
   3.5× the tokens, so the next step is a router that sends simple single-lookup questions
   down the cheap linear path.
4. **Evaluation discipline.**
   - Gold answers computed from verified facts.
   - The judge validated before it is trusted.
   - A dev/test split with test run once.
   - Noise measured.
   - Paired significance testing.
5. **Error analysis story.** Traces showed 4 of 5 graph misses had all their evidence: the
   errors were downstream of retrieval. Two misses came from one misread (工商's 2024 capital
   ratio, in a table cut by a page break). Fixing the cause, not the questions, is why test
   (0.947) matched dev (0.966).
6. **Known limits** (good to raise yourself):
   - Methodology (口径): 招商 reports capital ratios under two methods, so the answer must
     state which one.
   - The calculator lacks `rank`, which caused the one test miss: when a tool can't do a
     step, the LLM falls back to mental work and errors return.
   - n is small (48 questions).

## Likely follow-up questions

- *Why not a ReAct agent?* Free-text tool calls are flexible but hard to test and to bound.
  Here lookups and rounds are capped, duplicates are dropped, and banks outside the corpus
  are reported without searching. All of it is unit-tested with a scripted planner.
- *How do you stop hallucinated numbers?* Three layers:
  - facts carry their source page and column;
  - every derived number comes from the calculator;
  - `verify` rejects any answer number that is neither a fact nor a calculation result,
    with one regeneration.

  What `verify` cannot catch is a real number used in the wrong way: the wrong year,
  unit or method. That is why the column check and units exist.
- *How is the 47% → 95% not overfitting?* The fixes were made on dev only. Test was run
  once afterwards, and its gap between pipelines (9 to 0 discordant questions) matches dev's.
- *Cost/latency?* About 21k tokens and a 5 s p50 per question, against 6k and 2 s for linear.
  Levers: routing, fewer chunks per extract, batching a bank's lookups into one call, and
  caching facts across questions.
