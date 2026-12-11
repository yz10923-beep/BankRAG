# BankRAG

An analyst assistant over Chinese bank annual reports (银行年报) for questions one search
can't answer:
- **Cross-report comparisons:** "招商和平安谁的不良率高、高多少"
- **Dependent lookups:** "净利润增速最快的那家，它的拨备覆盖率"
- **Arithmetic over many figures:** "四家合计/平均/占比"
- **Follow-up turns:** "那上一年呢？"
- **Answers a person must approve** before they go out

The workflow is a LangGraph state machine. DeepSeek is the only API. Embeddings
(bge-small-zh) run locally on the CPU.

```mermaid
graph TD
  START([start]) --> contextualize
  contextualize --> plan
  plan -. lookups .-> extract["extract ×N (parallel)"]
  plan -. calcs only .-> calculate
  plan -. done .-> compose
  extract --> calculate
  calculate -. next round .-> plan
  calculate -. out of rounds .-> compose
  compose --> verify
  verify -. unsupported number, once .-> compose
  verify -. ok .-> review
  review --> respond --> END([end])
```

| node | what it does | which production problem it solves |
|---|---|---|
| `contextualize` | Rewrites a follow-up into a standalone question from the conversation. The checkpointer keeps the conversation per `thread_id`. | Multi-turn: "那上一年呢？" |
| `plan` | An LLM planner that never answers and never calculates. Each round it emits structured lookups `{bank, period, metric}` and calculator expressions over fact ids, or `done`. | Decomposition. Dependent questions take two rounds: rank, then look up the winner. |
| `extract` ×N | One parallel branch per lookup (LangGraph `Send`). It searches only that bank's report, reranks, and has the LLM read one value, with its source page. On a miss it rewrites the query in report terms and retries once. | Cross-report evidence. One search's top 5 holds only ~30% of it (below). |
| `calculate` | A deterministic calculator: AST-whitelisted arithmetic plus `argmax`/`argmin`, which return the winning id. | No number in the answer comes from the model's mental math. |
| `compose` | Writes the answer from facts and calculator results only, with citations, and states what the reports don't contain. | Grounding, and honest partial answers ("交通银行不在资料中"). |
| `verify` | Checks that every number in the answer is a fact, a calculator result or a unit conversion of one. If not, it regenerates once with feedback. | Fabricated or garbled numbers. |
| `review` | `interrupt()` pauses the graph and hands the draft to a person. The state is checkpointed and the graph resumes with approve / edit / reject. | Compliance sign-off before an answer reaches a client. |

## Why a graph framework here

A linear RAG pipeline (retrieve → rerank → generate) has one shot at retrieval. Measured on
the dev set, **one search's top 5, which is what the generator sees, covers 29.5% of the
evidence the question needs.** Even its top 20 contains the complete evidence for none of
the 4 dependent questions:

| dev, one hybrid search | evidence@5 | evidence@10 | evidence@20 | all evidence in top 20 |
|---|---:|---:|---:|---:|
| compare (2 reports) | 0.25 | 0.50 | 0.75 | 0.67 |
| rank (4 reports) | 0.25 | 0.50 | 0.83 | 0.33 |
| dependent | 0.25 | 0.35 | 0.55 | **0.00** |
| calc (4 reports) | 0.25 | 0.50 | 0.81 | 0.25 |
| multi-turn (history prepended) | 0.44 | 0.44 | 1.00 | 1.00 |
| all | **0.30** | 0.46 | 0.84 | 0.61 |

The fix is control flow: plan, branch in parallel, loop until the plan is complete, pause
for a human. LangGraph provides those pieces, so they don't have to be built by hand:
- **`Send` fan-out:** parallel branches whose results reducers merge back into the state.
- **Conditional edges and loops:** the plan → extract → calculate → plan cycle.
- **A checkpointer:** conversation memory per thread, and the ability to pause.
- **`interrupt` / `Command(resume=…)`:** human review without polling or rebuilding state.

A hand-written `while` loop was the same size for a simple corrective retry
(`docs/phase1_singlehop.md`). It stops being that once you need parallel branches,
persistence across turns and resumable human review.

## The question set

48 questions (29 dev / 19 test) in `eval/questions.jsonl`. None can be answered from one
page:

| type | n | example | what it needs |
|---|---:|---|---|
| compare | 10 | 招商银行和平安银行的2025年末不良贷款率谁更高？高多少个百分点？ | 2 reports, a subtraction |
| rank | 5 | 四家银行中2025年末拨备覆盖率最高的是哪家？ | 4 reports, an argmax |
| dependent | 6 | 四家银行中归母净利润增速最快的那家，2025年末不良贷款率是多少？ | 8 lookups, 4 growth rates, an argmax, then 1 more lookup |
| calc | 8 | 四家银行2025年营业收入合计比2024年增长了百分之几？ | 8 lookups, sums, a ratio |
| multiturn | 14 | 5 conversations: "招商银行2025年末的不良贷款率是多少？" → "那上一年末呢？" → "平安银行同期呢？" | memory of the bank, metric and period |
| unanswerable | 5 | 招商银行和交通银行2025年末不良贷款率谁更高？ | answer the available part, name the missing part |

**Gold answers are computed, not typed.** `eval/facts.jsonl` holds 40 facts: 10 metrics ×
4 banks, each with its 2025 and 2024 values and source page. A script checked that, for
every fact, the two values sit next to each other on the cited page and the row label is
present. `eval/build_questions.py` then derives every question and gold answer from those
facts. A gold answer can only be wrong if a fact is wrong, and there are 40 facts to check
instead of 48 answers.

Each fact also lists every page of its report that prints the same value pair: summary,
MD&A and statements often repeat a figure. `evidence_recall` counts a fact as seen if any
of those pages was read.

## Evaluation

```powershell
bankrag check-judge                                   # the judges, on answers with known verdicts
bankrag eval-retrieval --split dev                    # what one search can reach (offline, free)
bankrag eval-answers --pipeline linear --split dev    # baseline: one search, one generation
bankrag eval-answers --pipeline graph  --split dev
bankrag eval-answers --pipeline graph  --split test   # once, at the end
```

Columns:
- **`correct`:** an LLM judge against the gold answer. For unanswerable questions a separate
  judge requires the missing part to be named, not invented.
- **`faithful`:** every number is supported by the context the system used.
- **`evidence_recall`:** the share of required facts whose page the system read. It tells
  "never saw it" apart from "saw it and misread it".
- **`lookups`, `rounds`, `tokens`, `total_s`.**

Multi-turn questions run as real conversations. In the graph, the turns of a conversation
share one checkpointer thread. The linear baseline has no memory, so it gets the earlier
user turns prepended to the question.

### Results

**Judge sanity (dev).** The correctness judge scores 1.00 on all five checks: oracle,
null, wrong, unanswerable gold and unanswerable fabricated. The faithfulness judge
rejects all 12 fabricated answers but accepts only 23 of 26 gold answers (0.88), so it is
slightly strict: read `faithful` as a conservative lower bound.

**First dev run (2026-12-11, 29 questions; one question = 3.4 points):**

| pipeline | correct | faithful | evidence_recall | lookups | tokens / question | p50 / p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| linear | 21/29 = 0.724 | 0.900 | 0.632 | 1 | 5,824 | 2.2 s / 3.0 s |
| graph | 24/29 = 0.828 | 0.962 | **0.964** | 3.3 | 21,988 | 5.8 s / 9.8 s |

| by type, correct | compare | rank | dependent | calc | multiturn | unanswerable |
|---|---:|---:|---:|---:|---:|---:|
| linear | 4/6 | 3/3 | 2/4 | 1/4 | 9/9 | 2/3 |
| graph | 5/6 | 3/3 | 3/4 | 2/4 | 8/9 | 3/3 |

- **The aggregate +3 questions is inside DeepSeek's run-to-run noise** (±3 of 49 in
  phase 1), so it proves nothing on its own.
- **The structural signal is evidence.** linear reads 63% of the evidence it needs (30% on
  dependent questions); graph reads 96%.
- **linear's calc answers are mostly mental math:** `faithful` is 0.33 on calc questions,
  so their numbers are not in the context it read.
- **The cost:** graph uses 3.8× the tokens and about 3× the latency. Dependent questions
  cost 48k tokens, mostly the extractor reading 5 reranked chunks per lookup.

**Error analysis of graph's misses.** 4 of the 5 wrong answers had all their evidence in
hand (`evidence_recall` 1.0), so the error was downstream of retrieval. The traces narrow
it to two causes:

| question | node | what happened |
|---|---|---|
| dep-04, calc-07 | extract | 工商's capital table crosses a page break. The chunk holding the row `13.57 \| 14.10` lost the year header, and a sentence nearby says "2025年末…13.57%". The 2024 lookup returned 13.57. One misread broke two questions. |
| conv-01-t2 | extract | The chunk only says "不良贷款率0.94%，较上年末下降0.01个百分点". Asked for 2024, the extractor returned 0.94 instead of "not found". |
| calc-01 | plan, compose | The sum was 590,709 百万元. The planner labelled it "(亿元)" without dividing by 100, and compose trusted the label: the answer was 100× too large. `verify` can't see it, because the number does come from the calculator. |

**Fixes (2026-12-11), each checked by an offline test:**
1. **Column check.** The extractor now reports the column header or time word it read
   from. Code accepts the value only if that names the requested year: an explicit year
   must match exactly, and relative words ("上年末", "报告期末") are resolved against the
   report's year. Otherwise the read is rejected and goes to the existing rewrite-and-retry.
2. **Units.** Amounts are normalized to 百万元 and ratios to %. Calculator results carry
   a unit derived from the expression: 百万元 + 百万元 → 百万元; % − % → 个百分点;
   百万元 / 100 → 亿元; growth rates get no unit. Compose sees "C1 = 590,709.00百万元".
3. **Display.** No more "1.05%%".

A live re-check of the 4 failures plus 2 previously correct questions:
- **calc-01 and conv-01-t2 are now correct.**
- **The two control questions are still correct.** The column check didn't reject good reads.
- **dep-04 and calc-07 changed from a wrong number to an honest gap.** The 2024 misread is
  rejected twice, and the answer says "报告中未找到工商银行2024年末数据" instead of
  "变化0.00". The judge still marks them incorrect.

4. **Tables cut by a page break** (fix 3 in the analysis). The parser makes the second part
   of such a table a new table, without the year header and often one column short.
   `continues_table` recognizes the continuation:
   - it starts on the next page;
   - at most 3 short non-heading lines sit in between (page number, footnote);
   - its first data row has as many filled cells as the previous table's last row;
   - it has no header of its own.

   Such a table inherits the previous part's caption and header as display-only context.
   The check is conservative: 12 tables in the corpus. Offline tests cover the positive
   case, a footnote in between, and four look-alikes that must not inherit.
5. **Header rows with parser placeholders** (found while testing 4). The table parser
   names unnamed columns `Col2`, `Col4`, and so on. Their digits made `is_header_row`
   treat such header rows as data, so those tables never had their header repeated at
   all. After the fix, 1,799 chunks carry a repeated header instead of 1,452. The index
   grows from 4,561 to 4,916 chunks, because the context takes room inside each piece.
   Single-search evidence coverage is unchanged (top 5: 0.295 → 0.280; top 20:
   0.838 → 0.852). The archived phase-1 numbers were measured on the old index.

**Live re-check after all five fixes:** dep-04, calc-07, calc-01, conv-01-t2 and the control
cmp-01 are all correct. 工商's 2024 core tier-1 ratio is now read as 14.10 from p.102,
with the column reported as "2024年12月31日".

**Dev re-run after the fixes (2026-12-11, new index, both pipelines re-run):**

| pipeline | correct | faithful | evidence_recall | lookups | tokens / question | p50 / p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| linear | 22/29 = 0.759 | 0.905 | 0.684 | 1 | 5,910 | 2.1 s / 2.7 s |
| graph | **28/29 = 0.966** | 1.000 | 0.964 | 3.3 | 23,114 | 5.0 s / 8.8 s |

| by type, correct | compare | rank | dependent | calc | multiturn | unanswerable |
|---|---:|---:|---:|---:|---:|---:|
| linear | 4/6 | 2/3 | 1/4 | 3/4 | 9/9 | 3/3 |
| graph | 5/6 | 3/3 | 4/4 | 4/4 | 9/9 | 3/3 |

- **graph gained exactly the 4 targeted questions** (dep-04, calc-01, calc-07, conv-01-t2)
  and lost none.
- **linear did not change** (+5 / −4 questions between its two runs, net +1). Its errors
  move around because it never sees most of the evidence, not because of the fixes. Its
  dependent accuracy stays the weakest (1/4), and calc `faithful` is still 0.33: mental math.
- **The remaining graph miss, cmp-07, is a methodology question.** 招商 discloses two
  capital adequacy ratios: advanced approach 18.24%, the headline figure the gold uses,
  and weighted approach 15.00%. The extractor took the second, and its label even says
  "（权重法下）", but the answer didn't mention the method. Comparing banks on different
  methods is a real analyst error. The candidate fix is a compose rule to state any 口径
  qualifier (权重法/高级法, 本行/本集团) the facts carry, plus a preference for the headline
  figure when a report gives two. Not yet applied.
- **Caveat: graph has now been fixed using dev's own failures,** so 0.966 is an optimistic
  number. The honest one comes from the test split (19 questions, never looked at), run
  once.

### Test split (run once, 2026-12-11, after all dev fixes; no change made after it)

| pipeline | correct | faithful | evidence_recall | tokens / question | p50 / p95 latency |
|---|---:|---:|---:|---:|---:|
| linear | 9/19 = 0.474 | 0.900 | 0.476 | 5,993 | 1.9 s / 3.2 s |
| graph | **18/19 = 0.947** | 1.000 | 0.903 | 21,265 | 5.0 s / 8.3 s |

| by type, correct | compare | rank | dependent | calc | multiturn | unanswerable |
|---|---:|---:|---:|---:|---:|---:|
| linear | 3/4 | 1/2 | 0/2 | 0/4 | 3/5 | 2/2 |
| graph | 4/4 | 2/2 | 2/2 | 4/4 | 4/5 | 2/2 |

- **The paired comparison is unambiguous.** graph alone got 9 questions right and linear
  alone 0. The exact sign test gives p = 0.004 on test. Over dev and test together it is
  16 to 1.
- **Test confirms dev rather than falling below it** (graph 0.947 against 0.966). The fixes
  generalized: they addressed causes (column header, units, page breaks), not the specific
  questions.
- **linear collapses where the evidence is spread:** 0/4 on calc, 0/2 on dependent. It
  reads under half of what it needs (evidence 0.48).
- **The one graph miss, conv-03-t3, is a tool gap.** The question is "它在四家里排第几？".
  The calculator has `argmax`/`argmin` but no rank, and it rejects comparisons. The planner
  tried `1+(L1<L2)+…` three times, each one rejected, and used up its rounds. compose then
  ranked the banks itself and got it wrong ("第3", the right answer is 第2). `verify` can't
  catch an ordinal. The lesson matches the calculator's reason to exist: when the tool
  can't do a step, the LLM falls back to mental work, and that is where errors come back.
  Two fixes for a next version, which would be reported apart from this test run:
  - add a `rank(x, a, b, …)` function;
  - show the planner the calculator's error message, so it doesn't retry the same
    expression.
- **Cost:** 3.5× the tokens and 2.6× the p50 latency of linear. Unanswerable questions are
  cheap (about 1k tokens): the planner reports the gap without making a lookup.

## Usage

```powershell
bankrag ask "招商银行和平安银行2025年末不良贷款率谁更高？"          # graph, prints the trace
bankrag ask "..." --pipeline linear                                   # the baseline
bankrag ask "..." --review          # pauses for approve / edit / reject before answering
bankrag chat                        # multi-turn; memory lasts for the session
bankrag graph                       # the compiled graph as Mermaid
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build first
.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env   # then fill in DEEPSEEK_API_KEY
.venv\Scripts\python -m pytest -q   # offline, no keys needed
bankrag ingest                      # PDFs in data/raw -> data/index/pages.jsonl
bankrag index --chunker section
```

Corpus: the 2025 annual reports of 招商银行, 工商银行, 平安银行 and 宁波银行 from 巨潮资讯
(cninfo.com.cn), in `data/raw/` as `银行_年份.pdf`. These are four banks of different kinds
and sizes: joint-stock, large state-owned and city commercial.

## Graph design choices

**The planner emits structure, not prose.** The planner only produces lookups and
expressions as JSON, and code acts on them. That makes each step checkable:
- duplicate lookups are dropped;
- the number of lookups per turn is capped (12);
- the rounds are capped (4);
- a lookup for a bank outside the corpus is answered "missing" without searching.

A ReAct-style agent that writes free-text thoughts and tool calls would be more flexible
and much harder to test. The tests run this graph against a scripted planner.

**Arithmetic goes to a calculator.** LLMs are unreliable at multi-step arithmetic over
7-digit numbers. The calculator parses the expression with `ast` and allows only numbers,
fact ids, `+ - * / **` and a few functions, so it never runs `eval` on model output.
`argmax`/`argmin` return the winning id, which lets the planner choose "the bank with the
highest growth" without comparing numbers itself.

**Per-turn state versus conversation state.** The checkpointer keeps everything in a
thread. `messages` accumulates across turns. `facts`, `calcs`, `missing` and `trace` use a
reducer that resets on `None`, which each new turn sends, so turn 2 doesn't inherit turn
1's facts and only its conversation carries over.

**Parallel branches and shared resources.** `extract` branches run concurrently in
LangGraph's thread pool. The local embedding model sits behind a lock, and the usage
counters are thread-safe. API calls run concurrently, so a dependent question's 8 lookups
cost about one lookup of wall time.

**Human review is a node, not a wrapper.** `interrupt()` saves the state at the review node.
The caller can come back any time later with `Command(resume={"action": "edit", "text": …})`,
and the graph continues from there, with no LLM step re-run (an offline test checks this).
With a persistent checkpointer (SQLite or Postgres) the reviewer could be a different
process, or approve the next morning.

**What the tests pin down** (`tests/test_graph.py`, scripted LLM, no API):
- fan-out, with one branch per report;
- duplicate lookups dropped;
- the two-round dependent flow, with argmax choosing the bank;
- a bank outside the corpus reported missing and not searched;
- follow-up turns using memory, with per-turn state reset;
- one regeneration after a fabricated number;
- approve, edit and reject on resume;
- the calculator rejecting code.

## Retrieval design choices

**Why tables become Markdown.** Most numbers in a 年报 live in tables. Plain `get_text()`
turns a table into a column of bare numbers with no row or column labels, so neither BM25
nor embeddings can match "不良贷款率", and the LLM can't tell which year a number belongs
to. `ingest.py` detects tables with PyMuPDF and writes each one as a Markdown table where
it sits on the page. Running headers and footers (the top and bottom 6% of each page) are
dropped because they repeat on every page and add noise to BM25. Superscript footnote markers are removed before extraction. Otherwise
"金融债券¹27,399.12亿元" is read as "127,399.12亿元", a wrong number that looks entirely
plausible. Only 1 decimal number in about 1,300 pages changed, but a question in the gold
set happened to hit it. A bad parse silently corrupts the ground truth that both the
pipeline and the eval depend on, so check the parsed numbers, not just the parsed text.

**Chunking.** The fixed-size baseline cuts through tables and sentences. The section
chunker splits at the report's own headings and adds `【doc｜section path】` to each chunk.
A chunk that only says "同比增长 8.2%" then still carries the bank and the section, which
helps both retrievers and the LLM (this is the idea behind Anthropic's "contextual
retrieval"). Overlong PDF lines are split at 。 or ；.

**Why BM25 in Chinese needs jieba.** Chinese text has no spaces, so the tokenizer decides
what a term is. `lcut_for_search` also emits sub-words (净利润 → 净利, 利润, 净利润) for
partial matches. BM25 wins on exact terms such as metric names (核心一级资本充足率) and
numbers; dense retrieval wins on paraphrase ("赚了多少钱" → 净利润). Measure it per
question type rather than assuming it.

**Local embeddings.** bge-small-zh-v1.5 has 512 dimensions and about 100 MB of weights.
It runs on a laptop CPU, costs nothing per call, and the text never leaves the machine,
which matters to a bank. The catch is its 512-token window: anything longer is silently
cut off. Chunks are therefore kept at about 400 characters (roughly one token per Chinese
character), and `bankrag index` reports how many chunks were truncated. bge-zh also expects
an instruction prefix on queries but not on passages, because a short question and a long
passage are embedded differently (asymmetric retrieval).

**RRF.** BM25 scores have no fixed range while cosine similarity lies in [-1, 1], so adding
them needs per-query normalisation and a weight to tune. Reciprocal Rank Fusion,
`Σ 1/(60 + rank)`, uses ranks only, so it needs no tuning.

**Reranker.** Bi-encoders embed the query and the chunk separately. A reranker reads them
together, which is more precise but too slow to run over the whole corpus. So hybrid search
fetches 20 candidates and the reranker keeps the top 5, trading latency for precision.
Here the reranker is DeepSeek used listwise: it sees the question and all 20 candidates in
one call and returns their order as JSON. If the reply is malformed or misses ids, the
missing candidates keep their hybrid order, so a bad reply never loses a candidate. The
alternative is a cross-encoder such as bge-reranker. It is cheaper per query and gives
real scores, but it needs another local model. LLM reranking costs API tokens per query
but can reason, for example that a paragraph mentions 不良贷款率 but not the 2025 figure.

**API failures are not scores.** A 503 "Service is too busy", a 429, a timeout or a dropped
connection is retried with backoff (2–60 s with jitter, up to 6 attempts). The retries are
printed and counted per question (`api_retries`), and latency covers the successful attempt
only. A question that still fails is written to the run log as an error and left out of the
table, and the report says so. It is never counted as a wrong answer. Errors that point to
a bug, such as a 400 or 401, are not retried and stop the run.

**Known limits.** Tables with merged cells come out scrambled, with labels and values
from several rows in one cell. An example is 招商银行 p.16 (2.2 补充财务比率): its asset-quality
table is clean, but the profitability table above it isn't. A layout or vision model
(MinerU, or a vision LLM reading the page image) would fix this, at a higher ingest cost. Tables
that cross a page break are split. Scanned PDFs would need OCR.
