# Phase 1: single-hop retrieval (archived)

Before the project moved to multi-report questions (see README), it was tuned on 85
single-hop questions, each answerable from one page. That set is in
`eval/archive/questions_singlehop.jsonl`. The code it used has since changed: `--mode`
and `--pipeline loop` no longer exist, and the corrective loop's retry now lives inside
the graph's extract node. These results are a record of what was learned, not something
the current CLI reproduces as-is.

What carried over:
- **Section-aware, table-aware chunking.** Table pieces repeat their caption and header as
  display-only context.
- **Footnote and scope-label fixes in ingest.**
- **The LLM reranker.** recall@5 went from 0.65 to 0.84 on single-hop dev.
- **The deterministic number check.**
- **Measuring DeepSeek's own run-to-run noise** (±3 of 49 questions) before reading
  anything into small differences.

## Results

Corpus: the 2025 annual reports of 招商银行, 工商银行, 宁波银行 and 平安银行 (1,283 pages,
3,922 section chunks). Question set: 85 questions with hand-checked gold pages, 55 dev and
30 test, including 9 unanswerable questions and 10 paraphrases. Run of 2026-12-08 (v1).

**Retrieval, dev (49 answerable questions)**

| chunker | mode | recall@1 | recall@5 | recall@10 | mrr@10 | recall@5, paraphrases (n=5) |
|---|---|---:|---:|---:|---:|---:|
| fixed | dense | 0.204 | 0.408 | 0.571 | 0.315 | 0.200 |
| fixed | hybrid | 0.286 | 0.633 | 0.633 | 0.428 | 0.200 |
| fixed | rerank | 0.531 | 0.694 | 0.755 | 0.600 | 0.200 |
| section | bm25 | 0.449 | 0.694 | 0.857 | 0.560 | 0.400 |
| section | dense | 0.327 | 0.592 | 0.653 | 0.432 | 0.600 |
| section | hybrid | 0.510 | 0.653 | 0.755 | 0.581 | 0.600 |
| section | **rerank** | **0.673** | **0.837** | **0.898** | **0.755** | **0.800** |

**End to end, section chunker, k=5**

| mode | split | accuracy (answerable) | unanswerable refused | retrieval hit |
|---|---|---:|---:|---:|
| hybrid | dev | 29/49 = 0.59 | 6/6 | 0.65 |
| rerank | dev | 35/49 = 0.71 | 6/6 | 0.84 |
| rerank | **test** | **16/27 = 0.59** | **3/3** | 0.74 |

The judge passed its oracle, null and wrong checks 49/49 each. The latency numbers from v1
are left out: query embedding was charged only to `dense`, and `hybrid` and `rerank`
reused its cached query vectors. That is fixed, so re-measure before quoting latency.

**What the numbers say**
- **Section chunking beats fixed-size chunking in every mode**: rerank recall@5 is 0.837
  vs. 0.694, and dense is 0.592 vs. 0.408. The `【bank｜section】` header and unbroken
  tables matter more than the retriever choice.
- **The LLM reranker is the largest single gain**: recall@5 goes from 0.653 to 0.837, and
  dev answer accuracy from 0.59 to 0.71. It costs about 1 s and about 5k tokens per query.
- **Plain RRF hybrid did worse than BM25 alone** at recall@5 and recall@10. The question
  set is mostly exact table labels, where BM25 is strong and the small local embedding
  model is weak, so fusing them with equal weight pulls good BM25 hits down. Dense does
  help on paraphrases (0.60 vs. 0.40 recall@5), but n=5 is too small to show it reliably.
- **The test score is below dev** (0.59 vs. 0.71). With n=27, one question is worth about
  4 points, so the gap is mostly noise. The test set was run once, and nothing was tuned
  on it.

**Error analysis: all 25 rerank failures on dev and test, read by hand**

| cause | n | example |
|---|---:|---|
| right page retrieved, but the chunk lacks the table's column headers, so the model picks the wrong column, row or entity (本集团 vs. 本行, 2025 vs. 2024) | 6 | 工商 318-34: added up 本行 segment totals instead of 本集团 |
| right page, refused: the needed rows are in a chunk that wasn't retrieved, or the cell is scrambled | 8 | 招商 329-17: the related-party interest table was split away from its title |
| retrieval miss (3 of these answered with some other figure instead of refusing) | 8 | 工商 353-55: maturity table for customer deposits |
| over-strict prompt: the value was there in 亿元 but the question asked for 百万元 | 1 | 工商 318-33 |
| ambiguous question wording | 2 | 平安 219-14: "相差多少" accepts both +819 and −819; para-03: "企业客户的存款利率" could mean 公司定期 or all corporate deposits |

No answer was a hallucination: every wrong number appears in the retrieved context, which
is why faithfulness was 1.00. The failures come from reading tables, not from inventing
numbers. Most of them trace back to how tables are chunked, which points to the next
change: keep each table whole, or repeat its caption and header row in every piece.

### v2 (2026-12-10): table-aware chunks, stricter prompt

Changes, each driven by the v1 dev failures:
1. **Tables split only between rows**, and every piece carries the table's caption and header
   rows, plus the latest sub-header such as `||||本行||`. The first try indexed that
   repeated context too, and recall dropped: for "沧州分行资产规模", all top 5 hits were
   pieces of one branch table on p.78, because every piece repeated the same header words
   and they crowded out p.80. The fix separates what is indexed from what is shown. A chunk
   indexes only its own rows (`text`), while the reranker and the answering model read the
   rows with the table's caption and header (`display`).
2. **The prompt allows unit conversion** (百万元 ↔ 亿元) and asks the model to check 本集团 vs.
   本行, the year column, and 合计 vs. 小计 before picking a number.
3. **Two ambiguously worded questions were reworded** (219-14 and para-03). Both are in the
   test split, which was seen once in v1; each line in `eval/questions.jsonl` carries a
   `revised` note.
4. **Sentence fragments such as "22.49 亿元）。" are no longer taken as headings**, so
   section paths are cleaner.

Offline first-stage retrieval on dev, 49 questions. One question is about 2 points.

| index | bm25 R@5 | bm25 R@10 | dense R@5 | hybrid R@20 (the rerank pool) |
|---|---:|---:|---:|---:|
| `section_v1` | 0.714 | 0.857 | 0.592 | 0.898 |
| `section` (v2) | 0.714 | 0.755 | 0.449 | 0.857 |

This is a trade-off. Pieces that hold only number rows are harder for BM25 and the embedder
to find, while each retrieved piece is now readable. The v1 index is kept as
`data/index/section_v1`, so the two can be compared end to end with the same prompt.

**v2 end-to-end, dev (49 answerable + 6 unanswerable), rerank, k=5.** This separates the
prompt change from the chunking change:

| index | prompt | accuracy (answerable) | unanswerable refused | tokens / question | p50 / p95 latency |
|---|---|---:|---:|---:|---:|
| v1 | v1 | 35/49 = 0.714 | 6/6 | – | – |
| v1 | v2 | 35/49 = 0.714 | 6/6 | 7,030 | 1.92 s / 2.69 s |
| **v2** | v2 | **38/49 = 0.776** | 6/6 | **6,151** | **1.72 s / 2.26 s** |

- **The prompt change alone did nothing:** 1 question gained, 1 lost.
- **The chunking change: 5 gained, 2 lost.** An exact sign test on those 7 changed
  questions gives p = 0.45, so this is not statistically significant at n=49. The evidence
  that it works is *which* questions flipped. The 5 gains are the failure the change
  targeted: 329-17/18 (the related-party table now carries its title), 318-34 (本集团 vs.
  本行), 239-50 and 155-61. Both losses (211-27, para-07) are retrieval misses that ended in
  a refusal, the cost visible offline as a smaller rerank pool. That is the case the
  corrective loop's retry is for.
- **It is also cheaper:** chunks are shorter (350 vs. 430 characters on average), so tokens
  per question fell 12% and p50 latency fell 10%.
- **Rerank retrieval is flat:** recall@5 is 0.837 in both, and recall@10 is 0.857 vs. 0.898.

**Decision: keep v2.**

**Found while reading the v2 failures: lost scope labels.** 平安 p.218 (本集团) and p.219
(本行) hold the same table layout. The label sits inside the table's area, the parser
doesn't capture it, and ingest dropped text inside tables, so the two pages extracted
identically. Ingest now keeps such labels (and only such labels) and places them above
their table, which makes them part of the table caption in each chunk. Re-ingesting
changed 8 pages: 7 labels added, nothing else added or removed. Every page whose PDF
carries a standalone 本集团/本行/本公司 label now has it in the extracted text, and 28 of
4,561 chunks were re-embedded. Two questions whose gold page is the 本行 table
didn't say so, and now say "本行口径" (219-13 dev, 219-14 test). When a question gives no
scope, the convention is 本集团.

**Judge sanity, v2:** oracle, null and wrong are all 1.00. The faithfulness judge accepts 41
of 44 gold answers against their own gold page (0.93), so it is slightly strict, and
rejects 38 of 38 fabricated answers.

### Corrective loop: hand-written vs. LangGraph (2026-12-10)

`--pipeline linear|loop|graph` on `ask` and `eval-answers`.

```
retrieve -> rerank -> generate --(refused, retries left)--> rewrite -> retrieve ...
                         |
                     (answered) -> verify --(ok)--> END
                                     |--(unsupported numbers, 1st time)--> generate + feedback
                                     '--(still unsupported)--> refuse
```

- **The retry trigger is the generator's own refusal,** not an extra "is the context enough?"
  call. A question the first pass answers costs exactly what `linear` costs, and the first
  pass is identical to `linear`, so any difference comes from the loop.
- **A retry searches with a rewritten query** in report terminology ("给股东挣了多少钱" →
  "归属于本行股东的净利润"). If the question names exactly one bank in the corpus, the retry
  searches only that bank's report. The previous best hits stay in the candidate pool, and
  the reranker always ranks against the original question. There are at most 3 retrievals.
- **`verify` is deterministic, with no LLM.** Every multi-digit number in the answer must
  appear in the context, or follow from numbers the answer cites (sum, difference, ratio,
  % change, possibly chained) or from a unit change (百万元 ↔ 亿元). If not, the answer is
  regenerated once with feedback, then refused.
- **The verifier was checked offline on the v1 run logs:** all 80 correct answers pass, and
  none is falsely flagged. The first version flagged 1, a ratio built on a computed sum,
  which led to the chained-operand fix. It catches none of v1's 11 wrong answers: those
  used real numbers from the wrong column, which a number check cannot see. Its job here is
  to stop the retries from turning refusals into invented numbers.

**Same graph, two implementations.** Both share the node functions and routers in
`pipeline.py` (about 106 lines). An offline test checks that they take exactly the same
path through the nodes, for both a recovered question and an unanswerable one.

| | hand-written (`pipeline.run_loop`) | LangGraph (`graph.py`) |
|---|---|---|
| orchestration code | 29 lines: a `while` loop and a hand-written trace merge | 33 lines: state schema and edges |
| dependencies | none | langgraph 1.3 + langchain-core |
| trace | the nodes append it by hand | the same, plus `app.stream()` gives node-by-node updates |
| diagram | none | `app.get_graph().draw_mermaid()` |
| checkpoints, resume, human review | would have to be built | a checkpointer and `interrupt` |
| debugging | an ordinary stack trace | frames inside the framework |

For this graph the two are the same size, so the framework buys nothing in code. It pays
off once you need persistence (resuming a long run), streaming each step to a UI, or a
human approving an answer before it is sent. Both of those are realistic for a bank, and
neither is needed here.

**Dev results, final v2 index** (49 answerable + 6 unanswerable, rerank, k=5, one run each):

| pipeline | accuracy (answerable) | unanswerable refused | avg retrievals (answerable / unanswerable) | tokens / question (answerable / unanswerable) | verifier fired |
|---|---:|---:|---:|---:|---:|
| linear | 39/49 = 0.796 | 6/6 | 1 / 1 | 6,150 / 5,883 | – |
| loop | 40/49 = 0.816 | 6/6 | 1.29 / 3 | 8,002 / 18,460 | 0 |
| graph | 41/49 = 0.837 | 6/6 | 1.31 / 3 | 8,112 / 18,503 | 0 |

Latency is left out on purpose: DeepSeek was overloaded during the linear run (the same 55
rerank calls took 3.4 s each, against about 1 s in the loop runs), so the clocks don't
compare. Tokens and calls do.

**How to read it: measure the noise first.** `loop` and `graph` execute the same nodes, and
a test shows they take the same path. Any difference between those two runs is therefore
DeepSeek's own nondeterminism, which persists at temperature 0. On the 40 questions that
both answered in a single pass:
- 19 answers differ in wording
- 6 reranked top-5 lists differ
- 1 verdict differs

Over all 49 questions they disagree on 3, so ±3 questions is the noise floor of one dev run.
Two of the linear → loop "losses" (279-48, 318-34) had identical hits and a single pass,
so they are this noise, not the loop.

**What the loop reliably buys: 2 questions.** 211-27 and para-07 are recovered by the retry
in *both* loop and graph. They are exactly the two retrieval misses the v2 chunking lost,
the case the loop was built for. 376-66 and 318-33 were each recovered in only one of the two
runs. The 6 unanswerable questions stay refused after 3 retrievals in both.

**What it costs:** +30% tokens per answerable question. It also costs 3× on every
unanswerable one, because a refusal always uses up all 3 retrievals.

**What the run showed doesn't work:**
- **The verifier never fired (0 regenerations).** The wrong answers that got through
  quote a real number from the wrong place, for example 318-33 in `loop`, which gives a
  segment figure as total liabilities. A number check can't see that. Catching it needs
  the right 口径, not arithmetic.
- **Retries on retrieval hits are wasted.** Of the 5 answerable questions that used all 3
  retrievals without recovering, 3 already had the gold page in context. The generator
  refused anyway, typically "未标明日期列": the chunk carries the table but the model
  can't see which column is which year. Another retrieval can't fix that.
- **The rewriter repeats itself.** In 4 of those 5, the 2nd rewrite is the same query as
  the 1st, so retrieval 3 buys nothing.

**Verdict:** the loop is a small, real gain (+2 of 49) for +30% tokens, on top of the +3
the v2 chunking gave. With these runs it can't be distinguished from noise by accuracy
alone. Its evidence is *which* questions flip, the same argument as for v2. **Change after this run (2026-12-11): stop when the rewrite repeats.** The loop keeps
every `(query, doc_filter)` it has searched. If a rewrite produces one of them again, it
ends with the refusal instead of running the same retrieval again (`route_after_rewrite`,
the same function in both the loop and the graph). Expected effect: fewer retrievals and
tokens on unanswerable and unrecoverable questions, with the same accuracy, since the
skipped retrieval could only have returned the same hits.

Dev re-run (2026-12-11), loop with the stop vs. loop without:

| loop | accuracy (answerable) | unanswerable refused | avg retrievals (answerable / unanswerable) | tokens / question (answerable / unanswerable) |
|---|---:|---:|---:|---:|
| without stop | 40/49 | 6/6 | 1.29 / 3 | 8,002 / 18,460 |
| **with stop** | **40/49** | **6/6** | **1.20 / 2.17** | **7,475 / 13,853** |

- **The stop fired on 8 questions and saved 9 retrievals.** Unanswerable questions cost
  25% fewer tokens, answerable ones 7% fewer.
- **Accuracy and recoveries are unchanged.** 211-27 and para-07 are still recovered, now
  in 3 of 3 loop/graph runs.
- **One question flipped each way.** 318-33 was gained and 376-66 lost. 376-66 was
  stopped by the new rule, so it was checked: in the earlier run that "recovered" it, the
  3rd retrieval used the *same* query and returned the *same* 5 chunks, only in a
  different rerank order. That recovery was DeepSeek noise, not the retry, so the stop
  cost nothing real.

Later change: dev question 279-48 was reworded. Its table has a row literally named
"本年减少" (410), while the gold answer is the net change of the balance (1,032), so the
old wording "年内减少了多少" was ambiguous. Runs before 2026-12-11 used the old wording.

