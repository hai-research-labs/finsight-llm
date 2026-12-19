# Engineering log

Problems found while testing the system end to end, what caused them, and how
they were fixed. Newest first. Each entry links the problem to a test, so the
same bug cannot come back silently.

## 2026-12-18 · Retrieval misses Microsoft Cloud revenue growth (open)

**Symptom.** "How much did Microsoft Cloud revenue grow?" returned a paragraph of
metric definitions instead of the figure. The FY2026 10-K does state it:
"Microsoft Cloud revenue increased 27% to $214.4 billion."

**Cause.** The chunk with that sentence ranks about 30th in BM25 for this
question. The question says "grow", the filing says "increased", and the
highlights chunk mixes many topics, so keyword overlap is weak. Only the top 4
chunks reach the model.

**Plan.** Do not tune by eye on one question. Measure retrieval recall on the
FinanceBench questions first (eval stage), then try: larger k (6-8, the 8k
context allows it), smaller chunks for bullet-list highlights, and query
expansion for common verbs (grow / increase / rise). Keep whichever improves
the measured recall.

## 2026-12-18 · Ollama silently truncated long prompts (fixed)

**Symptom.** Found while checking the 12,000-character limit of the paste box.

**Cause.** Ollama's default context window is 2,048 tokens, and it drops the
start of longer prompts without an error. Four retrieved chunks of ~300 words,
or a full 12,000-character paste (table-heavy text reaches ~4,000 tokens), could
exceed it, so the model would answer without seeing part of its sources.

**Fix.** `n_ctx` is now 8,192 and is sent to Ollama as `num_ctx` on every
request (`config.py`, `llm.py`); llama.cpp uses the same setting. Test:
`test_ollama_request_shape` checks that `num_ctx` is sent.

## 2026-12-18 · Microsoft 10-K lost 75% of its text when parsed (fixed)

**Symptom.** Building the library for AAPL and MSFT gave 162 chunks for Apple but
only 37 for Microsoft, although Microsoft's 10-K is longer (48k vs 36k words).

**Cause.** Microsoft repeats "PART I / Item 1A" as a running header at the top of
every page. The parser started a new section at each header and, to skip the
table of contents, kept only the longest span per item, which was a single page.

**Fix.** Consecutive headings of the same item are merged into one section, and
running headers and page numbers are removed from the text (`rag/parse.py`).
Result: Microsoft 37 -> 196 chunks (96% of the words kept), Apple unchanged.
Test: `test_split_sections_merges_running_page_headers`.

## 2026-12-18 · Output guardrail refused correct list answers (fixed)

**Symptom.** "What are the primary types of businesses that Berkshire Hathaway
owns?" with the right paragraph pasted was refused as `ungrounded_numbers`.

**Cause.** The model answered with a numbered list ("1. Insurance ... 2. Freight
rail ..."). The output check treats every number in the answer as a figure that
must appear in the sources, and "1", "2", "3" do not.

**Fix.** List markers at the start of a line or after `:` `;` `,` are ignored
before the number check (`guardrails.py`). Invented figures are still caught,
inside lists too. Tests: `test_output_list_numbering_is_not_an_ungrounded_number`,
`test_output_list_numbering_does_not_hide_real_numbers`.
