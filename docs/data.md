# Data

Numbers below come from `uv run python scripts/data_stats.py` on the dataset
commits recorded in `data/raw/manifest.json`.

## Decision

| Role | Dataset | Why |
| --- | --- | --- |
| Training | [virattt/financial-qa-10K](https://huggingface.co/datasets/virattt/financial-qa-10K) | (question, 10-K passage, answer) is exactly the shape of a RAG answer step |
| Evaluation | [PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench) open sample | Human-written answers with evidence pages from real filings; never trained on |

ECTSum (earnings call summaries) was used in an earlier experiment; it was
dropped because it trains a different task (summarising transcripts) on a
different document type.

## financial-qa-10K (training)

| Fact | Value |
| --- | --- |
| Rows after cleaning | 6,988 of 7,000 (9 duplicates, 3 empty fields) |
| Companies | 69 tickers, about 100 rows each (JNJ 199) |
| Filings | all fiscal 2023 10-Ks |
| Question length | median 14 words |
| Answer length | median 18 words, p90 39, max 124 |
| Context length | median 27 words, p90 57, max 787 |
| Answers containing a number | 59% |
| ...whose numbers all appear in the context | 92.3% |

**Findings and what they changed**

1. **Contexts are single short passages (median 27 words).** At serving time the
   model sees several retrieved chunks. So each training prompt mixes the gold
   passage with 2 distractor passages from the same company, in random order,
   and the target answer cites the gold one (`[Source N]`).
2. **7.7% of numeric answers contain numbers that are not in their context**
   (the answers appear to be machine-generated). Those 317 rows are dropped, so
   the model is never trained to produce unsupported numbers.
3. **Answers sometimes paraphrase beyond the passage.** Not fixable by a rule;
   noted as a limitation and measured by the numeric-grounding metric.
4. **Balanced per company,** so a split by company is clean: 7 tickers
   (AXP, COST, EA, GIS, HAS, KR, PLTR) are held out for validation.
5. **No refusals exist in the data.** About 20% extra examples pair a question
   with distractors only, and the target is the fixed refusal sentence. A
   refusal is skipped when a distractor might contain the answer.
6. **License is not stated** on the dataset card; acceptable for a
   non-commercial portfolio project, flagged here.

Result (`scripts/prepare_sft.py`, seed 42): 6,014 answer + 1,157 refusal
training examples, 657 + 106 validation. Prompts are about 300 tokens
(max about 1,800), so `max_seq_length=2048` fits every example.

## FinanceBench open sample (evaluation)

| Fact | Value |
| --- | --- |
| Questions | 150 (license CC-BY-NC-4.0) |
| Companies / documents | 32 / 84 |
| Question types | 50 metrics-generated, 50 domain-relevant, 50 novel-generated |
| Document types | 112 10-K, 15 10-Q, 14 earnings, 9 8-K |
| Filing years | mostly 2022 and earlier |
| Evidence per question | median 190 words, p90 499; 1 passage for 115 questions |

**Findings and what they changed**

1. **Harder than training.** "metrics-generated" questions need arithmetic over
   statement tables (for example capex from a cash flow statement), which the
   training data rarely asks for. Scores are reported per question type.
2. **Evidence is long (median 190 words).** The serving context window and the
   RAG chunk size must fit about 4 such passages.
3. **13 of 32 companies also appear in training** (AMD, Amazon, American
   Express, CVS, Coca-Cola, Costco, General Mills, JPMorgan, J&J, Microsoft,
   Netflix, Nike, Walmart), but from 2023 filings, while FinanceBench uses
   earlier ones. Results are reported for overlapping and non-overlapping
   companies separately to show this does not inflate scores.
4. **Two evaluation modes:** with the gold evidence given as sources (tests the
   model alone), and with retrieved sources (tests the full RAG system).
