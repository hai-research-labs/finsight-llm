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

## Test sets for A1

The tests so far ask for items of the whole company, which the app looks up in SEC data. The new questions ask for
what lies beyond them. `scripts/build_breakdown.py` builds two sets with the same rules and different wording.

| Kind | Example | Where the right answer comes from |
| --- | --- | --- |
| Part | Revenue of one segment, product or region | The tags inside the report, with no model involved |
| Ambiguous | A segment's sales, given with and without sales to other segments | Both figures; an answer must name both or ask |
| Discussion | "Outside steel shipments" in the management discussion, which carries no tags | The table, read by row and by the year above the column |

| | Development set | Final test |
| --- | --- | --- |
| Purpose | Finding faults; may be read | One run, when the release is ready |
| Companies | The 42 known test companies | 58 that no training data, test or library here contains |
| Questions | 517 (300 part, 21 ambiguous, 196 discussion) | 508 (394 part, 20 ambiguous, 94 discussion) |
| Chosen by | Fixed list | A secret random number, from the 1,500 largest companies |
| Reports | Fiscal 2025 and 2026 | Filed from April 2026 on |

**Keeping the final test unseen**

1. The script prints and saves only counts. The questions go into one file whose SHA-256 is published in `docs/final-test.json` before any result.
2. A company is compared by SEC number, ticker, name and earlier names. Companies whose first 10-K is from 2022 or later are left out,
   because a young SEC number can be an old company under a new one.
3. Every question is compared with all training examples: the company, the report, the question's words, and the figure together with the
   company's name. The script stops if anything is found. For the development set nothing was found in 22,057 examples. As a control, 60
   questions taken from the training data were all recognised by their words, and 54 also by their figure; the other six have fewer
   than four digits, which are too common to compare.

**Review of the discussion questions.** All 196 were compared with the tables printed in the reports. Every figure was right, but 28 questions (14%)
could not be answered without seeing the table, such as "net income" from a table that covers only the companies that owe Linde's debt. Each question now
names the group of companies, the basis (adjusted, per share, per barrel), the total or the heading that its table is about, and "at the end of" the year for a balance.

**Check of the tagged figures.** 50 of the 300 questions on a part, at least one for each company, were compared with the tables printed in the reports. All 50 figures
were right. One name was not the report's own: ServiceNow's tag says "License and Service" where the report prints "Subscription". Questions whose segment, product or
region has another name in print are therefore not scored, in both sets. In the development set these are 15 of 517.

**How it is scored.** `scripts/eval_breakdown.py` asks the questions as a visitor would, from the 42 reports they were made from. An answer is right with the right
figure, unit and sign; an ambiguous question needs both figures. Each failure gets the first stage that went wrong: reading the question, search, model, calculator or
check. A right answer that is counted as wrong is found by reading the failures, not by a rule.

**Starting point.** The version before step 3 answered 502 development questions on 2026-12-26 (15 more are not scored, because the report prints another name for the part).

| | Questions | Right | Wrong | Withheld by a check | Not answered |
|---|---|---|---|---|---|
| Segment, product or region, tagged in the report | 285 | 93 (33%) | 23 | 9 | 160 |
| Management discussion | 196 | 82 (42%) | 35 | 12 | 67 |
| Name with two figures | 21 | 0 | 4 (one figure of two) | 0 | 17 |
| **All** | **502** | **175 (35%)** | **62** | **21** | **244** |

Of the 237 answers shown, 175 are right (74%). Of the 327 others, 159 fail in the search, 132 in the model although it had the figure, 15 are right answers that a check
withheld (one of them with a misread digit), 15 have the right number with a wrong unit or sign, and 6 were taken for another question.

These numbers contain 19 corrections from reading the failures and the right answers. The scoring rule now accepts a calculated 11.2% where the report prints 11% (4 answers).
Fifteen answers in the discussion have the right number and an invented unit, such as "$88 million" for 88 million rental car days, or the wrong sign. The rule cannot see this,
because a figure "as printed" has no unit in the question set. They are counted as wrong by hand, and a later version must be read in the same way.

The 530 known number questions gave 433 right (82%), against 429 in the earlier run with the same model. All times and answers are from the laptop's GPU.

**Limits.** Figures of the discussion are read only from plain tables, so text and complex tables are not covered. The wording rules were made
from the 28 cases, so some questions of the final test can still be unclear. Nobody may open it to look, and it is reported with this limit.

**Fixed before the first run.** The final test was sealed with commit e68f51e. One rule came right after it: no question is made from a row that stands in two
tables of a report with different figures, unless the tables have names that tell them apart. The sealed file is not replaced. When it is run, questions that
this rule would leave out are not scored, and their number is reported. In the development set the rule concerned one of 196 discussion questions.

A second rule came later: a year that ends in January is now named as the company names it. In the sealed file it still has the calendar year it ends in, so
questions on companies that name it otherwise are not scored for either version, and their number is reported.

**Rules for the one run of the final test**

1. Before the file is opened, its companies are compared again with everything used since (library, user tests, questions tried by hand). Only the count is printed.
2. The release and v0.5.6 answer it in the same run, because "not fewer answers than before" needs both.
3. Tagged and discussion questions get separate scores. The app will answer the tagged ones from the same tags that the right answers come from, so a fault of the reader
   would count as right there. Only the discussion questions are an independent test.
4. Each score is given with its 95% range. With 94 discussion questions a score of 95% is known to about 4 points, so "not decided" is a possible result.
5. Figures from the notes are covered only for goodwill, segments and the like. The test says nothing about others.
