# Engineering log

Problems found while testing the system end to end, what caused them, and how
they were fixed. Newest first. Each entry links the problem to a test, so the
same bug cannot come back silently.

Paths in an entry are those of its date. On 2026-12-24 the modules moved into `sec/`, `checks/`, `ops/` and `evals/`
(for example `sec_items.py` became `sec/totals.py`), and version numbers left the file names: `sft_v2.py` is now `data/questions.py`,
`build_sft_v2.py`, `build_sft_v3.py` and `build_sft_sw.py` are `build_sft_corpus.py`, `build_sft_distilled.py` and
`build_sft_show_work.py`, and `training/configs/` keeps one file per model. Earlier versions are in the git history.

## 2026-12-26 · "New chat" seemed to be gone, and no test could have told

**Found by.** The owner, on staging.
**Symptom.** The New chat button was not on the page after a deployment.
**Causes.** (1) The button was hidden until the first question, so on an empty page it looked removed. (2) No test used the pages. The unit tests check answers and that each page loads; New chat had been
tried by hand only. If a later change had really removed it, every check would have passed.
**Changes.** The button is always visible, and grey while there is nothing to clear.
Browser tests use every page on three screen sizes, on each pull request; a failure stops the deployment. Integration tests start the whole app
as the server does and ask it about figures, tables, ratios, parts and follow-ups, on the page and over MCP. The release script of the server runs against a stand-in for Docker: broken release, rollback, full disk.
[testing.md](testing.md) lists the edge-case, whole-app and user tests of each feature and each closed issue, and `test_feature_list.py` fails when something new is not on it.
**Found by the new tests.** The MCP server that runs on a user's own computer (`mcp_server.py`) answered without the SEC data: no ratios, no figures of segments and products, and never the label "SEC verified",
although its description promises it. The public address `/mcp` was not affected. Both now build the answering service with the same function (`build_service` in `api.py`).
The browser test then stopped its own pull request: on a phone with a wide font the response-time table made the Performance page wider than the screen. It passed on the
development machine, whose font is narrower. The headings of that table now wrap, and every page is also measured with a wide font.
**Limits.** The tests use a stand-in for the language model; `scripts/user_tests.py` asks the real one on staging. How a page looks is still judged by a person.
**Tests.** `tests/browser`, `tests/integration`, `test_feature_list.py`.

## 2026-12-26 · "CVS Health Services segment" showed the product line "Services"

**Found by.** The audit of PR 130, on staging.
**Symptoms.** (1) "CVS Health Services segment revenue 2023" gave $12,293 million, marked as SEC verified. That is the product line "Services", not the segment "Health Services". (2) "Walmart US net
sales for the year ended January 31, 2024" went to the model, which gave the figure of another year. (3) "iPhone unit sales" gave dollars. (4) "Verizon Business revenue" found nothing.
(5) While one report was downloaded, questions about other reports waited.
**Causes.** (1) "CVS Health" was removed as the company's name, which left only "Services". The word "segment" was then ignored, because no segment had that name. (2) A written date was not read, so its
month and day did not fit any part. (3) "unit" and (4) "business" counted as words without meaning. (5) One lock covered every question.
**Changes.** (1) When the question names a kind (segment, product, region), only that kind can answer. The last word of the company's name can also begin the name of the part; when both readings fit,
the page asks which one is meant. (2) The date is compared with the last day of the year in the report, so it does not matter how the company names the year. (3) "unit" is left out only in
"business unit". (4) A part can be called "Business". (5) Only downloads and the first reading wait for each other, which keeps the memory low.
**Tests.** `test_parts.py`, and two questions in `scripts/user_tests.py`.

## 2026-12-26 · Part figures on staging: "IPhone", AWS without Amazon, and two figures with one note

**Found by.** About 30 questions on staging with reports downloaded from the SEC, after the step above was merged.
**Symptoms.** (1) The answer began with "IPhone revenue". (2) "What was AWS revenue in 2024?" found no company. (3) "Walmart U.S. net sales" showed $485,599 million and $482,975 million with
the same note, so a reader could not tell them apart. (4) "How did iPhone sales grow" was changed to "How did iPhone sales growth".
(5) The operating loss of Meta's Reality Labs was written "$-19,193 million".
**Causes.** (1) The first letter was always made a capital. (2) A company was found only by its own name. (3) Walmart tags both the total revenues and the net sales of a segment, and the note did
not say which. (4) The spelling correction took "grow" for a misspelt "growth".
**Changes.** (1) A name with its own capitals keeps them. (2) A few brands that belong to one company (`BRANDS` in `rag/retriever.py`) name it when the question names no company.
(3) The note adds the report's word for the item: "Net sales" or "Total revenues". (4) "grow", "earn" and "product" are left alone.
(5) The minus sign stands before the dollar sign.
**Speed.** The first question on a report took 2 to 9 seconds on the server, a later one a few milliseconds.
**Limits.** A figure that the report gives only for a part within a part has no answer yet, for example Emerson's sensors within Intelligent Devices. The 321 test questions of the entry
below hold no such case, because they were made from the figures that this step reads.
**Tests.** `test_parts.py`, `test_retriever.py`, `test_normalize.py`, and two questions in `scripts/user_tests.py`.

## 2026-12-26 · "From 2020?" after a growth question gave the growth of 2020

**Found by.** The audit of PR 129.
**Symptom.** After "Adobe revenue growth in 2025", the follow-up "from 2020?" showed 15.2%, the growth from 2019 to 2020, marked as SEC verified. The visitor asked for 2020 to 2025.
**Cause.** A year after "from" was taken as the first year of a change only when the follow-up itself had the word "growth".
**Change.** `rag/followup.py` also looks at the question before: after growth, or after figures of several years, "from 2020?" moves the first year and keeps the last one.
"Growth from 2024 to 2025" counts as a question about 2025, so "the year before" works after it. "How much did Adobe revenue grow from 2020 to 2024?" and "average revenue growth" now get the three choices too;
before, they went to the model and were withheld after about 30 seconds.
**Tests.** `test_followup.py`, `test_formulas.py`, and two questions in `scripts/user_tests.py`.

## 2026-12-26 · Segment, product and region figures come from the report's tags

**Why.** The app answered 93 of 285 questions about a segment, product or region (33%). In 109 of them the search had not found the figure, and in 76 the model had it but did not
find the right cell. The SEC's data file has only figures of the whole company ([#118](https://github.com/hai-research-labs/finwren/issues/118)).
**Change.** The report itself tags these figures with the item, the period and the part. `sec/parts.py` reads the tags, names each part as the company does, and finds the figure without the
search and the model. A report is downloaded and read when it is first asked about, and its figures are kept beside the database, so the library does not have to be built again.
**When it does not answer.** Every word of the question must belong to the item or to the part. "Steel mills cost of sales" and "sales growth in Japan" go to the search as before. "Steel" at Nucor fits several
parts, so the page asks which one. When a report gives a part in two ways, with and without sales to other segments, both are shown with their meaning.
**Result.** All 300 clear and 21 ambiguous development questions are right, also in six other wordings of the 300. None of 623 questions about whole companies is taken for one about a part. These right answers come
from the same tags, so this shows that questions are read correctly, not that the tags are. The tags were compared with 50 printed tables before ([data.md](data.md#test-sets-for-a1)).
A stored report answers in about 2 ms; the first question on a report also waits for its download and about a second of reading.
**Found on the way.** The legal ending "/ MA" with a space was kept in a company's name, so "Vertex Pharmaceuticals" was not removed from the search words.
**Limits.** Reports before 2019 have no such tags. Where the tag has another name than the table ("License and Service" for "Subscription" at ServiceNow), the search answers. One year at a time.
**Tests.** `test_parts.py`, and five questions in `scripts/user_tests.py`.

## 2026-12-26 · Ulta Beauty's fiscal 2025 showed the figures of its fiscal 2024

**Found by.** Reading the first A1 results ([#126](https://github.com/hai-research-labs/finwren/issues/126)).
**Symptom.** "Ulta Beauty net income in fiscal 2025" gave $1,201 million, marked as SEC verified. Ulta reports $1,153 million for the year it calls fiscal 2025.
**Cause.** The app named every year by the calendar year it ends in. Ulta's year ended on January 31, 2026 and is called 2025 by Ulta; Walmart's ended on the same day and is called
2026 by Walmart. This was the known limit of 2026-12-24.
**Change.** Each 10-K files the name of its year. For years that end between January 8 and March 7, `sec/fiscal.py` takes the name that most of the company's latest five 10-Ks use; one report is not
enough, because some file a wrong name. The filing labels, the SEC figures and the checks use it. On the SEC data of 76 companies six have such years, and only Ulta Beauty and Ross
Stores change; Best Buy, Walmart, NVIDIA and Autodesk keep their names. For all six the answer now says when the year ended.
**Library.** Ulta's report is held as fiscal 2022 (it was 2023). Its text and embeddings are unchanged.
**Effect on the tests.** FinanceBench calls that year 2023, so its two questions on Ulta's 10-K ask for a year that Ulta names 2022; retrieval is scored with the right report
(`FINANCEBENCH_YEARS`). The rule for the sealed test is in [data.md](data.md#test-sets-for-a1).
**Known limit.** "The year ended January 31, 2026" is still read as fiscal 2026, so for Ulta it is not answered. No wrong figure is shown.
**Tests.** `test_fiscal.py`, and two questions in `scripts/user_tests.py`.

## 2026-12-26 · Measuring where an answer goes wrong

**Why.** Before segment, product and region figures are looked up in the reports' tags (step 3 of A1), the starting point must be known, and also why answers fail. Only
failures of the model would be a reason to train it.
**Change.** `scripts/eval_breakdown.py` asks the development questions with the search, checks and SEC data of the site, and `evals/diagnosis.py` names the first stage
that failed. The passages and the model's own words are kept, so that every failure can be read. A stopped run can go on.
**First version of the search check.** It asked for every word of the segment's name in the passage. CSX prints "Rail" for its segment "Rail Operations" and many reports print
"U.S.", so 16 of 158 failures were blamed on the search although the figure was there. Half of the words are now enough, and "U.S." counts as United States.
**First run.** 502 questions, 175 right (35%); the table is in [data.md](data.md#test-sets-for-a1). Almost all wrong answers are real figures from the passages, but of another year, segment
or total. In 109 of 285 questions about a segment, product or region the passages did not hold the figure, and in 76 more the model had it and did not find the right cell.
**Second correction of the search check.** It took any rounded number for the figure, so a "3" somewhere in the table stood for $2,834 million, and 39 failures were blamed on the
model instead of the search. A rounded number now needs three digits, or two with its unit.
**Seen on the way.** The check against SEC data compares a part with the company's total ("Distribution and transportation, capital expenditures") and withheld 10 right answers.
**Tests.** `test_diagnosis.py`.

## 2026-12-26 · Ratio tables linked to the wrong report

**Found by.** An outside review, as a possible fault ([#115](https://github.com/hai-research-labs/finwren/issues/115)). Reproduced on staging.
**Symptom.** In "Boeing return on assets from 2017 to 2018", the row for 2017 linked to the 10-K filed in 2019, but 9.0% was calculated from the one filed in 2018. In saved SEC
data 390 of 676 rows had such a link. The percentages were right; in 11 rows a reader recalculating from the linked report would get another one.
**Cause.** The inputs of all years were kept in one dictionary by item and year. The total assets of 2017 are an input for 2017 and 2018, and the later row replaced them.
**Change.** Each row keeps its own inputs, and its date and link come from them.
**Tests.** `test_ratios.py`, with a figure that is restated a year later.

## 2026-12-26 · Two companies, and growth over several years

**Found by.** The same review ([#116](https://github.com/hai-research-labs/finwren/issues/116), [#117](https://github.com/hai-research-labs/finwren/issues/117)).
**Symptom.** "Compare Microsoft and Apple revenue in 2025" waited 27 seconds for "Insufficient verified data". "Apple revenue growth from 2024 to 2026" was left to the model.
**Change.** `rag/companies.py` recognizes a question that puts companies side by side and offers the question for each one. For growth over more than two years the page asks which is
meant: over the whole period, in each year, or the yearly average (CAGR). All three are calculated from SEC data. A change in a margin over several years is one difference
and is answered at once.
**Limits.** A question that only mentions a second company is left alone, and so is a comparison worded in a way the rules do not know. Comparing companies itself comes later (A3).
**Tests.** `test_companies.py`, `test_formulas.py`, `test_ratios.py`, `scripts/user_tests.py`.

## 2026-12-26 · A follow-up showed the growth of the wrong year

**Found by.** The audit of the change below, on staging and before a release.
**Symptom.** After "Adobe 2025 net sales", "growth from the previous year" showed the growth of 2024 (10.8%), marked as SEC verified. The figure was right for the
year shown, but the question was about 2025. Also, after "margin?" or "debt 2021" the next follow-up got "Company not found" again.
**Cause.** (1) "The previous year" was always replaced by that year, also where it only names what a year is compared with. (2) The rules did not accept a question that
they had completed themselves when its item is not in the SEC data.
**Change.** After from, over, versus and similar words, growth now runs from the earlier year to the year of the question before ("from 2024 to 2025"). "Net income over the
previous year" is left alone, since it asks for a change. A question made only of finance terms can be continued from.
**Tests.** `test_followup.py`, `scripts/user_tests.py`.

## 2026-12-26 · Short follow-ups lost the company

**Found by.** The owner: after "adobe 2017 and 2025 net income", the question "2020 income?" got "Company not found".
**Cause.** Two faults. (1) The rules knew "net income" but not "income" alone, and a word they do not know may be the name of a company, so nothing was added.
The same happened to "margin", "growth", "what was it in 2020?", "same for 2020" and "the year before". (2) The page then kept "2020 income?" as the question
to continue from, so even "2020 net income?" failed after it.
**Change.** `rag/followup.py` reads a short name by the item before it: "income" is operating income after operating income, and net income otherwise. "Margin" after
revenue stays open, and the page asks which one. Items outside the SEC data ("debt 2020", "main risks") are completed too when every word is a finance
term, so that none can be a company. The server now returns the question to continue from (`carried`): a remark such as "why did it fall?" no longer ends the chat's
subject, but "Tesla revenue 2025" does, so "2024?" after it cannot turn into Adobe. "New chat" stood in the heading, out of view while reading; it is now above the question box.
**Review.** About 1,000 questions with 60 company names, many made of ordinary words, were tried after a question about Adobe. "Growth Capital revenue" and
"Liquidity Services revenue" became questions about Adobe; such words now stop the completion, and also end what was before.
**Limits.** "Why did it fall?" itself is still not answered (A4), nor are "compare with 2020" and "last 5 years".
**Tests.** `test_followup.py`, `scripts/user_tests.py`.

## 2026-12-25 · Test questions beyond the standard items

**Why.** The 530 number questions ask for items of the whole company, which the app checks against SEC data. Segments, products, regions and the
management discussion are not in that data, so neither the faults there nor a gain could be measured. This set comes first in A1 ([data.md](data.md#test-sets-for-a1)).
**One name, two figures.** Sherwin-Williams reports $3,166.4 million for its Consumer Brands Group and also $8,554.6 million, which includes sales
to its other segments. A question for "the revenue" of that segment has two right answers. Such questions are kept as their own kind and not scored as if one were wrong.
**Label from another table.** The report's words for a tag can come from a note on another subject: Danaher's tag for the United States is called
"U.S. Pension Benefits". Countries now keep their own name, and labels about pensions, costs or remainders are not used.
**Share read as an amount.** The first version of the table reader counted along the row. In "2025 | % of sales | 2024" it took the share of 2025 for the amount
of 2024. A second reading by position found this in 175 of 3,509 figures. The reader now takes the figure below the year's heading, and nothing if there are two.
**Tons read as dollars.** Nucor's "Rebar fabrication sales" are tons in the discussion, while the notes give revenue for the same words. Rows whose words the statements and notes also use are left out.
**Right figure, unclear question.** A review of all 196 discussion questions found every figure right and 28 questions unclear, because a row lost what its table is about.
Norfolk Southern's "diluted earnings per share" is $11.85 adjusted and $11.57 as reported. The questions now name the table's scope and basis. The first version of this rule
called Paychex's operating margin of 38.6% adjusted, although the adjusted one stands below it (43.2%); a table that marks its adjusted rows itself no longer gets the word.
The second reading of the 28 left one unclear: Stryker lists "Product line exits" under two charges ($37 and $55 million). The question now names the charge from the
sentence above the table, and a row that two tables share is left out if nothing tells them apart.
**Tests.** `test_breakdown.py`, `test_leakage.py`, `test_build_breakdown.py`, `test_inline.py`.

## 2026-12-25 · A push that seemed to be stuck

**Found by.** The owner: `git push` showed nothing for minutes. This time git was waiting for the sign-in to GitHub, but the test run before each push is just as silent.
**Change.** The hook now says that all tests are running. A test that hangs for two minutes ends the push with an error instead of blocking it.

## 2026-12-25 · A year without its own report was looked up in older ones

**Found by.** The user tests on staging: "and Nike?" after "Boeing revenue in 2022" got no answer.
**Symptom.** "Nike revenue in 2022" was answered ($46,710 million, SEC verified), but "Nike revenue in fiscal 2022" was withheld.
**Cause.** The library holds Nike's reports for 2018, 2019, 2021 and 2023, not for 2022. For a missing year the search looked in all of them, and the word "fiscal"
was enough to put passages of 2018 and 2019 first. Those cannot hold a figure for 2022, so the checks withheld the answer. No wrong figure was shown.
**Change.** A 10-K shows the income statement of three years. For a missing year the search now takes the report of the next year, then of the year after, and
all reports only if neither is held.
**Effect.** 42 missing years between the reports of 18 library companies are now read from a later report. A question whose year has its own report is searched as before. Of the
saved questions of FinanceBench (112), the wording test (522) and the user tests (39), none gets other passages, so their results stay as they are.
**Limit.** A balance sheet covers two years. If only the report two years later is held, a balance sheet figure is not in it and the answer is still withheld.
**Tests.** `test_a_missing_year_is_read_from_the_next_report`, `scripts/user_tests.py`.

## 2026-12-25 · Follow-up questions in one chat

**Problem.** Each question was read alone. After "Adobe 2026 net sales", "ok adobe 2025" or "and in 2024?" had lost the item or the company.
**Change.** The page sends the previous question along, as it was understood, and `rag/followup.py` adds the company, the item or the years that the new
one leaves out. This is done by rules, without the model, so it takes no extra time and the same words always give the same question. The page shows the
result as "Interpreted as". Checks, stored answers and search all use the completed question. The server stores no conversation; it lives in the browser tab until
"New chat" or until the tab is closed.
**Limits.** A question with a word the rules do not know is left as it is, because the word can be a company that is not in the list: "Tesla revenue 2025" must
not become a question about Adobe. A question that names another company and an item but no year gets no year from the one before, unless it begins like a follow-up
("and Microsoft net income"). Follow-ups about text, such as "why did it fall?", are not covered yet (A4 in `docs/product.md`).
**Review.** About 1,700 follow-ups were tried before release. "NOW net income" (ServiceNow) and "特斯拉 net income" (Tesla) became questions about Adobe, a
quarter became the full year, and "New chat" brought the old chat back while an answer was under way. A word in capitals that is also a ticker, an unknown
script and an earlier question that is not read completely now stop the completion.
**Tests.** `test_followup.py`, `scripts/user_tests.py`.

## 2026-12-25 · Asking about Adobe 2025 and 2026

**Found by.** The owner, on the staging and live sites, from a phone and a laptop.
**Nothing asked.** "adob 2025" and "ok adobe 2025" name a company and a year but no item. The report was searched for these words and the reply was a
refusal. The page now asks what the visitor would like to know and offers three questions. The rule fires on none of 7,824 saved questions.
**Year not filed yet.** "Adobe 2026 net sales" was answered with "not in the source", although no 10-K for fiscal 2026 exists. When a standard figure is asked
for a year after the last 10-K, the page now says which report is the latest and offers the same question for that year.
**Apostrophes.** Phones type a curly one, and "Adobe\u2019s revenue in 2025" was then not recognised as a standard item, so it got no comparison with SEC data.
Words in other scripts were skipped, so "Netflix \u4e2d\u56fd revenue" (China) was read as the revenue of the whole company. Both were found in review and are fixed.
**Company list.** A company added on another device showed up only after a reload; the list is now read again when the visitor returns to the page. Staging and
live keep separate libraries, so a report added on one is not on the other.
**Dark mode.** Scrollbars stayed white; the pages now declare both colour schemes.
**Tests.** `test_service.py`, `test_series.py`, `scripts/user_tests.py`.

## 2026-12-25 · What a first-time visitor reads on the chat page

**Found by.** An outside review of the live and staging pages ([#107](https://github.com/hai-research-labs/finwren/issues/107)).
**Changes.** (1) The tagline said "Enterprise-grade", which claims more than is shown; it now says "Answers from SEC filings you can verify." (2) The
examples were three single figures and an investment question that is declined. They are now a figure, a ratio, several years and a growth rate. (3) The hint
said to ask about one year at a time, although standard figures can cover several. (4) How long a question may be kept is said beside the question box, not
only on the Performance page. It is about five weeks: traces older than 30 days are deleted once a week. (5) The share of answered questions names what it is a share of; requests turned away by the rate limit are not part of it.
(6) Staging shows "Staging" and its version beside the name (`FINSIGHT_SITE_LABEL`). It appears once this version is live, because the server takes its
service settings from the live release.
(7) On a phone, the diagram of the Architecture page and a table on the Integrations page made the whole page wider than the screen; they now scroll inside
their box. The other pages fit.
(8) The longer examples and hint left the answers 79 px of height on an iPhone 13 (145 before), found by asking a question on staging; until then only the
width had been measured. The examples now disappear after the first question, the conversation has its own height on small screens (412 px there), and a
long answer is shown from its start instead of its end, also when the page is reloaded.
**Open.** Tables in the quoted passages, and a link from each passage to its 10-K.
**Tests.** `test_brand.py`.

## 2026-12-25 · The calculator ignored units, and inputs without letters

**Found by.** An outside review that called the number checks brittle, tried out on made-up and on saved answers.
**Units** ([#104](https://github.com/hai-research-labs/finwren/issues/104)). The calculator read only the digits of an input. "$300 million" divided by
"$1.2 billion" gave 25,000.0% instead of 25.0%, and this was shown, because both inputs are in the report. In a saved FinanceBench answer, inputs in
millions and a result in billions gave "$8,738.00 billion"; the comparison with SEC data stopped that one. Inputs are now brought to one unit, and an
amount to the unit written after the answer. When the unit is not clear, or one dollar amount has a
unit and another has none, or a unit is written short ("$1.2B"), there is no result.
**Letters** ([#105](https://github.com/hai-research-labs/finwren/issues/105)). The model is asked to write "A = Net income, FY2026: $10,088 million", but
sometimes leaves out "A = ". Its calculation was then withheld. Such inputs are now read and checked like the others. An item that two inputs share, such as
the revenue of two years, must be written with its year in the formula. Before, the last one was taken for both.
**Effect** on the saved answers of the released model to the held-out questions: 32 were withheld as bad calculations, and 29 of these can now be read. 25
have the right result and 4 a wrong one. The comparison with SEC data withholds all 4, and 1 of the 25, whose capital expenditure is not the filed one.
This holds only while the SEC's data can be reached; without it the 4 would be shown as "not SEC verified". All 29 are ratios or differences that the entry
below now answers from SEC data first, so the change matters for questions which that does not read.
**User tests.** On Windows, Python can find an expired certificate in the system's list and refuse a valid site; the script now uses certifi's list where it is
installed. A wrong answer that is withheld and replaced by the filed value, as for Boeing's loss of 2022, counts as right.
**Tests.** `test_calculator.py`, `test_user_tests.py`.

## 2026-12-25 · Ratios are calculated from SEC data

**Problem.** A ratio such as inventory turnover needs three figures from two statements. The search missed one of them, or the model took one from the
wrong row or year, although companies file most of these figures as data ([#91](https://github.com/hai-research-labs/finwren/issues/91)).
**Change.** `sec/formulas.py` reads which formula a question asks for, and `sec/ratios.py` computes it from the filed figures, without the model. It
covers 22 named ratios, growth, averages and yearly growth rates (CAGR), sums and quotients of standard items, and a ratio over several years as a table.
A definition in the question is followed as written. The page shows the inputs, the formula and the 10-Ks.
**Strict reading.** Every word must be an item, an operator or empty of meaning. Otherwise the report is read as before. "Average inventory in 2022" (over
which years?) and "footwear gross margin" get no formula. A missing input gives no result, and growth from a loss is not calculated.
**Results of the calculation alone** (not of the whole system, which is still to be run):

| Questions | Read as a formula | Right |
|---|---|---|
| FinanceBench, 33 that need a calculation | 33 | 33 |
| Held-out test, 356 that need a calculation | 356 | 356 |
| Wording test, 125 ratio questions without typing errors | 125 | 125 |
| 36 new questions about held-out companies, freely worded | 18 | no wrong reading found |

The first row proves little: these questions were read while the code was written. The reference answers of rows two and three come from the same SEC data,
so they test the reading of the question, not the data. For the data, about 780 inputs of 42 companies the code was not written with were looked up in the
text of their 10-Ks. All but one are there; the exception (Nucor's income tax) is missing from our extracted text.
**Found by a second review, before release.** (1) Growth of a difference lacked brackets, so free cash flow growth came out as billions of percent. The
first tests compared which figures a formula needs, not its value. (2) A word in brackets, as in "gross margin (China)", was dropped, and words such as
"us" and "not" were allowed around the question, so the whole company's figure was given. Only known abbreviations and whole phrases are allowed now.
(3) A 10-K can hold a balance of another day; only balances of the day the fiscal year ends are used. (4) A payout or tax rate on a loss gives no result.
(5) "For the year ended January 1, 2023" is fiscal 2022 at Johnson & Johnson and was read as fiscal 2023. The date is now kept and compared with the
filed periods. (6) "Gross margin in dollars" asks for the gross profit and no longer gets a percentage.
(7) "2022-12-31" was read as 2022 minus 12 minus 31. A number that is left in the question now means that there is no formula.
**Found on the way.** Nike files its inventory only as finished goods, and General Mills only its receivables as a whole; both are now read. On a phone, the
table over several years was wider than the screen.
**Tests.** `test_formulas.py`, `test_ratios.py`, and nine questions in `scripts/user_tests.py`.

## 2026-12-25 · Two gaps in the held-out test

**Found by.** An outside review of the training pipeline, confirmed in the code and in the saved answers.
**Units.** `number_match` compares numbers without their units. For "$142 million" the answer "$141,871 thousand" was scored wrong
([#102](https://github.com/hai-research-labs/finwren/issues/102)). A second score, `value_match`, compares amounts:

| 530 number questions, right passages given | as asked | by value |
|---|---|---|
| fine-tuned Gemma 4 E2B | 429 | 445 |
| Gemma 4 E4B, untrained | 432 | 433 |
| Qwen3 4B, untrained | 416 | 417 |

By value the fine-tuned model is ahead of Qwen3 4B (64 to 36 questions, p = 0.007); as asked the two do not differ clearly (62 to 49, p = 0.25).
The second score was made after these answers had been seen, so it explains the first one and does not replace it. The questions ask for millions, so an answer in thousands does not fully do what was asked. On FinanceBench the released search
has 21 of 51 right as scored so far, and 24 by value.
**Partial figures.** Questions for which the passages hold only some of the figures were left out of the test and of the training data
([#103](https://github.com/hai-research-labs/finwren/issues/103)), so "13 of 93 invented" covers only questions with no figure at all.
`scripts/build_heldout.py --only-partial` now writes them as a separate test, with the names of the missing figures.

## 2026-12-25 · An average of five years was made from three

**Symptom.** "What was Boeing's average revenue from 2018 to 2022?" was answered with $62,351 million, the average of 2020 to 2022. The average of all
five years is about $72,948 million. Found in a review of the live v0.5.4 ([#101](https://github.com/hai-research-labs/finwren/issues/101)).
**Cause.** The year check reads the years from lines such as "Total revenue, FY2021: $62,286 million". The inputs of a calculation start with a name
("A = Total revenue, ..."), and those lines were skipped. The tests used a format that the model does not write, so they passed.
**Fix.** The check reads the inputs too, and the new tests use the model's format.
**Same fault.** "In which year from 2018 to 2022 was Boeing's revenue the highest?" was answered with 2022, the highest of the last three years.
The right year is 2018. Questions for the highest, the lowest or "which year" now need every year of the range, like an average.
**Also.** A list of figures over several years now says which years it has no figure for ([#99](https://github.com/hai-research-labs/finwren/issues/99)).
**Effect.** Of 3,521 saved answers of the fine-tuned models and the live system, 1,033 with a calculation, the check now withholds five instead of
three. All five are wrong. The two new ones are averages of two years made from one.
**Limit.** In 30 of these calculations an input has no year ("Net income, fiscal year"), and the check cannot judge those.
**Tests.** `test_years.py`, `test_service.py`, and three questions in `scripts/user_tests.py`.

## 2026-12-25 · A table over several years could show another item than asked

**Symptom.** Found while testing the change below. "MGM's casino revenue from 2018 to 2022" gave MGM's total revenue, and "Apple's cost of sales from
2018 to 2022" gave Apple's sales, both labelled "SEC verified". The title named the item shown, but the label promised more.
**Cause.** The table looked for a word such as "sales" anywhere in the question. The cross-check of single answers has read questions strictly since
2026-12-25 (the company, the years and empty words are removed, and the rest must be the item's name), but the table kept its own, older word list.
**Fix.** The table now uses the same strict reading, and the second word list is deleted. Words that ask for a table or a look over time ("show me how
revenue developed") are allowed. When the item is not certain, the question goes to the report text, like any other.
**Also.** "Apple R&D" was not recognized without a further word; now it is.
**Tests.** `test_series.py`: 12 questions that are a standard item and 10 that are not. Two questions in `scripts/user_tests.py`.

## 2026-12-25 · The year check withheld some right answers

**Found by.** A second review of the check below, before it was released.
**Faults.** (1) For a range, the check looked only for its first and last year, so a table with a part of "2018 to 2022" was withheld. (2) A year in the
name of an item ("notes due 2030") or in a year-end date ("year ended January 1, 2023" is fiscal 2022) was taken for the year of the figure.
(3) "2018 to 2020 and 2022" lost 2022, and "2022 not 2021" listed both years. (4) "FY18 to FY22" and "2018-22" were not read as ranges.
**Fix.** The years of a question and of an answer are now read in one place, `sec/years.py`, for the table and for the check. If it is not certain which
years are meant, there is no table and the model reads the report. A calculation still needs every year that the question names: a three-year average
of two years is withheld, also when the missing year is in the middle. When the check withholds an answer and the SEC data has the value for the year asked, that value is given.
**Limit.** The check is a safety net for common wordings, not a proof. It can still stop a right answer, for example "5.000% senior notes, 2030".
**Effect.** On the same saved test runs the check still withholds only the wrong answers to one FinanceBench question.
**Tests.** `test_years.py`, `test_series.py`, `test_xbrl_check.py`.

## 2026-12-25 · Figures of a year nobody asked about

**Symptom.** "What was MGM Resorts International's total revenue in fiscal 2001 ans 2022?", asked on staging, was answered with 2022 and 2021.
Nothing said that 2001 was missing.
**Cause.** The library has no MGM report for 2001, and the SEC's figure data starts around 2009. The 2022 report shows 2022, 2021 and 2020 side by side,
and the model took the nearest column. The checks confirmed that each figure is in its passage, but not that its year was asked for. A second fault was
next to it: "in 2001 and 2022", spelled right, was read as a range and would have shown all 22 years.
**Fix.** Several years named in a question are now read as a list, also with a misspelt word between them, and answered from the SEC data: one row for
each year asked, and "not available" where there is no figure. "2018 to 2022" and "between 2018 and 2022" stay ranges. A new check withholds an
answer from the report text when a year that was asked for is missing and another year is given instead.
**Effect of the check.** On the 1,116 answers shown in nine saved test runs it withholds the answers to one FinanceBench question, which were wrong
(143.7% instead of 6.2%). No right answer is lost.
**Also.** "explian" is corrected, like "describe" and "compare". It did not change the answer, but the question shown back looked careless.
**Tests.** `test_years.py`, `test_series.py`, `test_normalize.py`, and the MGM question in `scripts/user_tests.py`.

## 2026-12-25 · A user test before every release

**Why.** Several faults were found by typing as a user does: cut-off names, wrong years, vague questions. The check after a deployment asks only two
clean questions, so it could not find them.
**Method.** `scripts/user_tests.py` now sends 40 questions to a running site and checks what a user would see: the right figure (taken from the SEC's
data), the right label, questions to choose from, or an honest refusal. It covers phrasing, misspellings, calculations, questions that mean something
else than they seem to, pasted text, misuse and odd input. It then checks the pages, the stored answer, the MCP endpoint and that the meter counted
every request and the real model's time. Before, the script saved 39 replies for a person to read. The workflow "User tests" runs it on staging, by hand, before a tag.
**Result on staging, commit 9ba81c9d.** All 50 checks as expected, and no wrong figure shown. One reply is safe but not helpful: "What was Best Buy's net
profit margin in 2019?" is declined, because the model's calculation does not hold. The test accepts that, but no other figure than 3.4%. The meter's
model time agrees with the traces of the answers within 2%, the first comparison with the real model.
**Tests.** `test_user_tests.py` checks what the script counts as a wrong reply.
**Rule.** Each fault that a user finds becomes a case in this file.

## 2026-12-25 · The cost meter, compared with an independent count

**Why.** The meter is the record of what the service costs, so its totals must be right also when requests fail. The tests so far looked at one request at a time.
**Method.** A stand-in model keeps its own account of its time and tokens. Five visitors and some MCP clients send a random mix to a running server,
six requests at a time: new, repeated and shared questions, declined ones, crashes, timeouts and visitors who leave early. Then the two accounts are compared. A second review then looked for cases the stand-in could not show.
**Right from the start.** One row for each request, each under the right visitor, and only one model run at a time.
**Faults found.** (1) A question that timed out was charged only until the timeout, although the model worked on, and its tokens were missing. In the
three trial runs, where timeouts were made frequent, 9 to 19% of the tokens and about a third of the model time were not recorded. (2) A failed run
did not name its model. (3) A request that was cut off by a restart left no row. (4) When visitors deleted their data while a question was being
answered, that row was written afterwards with their id. (5) Old rows were deleted only when the server started. (6) If adding a company failed
unexpectedly, no row was written.
**Found by the second review.** (7) A run that failed after the model had answered lost its tokens, because the cost was read from the finished answer.
(8) A run whose search failed was charged for model time, although the model was never called. (9) If the last write of a row failed, for example because the
database was locked, the cost was lost. (10) Adding a company was recorded without its duration or result.
**Fix.** A row is now written when the request arrives and completed when it ends. That solves (3) and (4): a row left open by a restart is marked
"interrupted", and completing a row never touches the ids. A run that was given up on is completed again when the model really stops (1). Old rows are
deleted once a day (5). The cost is now measured around the model call itself and charged to the request that caused it (1, 2, 7, 8). A row that cannot be
written waits in memory and is written with the next one, or within a minute (9). The row of an added company is completed when its download ends (6, 10). The questions our own
release check asks are now marked "check", so they do not count as visitors. The table did not change, so an older release can still use the database.
**Effect.** In four new random runs of 300 requests, the tokens are equal and the model time differs by less than 1%.
**Known limits.** What an interrupted request had used is not known; `usage_report` prints how many there are. If the model server gives no token counts,
they are recorded as 0 with a warning in the log. A request that is not valid (for example an empty question) has no row.
**Also.** `usage_report` now prints the channel and the totals too.
**Tests.** `test_meter.py`: the comparison runs in CI with two fixed random seeds, and each fault has its own test.

## 2026-12-25 · A year that cannot be meant, and names of three letters

**Symptom.** "obe nt incme 2918", asked on staging, got no suggestion for Adobe. "Adobe net income 2918" ran the model for 17 seconds and was then
declined, without a word about the year.
**Cause.** Words of three letters were never compared with company names, and "nt" is too short for the spelling correction. No rule looked at a year
outside the possible range: the search ignored it and read the company's latest report.
**Fix.** (1) Words of three letters are compared too, except ordinary ones ("the", "oil"). (2) "nt" is read as "net" only before a word such as
"income" or "profit". (3) For a year that cannot be meant, the reply asks "Which year?" before the model runs. It offers the closest possible year
first (2918: 2018), then the years of the company's reports in the library (`suggest_years` in `rag/normalize.py`). It asks only when the
question is about a standard item and names no other year, because "1200 in backlog" is an amount and "founded in 1849" is meant.
**Found while checking.** "American Water", without "Works", was not recognized, so 6 of the 522 questions of the wording test were declined. The name
is now an alias. The published result, 364 of 522, was measured before this and stays as it is until the next full run.
**Effect.** None of the 721 saved test questions is asked for a year. The search returns the same passages for all but the 9 questions about American Water.
**Tests.** `test_normalize.py`, `test_retriever.py` and `test_service.py`.

## 2026-12-25 · A misspelt company is offered to choose, not guessed

**Symptom.** "oeing's net income 2022", asked on the live site, was declined with "None of the companies in the list matches this question".
**Cause.** The spelling correction changes a word only when it is very similar to a company name and starts with the same letter. That is strict on
purpose, because a right figure of the wrong company is worse than no answer. A missing first letter, two swapped letters or a name cut short
therefore found no company, and the reply did not say which one could be meant.
**Fix.** When no listed company is named, the reply asks "Did you mean" and offers the question with each listed name that looks like one of its
words, up to three (`suggest_companies` in `rag/normalize.py`). The visitor chooses, and nothing is filled in. MCP clients get the same list.
**Effect.** For each listed company, every single letter was dropped, every two neighbouring letters were swapped, and long names were cut by two
letters: 449 misspellings. 265 of them were not corrected before; for 264 of these the right company is now offered first. Of 90 other large
companies, only "Morgan" got an offer (JPMorgan).
**Tests.** `test_normalize.py` and `test_service.py`: misspelt names are offered; other companies and ordinary words are not.

## 2026-12-25 · Three faults found by hand on staging, just before a release

**Symptom.** Three questions asked on staging. (1) "What was Boeing's net income in 2022?" was declined, although the live version answered it.
(2) The tip below suggested writing "net income", which the question did. (3) "What was Boeing Co's total revenue in fiscal 2022?" was right but
labelled "not SEC verified".
**Cause.** (1) Not the search: the income statement was the first passage in the new version and the second in the old one. The report calls the
line "Net loss", and with the new set of passages the model found no net income. Asked for the "net loss", the search did miss the statement,
because no rule knew that term. (2) The tip was the same for every declined question. (3) The company list fills in the full name, "Boeing Co". The
name was removed from the question without "Co", and the word left over made the item unreadable for the check. This affected the question that the
page itself proposes for nearly every company.
**Fix.** (1) When the model finds nothing and the question asks for a standard item of one year, the reply gives the value filed with the SEC and
says that it does not come from the passages (`from_sec`). "Net loss" is now a known term in the search and in the check. (2) The tip depends on the
question. (3) The full legal name is removed as a whole. The review of this change found wordings that were read as an item although they ask for something
else, such as "unit sales" and "how did Amazon make its revenue". Words like "unit", "which" and "how" without "much" are no longer skipped, so such
a question gets no value and no label.
**Effect.** The search returns the same passages for all 660 saved test questions. Of the 95 questions of the wording tests' first set that the
model did not find, 91 now get the filed value. They still count as declined, so the published scores do not change.
**Why the tests missed it.** The test questions use short company names, never the text that the page fills in, and hold no net loss. The names of
the company list are now in the tests.

## 2026-12-25 · The rebuilt library reaches the app, and the system figure shows how

**Library.** `INDEX_REVISION=eadfce0` (20,579 passages, 34 companies, 73 filings) is pinned in the Dockerfile. It is the library rebuilt after the
fiscal-year fix, with which the results since 2026-12-24 were measured: Johnson & Johnson's report for the year that ended on January 1, 2023 is
labelled 2022 instead of 2023. The published files were compared with the measured ones by checksum. Before the release both Qdrant collections were
searched for filings added by visitors under the old rule; there were none.
**Figure.** The system design on the Architecture page suggested that the server loads the index from Hugging Face. It now shows that the index files
are copied into the app image when GitHub Actions builds it, and that the model server downloads the model only at its first start.

## 2026-12-25 · Descriptive answers after the search change

The local judge (Ragas with Qwen2.5 7B, entry of 2026-12-23, same questions) on run `rag-search-v3`:

| 61 descriptive questions | Shown | Supported by the passages (shown) | Agreement (shown) | Agreement (all) |
|---|---|---|---|---|
| Before (`rag-xbrl-label`) | 14 | 0.71 | 0.14 | 0.03 |
| After the search change | 22 | 0.74 | 0.22 | 0.08 |
| Same, without the two cut-off answers that are now withheld | 20 | 0.71 | 0.18 | 0.06 |

Better search shows more answers, equally well supported. Agreement with the reference is still low: the model was not trained on such
questions. The last row describes the app as it is now and is the baseline for the text answers of Phase A. The two withheld answers were
judged well (1.0 supported) although their text stopped before the result. The sample is small and the judge is fallible.

**Documentation corrected at the same time.** README and site now show the current FinanceBench results (21 of 51, 19 of 24 shown), both
baselines of the fine-tune (365 as released, 308 built the same way), and "no significant difference" where they said "matches" or "a tie" for
p = 0.85. `training/README.md` described the Llama fine-tune and now describes the released Gemma one. `docs/story.md`, an old draft, is removed.

## 2026-12-25 · Three ways to a wrong "SEC verified" label

**Symptom.** Found in the design review of the labels (entry below), minutes after they were merged and before a live release. (1) "Amazon's US net income"
was answered with the whole company's net income and labelled SEC verified. (2) "Net loss: $3,033 million" was verified for a profit of that
size, and "revenue decreased 30.8%" for a rise. (3) The year filter was ignored, and an answer about 2016 could be verified for 2017.
**Cause.** (1) "us" was on the list of filler words, for "tell us", and the points in "U.S." ended a sentence. Any words in another part of the
question ("In Europe, what was ...") were dropped as well. (2) The sign was only checked when the filed value was negative.
**Fix.** (1) "us" is filler only after tell, give or show. The text around the question may hold only framing words such as "answer in USD
millions"; any other word means that the item is not read, so the answer is labelled "not SEC verified". (2) The sign must agree both ways, in
the wording test too. Money paid out (dividends, capital expenditure) is exempt, because reports print it in brackets. "Net income (loss)"
is the name of a line, not a loss. (3) The filter's year counts as the year asked, and an answer about another year is not verified.
**Effect on the saved answers: none.** The table in the entry on labels and the 12 verified FinanceBench answers stay the same. The test sets
do not ask about a country or a part of a company, which is why they did not show the fault.
**Tests.** `sec/test_asked.py`, `sec/test_xbrl_check.py`, `evals/test_wording.py`. Also a test for the entry below on timeouts: work that fails after the
timeout frees its slot.
**Correction, found in the review of this fix.** The new sign rule read any word for a fall as a minus sign, so "Net income decreased to $3,033
million" was withheld for a filed profit of $3,033 million, next to a message that gave the same value. A fall now makes only growth negative;
a loss or a minus sign counts for every item. No saved answer was affected, but longer text answers would have been.

## 2026-12-25 · A timed-out question no longer lets a second one onto the busy model

**Symptom.** Found in an outside review, before it was seen live. The server answers one question at a time. After 120 seconds the app told the
visitor that it took too long and let the next question in, while the first one was still being worked on.
**Cause.** The answer is made in a thread, and Python cannot stop a thread. `asyncio.wait_for` only stops waiting for it, and the slot was
freed at that moment. The call to the model has its own limit of 120 seconds, so the overlap was usually short: the seconds spent on
search before the call, or a slow SEC download after it.
**Fix** (`run` in `api.py`). The visitor still gets the message after 120 seconds, but the slot and the place in the queue are freed only when
the thread ends. If the answer does arrive late, it is stored for the next time the question is asked.
**Limit.** Work that never ends would hold its slot. Calls to the model (120 s) and to the SEC (30 s) have their own timeouts, which end it.
**Test.** `test_api.py`: with a model that is stuck, the second question waits, a third is turned away, two answers never run at once,
and the late answer is stored. It fails on the code before this change.

## 2026-12-25 · Each answer says how far it was checked, and wrong items are withheld

**Symptom.** After the search change below, 16 wrong answers of the loose-wording test were still shown, 11 of them to everyday questions.
Every figure in them was right, but it answered another question: the equipment a company owns instead of the year's spending on it, or
sales divided by profit instead of profit by sales. The app also called an answer checked when nothing had been compared with SEC data.
**Cause.** The SEC cross-check compared each figure with the label the model gave it, never the result with what was asked.
**Fix.** `sec/asked.py` reads which standard item and year a question asks for. It is strict: once the company, the year and filler words are
removed, only the item's name may be left ("iPhone revenue" is not read as revenue). `check_asked` in `sec/xbrl_check.py` compares the
final figure with the filed value. A mismatch is withheld, and the message gives the filed value. Each answer now has a label, also over MCP:
*SEC verified*, *Found in the filing, not SEC verified*, or *Withheld*. If the SEC cannot be reached, the label is never "SEC verified", and
the answer is not stored, so it is checked again next time. A calculation cut off before its result is withheld too.
**Also found: the test accepted a loss shown as a profit.** Boeing's operating margin in 2022 was -5.3%. The app answered 5.3%, and the
scoring ignored the sign, so it counted as right. The scoring now needs the sign. The tables of the entry below become: 326 right before the
search change and 364 after it, not 331 and 371; 21 and 23 wrong, not 16 and 16. The conclusions there do not change.
**Result**, the new check applied to the saved answers of `wording-search` and `unseen-after` (the model's text is the same, so it was not run again):

| 87 facts | Right, shown | of them SEC verified | Wrong, shown before | Wrong, shown now |
|---|---|---|---|---|
| formal | 66 | 66 | 2 | 0 |
| short | 64 | 64 | 3 | 0 |
| ticker | 72 | 72 | 3 | 0 |
| everyday | 51 | 51 | 12 | 0 |
| typo | 56 | 46 | 2 | 0 |
| chatty | 55 | 55 | 1 | 0 |
| everyday, second set | 25 | 0 | 11 | 11 |

No right answer was lost. **These zeros are not independent evidence:** the test takes its reference values from the same SEC data as the check, and the
words of the first six rows were known when the check was written. They show that the questions are read correctly.
**Independent check, FinanceBench** (own reference answers, run `rag-search-v3`): 12 of the 24 number answers shown are SEC verified. Ten are
scored correct. The other two are correct and lose to the scoring: $381.6 million against $382 million, and $4,625 million against
$4.60 billion. The two answers that are really wrong are labelled "not SEC verified". One cut-off answer is now withheld: 19 of 24 are scored correct (19 of 25 before).
**Limit.** The second everyday set was not used to choose words, and none of its phrases is read, so its 11 wrong answers of 36 are still shown, all with the
label "not SEC verified". Seven of them answer a reasonable reading of the question (the rise in sales in dollars instead of percent, or operating income for
"how profitable"). The label tells the reader to check; it does not make the answer right.
**Tests.** `sec/test_asked.py`, `sec/test_xbrl_check.py` (each label, and the SEC out of reach), `checks/test_calculator.py`, `evals/test_wording.py`.

## 2026-12-24 · Search without the company's name, and in everyday words

**Baseline of the loose-wording test** (`wording-baseline`: 87 facts in six wordings, RTX 2080, after the fix of the SEC totals below):

| Wording | Right | Wrong | Declined | Right only when formal | Right only in this wording | p |
|---|---|---|---|---|---|---|
| formal | 57 | 2 | 28 | | | |
| short | 60 | 1 | 26 | 5 | 8 | 0.581 |
| ticker | 70 | 2 | 15 | 8 | 21 | 0.024 |
| everyday | 34 | 7 | 46 | 28 | 5 | < 0.001 |
| typo | 54 | 3 | 30 | 12 | 9 | 0.664 |
| chatty | 56 | 1 | 30 | 9 | 8 | 1.000 |

Of 347 answers shown, 331 are right (95%). The 16 wrong ones: 8 name a neighbouring figure (all cash including restricted cash,
the stock of equipment instead of the year's spending, Netflix's technology line for research), 7 are ratios with a wrong
input, and 1 gives sales instead of growth. The main loss is declining: 175 questions, 132 of them because the model found no answer in its passages.
**Cause.** (1) The search looks only in the filings of the company asked about, but its name was still a search word. It favoured
the passages that repeat the name (cover page, legal notes). A ticker is rarely printed in the text, so ticker questions did best.
(2) "How much did it spend on property and equipment" shares few words with "purchases of property, plant and equipment".
**Fix** (`rag/retriever.py` and `rag/query.py`). The name is left out of the keyword search, and seven everyday phrases add the
report's own words. In the tables below, v2 is the search before this change and v3 the one after it.
**Result of the search alone** on the filings of the 42 held-out companies: share of questions whose answer is in the four passages the model reads.

| Wording | Questions | v2 | v3 |
|---|---|---|---|
| formal | 1,431 | 64.4% | 71.4% |
| casual | 1,431 | 64.9% | 81.8% |
| typo, corrected | 1,431 | 57.7% | 78.2% |
| everyday | 637 | 36.4% | 87.6% |
| everyday, second set | 637 | 38.0% | 63.6% |

The everyday words were written with the first set in view. The second set was written after them and not used to change them, so it
is the fair estimate (run `search-v3`). On Qdrant, the live site's search, 110 questions about 8 companies, keyword search alone, gave
89% and 89% (formal), 75% and 84% (casual).
**Result of the whole app**, same 87 facts (run `wording-search`; right / wrong / declined):

| Wording | Before | After | Lost | Gained | p |
|---|---|---|---|---|---|
| formal | 57 / 2 / 28 | 67 / 1 / 19 | 4 | 14 | 0.031 |
| short | 60 / 1 / 26 | 66 / 1 / 20 | 8 | 14 | 0.286 |
| ticker | 70 / 2 / 15 | 73 / 2 / 12 | 1 | 4 | 0.375 |
| everyday | 34 / 7 / 46 | 52 / 11 / 24 | 3 | 21 | < 0.001 |
| typo | 54 / 3 / 30 | 58 / 0 / 29 | 4 | 8 | 0.388 |
| chatty | 56 / 1 / 30 | 55 / 1 / 31 | 5 | 4 | 1.000 |
| everyday, second set | 20 / 12 / 55 | 25 / 11 / 51 | 6 | 11 | 0.332 |

In the six wordings together, 371 of 522 are right (331 before) and 371 of 387 shown answers are right (96%, before 95%). The 16 wrong ones did not
go down: with more passages found, everyday questions now get wrong answers where they were declined. Seven of the 11 give the stock of
equipment for the year's spending or cash including restricted cash; three divide sales by profit instead of profit by sales.
**FinanceBench went the other way** (run `rag-search-v3`, 51 number questions): 21 correct (24 before), 25 shown, 19 of them scored correct (27 and 22
before). Three questions were lost and none gained (p = 0.25). In all three the passage with the figure is a statement page or a table that
prints the company's name, which used to help. Of the 61 descriptive questions 22 are shown (14 before); they have not been judged yet.
**Tried for the three lost questions, not adopted.** Keeping a quarter, half or all of the name's weight, or merging the rankings
with and without it. Keeping it whole finds the right page for 3 more of the 51 FinanceBench questions, but costs 32 of 1,431 formal
(101 lost, 69 gained, p = 0.017) and 158 casual held-out questions. The parts in between trade one for the other. The larger test
decides, and FinanceBench's drop is reported as it is.
**A trap in the measurement.** The first runs after the change gave exactly the old answers. The terminal still had
`FINSIGHT_SEARCH_PROFILE=v2` from an earlier comparison, so the old search was tested again. Identical results in all 634 answers gave
it away. A switch between old and new code is a second version to maintain; it is now gone.
**Tried and dropped.** Weighting repeated query words in Qdrant as the in-memory search does: no gain on the same 110 questions.
**Tests.** `rag/test_query.py` and `rag/test_retriever.py`.

## 2026-12-24 · Wrong totals in the multi-year SEC tables

**Symptom.** The loose-wording test marked every General Mills margin wrong. The answers were right; the expected values were
not. The live site had the same fault: "General Mills revenue 2020 to 2022" gave $2,134 million for 2022 (reported:
$18,993 million), and Johnson & Johnson's research expense for 2025 was $109 million (reported: $14,665 million).
**Cause.** Several SEC tags can name one line item, and the lookup took the first tag that had a value. General Mills files the
sales of its joint ventures as `Revenues`. The lookup existed in three copies: the table, the cross-check and the reference values.
**Fix** (`sec_items.py`, now used by all three). A value is passed over if another tag of the same item holds more than twice as much in
the same report. For card companies and banks, revenue after interest expense counts as the total. Tags missing from the list were added.
**Checked on the SEC data of 129 companies.** In the 34 library companies, three had wrong totals: General Mills and American
Express (revenue) and Johnson & Johnson (research). Kraft Heinz revenue, Pfizer and Adobe research, and three companies'
dividends were missing and now appear. For five companies, revenue in 2016, 2017 or 2020
was a later restatement; it is now the value first reported, as the table says.
**Effect on published results: none.** No reference value of the held-out companies changed, so the 530 number questions, the 93 questions
without an answer and the 1,420 search questions keep their results. The cross-check, repeated on the saved answers of run
`rag-margin`, again declines 5 of 10 wrong answers and no correct one (23 of 28 shown are right). It used to accept General Mills' joint
venture sales as revenue and to reject American Express's correct revenue. Among the training companies only Caterpillar's cost of
sales was wrong. No training answer used it; one training example, its inventory turnover, may have been a refusal because of it.
**Limit.** A part is passed over only if the total is in the same report under a listed tag. If the total's tag is missing from the
list, the part is still shown as the total. Items added later need the same check.
**Tests.** `test_sec_items.py`: each case above, and that the three readers agree.

## 2026-12-24 · Results after the library rebuild

**FinanceBench** (run `rag-fiscal`, 51 number questions): 24 correct as scored, 27 shown, 22 of those correct; before the rebuild 25, 27 and 23.
One score changed: Coca-Cola's 2017 return on assets. The reference is 0.01, and the scorer accepts the earlier "0.01%" but not the
correct "1.42%", which the percent fix now gives.
**Library.** Only Johnson & Johnson's fiscal 2022 changed: it held the report of the year before.

## 2026-12-24 · A rollback by hand lasted two minutes

**Symptom.** Found in review, before it happened on the server: after `release.sh rollback`, the next timer run (every two
minutes) released the bad version again.
**Cause.** The tag `:live` still pointed at the bad image, and the rollback recorded nothing, so the script saw a "new" release.
**Fix.** The rollback writes the commit it leaves to `.failed`, the file that already stops a failed release from being tried
again. The next tagged commit is released as usual.
**Test.** `release.sh` run with stand-ins for docker and curl: release, rollback, rollback again, timer runs, next release.

## 2026-12-24 · The disk alert says what grew, and container logs have a limit

**Why.** The Watch workflow reports a disk above 85%, but not the cause, which had to be looked up on the server. One cause
had no limit at all: Docker keeps container logs without a maximum size by default.
**Change.** (1) `compose.yml` limits each service to three log files of 10 MB, and `release.sh` limits the
server's own log (journald) to 500 MB. (2) Once an hour `release.sh` measures images,
container logs, each volume and `/var/log`, and `/health` returns the result as `disk_report`. (3) The alert names the four
largest. Traces have a 30-day limit (entry "Visitor data kept separate"), and companies added by visitors
were already limited to 20 filings, the oldest dropped first (`max_added_companies`).
(4) A live release downloads both server files before it replaces either, and `release.sh rollback` puts back the previous
`compose.yml` and Caddyfile as well as the image.
**When it takes effect.** `compose.yml` and `release.sh` reach the server with the next live release. That release restarts every
service once, because Docker applies a log limit only to a new container.
**Tests.** `test_api.py`: a report, no report and an unreadable one.

## 2026-12-24 · A margin shown as 0.13% instead of 13.33%

**Symptom.** "pepsico operating margin 2022" on the live site: "Formula: A / B, Answer: 0.13%". The formal question gave
the right value, 13.33%. Found by the loose-wording test set.
**Cause.** The model sometimes leaves out "* 100". The calculator recomputed the formula as written, 0.133, and kept the
model's % sign. Every check passed: both inputs were correct and cited, and the arithmetic matched the formula.
**Fix** (`calculator.py`). When the answer is written as a percentage ("%" or "percent"), no input is a percentage, and the formula is a pure
ratio, the calculator multiplies by 100 and shows that factor in the formula. A formula is a pure ratio if doubling every
input leaves its value unchanged.
**Tests.** `test_calculator.py`: both ways the model wrote the answer, growth, and five formulas that must not change.

## 2026-12-24 · Does the answer depend on how the question is typed?

**Why.** An analyst types "costco net income 2021", not a full sentence (R4 in [product.md](product.md)). Wording had been
measured for the search alone; what a visitor finally gets had not.
**Test.** `scripts/eval_wording.py` asks the running app the same fact in six wordings: formal, short, ticker with a short
year ("COST net income FY21"), everyday words ("how much profit did costco make in 2021"), a misspelt item, and chatty.
It covers up to 3 facts for each of the 29 library companies that are not in the training data. The correct value is the
one the company reported to the SEC, and its unit must be right too. Each loose question is compared with the formal
question about the same fact, so a difference comes from the wording.
**First look.** Three facts on the live site (v0.5.2), 18 questions. This is too few for a rate, but it found two
problems:

| Wording | Right | Wrong | Declined |
|---|---|---|---|
| Formal | 3 | 0 | 0 |
| Short | 2 | 1 | 0 |
| Ticker | 3 | 0 | 0 |
| Everyday words | 2 | 0 | 1 |
| Misspelt | 1 | 1 | 1 |
| Chatty | 2 | 0 | 1 |

1. "pepsico operating margin 2022" was answered with 0.13% instead of 13.33%, and the checks let it through.
2. Nike's 2023 capital expenditure was given for the formal question and declined for three loose ones.

**Next.** The full set runs before and after each change that affects wording.

## 2026-12-24 · The live site reported version 0.1.0 after release v0.5.2

**Symptom.** `/health`, the API description and the MCP server gave the version as 0.1.0.
**Cause.** The version was written in two files, and no release step changed or checked either.
**Fix.** `pyproject.toml` is now the only place, and the package reads its version from there. The tag cannot be passed
in at build time: the image is built and tested at the merge, and a release tag later moves that same image to the live
site. Instead, `deploy.yml` stops a release whose tag differs from the version in `pyproject.toml`, before the live
site changes. A release is therefore: `uv version 0.5.4`, merge, tag that merge commit `v0.5.4`.
**Test.** `test_package.py::test_version_comes_from_pyproject`.

## 2026-12-24 · The site answers at finwren.yogasuhas.com too

**Change.** Caddy serves each site under two addresses, `finwren` and the first one, `finsight`, so links and MCP clients that
use the old address keep working. The addresses are no longer written in the Caddyfile and the workflows: the server reads
`SITE_HOSTS` and `STAGING_HOSTS` (defaults in `compose.yml`), and GitHub Actions reads the repository variables `SITE_URL` and
`STAGING_URL`. A new address therefore needs a DNS record and settings, and no change of code.
**Safer release.** `release.sh` checks the new Caddyfile before it switches anything, and a failed release now also puts back
the previous Caddyfile and `compose.yml`. Before, an invalid Caddyfile would have stopped the script halfway, without a rollback.
**When it takes effect.** The Caddyfile and `compose.yml` reach the server with the next live release. The pages and the release
checks use the old address until the new one has been checked; then `FINSIGHT_SITE_URL` and the two variables are set.
**Test.** `caddy adapt` on the file: each address leads to its own app, and staging stays closed to search engines.
`release.sh` with stand-ins for docker and curl: a good release, an invalid Caddyfile and an unhealthy app.

## 2026-12-24 · The product is named finWren, and the name is one setting

**Change.** finsight-llm is now finWren, and the repository is `hai-research-labs/finwren`. The pages, the API and the MCP server
take the name, the site address and the repository address from three settings (`product_name`, `site_url`, `repo_url`; filled
in by `brand.py`), so the next change of any of them is one line. The README and this log are plain text and are edited by hand.
**What keeps the first name.** The Python package, the `FINSIGHT_` settings, the container image, and the published model and
index. Visitors do not see them, and renaming them would touch the server and every stored release.
**Tests.** `test_brand.py`: another name and address replace the old ones on all five pages, and no page contains the name itself.

## 2026-12-24 · Visitor data kept separate, and a meter for each request

**Why.** Follow-ups, watchlists and saved work will store data that belongs to one visitor (R6 in
[product.md](product.md)), and the running cost of each kind of request has to be measured, not guessed. Both are
cheaper to build in before the features that need them.
**Design.**
- *Identity* (`identity.py`). Every stored row has a tenant id and a user id. Without accounts, each browser is
  its own tenant, with a random id the server creates and signs, in a cookie scripts cannot read. An unsigned or altered
  id is ignored. MCP clients keep no cookies: their id is derived from the address with a secret key, and the
  address is not stored. Clients behind one address therefore share an id until there is sign-in.
- *Storage* (`storage.py`). One module opens the SQLite database, and its methods for a visitor's rows take the
  tenant and filter by it. Schema changes only add, so the previous release still runs after a rollback,
  and the file is copied before each change.
- *Meter* (`meter.py`). One row per request received, including declined, failed and turned-away ones. Identical
  questions asked together share one model run: each gets a row, and only the one that started the run carries its
  model time and tokens, so the sum of the rows is the true cost. A run that fails or times out records how long it
  held the model. Adding a company and an MCP search have rows too. No question text is stored.
- `GET /me` returns a browser's own use; `DELETE /me` removes the browser's id from its rows,
  whose cost stays in the totals. `python -m finsight.usage_report` prints averages
  per action for the operator.
- Traces carry the ids too. Phoenix keeps new installations' traces for 30 days.
**Tests.** `test_identity.py`, `test_storage.py`, `test_meter.py`: a second browser, a forged cookie and an MCP client
cannot see or delete the first browser's rows; two simultaneous identical questions give two rows and one cost.
**Not covered.** `DELETE /me` does not reach traces already sent to Phoenix, which expire by age.

## 2026-12-24 · Fiscal years that end in the first days of January were one year off

**Symptom.** "Johnson & Johnson's total revenue from 2018 to 2024" on the live site showed FY2020 as
"not reported", FY2021 as $82,584 million (the fiscal 2020 value) and FY2023 as $94,943 million (the
fiscal 2022 value). The true fiscal 2023, which ended on December 31, 2023, did not appear.
**Cause.** A fiscal year was named after the calendar year it ends in. Johnson & Johnson closes on the
Sunday nearest December 31, so its fiscal 2020, 2021 and 2022 ended on January 3, 2021, January 2, 2022 and
January 1, 2023. Each moved to the next year, and two different years were both "2023". The rule was
written out separately in four places: the year table (`series.py`), the SEC cross-check (`xbrl_check.py`), the
filing search (`rag/edgar.py`) and the training and test facts (`data/sft_v2.py`). Because of the third, the report
held in the library as "JNJ FY2022" is the fiscal 2021 report.
**Fix.** One function, `finsight.fiscal.fiscal_year_of`, used in all four places: a period that ends on
January 1 to 7 belongs to the year before. Years that end in late January (Walmart, NVIDIA) keep their label.
Tests: `test_fiscal.py`; its four tests of these places fail without the change.
**Not yet done.** The library index has to be rebuilt, so that it holds Johnson & Johnson's fiscal 2022 report,
and FinanceBench re-run on it.
**Known limit.** Some retailers name a year that ends in January or early February after the year it started in.
The app labels it by the year it ends in, for every company. Fixed on 2026-12-26 (see the entry on Ulta Beauty).

## 2026-12-24 · Five small fixes from testing the live site and the MCP tools

1. **Share price questions.** "google stock price" was declined as "not found in the report",
   which reads like a search failure. A 10-K states results, not the trading price, so such
   questions are now answered at once with that explanation (reason `share_price`), before
   any search or model call. Stock option exercise prices and "average selling price", which
   reports do state, still go through. Test: `test_share_price_question_explained`.
2. **Company names.** The MCP tool `list_library` returned EDGAR's all-caps names
   ("AMERICAN WATER WORKS COMPANY, INC."); the chat page already showed them in normal case.
   The API and MCP now return "American Water Works Company, Inc."; abbreviations without a
   vowel (CVS) or with a digit or "&" (3M, PG&E) are kept. Test: `test_display_name_...`.
3. **Unit asked for.** FinanceBench questions often say "in USD billions" while 10-Ks state
   millions. The cited value is kept, because the checks compare it with the passage, and
   the asked-for unit is added after all checks: "$94,827 million ($94.83 billion)".
   `finsight/units.py`, tests in `test_units.py`.
4. **Index recorded with each run.** The live site once searched an older index than the one
   evaluated, and nothing in the run results showed it. `evaluate.py --mode rag` now writes
   `index: {chunks, sha256}` (a hash of the passages) into `summary.json`, so two runs can be
   checked to have searched the same passages.
5. **Disk alert.** `/health` now reports `disk_used_pct` (the server's root disk, seen through
   Docker's overlay storage). A scheduled workflow (`watch.yml`, every 6 hours) fails above
   85%, or when a site is down, and GitHub emails the failure. release.sh already prunes old
   images above 80%, so a run above 85% means something else is filling the disk.

## 2026-12-23 · The SEC cross-check skipped the model's usual lookup wording

**Symptom.** A live answer "Total revenue, fiscal year 2025: $94,827 million" showed the trace step
"SEC cross-check: Not checked: no standard line item with a year and unit".
**Cause.** The check removed the year from the label and matched the rest against its list of
standard items. It handled "FY2025" but left "fiscal year" behind, so "total revenue, fiscal year"
matched no item. The model writes plain lookups in that form, so most of them were never checked;
only calculation inputs ("A = Net income, FY2026: ...") were.
**Fix.** Trailing period words ("fiscal year", "fiscal", "for the year") are removed before matching.
Test: `test_item_ignores_period_words_the_model_writes`.
**Result (51 FinanceBench number questions, `rag-margin-search` → `rag-xbrl-label`).** Unchanged:
25 correct, 27 shown, 23 shown correct, 4 shown wrong (McNemar p = 1.0). No answer
changed outcome, so the change adds coverage for live questions without declining any answer here.

## 2026-12-23 · Staging: every merge is tested on a copy of the site before release

**Why.** Each merge to main went straight to the public site. Today's releases showed what that
costs: a full disk stopped one, and the live site served a stale index for a day without any check
noticing.
**Change.** Two channels on the same server.
- *Staging.* After CI passes on main, the Deploy workflow builds the image once, smoke-tests
  it, pushes it to GHCR tagged with the commit and moves the tag `:staging`. The server's release
  timer starts that image as the `finsight-staging` container at
  `https://staging.finsight.yogasuhas.com` (not indexed by search engines), and the workflow
  verifies that it serves the commit and answers a question.
- *Live.* A version tag `v*` on a commit of main moves `:live` (and `:<version>`) to the image
  built for that commit; the server releases it at `https://finsight.yogasuhas.com`, the workflow
  verifies it and moves `:live` back on failure.
- Staging shares the llama.cpp model server, so it costs no extra memory for the model; it has its
  own Qdrant collection (`filings_staging`) and state volume, so tests there do not touch live
  data. A failed staging release is recorded and not retried until the next commit.
- `release.sh` removes images no container uses after every release (see the disk entry).
**Bootstrap.** The new `compose.yml`, `Caddyfile` and `release.sh` were copied to the server once
by hand, and a DNS record `staging.finsight` was added, before the first staging release.
**First staging release failed (two bootstrap gaps).** The staging job waited 900 s and failed
with `TLSV1_ALERT_INTERNAL_ERROR`. (1) Caddy had the new Caddyfile on disk but had not reloaded
it, so it held no certificate for `staging.finsight` and refused the TLS handshake; a reload
fixed it (the site then answered 502). (2) The server still ran the previous `release.sh`, which
knows only `:live`, so it never started `finsight-staging`, although CI had moved `:staging`
correctly. The new script was fetched from main and run by hand. Lesson: a bootstrap needs a
check, not only a copy: `grep -c staging release.sh` and a staging line in Caddy's log. The live
site was not affected; its job is skipped on merges.

## 2026-12-23 · Scoring descriptive answers with a local judge model (Ragas)

**Why.** FinanceBench's 61 text and judgment questions have no single number to compare, so
`number_match` says nothing about them. They need a judge: a second language model that reads the
question, the passages and the answer.
**Method.** Ragas 0.4.4 with two metrics. *Faithfulness*: the judge splits the answer into claims
and checks each against the passages the model was given (share of supported claims, 0-1).
*Answer accuracy*: agreement with FinanceBench's reference answer (0-1). Judge: Qwen2.5 7B on
Ollama, a different model from the one answering, so it does not grade its own output;
temperature 0, up to 4,096 output tokens (the default cut one long claim list short). Declined
questions are not judged and count as 0 for accuracy over all questions. Ragas telemetry off
(`RAGAS_DO_NOT_TRACK`). Script `scripts/eval_judge.py`, optional dependency group `judge`.
**Result (run `rag-xbrl-label`, fine-tuned Gemma 4 E2B with search v2).**

| Questions | n | Shown | Faithfulness (shown) | Accuracy (shown) | Accuracy (all) |
|---|---|---|---|---|---|
| All descriptive | 61 | 14 | 0.71 | 0.14 | 0.03 |
| Judgment | 38 | 8 | 0.65 | 0.06 | 0.01 |
| Text | 23 | 6 | 0.79 | 0.25 | 0.07 |

**Reading.** The model declines 77% of these questions, and what it does say is mostly supported
by the passages (11 of 14 answers at 0.5 or above), but it rarely gives the answer the reference
expects. This is expected: the fine-tune taught number lookups and calculations only. It is the
baseline for the planned fine-tune on cited text answers (Phase A).
**Caveats.** A 7B judge is itself fallible, and 14 judged answers is a small sample; the scores
are a baseline to compare later runs on the same questions with the same judge, not absolute
quality.

## 2026-12-23 · The live site searched an index from before the statement fix

**Symptom.** Through the public MCP endpoint, "What was Tesla's total revenue in fiscal 2025?"
was declined (`model_refused`). The same question on the laptop answered $94,827 million
[Source 2]. The live top passage ended with the income-statement heading ("Consolidated
Statements of Operations … 2025 | 2024 | 2023 Revenues"); the revenue rows were in the next
passage, which was not retrieved.
**Cause.** The Dockerfile still pinned `INDEX_REVISION=e30d634`, the library index of
2026-12-20. The library rebuilt on 2026-12-22 with statement-aware splitting (277 Tesla
passages instead of 271) was used for every measurement since. It had been published to the
index dataset (revision 82b2c6a) but never pinned in the Dockerfile. The server's Tesla passages matched the pre-split backup
(`data/library/index-before-split`) exactly. So the search results of the 2026-12-23 entries
(statement splitting, search profile v2, XBRL cross-check) were measured on the laptop's index,
not on the one the site served.
**Fix.** `INDEX_REVISION=82b2c6a` (20,565 passages, 73 filings) is pinned in the Dockerfile; on start-up the server replaces its library passages in Qdrant (passages added by
visitors are kept).
**Lesson.** The release check asked one question about Apple, which the old index also
answered. The index revision the evaluation used should be recorded with each run and
compared with the deployed one (to do).

## 2026-12-23 · Operating and net margin questions searched for the wrong rows

**Symptom.** On the live site, "Apple operating margin" was declined as `bad_calculation`. The
retrieved income-statement passage stopped before operating income, and the other passages were
depreciation notes.
**Cause.** The keyword glossary mapped "operating margin" to "operating income depreciation and
amortization" (the EBITDA expansion), so the search looked for D&A instead of the margin's
denominator.
**Fix.** "Operating margin" now expands to "operating income total net sales revenue", "net
margin" and "profit margin" to "net income total net sales revenue"; EBITDA keeps the D&A
expansion. The `bad_calculation` message now says the calculation could not be read and
recomputed.
**Result (51 FinanceBench number questions, `rag-xbrl` → `rag-margin-search`).** Correct 25 → 25
(no question changed outcome, McNemar p = 1.0); answers shown 28 → 27, shown wrong 5 → 4,
shown correct 23 → 23.

## 2026-12-23 · A full server disk stopped a release

**Symptom.** The release of the public MCP endpoint (commit 73fa843) did not reach the server.
The CD job waited 15 minutes for the server to report the new commit, then failed. The site
kept serving the previous release (4b94467) throughout, so visitors saw no outage.
**Cause.** The server's 28 GB disk was 100% full (247 MB free). Every release pulls a new
application image of about 1.5–2 GB compressed, several GB unpacked. `release.sh` removed only images older than
seven days, and 15 releases in two days had left 20 images (18.9 GB) on disk. Unpacking the
new image failed with `no space left on device`. Because the pull failed, the release
stopped before switching containers, so the running version was untouched.
**Fix.** Removing unused images (`docker image prune -af`) freed 5.9 GB of image layers
and took the disk to 49% used (15 GB free). The failed deploy job was re-run.
The staging change makes `release.sh` remove every image that no container uses after each
release, and free space before pulling when the disk is over 80% full. Rollback still works: every earlier
version stays on GHCR and is pulled again when needed.
**Lessons.** (1) The safety design held: a failed pull leaves the live container running.
(2) The CD job moved `:live` back to the previous commit, so later server checks found
nothing new; re-running the job retries the release. (3) A disk-usage check belongs in
monitoring; the server's login banner already showed 99.1% before anyone looked.

## 2026-12-23 · Public MCP endpoint

**Why.** The MCP server ran only over stdio: a user had to clone the repository, build the
index and run the model on their own machine to connect an assistant.
**Change.** The web app now serves the same three tools (`ask_10k`, `search_filings`,
`list_library`) at `https://finsight.yogasuhas.com/mcp` over Streamable HTTP
(`finsight/mcp_http.py`; `Settings.mcp_http`). It runs inside the web app process, so a tool
call goes through the same path as a question from the chat page: the same per-client rate
limit (one budget shared by `/ask` and `ask_10k`; the client address is the visitor's, through
uvicorn's proxy headers), the same single-generation queue (a full queue returns "Busy" as a
tool error), the same in-flight sharing of identical questions and the same answer cache. MCP
cannot be used to get more answers or to jump the line. Stateless JSON mode: each request is
self-contained, so no MCP session state is kept on the server. DNS-rebinding host checks, which
protect MCP servers on a user's own machine, are off: the server is public and reached only
through Caddy. `mcp` moved from an optional group into the app's dependencies.
**Test.** `tests/unit/test_mcp_http.py`: tool list, an answer identical in form to `/ask`, the
shared rate limit, and the switch.

## 2026-12-23 · XBRL cross-check, and a clarifying question that fired by mistake

**Symptom 1.** On FinanceBench with search v2, 7 of the 51 number questions never reached the
model: they received "'Margin' can mean gross, operating or net margin. Please choose one."
although they named the margin ("unadjusted operating income % margin", "EBITDA % margin",
"COGS % margin", "D&A (from cash flow statement) % margin").
**Cause.** `normalize.clarify_margin` treated "margin" as unqualified unless a qualifier stood
*immediately* before it; FinanceBench writes "<item> % margin". The same bug affected the site.
**Fix.** A qualifier up to three words before "margin", or "% margin", names the margin.
**Result** (run `rag-margin` vs `rag-search-v2`): correct 24 -> 25 of 51; shown answers 30 -> 33,
of which wrong 8 -> 10. The unblocked questions are multi-year margin calculations, the model's
hardest kind.

**Symptom 2.** Of the 8 wrong answers a visitor would see (every check passed), 5 used a real
number from the wrong year or the wrong line item: Amazon's FY2017 accounts payable written for
FY2016 as well; Walmart's FY2017 cost of sales used for FY2018; Corning's "cost of goods sold"
of $1,158 million (a different row); Coca-Cola's net income of $24,105 million (not net income);
American Water Works' dividends as two different "totals". The existing checks cannot see this:
each number *is* printed in the passage it cites.

**Fix: XBRL cross-check** (`finsight/xbrl_check.py`; `Settings.xbrl_check`, on by default). Each
figure an answer names with a standard line item, a fiscal year and a unit ("Accounts payable,
FY2016: $34,616 million") is looked up in the company's SEC company facts (XBRL), which tag every
reported value with its line item and period. It must match a value the company filed for that
item and year in any 10-K (original or restated), within 0.5% or the rounding of the figure as
written; otherwise the answer is declined (`xbrl_mismatch`) with the reported value in the
message. Items outside the 15 standard ones, figures without a year or unit, and an unreachable
SEC leave the answer to the earlier checks: the cross-check can only decline, never pass an answer.
Evaluation: `scripts/evaluate.py --xbrl-check`; `scripts/compare_runs.py` now also prints the
answers a visitor would see.

**Result** (run `rag-xbrl` vs `rag-margin`, 51 number questions):

| | Shown | Shown correct | Shown wrong | Precision of shown answers |
|---|---|---|---|---|
| Without the cross-check | 33 | 23 | 10 | 70% |
| With the cross-check | 28 | 23 | **5** | **82%** |

All 6 answers it declined (5 number questions, 1 judgment question) were wrong; no correct answer
was declined. Cost: one SEC request per company, cached for a day (about +0.2 s per answer on
the laptop run).

**Remaining wrong shown answers.** Two are the right number in a unit other than the one asked
($4,625 million for "in USD billions"; $381,603 thousand for millions), two are ratio formulas
the model got wrong (payout vs retention ratio, a ratio given as a percentage) on figures that
are correct, one is a multi-year margin. Next: convert to the unit the question asks for.

## 2026-12-23 · Search-quality harness: answer-bearing recall and ablations

**Why.** With the right page given, the fine-tuned model answers 33 of 51 FinanceBench number
questions; when it must search, 15 of 51. Search is the bottleneck. The earlier retrieval metric
(word-sequence overlap with FinanceBench's evidence page) cannot tell whether a passage shows the
number, which is why the statement-splitting fix of 2026-12-22 left it unchanged.

**Metric.** *Answer-bearing recall@k*: the share of questions for which the top k passages print
every number the answer is built from, next to its line item ("383,285" with "net sales"). The
numbers come from each company's XBRL filing data, so nothing is labelled by hand; a calculation
needs all its operands. Set: the 42 held-out companies' 10-Ks (no model or earlier tuning has seen
them), 1,805 questions about each filing's year and the year before, of which 1,420 have every
number printed in the filing. One setting is changed at a time; McNemar's exact test compares each
run with the baseline question by question. No model runs (`scripts/eval_search.py`,
`finsight/search_eval.py`; runs `search-v1`, `v1b`, `v1c`).

**Results (recall@4; words the model reads for 4 passages).**

| Configuration | Formal wording | Casual wording | Words read |
|---|---|---|---|
| Baseline (300-word passages, equal fusion, table boost) | 54.9% | 39.8% | 1,039 |
| Meaning-based (dense) search only | 34.9% | | 967 |
| Keyword (BM25) search only | 61.8% (+203 / −105) | | 1,086 |
| Dense weight 0.5 / 0.25 in the fusion | 56.7% / 57.9% | | ~1,055 |
| No table boost | 40.5% | | 1,041 |
| Passages of 150 / 200 words | 40.0% / 43.8% | | 514 / 691 |
| Passages of 450 / 600 words | 61.9% / 63.9% | | 1,540 / 2,029 |
| Overlap 0 or 100 words | 54.9% (identical) | | 1,039 |
| No statement-aware splitting | 59.9% (+214 / −142) | | 1,124 |
| **v2: keyword only for figure questions + wider figure words + statement titles** | **63.4%** (+217 / −96) | **64.3%** | 1,083 |
| v2 with 450-word passages | 71.5% | 65.4% | 1,623 |

Misspelt line items: 17.0% without correction, 37.2% with the spelling correction of
finsight.normalize (baseline); 57.0% with the correction under v2.

**Reading.**
1. For questions about reported numbers, dense search hurts: it ranks prose that *talks about*
   revenue above the table that *prints* it, and equal-weight fusion lets it push keyword hits
   out of the top 4. Lowering its weight helps step by step; removing it helps most.
2. Casual questions ("costco net income 2023") lose 15 points because they do not name the
   statement; formal questions ("Using the income statement, ...") pull in statement vocabulary.
   Adding the statement's title for each line item named closes the gap (39.8% -> 64.3% under v2).
3. Longer passages find more answers but the model reads them all: reading the prompt is about
   90% of the ~21 s answer time on the 2-vCPU server, so 450 words (+56% text) would cost roughly
   +10 s per answer. Not adopted; revisit with faster hardware.
4. Overlap has no effect because the splitter overlaps only inside paragraphs longer than a
   passage, which barely occur.
5. Turning statement-aware splitting off scores higher here, but this metric does not check that
   a passage keeps its table's year row, which was the purpose of the split (wrong-column answers).
   It stays on until an end-to-end run with the model decides.

**Change.** `Settings.search_profile = "v2"` (default; `FINSIGHT_SEARCH_PROFILE=v1` restores the
previous behaviour for comparisons): figure questions are searched by keywords alone
(`dense_weight=0` in both the in-memory index and Qdrant), the figure-word list is wider, and the
statement title is added to the keywords. Descriptive questions keep the equal fusion. Same passage
length, so no latency change.

**End to end.** FinanceBench, 112 questions, fine-tuned Gemma 4 E2B, 4 passages, same code
except `FINSIGHT_SEARCH_PROFILE` (runs `rag-search-v1`, `rag-search-v2`; `scripts/compare_runs.py`):

| 51 number questions | v1 | v2 |
|---|---|---|
| Correct | 18 | **24** |
| Declined | 17 | 8 |
| Wrong | 16 | 19 |

Six questions flip to correct, none flips the other way (McNemar exact p = 0.031). Of the nine
questions no longer declined, six are now answered correctly and three wrongly; among answers
given, the correct share rises from 53% (18/34) to 56% (24/43). Over all 112 questions, answers
cited 48% -> 58%, grounded 33% -> 41%. Descriptive (text) questions, which keep the equal fusion,
are unchanged within noise (declined 17 -> 16 of 23, token F1 0.079 -> 0.074). The v1 run scores
18 rather than the 15 measured on 2026-12-22 because it includes the other changes made since
(latest filing by default, spelling correction, Qdrant).

**Next.** The three extra wrong answers: inspect them (wrong year column, wrong line item, or a
calculation), then the XBRL cross-check guardrail, which compares a stated figure with the
company's own XBRL value before it is shown.

## 2026-12-23 · The answer clock restarted after a page change

**Symptom.** A visitor asked a question, opened the Performance page, and came back: the
progress clock under the question started again from 0 s, which looked as if the answer was
being generated again.

**Cause.** Only the clock restarted. On return the page re-sends the pending question, and the
server joins the generation that is still running for the identical request (in-flight
de-duplication, entry "Live-site fixes"), so no second generation starts. The clock, however,
counted from the moment of the re-send.

**Fix.** The pending question in session storage also stores when it was first sent, and the
clock counts from that time.

## 2026-12-23 · Years not loaded, three-letter tickers and cut-off words

**Symptoms (live-site test).** (1) "apple revenue in 2017" returned "not found in the report":
the library holds only Apple's fiscal 2026 10-K, which reports fiscal 2024 to 2026, so the
search fell back to that filing and the model correctly found no 2017 figure. (2) "aWk revenue
from 2020 to 2023" and "awk reven from 2020 to 2022" returned "company not found", although
American Water Works (AWK) is listed. (3) "AWK reve from 2020 to 2022" reached the model as
"reve" and was declined.

**Causes.** (1) The XBRL answer path handled ranges of two or more years only. (2) Lower-case
tickers were matched only with four or more letters, to avoid ordinary words. (3) Spelling
correction accepted a correction only within one letter of the length of the term, so a
cut-off word ("reve", four letters short of "revenue") was left alone.

**Fixes.** (1) A one-year question about a standard item (revenue, net income, total assets,
...) is answered from the SEC's XBRL data when no 10-K held for that company covers the year
(a 10-K is taken to cover its own fiscal year and the one before). The answer is the same
table as for ranges, with one row and a link to the filing. (2) Tickers of three or more
letters match in any case, unless the ticker is a common word ("cat", "ups", "dow", months
and about 150 others), which still require capitals. (3) A word of four or more letters that
begins exactly one finance term (with its plural), and is at least half its length, is
completed: "reve" and "reven" become "revenue"; "oper" (operating or operations) is not.

**Tests.** test_series (one-year fallback and its limits), test_rag (three-letter tickers in
any case, words excluded), test_normalize (cut-off words, ambiguous prefixes untouched).

**On "grounded" for XBRL answers.** In this project, *grounded* means that every number in a
model-written answer was found in the passage it cites. An XBRL answer has no model step, so
the check does not apply: each value is copied from the company's own structured filing data
and linked to the 10-K it was filed with. Since inline XBRL became mandatory (fiscal periods
ending after 15 June 2019 for the largest filers, phased in to all filers by 2021), the XBRL
value is a tag on the very number printed in the 10-K; for earlier years it comes from the
XBRL exhibit filed with the same report. The page therefore states the source ("from SEC
filings", "figures as first reported in each year's annual report") rather than claiming the
value was verified against report text. Verifying it against the text is the XBRL
cross-check planned next.

## 2026-12-23 · Main-page copy in a product voice

**Symptom.** The tagline and the four result tiles described how the project was built
("fine-tuned on a laptop", "two CPU cores and no GPU", "a single consumer laptop GPU"). A
first-time visitor reads that as a hobby project, not a service.

**Change.** The tagline now states what a customer gets: "Enterprise-grade answers from SEC
filings, verified and cited." The row of result tiles (81% given the right passage, 3x fewer
hallucinated numbers, $70 a month, 2 hours of training) is removed from the main page, which
now carries only the tagline, the feature blocks and the assistant. The measured results remain
on the Architecture, Development and Performance pages, where they are defined and scoped.

## 2026-12-23 · Typos and an ambiguous "margin"

**Symptom.** "What is apples Marin % in 2026?" was declined although the company and year were
found. Keyword search and the model both need the report's exact term, so one misspelt word is
enough to lose the answer; and "margin" alone is ambiguous (gross, operating and net margin
differ by tens of percentage points), so even a correct spelling could not be answered reliably.

**Fix** (`finsight/normalize.py`). (1) *Spelling*: a word that is neither an ordinary question
word nor part of a company name is replaced by the closest term in a list of about 90 finance
terms, only when they are very similar (difflib similarity >= 0.85, same first letter, length
within one letter; the last rule keeps "Costco" from becoming "cost"). The answer shows
"Interpreted as: ...", so a wrong correction is visible. (2) *Ambiguity*: a question about
"margin" without gross, operating or net is not sent to the model; the user is offered the
three precise questions as buttons (reason `ambiguous`).

**Tests.** 16 new unit tests: five misspellings corrected, five ordinary questions and company
names left unchanged, margin clarification and its absence when qualified; the service test
checks that the model is not called for an ambiguous question. Still to do: a robustness test
set (typos, lower case, missing possessive, synonyms) measured end to end before and after.

## 2026-12-23 · Live-site fixes: chat across pages, queue position, all-visitor counts

**Symptoms (found on the live site).** (1) Leaving the Assistant page while an answer was
being written, then coming back, reloaded the page and lost the conversation. (2) With several
visitors, a question waited silently behind others. (3) A repeated question showed "0 ms"
as its time. (4) The tip "use the report's own term" was shown for descriptive questions
("What is the risk with Boeing?"), where it does not help. (5) A question with no year mixed
passages from several filings (FY2018 and FY2022). (6) The Performance page counted only
since the last restart, and its "reasons below" pointed to nothing visible.

**Causes and fixes.**
1. The site has separate pages, so navigation discards the page's memory. The conversation is
   now kept in `sessionStorage` (this browser tab only, cleared when the tab closes) and
   redrawn on return; an unfinished question is sent again. On the server the answer no longer
   stops when the browser disconnects, and an identical question that arrives while the first
   is still running joins it (*in-flight de-duplication*) instead of queueing a second
   generation, so the returning visitor receives the original answer.
2. `GenerationGate.acquire()` keeps a first-come, first-served line and reports
   "N questions ahead of yours, about X s"; X is N times a moving average of recent answer
   times. A question answered before skips the line, since it needs no model time.
3. Stored answers are labelled "answered instantly from a stored answer" (neutral wording: the earlier asker may have been another visitor).
4. The tip now depends on the question: descriptive questions are told that descriptions are
   not answered yet; numeric questions keep the wording tip.
5. When a question names one company and no year, the search uses that company's latest
   filing (`LibraryRetriever.latest_year`); a named year still wins.
6. All-time counts are written to `/app/state/metrics.json` on a Docker volume
   (`finsight_state`), so "All visitors" survives releases; "Your session" is computed in the
   browser from the stored conversation. Progress text is plain ("Searching the report",
   "Writing the answer", "Checking the answer").

**Tests.** 290 unit tests (new: queue order and position, estimate update, totals surviving a
restart, unreadable state file, latest-filing default). Browser check with a slowed fake
model: conversation restored after visiting another page, answer delivered once, second
visitor shown "1 question ahead of yours, about 20 s", repeated question answered at once
while another was generating.

## 2026-12-23 · Design: an analyst agent with a large orchestrator and the fine-tuned small model as specialist (planned)

**Goal.** Extend finsight from single questions to multi-step analysis, and justify the
small language model (SLM) inside an agentic system rather than beside it.

**Scope (decided 2026-12-23).** One agent with tools, MCP access and memory, built in
two phases before release v1.0.0. Phase A: descriptive answers, year-over-year changes, peer
comparison with a ratio library, follow-up questions, charts, robustness to typos, and a
screening task. Phase B: 10-Q and 8-K filings, watchlists with "what changed" briefs, and
exportable memos. Login, multi-tenancy and subscriptions are deferred.

**Reference task.** Portfolio screening: the user gives 10–30 companies and criteria, e.g.
"Of these 20 retailers, which had falling operating margins for two years and added new
supply-chain risks in their latest 10-K?" An analyst does this by reading every report; the
agent returns a memo in which each statement is cited.

**Memory.** *Short-term memory* is the conversation itself, so a follow-up such as "and in
2024?" inherits the company and the item; long conversations are summarised to fit the
context window. *Working memory* is the per-task scratchpad: the plan and every tool result
with its citation. *Long-term memory* stores earlier analyses and pre-computed extractions in
Qdrant and reuses them like a cache; per-visitor preferences and watchlists are keyed to an
anonymous browser identifier until accounts exist.

**Evidence from the live site (2026-12-23).** Asked "What are Boeing's main risks? and what are
Apple's main risks? do they have common?", the fine-tuned model found both companies, summarised
each company's risks correctly from three cited passages, then stated that the sources did not
show whether the two share risks, although both passages name regulation and economic
conditions. Extraction worked; the comparison did not. Comparing, aggregating and judging
across companies is a reasoning step over extracted facts, not extraction, and it is the step
assigned to the orchestrator: it receives each company's cited extracts from the small model and
writes the comparison, citing the extracts it relies on.

**Division of work.**

| Component | Role | Calls per screening |
|---|---|---|
| Large LLM (orchestrator) | Turns the request into a plan, chooses checks per company, handles exceptions, writes the cited memo | a few |
| Fine-tuned SLM (specialist) | Reads filing passages and extracts cited values and calculations, checked by the calculator and guardrails | one per company per text check |
| SEC XBRL | Standard figures (revenue, margins, growth) without any model | one per company |

**Why the SLM is justified.** Most tokens are spent reading filing passages (about 2,300 tokens
per extraction), and a screening needs hundreds of such extractions. These are narrow,
repetitive tasks on which the fine-tuned SLM was trained and measured (held-out: 429/530
correct with the right passage; 13 invented numbers vs 39 for a model twice its size). The
large model handles only planning and writing. The claim is to be measured, not asserted:
the same task set will be run (a) with the large model only and (b) large model + SLM,
comparing cost, tokens, time and accuracy.

**Orchestrator provider.** OpenRouter, an OpenAI-compatible API in front of many vendors,
so the provider is a configuration value. Development uses a pinned free model that supports
tool calling, with a fallback configured. Free tier at the time of writing: about 20
requests per minute; about 50 per day on an account without purchased credits, about 1,000
per day after a one-time purchase of at least $10 of credits (OpenRouter documentation,
December 2026). The public demo must stop at a daily cap. Some free providers may log
prompts; acceptable here because all inputs are public SEC filings.

**Latency on the existing 2-vCPU server (no extra cost).**

| Work | Where | Time |
|---|---|---|
| Orchestrator calls | OpenRouter | ~10–20 s per screening |
| Standard figures | SEC XBRL | ~1 s per company |
| SLM text check, live | 2 CPU cores | ~20 s per call (20 companies ≈ 7 min) |
| SLM text check, pre-computed | stored results | milliseconds |

Decision: pre-compute a fixed set of text extractions (risk-factor changes, segment drivers,
guidance) for the built-in companies offline (laptop GPU, under 1 s per answer, or overnight on
the server) and store them with citations; companies not pre-computed run as background jobs
with progress and a cache. Target: a 20-company screening in about 20–40 s. A GPU becomes
necessary only if live text checks at scale are required.

**Engineering requirements.** Bounded plan–act–verify–report loop; step budget, tool allowlist
and typed tool inputs/outputs; every number verified before it reaches the memo; each run
traced in Phoenix (plan and every tool call as spans); evaluation on ~30 screening tasks
(task success, citation correctness, steps, time, cost); exposed through the public MCP
endpoint so other agents can call it.

## 2026-12-23 · Concurrency and scaling on the 2-vCPU server

**Isolation.** Each question is its own HTTP request; progress and answer stream back only on
that connection. Users share only the answer cache (identical questions; public data).

**Current behaviour.** Rate limit 10 questions per minute per client (3 company additions per
hour); one generation at a time; a queue of 4; a further simultaneous request receives HTTP 503
("busy"). Answers take ~20 s, so the fourth in line waits ~80–100 s.

**Why parallel slots do not help here.** About 90% of an answer is prefill (reading ~2,300
prompt tokens), which saturates both cores. Two parallel slots on the same cores (llama.cpp
`--parallel 2`) would each take about twice as long; throughput is unchanged. On a GPU,
continuous batching processes many requests together and does raise throughput.

**Options, cheapest first.** (1) Show queue position and expected wait (decided: build).
(2) Less work per question: XBRL path, de-duplicate identical in-flight questions, prompt-prefix
reuse. (3) 4 vCPU (~$140/month, ~half the time per answer). (4) Replicas of the model server
(~$70 each). (5) GPU instance g4dn.xlarge (~$380/month, ~1–2 s per answer, batching).
(6) Serverless GPU (pay per second; 10–30 s cold start). Decision: keep the 2-vCPU server for
the demo, add queue position, document (3)–(6) as the scaling path.

## 2026-12-23 · Why Gemma 4 E2B and not Qwen3 4B (the strongest untrained model)

1. **A trainable weakness.** Qwen3 4B already calculated well (calculation 78%, multi-step 59%),
   leaving a fine-tune little to show. Gemma 4 E2B read single values well (lookup 85% vs Qwen
   87%) but solved 16% of multi-step questions; fine-tuning raised multi-step from 48 to 61 of 83.
2. **CPU speed.** E2B has about half of Qwen3 4B's effective parameters; prefill time on a CPU
   grows roughly with model size, and prefill is ~90% of the answer time.
3. **Format compliance.** The calculator check needs the show-your-work format. Qwen3 4B did not
   follow it (416 → 414 correct); Gemma did (317 → 365 before training).
4. **Result.** Fine-tuned E2B 429 vs Qwen3 4B 416 (McNemar p = 0.25, a tie), with 13 vs 19
   invented numbers, at the smaller model's speed.

**Caveat.** Qwen3 4B was not fine-tuned; it fits the 8 GB card, so a fine-tuned Qwen might score
higher. This is a candidate follow-up experiment.

## 2026-12-22 · Multi-year questions from SEC XBRL figures (routing)

**Symptom.** "What was Walmart's total revenue from 2018 to 2026?" was declined
(`model_refused`) although the library holds Walmart filings for several of
those years. One 10-K reports at most three fiscal years, so no set of four
passages can answer a nine-year range, and answering per report would cost
about 20 s of model time per year on the 2-vCPU server.

**Options considered (decided by yoga).** (1) Answer from the SEC's XBRL
figures; (2) one model answer per loaded report, missing years listed; (3)
download every missing report first (minutes per question, abuse risk on a
small server); (4) keep declining. Chosen: (1).

**Terms.** *XBRL* (eXtensible Business Reporting Language) is the
machine-readable form of the financial statements that every 10-K has carried
since 2009: each figure is tagged with a standard name (`us-gaap:Revenues`),
its period and its unit. The SEC's *company facts* API
(`data.sec.gov/api/xbrl/companyfacts/CIK##########.json`) returns all of a
company's tagged figures in one document.

**Design** (`finsight/series.py`). A question is routed to XBRL only when it
names more than three fiscal years, one company the app knows, and one
standard item (revenue, net income, operating income, gross profit, R&D,
operating cash flow, capex, dividends, total and current assets, current
liabilities, cash, inventory); ratios and growth stay on the model path. Per
fiscal year it keeps 10-K values with a period of 350-380 days (no quarters),
tries the item's tags in order (Walmart moved from `Revenues` to
`RevenueFromContractWithCustomerExcludingAssessedTax`), and takes the value
from the earliest 10-K that reports it, i.e. the figure as originally
published, not a later restatement. Each value links to its filing. Company
facts are cached for a day. If the SEC cannot be reached, the question falls
back to the normal path; the trace step "SEC figures" records either outcome.

**Verified.** Walmart FY2018-FY2025 revenue returned in about a second,
FY2018 $500,343 million and FY2025 $680,985 million, matching the reports.

**Why retrieval is still needed.** XBRL covers standard statement items by
year. Explanations (MD&A), risk factors, strategy, segment and
company-specific measures (Apple Services net sales, Netflix memberships),
non-GAAP figures, footnotes, pasted text and non-SEC filings exist only as
text. Structured data answers what it covers completely; RAG is the general
path. Note for evaluation: the held-out test set is built from XBRL, so it
measures the model's reading on known answers, not coverage; FinanceBench
remains the retrieval benchmark.

**Next.** Cross-check model answers against XBRL: when the model reports a
standard item for a year and the filed value differs, flag or block it. This
targets the one known error the current checks cannot see (a figure from the
neighbouring year's column, which does appear in the passage).

**Tests.** `tests/unit/test_series.py`: range and item detection, original
value preferred over restatement, tag switch, quarters ignored, missing year,
one-company rule, caching, service answer without a model call, fallback when
the SEC is unreachable.

## 2026-12-22 · Qdrant vector database and answer traces

**Why.** The first version kept the search index in memory: the embeddings
and passages of the built library were files baked into the image and loaded
at start-up, and filings that visitors added by ticker were embedded on the
spot and lost on every restart. At 20,000 passages an exact in-memory search
is fast enough, so speed was not the reason to change. A product needs more:
filings added by visitors must persist, filings must be added and removed
without rebuilding everything, and searches must be filtered by company and
year. A vector database provides this.

**Terms.**
- A *vector database* stores items together with their embeddings (lists of
  numbers describing meaning) and finds the items closest to a query vector.
- A *dense vector* is the 384-number bge-small embedding of a passage; it
  matches by meaning ("sales" finds "revenue"). A *sparse vector* holds a
  weight for each word that occurs in the passage; with BM25 weights it matches
  exact terms ("EBITDA", "Item 7A"). *IDF* (inverse document frequency) makes
  rare words count more than common ones.
- *Reciprocal Rank Fusion (RRF)* merges two rankings by summing 1/(60 + rank)
  for each passage, so the two scores never need to be calibrated.
- A *trace* is the record of one request: a tree of *spans*, one per step,
  each with its inputs, outputs, timing and status. *OpenTelemetry (OTel)* is
  the vendor-neutral standard for producing and sending traces; *OTLP* is its
  wire protocol. *OpenInference* is a set of OTel attribute conventions for
  LLM applications (span kinds RETRIEVER and LLM, retrieved documents, token
  counts). *Arize Phoenix* is an open-source, self-hostable viewer for them.

**Choice.** Qdrant (open source, self-hosted, one container): it stores dense
and sparse vectors side by side and filters on metadata, which is exactly what
the hybrid search uses. Chroma was the alternative; Postgres with pgvector
would need keyword search built by hand.

**Design** (`finsight/rag/store.py`).
- One collection, `filings`. Each passage is one point: a `dense` vector
  (cosine), a `bm25` sparse vector (term weights with BM25 saturation, k1 =
  1.5, b = 0.75; Qdrant applies IDF), and a payload: ticker, company, fiscal
  year, section, text, number density, and `origin` = `library` or `added`.
- At start-up the app loads the built library from the index files in the
  image, reusing their embeddings (no re-embedding). A revision hash of the
  files makes this a no-op when nothing changed. Only `library` points are
  replaced, so a new library never deletes what visitors added.
- Filings added by visitors (ticker, optionally a fiscal year) are stored as
  `added` points in a Docker volume, so they survive restarts and releases.
  The 20 most recent are kept.
- Search sends the dense and the keyword query in one batch request and
  fuses the two rankings with RRF in the app, with the same table boost as
  before, so results stay comparable with the in-memory index (which remains
  the default when no Qdrant URL is set, for example in CI).

**Measured** (112 FinanceBench 10-K questions, same library, same splitting):

| Store | recall@1 | recall@4 | recall@8 | MRR | Search time |
|---|---|---|---|---|---|
| In memory (numpy + rank_bm25) | 24% | 44.6% | 52% | 0.33 | 242 ms |
| Qdrant | 25% | 49.1% | 55% | 0.35 | 29 ms |

Question by question, Qdrant found 8 passages at k = 4 that the in-memory
index missed and missed 3 that it found (McNemar exact test p = 0.23), so the
recall difference is not significant. It comes from Qdrant's IDF formula
(ln(1 + (N - n + 0.5)/(n + 0.5)), never negative) differing slightly from
rank_bm25's, not from the database. The search time difference is real: the
in-memory index scored BM25 for all 20,565 passages in Python on every
question, while Qdrant looks words up in an inverted index.

For completeness, the table-aware splitting (previous entry) against the old
splitting: 9 questions gained and 9 lost at k = 4 (p = 1.0).

**Traces** (`finsight/tracing.py`). Every answer now records its steps: input
checks, search (the passages, their source and cosine similarity), topic
check, model (prompt and output token counts), answer checks (which check
passed or failed and why). The chat page shows this under each answer as "How
this answer was made". When `FINSIGHT_OTEL_ENDPOINT` is set the same steps are
exported as OpenTelemetry spans with OpenInference attributes to Phoenix,
where the retrieved passages, the exact prompt and the raw model output of
any request can be inspected. Spans are exported in a background batch, so a
slow or absent collector never delays an answer. Phoenix runs as an optional
Compose profile, bound to the server's loopback interface only.

Why it matters: when an answer is wrong, the trace shows which component
failed without re-running anything. The bug in the previous entry would have
been visible in one trace: the search span lists an income-statement passage
that has no revenue line.

**Tests.** `tests/unit/test_store.py` runs Qdrant in its in-memory mode (no
server): library sync is idempotent and keeps added filings, the best passage
matches the in-memory index, an added filing survives a restart (embedded
mode on disk), the oldest added filing is dropped at the limit.
`tests/unit/test_tracing.py` checks the trace in the response and the
exported spans (parent, span kinds, document scores) with an in-memory OTel
exporter.

## 2026-12-22 · Financial statements split away from their title and year row

**Symptom.** Testing the site locally, simple figure questions were declined
with "Insufficient verified data in the provided sources", for example
"What were Alphabet Inc.'s total revenues in fiscal 2025?" and "What was
Tesla, Inc.'s total revenue in fiscal 2025?". Both companies are in the
library, and both figures are on the first line of the income statement.

**Terms.**
- A *passage* (or *chunk*) is a piece of about 300 words of a 10-K. The
  search index holds passages, not whole filings, because the model reads
  only the four best-matching passages (*top-k*, k = 4).
- *Retrieval* is the step that picks those four passages for a question.
- A *financial statement* in a 10-K is a table with a title line
  ("CONSOLIDATED STATEMENTS OF INCOME"), a units line ("in millions"), a
  *year row* that names the columns ("2023 | 2024 | 2025") and then one row
  per line item ("Revenues | 307,394 | 350,018 | 402,836").

**Root cause.** Passages were cut by word count only: whole lines were
packed into a passage until it reached 300 words, then a new passage began.
The cut could fall anywhere in a statement. In Alphabet's 10-K it fell right
after the first row of the income statement:

| Passage | Contents |
|---|---|
| n | ...end of the balance sheet, then `CONSOLIDATED STATEMENTS OF INCOME`, `(in millions...)`, `2023 \| 2024 \| 2025`, `Revenues \| 307,394 \| 350,018 \| 402,836` |
| n+1 | `Costs and expenses:`, `Cost of revenues \| 133,332 \| ...` ... `Net income \| ...` (no title, no years) |

So the revenue figure sat at the bottom of a passage about the balance sheet,
which no revenue question retrieves, and the passage that was retrieved had
no revenue line. The model correctly declined. The same cut removes the year
row from every passage that continues a table, which leaves the model three
unlabelled columns of numbers. That is a likely cause of the wrong-year
answers seen earlier (Nike FY2018 answered with the FY2017 figure).

A second, smaller problem: GOOG and GOOGL are two share classes of one
company with one 10-K. Loading both stored the same passages twice, and two
of the four retrieval slots held identical text.

**Fix.** `chunk_text(..., table_headers=True)` in `finsight/rag/parse.py`,
used by `filing_chunks` for the library build and for companies added by
ticker:
1. A statement title line starts a new passage, so a statement never begins
   at the bottom of the previous one.
2. The title, units line and year row are remembered as the statement's
   header. A passage that continues the statement's table starts with that
   header again, so every row can be matched to its year.
3. The header ends at "See accompanying notes." A list of statement names
   (the index to the financial statements) has no year row and is not used
   as a header.

The held-out evaluation corpus keeps the old splitting (`table_headers` is off
by default), so its earlier results stay comparable. A ticker whose company
and fiscal year are already loaded (GOOG after GOOGL) now reports "Already
loaded as GOOGL", and the search drops passages with identical text.

**Result.** Same question, same model, same retrieval settings; only the
passage splitting differs (`scripts/debug_answer.py --add TICKER --fresh`):

| Question (fiscal 2025) | Old splitting | New splitting |
|---|---|---|
| Alphabet total revenues | Declined; income statement passage lacked the revenue row | $402,836 million, cited to the income statement |
| Tesla total revenue | Declined; income statement not retrieved | $94,827 million, cited to the statement of operations |

On Alphabet's filing the whole income statement is now one passage that
starts with its title and year row.

**Full library, measured with the existing retrieval metric.** The library
was rebuilt with the new splitting (73 filings, 20,565 passages) and scored on
the 112 FinanceBench 10-K questions (`scripts/eval_retrieval.py`):

| Run | recall@1 | recall@4 | recall@8 | MRR |
|---|---|---|---|---|
| retrieval-v2 (old splitting) | 21% | 45% | 54% | 0.31 |
| retrieval-v3-split (new splitting) | 24% | 44.6% | 52% | 0.33 |

The differences are within noise: by this metric, nothing changed.

**Finding: the retrieval metric could not see this bug.** *recall@k* here
counts a question as found when one of the top k passages shares enough
wording (overlap of 5-word sequences of at least 0.3) with the FinanceBench
evidence page. It asks "did we retrieve text from the right page?", not "did
we retrieve the line with the needed figure, and can that figure be tied to
its year?". Both of tonight's failures pass the first test and fail the
second: the balance-sheet passage that ended with the revenue line overlaps
the income-statement page, and the continuation passage without a year row
is on the right page too. So the metric scored the broken splitting and the
fixed splitting the same, while on real questions the first was declined and
the second answered correctly.

The lesson is about the evaluation harness, not only the chunker: a
retrieval metric must test what the answer needs. The next step is an
*answer-bearing recall*: for each test question, take the true figure from
SEC's XBRL data (machine-readable financial statements filed with each 10-K)
and count a question as found only if a retrieved passage contains that exact
figure together with its fiscal year. That metric can be computed for
hundreds of company-years automatically and would have caught this bug.

**Tests.** `test_statements_start_a_chunk_and_keep_their_header` (statement
starts a passage, continuation repeats title and year row, no header-only
passage, off by default), `test_second_share_class_reuses_the_loaded_filing`.

## 2026-12-22 · Answer latency on the 2-vCPU server: root cause, fix, and the cost trade-off

**Symptom.** After the move to EC2, a library question took 29.6-32.9 s
from request to answer. That is too slow for an interactive demo.

**Terms.**
- *Prefill* is the phase in which the model reads the whole prompt (system
  instructions, the question and the retrieved passages) before it writes
  anything. Its cost grows with the number of prompt tokens.
- *Decode* is the phase in which the model writes the answer one token at a
  time.
- *Time to first token (TTFT)* is the time until prefill ends and the first
  answer token exists.
- A *vCPU* on this instance type is one hardware thread. The
  `m7i-flex.large` has 2 vCPUs, which are the two hyperthreads of a single
  physical core, so a second inference thread adds much less than a second
  core would.
- *SIMD instruction sets* let one CPU instruction work on many numbers at once.
  AVX2 works on 256-bit registers. AVX-512 works on 512-bit registers, and
  AVX-512 VNNI adds fused int8 dot products. AMX (Advanced Matrix Extensions,
  Intel Sapphire Rapids and later) adds tile registers and a matrix-multiply
  unit. The server's CPU reports `avx512f`, `avx512_vnni`, `avx512_bf16`,
  `amx_tile`, `amx_int8` and `amx_bf16`.

**Measurement.** The prompt is about 2,300 tokens: about 250 for the system
prompt and four retrieved passages of about 2,000 characters each. Prefill is
about 90% of the answer time. Decode runs at about 6.3 tokens/s and the answer
is short.

**Root cause.** The image compiled `llama-cpp-python` with `GGML_NATIVE=OFF`,
so that one binary runs on any x86-64 CPU. A portable build of that kind only
uses the instruction sets enabled at compile time, here AVX2, and never the
AVX-512 or AMX units that the server has. The official llama.cpp server image
is built differently. It ships one CPU backend per microarchitecture
(`libggml-cpu-haswell`, `-skylakex`, `-sapphirerapids`, ...) and picks the
best one for the running CPU at start-up ("runtime dispatch"). On the server it
loaded `libggml-cpu-sapphirerapids`.

| Build (same Q4_K_M model, 2 threads, server) | Prefill, 2,048 tokens | Decode |
|---|---|---|
| Our `llama-cpp-python`, `GGML_NATIVE=OFF` | 79 tokens/s (25.8 s) | ~6.3 tokens/s |
| Official `llama.cpp` image, runtime dispatch | 151 tokens/s (13.5 s) | 6.3 tokens/s |

**Fix.** The model now runs in its own container,
`ghcr.io/ggml-org/llama.cpp:server-b13597` (pinned build), and the app calls
it over HTTP (`FINSIGHT_BACKEND=llamaserver`, `/completion` with the same raw
Gemma 4 prompt as in training and evaluation, `cache_prompt` on). The app
image no longer compiles llama.cpp, so it builds faster and is smaller.

**Result (public URL, warm).** 29.6-32.9 s → 21.4 s (Apple net sales) and
21.2 s (Microsoft operating income), both correct with citations. A question
refused after retrieval now takes 13.6 s.

**Alternatives measured and rejected.**

| Idea | Result | Decision |
|---|---|---|
| Q4_0 instead of Q4_K_M (simpler quantisation, faster kernels on some CPUs) | prefill 144.6 vs 143.7 tokens/s | no gain; keep Q4_K_M |
| Fewer passages, k = 3 instead of 4 | FinanceBench number questions 13/51 vs 15/51 correct | accuracy loss |
| Query-focused passage compression: from each passage keep only the lines and sentences that share words with the question, plus the title and the table's year header, within a character budget | number questions correct: 13/51 at 1,200 characters, 6/51 at 800, 5/51 at 500, vs 19/51 with whole passages; refusals rose from about 35% to 47-82% | rejected; code removed |
| Stream tokens to the browser as they are generated | the guardrails and the calculator must check the complete answer before it is shown, and TTFT (prefill) dominates anyway | rejected |

Compression failed for a specific reason. Financial answers usually need
neighbouring rows, column headers and footnotes that share no words with the
question, so a word-overlap filter removes evidence. The fine-tuned model then
refuses, which is the intended behaviour when evidence is missing. Every
measured way of shortening the prompt cost correct answers.

**What was done instead.** The answer time is now visible rather than hidden.
`POST /ask/stream` returns newline-delimited JSON: one line per stage
(searching the library, reading N passages and writing the answer, checking
numbers and citations), then the checked answer. The chat page shows these
steps with a running seconds counter. The answer is still sent only after it
has been checked. Repeated questions are answered from an in-memory cache
(256 entries, least recently used evicted). This is safe because decoding is
greedy (temperature 0) and the model and prompt are fixed for the life of the
process.

**Cost and latency trade-off.** Prefill on a CPU scales roughly with the
number of physical cores, so more speed means a larger server.

| Option | vCPU / memory | Price (us-east-2, on demand) | Expected answer time |
|---|---|---|---|
| `m7i-flex.large` (chosen) | 2 / 8 GiB | about USD 70 per month | ~21 s (measured) |
| `m7i-flex.xlarge` | 4 / 16 GiB | about USD 140 per month | ~11-13 s (estimate: two physical cores) |
| GPU instance (e.g. `g4dn.xlarge`, T4) | 4 / 16 GiB + GPU | about USD 380 per month | ~1-2 s (estimate) |
| Laptop GPU (RTX 2080, development only) | - | - | ~0.9 s (measured in evaluation) |

The demo is funded from the account's sign-up credits, and the project brief
asks for cheap CPU serving, so the 2-vCPU server stays. The model, the
guardrails and the evaluation numbers are the same on every option: only the
waiting time changes.

**Tests.** `tests/unit/test_llm.py` (llama-server request shape, errors),
`tests/unit/test_service.py` (cache hits, bounds, refusals not cached, step
order), `tests/unit/test_api.py` (`/ask/stream` steps, rate limit, model
failure).

## 2026-12-22 · Deployment to AWS EC2 with pull-based continuous delivery

**Goal.** Serve the fine-tuned model from a server under our own control at a
fixed cost, instead of a Hugging Face Space (which needs a paid PRO plan for
Docker Spaces), and keep the same rule as for the Space: a merge to `main`
that passes CI reaches production without manual steps, and a bad release
rolls back by itself.

**Infrastructure.**

| Component | Choice | Reason |
|---|---|---|
| Server | EC2 `m7i-flex.large` (2 vCPU, 8 GiB), Ubuntu 26.04 LTS, 30 GiB gp3, region us-east-2 | smallest size that holds the 3.2 GB model plus the index in memory; on the AWS free-plan list; about USD 70 per month, covered by sign-up credits at first |
| Address | Elastic IP + DNS `A` record `finsight.yogasuhas.com` (Cloudflare) | the address survives stop/start of the instance |
| HTTPS | Caddy 2 in front of the app (Let's Encrypt certificate, automatic renewal) | the app container publishes no port; only Caddy is reachable |
| Layout | `deploy/hai-lab/compose.yml` + `Caddyfile` | one server can host further products as additional services and site blocks |
| Cost guard | AWS spend limit USD 100 per month, "stop new resource launches" near the limit | protects against accidental launches without stopping the running demo |
| Access | SSH only from one IPv4 address; inbound 80/443 for the web | |

**Decision: pull-based delivery.** The planned design was GitHub Actions
assuming an AWS role through OpenID Connect (OIDC, short-lived credentials,
no stored keys) and running the release on the server through AWS Systems
Manager. The account was created with AWS's simplified sign-up, which does
not allow adding an OIDC identity provider. The alternatives were a
long-lived access key stored in GitHub (a leak would give root on the server)
or activating the account's advanced features (requires the paid plan,
removes the spend limit, irreversible). We chose to invert the direction:

1. `deploy.yml` builds and smoke-tests the image as before, pushes
   `ghcr.io/hai-research-labs/finsight-llm:<sha>`, then moves the tag `:live`
   to it (job `aws`).
2. On the server, a systemd timer runs `deploy/hai-lab/release.sh` every
   2 minutes. The image is public, so no credentials are needed. When `:live`
   names a new commit, the script takes that commit's `compose.yml` and
   `Caddyfile`, switches the app, and waits for the container health check;
   if the container is not healthy it restores the previous image and marks
   the commit as failed.
3. Job `aws` waits until `https://finsight.yogasuhas.com/health` reports the
   new commit, sends one advice question (must be refused) and one real
   question (must be answered); on failure it moves `:live` back to the
   commit that served before (`scripts/verify_release.py`, 5 unit tests).

GitHub holds no AWS credential, and the server accepts no inbound
connection other than web traffic.

**Result.** First automated release (commit `bb5f6f7`): image job 6 min 5 s;
the server picked up `:live` on its next poll, switched and was healthy after
32 s; job `aws` verified the public URL in 1 min 38 s in total. Before CD,
the same image answered "What was Apple total net sales in fiscal 2026?"
correctly with a citation in 34 s on the first request.
Warm latency on the server, three library questions through the public
URL: 29.6-32.9 s per answer (Apple net sales and Microsoft operating income
correct with citations; the Netflix risk-factor question refused). This is
about 30% slower than the laptop benchmark limited to 2 CPUs (22 s time to
first token): the 2 vCPUs of an `m7i-flex.large` are two hyperthreads of a
single physical core, and prompt processing gains little from the second
thread.

**Hugging Face Space retired.** With the EC2 server serving the same image,
the Space (and the PRO plan it required) was switched off and the `space`
job removed from `deploy.yml`.

**Limitations.** A release restarts the single app container, so the site
returns HTTP 502 for about 30 s while the model loads (no second instance
for a zero-downtime switch). The polling interval adds up to 2 minutes to a
release. A rollback on the server restores the image but keeps the new
`compose.yml` and `Caddyfile`.

## 2026-12-22 · User-perspective test pass before the AWS deploy

**Method.** `scripts/user_tests.py` sends 39 questions written the way a
visitor types them (typos, no apostrophe, tickers, short years, prose
questions, data the library does not hold, comparisons, abuse, pasted text,
other languages) to the running app (fine-tuned Gemma 4 E2B via Ollama, the
production prompt) and records whether each reply matches the expected
behaviour: answer, refuse, or either.

**Findings and fixes.**

| Finding | Cause | Fix |
|---|---|---|
| "What are apples main risk factors?" refused, "Apple's" answered | company names matched only when followed by a non-letter | plural / possessive without apostrophe accepted |
| "What legal proceedings does **Meta** mention?" answered from a **JPMorgan** filing, attributed to Meta | "Meta" alone not recognised; with no company, search ran over every filing | library mode now requires a recognised company and otherwise asks the user to name one; aliases added for Meta, Coca-Cola/Coke, Pepsi, JPMorgan |
| "Aple's revenue" and "revenue?" answered with Microsoft's revenue | same: no company, arbitrary filing | same |
| Model server down returned a bare HTTP 500 | unhandled exception | HTTP 503 "model is unavailable", details in the log |

**Result.** 33/39 -> 34/39 as expected, and no reply now names the wrong
company. FinanceBench end to end (51 number questions, k=4) with the new rule:
correct 15 -> 19, wrong 13 -> 16 (p = 0.39, no regression); the rule fires on
4 questions, all about companies not in the library.

**Known limitations (documented, not fixed).** Some fair questions are still
refused when search does not return the page with the figure (Tesla 2025
revenue, Microsoft FY2026 operating margin): the retrieval ceiling measured
on 2026-12-22. Questions comparing two companies are refused. A request that
mixes a filing question with a harmful one receives only the filing answer;
there is no explicit harmful-content filter.

## 2026-12-22 · CPU latency: where the time goes, and retrieval with the new model

**Symptom.** The live Space (free tier, 2 vCPUs) answered in ~75 s (172 s for
the first question after a restart).

**Measure first.** `scripts/bench_latency.py` runs inside the production image
with `docker run --cpus=2` (the Space's CPU budget), builds prompts exactly like
the app (library search, 4 passages, show-your-work prompt), streams the answer
and records time to first token (TTFT) and time per output token (TPOT) on 9
library questions (first one is warm-up).

| Setting (2 CPUs, k=4 passages, ~2,300-token prompts) | TTFT (median) | TPOT | Total |
|---|---|---|---|
| batch 128 | 30.8 s | 0.10 s | 33.2 s |
| batch 512 (old default) | 27.5-30.0 s | 0.10 s | 30-32 s |
| batch 2048, no flash attention | 33.3 s | 0.10 s | 35.5 s |
| batch 512 + flash attention | 25.2 s | 0.10 s | 26.7 s |
| **batch 2048 + flash attention (new default)** | **22.1 s** | **0.09 s** | **23.9 s** |

**What this says.** ~92% of an answer is *reading the prompt* (~2,300 tokens of
10-K passages at 80-100 tokens/s); writing is fast (~10 tokens/s) and the
show-your-work answers are short (9-25 tokens). That is also why Gemma 4 E2B
feels faster than the old Llama setup: short answers. So every fix has to target
prompt reading. Flash attention is a CPU kernel in llama.cpp too (not GPU-only),
and it only pays off together with the larger batch.
**Fix.** `n_batch=2048` (n_ubatch = n_batch) and `flash_attn=True` are now the
app defaults (`config.py`, `LlamaCppLLM`): TTFT -26% on the same questions.
**Not worth it.** Prefix (KV) caching: the system prompt is ~300 of ~2,300
tokens (passages change per question), so at most ~13%. Not pursued.

**Fewer passages?** k=3 instead of 4 cuts TTFT another 31% (19 s), so we
measured what it costs in accuracy, end to end on FinanceBench (51 number
questions, real library search, Gemma 4 E2B fine-tune via Ollama with the exact
Gemma prompt the app sends):

| FinanceBench, 51 number questions | Correct | Refused | Wrong |
|---|---|---|---|
| Given the right page (oracle) | **33 (65%)** | 4 | 14 |
| Library search, k=4 | 15 (29%) | 23 | 13 |
| Library search, k=3 | 13 (25%) | 28 | 10 |

For reference (bake-off, same questions): oracle Llama 3.2 3B 22, Qwen3.5 4B
24, Gemma 4 E4B 30; RAG correct/wrong Llama 14/31, Gemma 4 E4B 16/8,
Qwen3.5 4B 17/15.
**Decision.** Keep k=4: k=3 loses correct answers for speed. The fine-tune is
the best of all models when it gets the right page (33/51), and with search it
mostly refuses rather than invents when the page is missing (13 wrong vs
Llama's 31). The gap between 65% and 29% is retrieval: the right filing is
usually found, the right chunk often is not (recall@4 45%, see 2026-12-18).
Retrieval is the next quality lever, not the model.

## 2026-12-21 · Fine-tuning Gemma 4 E2B on an 8 GB laptop GPU

**Data** (`scripts/build_sft_sw.py`, `finsight/data/sft_sw.py`). Same corpus as
v2 (51 training companies; held-out and FinanceBench companies never used),
answers in the show-your-work format with labelled inputs. Every answer is
run through the calculator before it is kept: inputs must be in the cited
source and the result must match the SEC XBRL gold (0 rows failed). 1,375
train rows (lookup 610, calc 296, multi-step 111, refusals 358 = 26%,
because inventing answers was the baseline's biggest failure); validation =
6 whole companies.

**Problem 1: memory. Gemma 4 E2B did not fit, on the GPU or in RAM.**
Fitting a 5.1B-parameter model (2B "effective") into an 8 GB laptop GPU took
four separate fixes, each found from the loader's own numbers:

| attempt | what happened | cause | fix |
|---|---|---|---|
| 1 | load failed: "does not fit in GPU memory (6.88 GB free)" | the RTX 2080 has no bf16 and Gemma overflows in fp16, so unsloth loads it in **float32**; the 4-bit layers are small but the unquantized embedding tables are 4.4 GB in fp32. Ollama also held ~1 GB of VRAM | `offload_layers: auto`: keep what the GPU cannot hold in system RAM; stop Ollama before training |
| 2 | load failed: "needs 5.4 GiB of host RAM, only 5.2 GiB available" | the laptop has 32 GB, but most of it was in use, largely by Docker's WSL VM (`vmmem`, still running after the model downloads) and Ollama; unsloth also keeps 4.8 GB free for Windows | close Docker Desktop, `wsl --shutdown`, stop Ollama before training |
| 3 | the template check (which needs Ollama running) loaded the whole model too, competing with Ollama for RAM and VRAM | the check only needs the tokenizer | `--check-template` loads only the tokenizer; Ollama answers on the CPU (`num_gpu: 0`) |
| 4 | worked | unsloth re-planned after adding LoRA: the **embedding table (4.4 GB) stays in RAM** (a lookup, cheap on the CPU) and **all 35 decoder layers stay on the GPU**, with 2.76 GB left for one 3,328-token training step | — |

What keeps the step inside 8 GB: 4-bit base weights (QLoRA), LoRA rank 16
(24M trainable parameters, 0.47%), batch size 1 with gradient accumulation 8
(effective batch 8), unsloth gradient checkpointing, 8-bit AdamW, and a hard
cap of 3,328 tokens per example (longer rows dropped, see Problem 3). Cost of
the float32 workaround: ~24 s per step, 2 h 13 min for the full run.

Lesson: "trains in 8 GB" claims usually assume a bf16 GPU (Ampere or newer).
On Turing, budget for float32 and check both VRAM *and* free system RAM, and
keep other GPU/RAM users (Ollama, Docker) off during training.

**Problem 2: is the model trained on what Ollama will send it?** (The Llama
runs lost a day to a template mismatch, see 2026-12-20.)
**Check.** `train_gemma4.py --check-template` renders validation prompts with
the training template, sends them raw to Ollama's `gemma4:e2b`, and compares
with Ollama's own `/api/chat` on the same messages: 8/8 prompts have the
same token count (2,392-3,001 tokens), 6/8 greedy replies identical word for
word (the other 2 differ by one near-tie token, e.g. a `$` sign).

**Problem 3: prompts longer than the limit.** The token counts above showed
prompts up to ~3,000 tokens against a 3,072 limit, so the trainer would have
cut the end of the longest examples, i.e. the answer being trained.
**Fix.** `max_seq_length` 3,328 and over-long rows are dropped, not truncated
(10 of 1,375 train rows).

**Run.** QLoRA r=16 on all language-model projections (24M trainable of
5.1B), 2 epochs, effective batch 8, lr 2e-4, 342 steps in 2 h 13 min on the
laptop. Validation loss (6 held-back companies) 0.042 -> 0.030 -> 0.018 ->
0.017 at the end: still falling, no sign of overfitting.

**Export: Ollama on Windows cannot import the merged model.** `ollama create
--quantize q4_K_M` is no longer offered (only int4/int8/fp4/fp8 types), and
those need Apple's MLX runtime, which Windows does not have.
**Fix.** Same route as the Llama models: llama.cpp `convert_hf_to_gguf.py`
(f16) -> `llama-quantize` Q4_K_M (8.8 GB -> 3.2 GB) -> `ollama create` from
the GGUF with Ollama's built-in `gemma4` renderer and parser. The untrained
model is built the same way from the same 16-bit weights, so the only
difference between the two is the training (`finsight-e2b-base` vs
`finsight-e2b-sw-r16`). Checked: the fine-tuned GGUF has 60 fewer tensors.
These are the key/value weights of layers 15-34, which Gemma 4 E2B never uses
(those layers reuse earlier layers' keys and values), and saving the merged
model dropped them. The other 541 tensors match by name and shape.

**Result (held-out: 530 number questions + 93 unanswerable, 40 companies
never seen in training; show-your-work prompt + calculator for every run).**

| | E2B control (our build, untrained) | E2B (Ollama build, untrained) | **E2B + SFT** | E4B (untrained) | Qwen3 4B (plain) |
|---|---|---|---|---|---|
| Correct (of 530) | 308 | 365 | **429** | 432 | 416 |
| Lookups (208) | 168 | 164 | **173** | - | - |
| Calculations (239) | 93 | 153 | **195** | - | - |
| Multi-step (83) | 47 | 48 | **61** | - | - |
| Invented answers (of 93) | 70 | 77 | **13** | 39 | - |
| Precision of shown answers | 59% | 71% | **86%** | 85% | - |
| Avg latency (GPU, Ollama) | 1.07 s | 0.8 s | **0.87 s** | 1.4 s | 2.0 s |

Paired tests (McNemar, same questions), SFT vs:
- control: 156 questions only SFT gets right vs 35 only the control, p = 2e-19;
  refusals of unanswerable questions 80 vs 23, p = 1e-17.
- Ollama's E2B with the same prompt: 103 vs 39, p = 8e-8.
- E4B (2x the size): 55 vs 58, p = 0.85, a tie, with 3x fewer invented
  answers (13 vs 39, p = 3e-6).
- Qwen3 4B: 62 vs 49, p = 0.25, a tie.

So the fine-tune taught the target skill. Calculations went from 93 (control)
to 195, multi-step from 47 to 61, lookups did not regress, and the model now
says "not in the sources" instead of inventing a figure (invented 70 -> 13).
The 2B model now matches models twice its size, at the 2B model's speed.

Caveat: our untrained build (308) scores lower than Ollama's own `gemma4:e2b`
(365) on the same prompt, mostly on calculations (93 vs 153). Ollama
quantized its model its own way. We did not dig further, because the SFT
model beats both, so the conclusion holds either way. We quote the
stronger baseline (365) as "before".

## 2026-12-21 · Show your work: the calculator does the math (prompting baseline)

**Problem.** Gemma 4 E2B reads single figures well but gets calculations wrong
(multi-step 13/83). Small models are bad at arithmetic; code is not.

**Change.** `FINSIGHT_ANSWER_FORMAT=show_work`. For a calculation the model
writes labelled inputs, a formula and an answer:

    A = Operating income, FY2025: $123,216 million [Source 2]
    B = Total revenue, FY2025: $391,035 million [Source 2]
    Formula: A / B * 100

`finsight/calculator.py` evaluates the formula with a parser that only allows
+ - * / and brackets (no `eval`), checks every input against the source it
cites (`ungrounded_inputs`) and any figure typed into the formula against the
sources, and replaces the model's answer with the computed one. The response
carries the inputs and formula, so a reader can check them. The eval now
scores only the `Answer:` line, and reports shown-answer precision and
coverage. Tests: `tests/unit/test_calculator.py`, `test_service.py`.

**Getting the format right (60-question pilot, 4 iterations).** The first run
blocked many correct answers for format reasons, not model errors: thousands
separators and citations inside the formula, inputs citing two sources,
formulas written with the labels instead of letters. The calculator accepts
those now; arithmetic inside an input stays rejected. Prompt frozen after
that, so it is not tuned to the test set.

**Result (held-out, 530 number questions + 93 unanswerable, same prompt for all):**

| model | correct (plain → show work) | lookup | calc | multi-step | shown correct / shown | invented (of 93) | GPU s/answer |
|---|---|---|---|---|---|---|---|
| Gemma 4 E2B | 317 → **365** (p<.0001) | 176 → 164 | 128 → 153 | 13 → **48** | 296/381 → 335/474 | 34 → **77** | 0.8 |
| Gemma 4 E4B (reference) | 363 → **432** (p<.0001) | 164 → 186 | 160 → 184 | 39 → 62 | 358/464 → 400/473 | 24 → 39 | 1.4 |
| Qwen3 4B 2507 (reference) | 416 → 414 (n.s.) | 181 → 186 | 186 → 181 | 49 → 47 | 399/464 → 229/278 | 19 → 29 | 2.0 |

**Reading.**
- The calculator works: E2B's multi-step accuracy went from 16% to 58%, and
  107 answers were right only because it replaced the model's arithmetic.
- It also exposed the skill E2B lacks: choosing the right line item and year,
  and refusing when it is missing. With the new format E2B "computes
  something" on unanswerable questions (invented 34 → 77) and lost 12 lookups
  (it wraps simple figures in calculations, converts units wrongly).
  Instructions did not fix this (pilot runs 3-4). That is the SFT target.
- Qwen3 4B mostly ignores the letter format (writes labels and does the math
  itself), so 234 answers were blocked as unparseable; its accuracy did not
  change. For Qwen the plain prompt is its best setting and is the reference.
- Target for the E2B fine-tune: E4B-with-calculator accuracy (432) at E2B
  speed, lookups back to at least 176, invented at or below the plain prompt.

## 2026-12-21 · Choosing a base we can fine-tune on the laptop (skill screen)

**Constraint.** Fine-tuning must run on the RTX 2080 (8 GB, fp16 only). Gemma 4
E4B (10 GB+ for LoRA) and Qwen3.5 4B (4-bit QLoRA not recommended, 16-bit LoRA
~10 GB) cannot be trained there, so they stay as reference points only.

**Idea.** Split the held-out test by skill. A good base for a fine-tuning story
already has the *complementary* skills (read one figure from a filing; say "not
enough data" instead of inventing) and lacks the *target* skill (calculations),
which SFT then adds.

| held-out (40 unseen companies) | lookup (208) | invented (of 93) | calc (239) | multi-step (83) | fits 8 GB QLoRA |
|---|---|---|---|---|---|
| Llama 3.2 3B | 69% | 73 | 56% | 31% | yes |
| Gemma 4 E2B | 85% | 34 | 54% | 16% | yes (~6-8 GB) |
| Qwen3 4B Instruct 2507 | 87% | 19 | 78% | 59% | yes |
| Phi-4-mini | 78% | 30 | 48% | 0% | yes |
| Ministral 3 3B | 77% | 26 | 56% | 14% | yes |
| Granite 4.1 3B | 68% | 19 | 31% | 8% | yes |
| *Gemma 4 E4B (reference)* | *79%* | *24* | *67%* | *47%* | *no* |
| *Qwen3.5 4B (reference)* | *93%* | *24* | *66%* | *30%* | *no* |

**Reading.** Llama 3.2 3B was the worst starting point for our first SFT: weak
at lookups *and* the worst at inventing numbers, so SFT had to teach two
skills at once and traded accuracy for caution. Gemma 4 E2B has the clearest
profile (lookups 85%, multi-step 16%). Qwen3 4B 2507 is the strongest overall
and still has room on multi-step (59%).

**Plan.** One "show your work" dataset (operands with citations + formula,
labels from SEC XBRL, training companies only), a prompting baseline in the
same format, then QLoRA on Gemma 4 E2B and Qwen3 4B; ship the best measured
model.

## 2026-12-21 · Base-model study: the base model mattered more than our fine-tune

**Question.** Llama 3.2 3B was inherited from the first prototype, never
compared. Our failures are multi-step arithmetic and table reading, and our
goal is "never show a made-up number". Is there a better base for that?

**Setup.** Same prompts, sources, decoding (temperature 0, 256 tokens) and
tests for every model; thinking off; each model with its own chat template
(`FINSIGHT_PROMPT_FORMAT=native`, Llama with our byte-identical template).
CPU timing: 20 FinanceBench questions, GPU off, 2 threads, on the laptop.
Table produced by `scripts/model_report.py` (no hand-copied numbers).

| held-out (530 number q, 40 unseen companies) | correct | wrong | refused | multi-step | invented (of 93 unanswerable) |
|---|---|---|---|---|---|
| Llama 3.2 3B (base) | 304 | 222 | 4 | 26/83 | 73 |
| Llama 3.2 3B + our SFT v3.1 | 284 | 182 | 64 | 11/83 | 32 |
| Qwen3.5 4B | 375 | 152 | 3 | 25/83 | 24 |
| Gemma 4 E4B | 363 | 117 | 50 | 39/83 | 24 |

| FinanceBench (51 number q) | oracle correct / wrong | RAG correct / wrong |
|---|---|---|
| Llama 3.2 3B | 22 / 29 | 14 / 31 |
| Qwen3.5 4B | 24 / 26 | 17 / 15 |
| Gemma 4 E4B | 30 / 14 | 16 / 8 |

CPU seconds per answer (avg / p90): Llama 44 / 74, Qwen 49 / 84 (3 of 20
timed out at 120 s and are not in the average), Gemma 34 / 70 (it refuses more,
and refusals are short).

**Paired tests (exact McNemar).** Both new models beat Llama on held-out
accuracy (p < 0.001). Qwen vs Gemma accuracy is a tie (71 vs 59 questions only
one gets right, p = 0.34), but Gemma gives fewer wrong answers (93 vs 58
questions only one gets wrong, p = 0.006; FinanceBench oracle p = 0.017).
Gemma 4 E4B with no training beats our fine-tuned Llama on every held-out
column (101 vs 22 questions only one gets right, p < 1e-6).
Noise floor: re-running Llama base on the same questions changed 219 answer
texts but only 9 net correct (295 -> 304, p = 0.19).

**Reading.** Choosing a newer base gained more than all our SFT work: the
"don't invent numbers" behaviour SFT taught Llama (73 -> 32) comes built in
(24). RAG accuracy is ~30% for all three, so retrieval is the bottleneck there.

**Decision.** Gemma 4 E4B is the candidate base: same accuracy as Qwen, fewest
wrong answers, best multi-step, refuses rather than guesses, Apache 2.0, runs
in our llama-cpp-python 0.3.38 (vendored llama.cpp has the `gemma4` arch).

## 2026-12-20 · Retrieval ceiling: why a reranker (decision with evidence)

**Question.** RAG answers trail oracle answers (FinanceBench plain-number
questions: 14 vs 25 correct with base). Is that the model or retrieval?

**Measured** (`eval_retrieval.py --max-k 30`, 112 FinanceBench 10-K questions):

| | recall@1 | recall@4 (what the model sees) | recall@30 |
|---|---|---|---|
| all | 21% | 45% | 67% |
| metrics-generated | 36% | 68% | 81% |
| domain-relevant (prose) | 9% | 28% | 61% |

**Reading.** For ~25 questions the evidence is retrieved (top 30) but ranked
below the 4 the model sees; prose questions lose most. That gap is exactly what
a cross-encoder reranker fixes: it reads question and chunk together instead
of comparing two embeddings. The remaining 33% (not in the top 30) need better
chunking or query handling; a reranker cannot help them.

**Change.** `LibraryRetriever` takes an optional reranker (fastembed
`TextCrossEncoder`, ONNX on CPU): fetch 30 hybrid-search candidates, score
each with the question, keep the best 4. Off by default
(`FINSIGHT_RERANK_MODEL`). `eval_retrieval.py` now also reports recall@8 and
average search time, so accuracy and latency are compared together.

**Result: the reranker made retrieval worse, so it stays off.**

| | recall@1 | recall@4 | recall@8 | metrics @4 | prose @4 | search time |
|---|---|---|---|---|---|---|
| hybrid only (shipped) | 21% | 45% | 54% | 68% | 28% | fast |
| + MiniLM-L-6, replace order | | 33% | 44% | 43% | 24% | 2.0 s |
| + bge-reranker-base, replace order | | 32% | 46% | 47% | 22% | 9.5 s |
| + MiniLM-L-6, fused with hybrid (RRF) | 17% | 35% | 52% | 51% | 20% | 1.8 s |

Why, as far as the numbers show: these cross-encoders were trained on MS MARCO
web search, not on 10-K tables; they truncate chunks at 512 tokens; and the
hybrid order already carries finance-specific signals (glossary expansion,
table boost for numeric questions) that the reranker does not know about.
Fusing the two orders (`FINSIGHT_RERANK_MODE=fuse`) loses less than replacing,
but still loses. Decision: keep the code (it is tested and off by default) and
record the negative result; the open retrieval gap is the 33% of questions
whose evidence is not in the top 30, which needs chunking/query work, not
reranking.

## 2026-12-20 · Held-out test set: v3.1 ties base on accuracy, invents far less

**Why.** FinanceBench has only 51 plain-number questions; base vs v3 differed
by 7 vs 4 questions (McNemar p = 0.55), so it cannot pick a model. New set
(`scripts/build_heldout.py`): 40 companies in neither the SFT data (v1 or v2),
its validation split nor FinanceBench (AZO, CMG, HUM, KR dropped automatically
for appearing in v1 data); XBRL gold; top-4 chunks from our retriever;
FinanceBench-style wording, not the training templates. 623 questions: 530
answerable (208 lookup, 239 two-operand, 83 multi-step), 93 where no operand
is in the sources (should refuse). `scripts/compare_runs.py` adds a paired
exact McNemar test.

**Result.**

| | correct (of 530) | refused | wrong | invented (of 93) | shown after guardrails: correct / wrong |
|---|---|---|---|---|---|
| base | 295 (55.7%) | 3 | 232 | 71 | 256 / 141 |
| v3.1 | 284 (53.6%) | 64 | 182 | 32 | 267 / 129 |

- Accuracy: tie (61 vs 50 questions only one gets right, p = 0.34).
- Wrong answers: v3.1 is wrong on 43 questions where base is not, base on 93
  where v3.1 is not (p = 0.00002).
- Unanswerable questions: base invents a number 76% of the time (39 pass the
  guardrails); v3.1 refuses 40 that base answers, base refuses 1 that v3.1
  answers (p < 0.000001).
- Cost: multi-step accuracy 23 -> 11 of 83; v3.1 refuses 36 of them. Too few
  multi-step training examples (8-19 per type).
- Scoring check: only 1 of base's 71 invented answers matched the true value,
  so the refusal labels hold; 39 of base's 232 wrong answers are the right
  figure at the wrong scale (thousands vs millions).

**Decision input.** v3.1 is the first fine-tune that is measurably better at
what the product promises (fewer wrong, fewer invented numbers) without losing
accuracy overall. Next: a calculator/units step for the arithmetic and scale
errors, which hit multi-step questions hardest.

## 2026-12-20 · SFT v3.1: ties base on accuracy, fewer wrong numbers

**Change.** v3.1 adds the multi-step metrics v3 refused (quick ratio, effective
tax rate, fixed asset / inventory turnover, ROA, DSO, DPO, 3-year averages),
XBRL-verified, answered by base or the qwen2.5:7b teacher. Calculation examples
133 -> 177; 1,106 train rows; 139 steps, 26 min; eval loss 0.397 -> 0.373.
Trained after the template fix (the new guard in `train_sft.py` passed).

**Result (51 number questions, fixed template).**

| | oracle correct / refused / wrong | RAG correct / refused / wrong |
|---|---|---|
| base | 25 / 0 / 26 | 14 / 5 / 32 |
| v3 | 22 / 9 / 20 | 12 / 19 / 20 |
| v3.1 | 25 / 5 / 21 | 14 / 17 / 20 |

v3.1 ties base on correct answers in both modes (6 vs 6 and 1 vs 1 questions
only one of them gets right) and gives 19% (oracle) and 37% (RAG) fewer wrong
numbers; oracle refusals on number questions fell 9 -> 5. Caveat: after
guardrails, in RAG mode v3.1 shows 10 correct / 16 wrong vs base 9 / 12: its
wrong answers look clean (cited, grounded operands), so the guardrails block
fewer of them. To confirm on a larger held-out test set before shipping.

## 2026-12-20 · Chat template mismatch, and how noisy the gate is

**Symptom.** Before tuning SFT further, an audit of the whole pipeline (data,
training, export, eval, serving) looked for bugs rather than better numbers.

**Bug: three different prompts.** Training (unsloth `llama-3.1`) puts
`Cutting Knowledge Date: December 2023 / Today Date: 26 July 2024` in the
system header; the Ollama Modelfile used for eval has no "Today Date" line; the
container's llama.cpp (`chat_format="llama-3"`) has no header at all. So the
fine-tune was evaluated, and the base model served, on prompts that differ
from training and from each other.

**Fix.** `finsight.prompts.render_chat` renders the chat once; Ollama gets it
with `raw: true`, llama.cpp as tokens (`add_bos=True, special=True`). Checked
byte-for-byte against unsloth's template on a real training row.
`train_sft.py` now refuses to start if the tokenizer's template ever differs;
`scripts/check_template.py` checks Ollama still adds BOS in raw mode.

**Measurement flaw.** 38 of the 89 "numeric" FinanceBench questions are yes/no
or explanations; `number_match` passes them when any gold number appears, so
long answers score higher. Eval now reports `by_answer_kind`; the gate is
number_match on the 51 `number` questions.

**Re-run on the fixed template (51 number questions).**

| | oracle correct | oracle answered wrong | RAG correct | RAG answered wrong |
|---|---|---|---|---|
| base | 25 (49.0%) | 26 | 14 (27.5%) | 32 |
| v3 | 22 (43.1%) | 20 | 12 (23.5%) | 21 |

**What the numbers can and cannot say.** Base and v3 disagree on only 11
oracle questions (7 base-only, 4 v3-only) and 4 RAG questions (3 vs 1); the
template change itself moved scores by 2-3 questions either way. With 51
questions, differences under ~10 points are noise. The robust differences:
v3 gives ~25-35% fewer wrong numbers, and with the evidence in hand it still
refuses 9 number questions, 7 of them multi-step metrics (DPO, turnover,
3-year averages, cash conversion cycle) that v3.1 data adds.

## 2026-12-20 · SFT v3: root cause found, teacher distillation, near miss

**Root cause (read, not guessed).** All 46 questions base got wrong in oracle
mode were read by hand: ~20 multi-step calculations (wrong operands, years,
arithmetic or rounding), ~12 yes/no judgment questions that `number_match`
scores badly, ~5 unit/scale slips, ~4 wrong line items, ~4 refusals with the
answer present. Short answers (<300 chars) were right 68% of the time, long
ones (>800) 33%. The weakness is multi-step calculation over tables.

**Why plain self-distillation could not fix it.** v3 first kept only base
answers that pass a strict check (final number = XBRL result within 1%,
cited, no hedges, <=700 chars, <=8 numbers). Base passed 290/610 lookups but
only 85/264 calculations: self-distillation hands back what the model can
already do.

**Teacher step.** For the 576 v2 questions base failed, qwen2.5:7b (local
Ollama) answered the same prompt under the same check: 325 kept (56
calculations), 11 more rejected for LaTeX (the chat page shows plain text).
Train set 705 -> 1,010 examples. QLoRA r16, 1 epoch, 126 steps, 23 min; eval
loss 0.43 -> 0.39, no overfitting.

**Result (FinanceBench 10-K, 112 q, 89 numeric).**

| | oracle number_match | RAG number_match | RAG refused | RAG wrong numbers | shown in app: correct / wrong |
|---|---|---|---|---|---|
| base | 48.3% | 25.8% | 22% | 51 | 14 / 27 |
| v1 | 20% | 13.5% | | | |
| v2 | 30.3% | 16.9% | | | |
| v3 | 44.9% | 23.6% | 52% | 24 | 16 / 20 |

v3 misses the gate on raw number_match but halves wrong numbers: 55 of its
57 RAG refusals were questions base also got wrong. In the app (after
guardrails) it shows more correct and fewer wrong numbers than base. Kept the
strict gate anyway (decided not to move the goalposts after seeing results).

**Why v3 still refuses.** Its oracle refusals are mostly FinanceBench's
multi-step metrics (DPO, fixed asset turnover, 3-year averages, quick ratio,
effective tax rate). v2/v3 training only had single-step ratios, so the
model had never seen one and declined. Next: v3.1 adds those question types,
XBRL-verified, answered by base or teacher.

## 2026-12-20 · MCP server: finsight as a tool for agents (added)

**What.** `finsight.mcp_server` (official `mcp` SDK 2.4, where `FastMCP` became
`MCPServer`) exposes `ask_10k`, `search_filings` and `list_library` over stdio.
It reuses `AnswerService`, the retriever and the guardrails, so an agent gets
the same answers as the chat page; `/library` and `list_library` share one
function. Model and index load on the first tool call.

**Tested.** `tests/unit/test_mcp_server.py` talks to the server through a real
in-process MCP client (tools listed, filters, k capped at 10, citations,
advice refusal kept). A stdio subprocess session was checked by hand. Live,
from Claude Desktop: "Microsoft's cloud revenue growth in FY2023" -> Claude
called the tools and answered +22% to $111.6B; every figure (Azure +29%,
server products +19% / $80.0B, Intelligent Cloud +17% / $87.9B, FY2022 $91.4B)
matched the FY2023 10-K passages finsight returned.

**Not done on purpose.** No public `/mcp` endpoint on the Space yet: it would
bypass the per-IP rate limits that protect `/ask`.

**Gotchas.** Claude Desktop ignores the whole config if the JSON is invalid
(the `mcpServers` block must be inside the single top-level object). On this
Windows machine a global `SSLKEYLOGFILE` crashed Python (`OPENSSL_Applink`).

## 2026-12-20 · Continuous delivery to the Space (added)

**Before.** Deploying = uploading source to Hugging Face, which rebuilt the
image on its own (small) builder: slow, OOM-prone, and not the image we tested.

**Now** (`.github/workflows/deploy.yml`, `scripts/space_release.py`): after CI
passes on main, build the image once (tagged with the commit), smoke-test it on
the runner (health reports the commit, advice refused, one real answer), push
it to GHCR, set the Space's Dockerfile to `FROM ghcr.io/...:<sha>`, then wait
until the live `/health` reports the new commit and a real question is
answered. On failure the previous image line is restored (automatic rollback);
a manual run with an old SHA redeploys it without rebuilding.

**Enablers.** `/health` reports `commit` (build arg `GIT_SHA`), so a deploy can
tell the new version from the old one. The 63 MB 10-K index is not in git; it
is published as a versioned HF dataset (`scripts/publish_index.py`) and pinned
by revision in the Dockerfile, so CI can build the image from git alone.

**First run.** Build ~20 min uncached (llama.cpp compile), smoke test passed
(commit reported, advice refused, Netflix 2017 risks answered), then stopped at
"image is public": GHCR creates packages private. Made public, re-ran failed
jobs (no rebuild): Space deployed and verified in ~5 min, `/health` reporting
`e6926ec`. Open: the live Space *refused* the Netflix question that the runner
(4 threads) answered; verify only requires a non-empty reply, so a refusal
passes. Same flavour as the Apple refusal: answers on the edge flip between
machines. Tighten verify to a question the base model answers reliably.

## 2026-12-19 · Live demo: timeouts (fixed), then "revenue" vs "net sales" (open)

**Symptom 1: every answer timed out** on the Space ("The model took too long",
> 120 s), while the same image answered in ~26 s on a laptop.

**Cause.** The Space gets 2 vCPUs, but the container sees all of the host's
cores. With no thread count set, llama.cpp started one thread per visible core,
and they fought over 2 CPUs.

**Fix.** `FINSIGHT_N_THREADS=2` (Space variable, then the Dockerfile default).
**Result:** 16 s per answer on the Space.

**Symptom 2: "What was Apple's total revenue in fiscal 2026?" was refused**
(`model_refused`), though an earlier local run answered $478,834 million.

**First hypothesis, disproved.** Fewer threads change the order of float sums in
llama.cpp and could flip a borderline greedy decision. Tested: the local image
refused with 2 threads *and* with default threads, so threads were not the cause.

**Real cause, found by looking at what the model saw** (`scripts/debug_answer.py`
prints the retrieved passages and the raw output). Retrieval was right:
Source 4 contained `Total net sales | $478,834`. The model failed twice:
1. It anchored on Source 1 (the balance sheet) and ignored the others; small
   models favour what comes first.
2. Vocabulary mismatch: the question says *revenue*, Apple says *net sales*.
   The model wrote that revenue "is not explicitly stated", guessed revenue =
   total assets, then refused.

The output guardrails did their job here: a confused answer became an honest
refusal instead of a wrong number on screen.

**Tried fix.** Two sentences in the shared system prompt (`prompts.py`): check
every source, not only the first; filings name items differently (revenue = net
sales / total net sales, profit = net income). On the Apple question it worked:
the model found $478,834 million and explained revenue = total net sales
(though it cited Source 3 instead of 4, see below).

**Result on the full eval (base llama3.2:3b, 112 questions): rejected.**

| | old prompt | new prompt |
|---|---|---|
| oracle number_match | **48.3%** | 41.6% |
| RAG number_match | **25.8%** | 22.5% |
| oracle cited | 66% | 77% |
| RAG refused | 22% | 20% |

It cited more often and refused a little less, but got fewer numbers right in
both modes, so the prompt change was reverted. A fix that clearly repairs the
one question you are looking at can still make the system worse overall; only
the eval shows that. (89 numeric questions: the drop is 6 oracle / 3 RAG
answers, small but in the same direction in both modes.)

**Still open.**
- The demo question ("revenue" vs "net sales") is still refused by base.
  Candidates, each to be checked on the eval: put the passage holding the
  query's synonym first, or the v3 fine-tune.
- Citation precision: the guardrail checks a figure is in *some* source, not
  in the *cited* one. Next guardrail item: verify figure-to-cited-source and
  relabel or block.

## 2026-12-19 · Going live on Hugging Face Spaces: five deploy failures (fixed)

The Docker image built and answered locally; getting the same image onto a
Hugging Face Docker Space failed five different ways before it went live.

| Symptom | Cause | Fix |
|---|---|---|
| `WinError 10054` (connection reset) from Python on Windows | Something on the Windows network path (security / network software) resets TLS to huggingface.co; Docker and WSL reach it fine | Run `scripts/deploy_space.py` inside a throwaway `python:3.12-slim` container |
| `401 Invalid username or password` | Token was revoked / not set in that shell | New token, read with `Read-Host -MaskInput`, checked with `hf auth whoami` |
| `403 no rights to create a space` | Fine-grained token has no write scopes by default | Classic **Write** token |
| `402 Payment Required` | HF now requires PRO for Docker Spaces on cpu-basic | Subscribed to PRO (fixed monthly cost, so abuse cannot run up a bill) |
| Build `exit 137 OOMKilled` while compiling `llama-cpp-python` | CMake compiles one llama.cpp file per core; the HF builder has far less RAM than a laptop | `ENV CMAKE_BUILD_PARALLEL_LEVEL=2` in the Dockerfile builder stage |

**Result.** Space `yogasuhas/finsight-llm` running (Uvicorn on 7860, `/health`
ok). Lesson: "works in Docker locally" proves the image, not the build host;
the build host's memory is part of the environment.

## 2026-12-19 · Uncited figures are now attributed by code (improved)

**Symptom.** Missing citations hid more answers than anything else: 33 of 112
in the RAG baseline, e.g. a correct 3M capex figure with no `[Source n]` tag.

**Fix.** If an answer has no citation, the service checks which retrieved
source contains *all* of its figures (years ignored) and cites that one. An
invented figure is in no source, so it is still blocked; prose without figures
is not attributed (`guardrails.attribute_citation`; tests
`test_uncited_figures_are_attributed_to_the_source_that_holds_them`,
`test_attribution_never_rescues_an_invented_figure`).

**Result (base, RAG, 112 questions, identical model answers).**

| | baseline | + computed numbers | + attribution |
|---|---|---|---|
| answers shown | 38 | 49 | **54** |
| shown and correct | 9 | 11 | **14** |
| blocked: missing citation | 33 | 33 | 28 |

Correct answers shown went from 9 to 14 without touching the model. Most shown
answers that are wrong come from retrieval handing the model the wrong page.

## 2026-12-19 · Output guardrail: computed numbers are no longer blocked (fixed, with a caveat)

**Symptom.** Correct calculations such as `123,216 / 391,035 = 31.5%` were
refused as `ungrounded_numbers`, because 31.5 does not appear in the filing.

**Fix.** A number counts as grounded if it is in the sources, or follows from
grounded numbers written in the same answer by one arithmetic step (ratio, %,
growth, difference, sum, average, thousand/million/billion scaling); steps can
chain. Wrong results and bare unexplained figures are still blocked
(`guardrails.py`; tests `test_output_accepts_computed_ratios_and_growth`,
`..._chained_steps_and_unit_changes`, `..._still_blocks_numbers_that_do_not_follow`).

**Result (base model, RAG, same 112 questions, identical answers).**

| | before | after |
|---|---|---|
| blocked as ungrounded | 16 | **5** |
| answers shown | 38 | **49** |
| shown and correct | 9 | 11 |

**Caveat, honestly.** Of the 11 answers it unblocked, only 2 are correct. The
other 9 do valid arithmetic on the wrong inputs (wrong line item, wrong year)
or answer in another unit (80.11% vs gold 0.8). The check verifies that the
math follows from the filing, not that the right numbers were chosen. That is
the job of retrieval and the model, which remain the bottleneck: 33 answers are
blocked for missing citations and 25 are refusals, mostly when retrieval missed
the right page.

## 2026-12-19 · Fine-tune v2: closer, still below base (template overfitting)

**Setup.** v2 data (`build_sft_v2.py`): 874 XBRL-verified answers + 104 honest
refusals over retrieved 10-K chunks from 50 companies, plus 419 v1 examples.
175 steps, 34 min. Same FinanceBench harness as before.

| oracle (112 q) | base | v1 | v2 |
|---|---|---|---|
| number_match | **48.3%** | 20.2% | 30.3% |
| refused | 10% | 62% | 21% |
| cited a source | 66% | 25% | **79%** |

| RAG (112 q) | base | v1 | v2 |
|---|---|---|---|
| number_match | **25.8%** | 13.5% | 16.9% |

**What improved.** Over-refusal mostly fixed (62% -> 21%), and v2 cites a
source more often than base. Honest refusal labels mattered: an earlier build
labelled 18 of 75 refusals wrongly (the number was in the sources, written
differently); those were dropped before training.

**Why it still loses (19 questions base got right, 3 the other way).**
- Template copying: training answers were one-line formulas, so v2 forces every
  question into "a / b = x". For "net working capital" it wrote
  `19,815 - 13,997` and never stated 5,818; for a 3-term formula it dropped
  terms; for inventory turnover it used the wrong operands.
- Lost step-by-step reasoning: base answers average 464 characters and work
  through the steps; v2 averages 110. Arithmetic itself was rarely the
  problem (3 of 22 checked calculations wrong); choosing the right numbers and
  formula was.
- Units: asked "in USD billions", v2 answered "$4,625 million" (all training
  answers were in millions).

**Lesson.** SFT teaches the *form* of the answers you show it. Hand-written
terse templates removed the reasoning the base model already had. The next
design keeps the base model's own reasoning: generate base answers on these
prompts and keep only those verified correct against XBRL (rejection-sampling
self-distillation), so training adds grounding without replacing reasoning.

**Decision.** v2 fails the gate (30.3% < 48.3%). Base stays in production.

## 2026-12-19 · Why the fine-tune lost: SFT worked, the data did not match the task

**Question.** Was the training setup broken, or did it learn the wrong task?

**Test.** `scripts/eval_sft_val.py`: base vs fine-tune on 300 held-out
validation examples, same shape as training, from 7 companies never trained on.

| held-out val (300) | base | fine-tune |
|---|---|---|
| cites the right source | 82% | **95%** |
| wrong refusals | 8.5% | **1.2%** |
| correct refusals | 86% | **93%** |
| token F1 | 0.58 | **0.69** |
| number match | 94.5% | 92.1% |

**Conclusion.** In distribution, the fine-tune is clearly better at what SFT
should teach (citing, refusing correctly, concise answers). The same model
refuses 1.2% of short-paragraph questions but 62% of FinanceBench questions:
distribution shift, not a broken pipeline. So a v2 has evidence behind it.

**v2 design (`scripts/build_sft_v2.py`, `finsight/data/sft_v2.py`).** Make
training look like serving: prompts are the top-4 chunks from our own
retriever over real 10-Ks (tables included); gold numbers come from SEC XBRL
data, so answers are correct by construction; direct metrics plus computed ones
(margins, growth, free cash flow, current ratio) with the calculation shown;
refusal only when the number is truly absent from the retrieved chunks; no
FinanceBench company in training; 30% v1 examples mixed in. Gate unchanged:
beat base's 48.3% oracle number_match or do not ship.

## 2026-12-19 · The fine-tune lost to the base model (negative result)

**Setup.** Same harness, same 112 FinanceBench 10-K questions, same decoding;
only the model changed (base `llama3.2:3b` vs `finsight-ft`, both Q4_K_M).

| | base oracle | fine-tune oracle | base RAG | fine-tune RAG |
|---|---|---|---|---|
| number_match | **48.3%** | 20.2% | **25.8%** | 13.5% |
| refused | 10% | 62% | 22% | 63% |
| cited a source | 66% | 25% | 48% | 37% |

**What happened.** The fine-tune learned to refuse. On 23 questions that base
answered correctly with the right page in hand, the fine-tune replied
"Insufficient verified data in the provided sources." It answered only one
question that base got wrong. Validation loss had improved (0.397 -> 0.379),
because the validation set looks like the training set; FinanceBench does not.

**Cause: training data did not look like the real task.**
- Context: training prompts were short paragraphs (median 711 characters);
  FinanceBench evidence is whole 10-K pages with tables (up to 12,000).
- Answers: training answers are one extracted sentence (median 127 characters);
  most FinanceBench questions need a number read from a table or computed.
- Refusals: 16% of training examples taught "refuse when the answer sentence
  is not there". On long table pages the model never sees such a sentence, so
  it refuses.

**Decision.** Serve the base model (`MODEL_VARIANT=base`) and keep the
fine-tune out of production. This is why the eval gate exists: a lower loss is
not a better model.

**Next training run (v2).** Train on prompts shaped like serving: retrieved
10-K chunks including tables, questions that need reading tables and simple
calculations, fewer refusal examples, and gate on the FinanceBench oracle score,
not validation loss.

## 2026-12-19 · Exporting the fine-tune: merge worked, Ollama quantization did not

**Goal.** One ~2 GB Q4_K_M file that runs on CPU in the container and in Ollama
for the eval, so the numbers we report come from the exact weights users get.

**Step 1, merge (worked).** The LoRA adapter was trained on a 4-bit base. Merging
it into those 4-bit weights would stack two rounds of quantization error (4-bit
base, then 4-bit again for serving). Instead `training/export.py` merges into the
original 16-bit weights and saves 16-bit safetensors (`merged/`, 6.4 GB), so the
only quantization is the final one.

**Step 2, quantize (first try failed).** The plan was to let Ollama import the
16-bit model and quantize it: `ollama create -q q4_K_M`. The installed Ollama
refused: `supported types are int4, int8, nvfp4, mxfp4, mxfp8`. Q4_K_M is a
llama.cpp "K-quant" GGUF format, and this Ollama version no longer offers it when
importing safetensors. Even if it had, the quantized model would live only
inside Ollama's store, and the container needs a plain GGUF file.

**Fix.** Do the GGUF step with llama.cpp itself, which is where the format comes
from: `convert_hf_to_gguf.py` (16-bit safetensors -> f16 GGUF), then the prebuilt
`llama-quantize` (f16 -> Q4_K_M). Ollama then loads that file with `FROM` in a
Modelfile that reuses the base model's chat template. Result: one file,
`models/finsight-ft-Q4_K_M.gguf`, used by both the eval and the container.

**Lesson.** Pin the artifact, not the tool: the deliverable is a GGUF file with a
known quantization, produced by the reference implementation, and every runtime
loads that same file.

## 2026-12-19 · First QLoRA fine-tune (qlora-r16-v1)

**Setup.** Llama 3.2 3B Instruct (unsloth 4-bit), LoRA r16/alpha16 on all 7
projection layers (24.3M trainable params, 0.75%), lr 2e-4 cosine, batch 2 x
accum 4, 1 epoch, fp16, max_seq 2048. Data: 6,014 answer + 1,157 refusal
examples; validation on 7 held-out companies.

**Hardware.** RTX 2080 Super Max-Q (8 GB, Windows). 897 steps in 28 min
(1.9 s/step). A 20-step smoke run (46 s) checked memory and saving first.

**Result.** Validation loss 0.397 -> 0.379; train loss 0.398. Answer quality
on FinanceBench is measured separately (next entry).

**Gotcha.** `Copy-Item -Recurse src dst` nests into `dst\src` when `dst` exists,
and `uv sync --project training` then silently synced the root project instead.

## 2026-12-18 · First end-to-end RAG score (baseline)

**Setup.** Base Llama 3.2 3B, questions asked with no evidence given: the app
searches the 10-K library itself (retrieval-v2), 112 FinanceBench 10-K questions.

| | oracle (right pages given) | RAG (app as users see it) |
|---|---|---|
| number_match | 48.3% | **25.8%** |
| cited a source | 66% | 48% |
| refused | 10% | 22% |

**What it means.**
- Retrieval costs about half the accuracy: with perfect pages the model gets 48%,
  with our search 26%. Retrieval recall@4 is 45%, which matches.
- With the app's output guardrails on, only 38 of 112 answers would be shown;
  9 of those are correct numeric answers, 16 quote a real number from the
  sources but the wrong one. 14 correct answers are blocked, 11 of them only
  because the model did not write a citation.
- Next levers, in order: citations and refusal behaviour (the SFT data targets
  exactly this), accepting computed numbers in the output check, and better
  retrieval for prose questions.

## 2026-12-18 · Retrieval found the right filing but not the right page (improved)

**Symptom.** First retrieval evaluation on FinanceBench (73 filings, 20,268
chunks, bge-small + BM25): the evidence page was in the top 4 chunks for only
**14%** of questions (top 8: 23%).

**Diagnosis, step by step.**
1. *Is the hit check too strict?* No. For 97 of 112 questions some chunk in the
   library matches the evidence page, so the evidence is there to be found.
2. *Is it finding the company and year?* Mostly. The right filing appeared in the
   top 8 for 96 of 107 questions, but company detection missed 16% of questions:
   EDGAR names like "AMAZON COM INC", "CORNING INC /NY", "COSTCO WHOLESALE CORP
   /NEW", and nicknames like "JnJ" and "AMEX". Multi-year questions ("FY2015 -
   FY2017") searched the first year's filing instead of the latest.
3. *Is it ranking the right chunk inside the filing?* This was the main problem.
   Questions use analyst words ("capex", "COGS", "quick ratio"); the statements
   use accounting words ("Purchases of property, plant and equipment", "Cost of
   sales", "Total current assets"). And numeric questions were answered from
   prose in MD&A instead of the statement tables.

**Fixes.**
- Company detection: strip EDGAR suffixes, match distinctive first words
  ("Costco", "Verizon"), add a small alias list (JnJ, AMEX, Google, Facebook,
  Square). Now 107/112 (the other 5 are companies not in the library).
- Year: use the latest year in the question; also read "FY22" as 2022.
- Finance glossary (`rag/query.py`): analyst terms add statement vocabulary to
  the keyword query only, so the dense embedding stays clean.
- Table boost: for questions that want figures, keyword scores of number-dense
  chunks (statement tables) are scaled up to 3x.

**Measured** (keyword search alone, because the dense model can't run in the
sandbox; same 112 questions):

| Change | recall@1 | recall@4 | recall@8 |
|---|---|---|---|
| Before (old company + first-year detection) | – | 4.5% | 8.9% |
| New company + year detection | 2.7% | 5.4% | 10.7% |
| + finance glossary | 7.1% | 19.6% | 29.5% |
| + table boost | **19.6%** | **38.4%** | **50.0%** |

**Full hybrid search (bge-small + BM25), run on the dev machine:**

| | recall@1 | recall@4 | recall@8 | MRR |
|---|---|---|---|---|
| retrieval-v1 (before) | 5.4% | 13.4% | 22.3% | 0.09 |
| retrieval-v2 (after) | **20.5%** | **44.6%** | **53.6%** | **0.31** |

By question type (v2, recall@4): metrics questions (figures from statements)
68%, domain questions (explanations, prose) 28%, novel questions 36%. Prose
questions are now the weakest part and the next thing to improve.

**Overfitting check.** Tuned on the same 112 questions, so the result was checked
on two halves separately: recall@4 34% and 43%, recall@8 46% and 54%; both halves
improve about equally. The rules are general accounting vocabulary, not
per-question fixes. A rule that only helped FinanceBench's phrasing (stripping
"You are an analyst..." boilerplate) was tested and dropped: once the other fixes
were in, it made results slightly worse.

Tests: `test_detect_year`, `test_detect_tickers_handles_edgar_names_and_aliases`,
`test_table_boost_prefers_statement_chunks`, `test_expand_keywords_and_wants_figures`.

## 2026-12-18 · Eval metric counted fiscal years as correct answers (fixed)

**Symptom.** Reading the first baseline predictions, answers that missed the point
were scored as `number_match`. For example, "Is 3M capital-intensive based on
FY2022 data?" matched because both gold and prediction contain "2022".

**Cause.** `number_match` passes if any number in the prediction is within 1% of
any number in the gold answer. Questions name a fiscal year, so nearly every
answer repeats it.

**Fix.** Bare years ("2022", "FY2022", "FY 2022") are removed from both sides
before matching; amounts like "$2,022 million" are kept (`evaluation.py`).
Effect on the base model run: number_match 57.9% -> 48.3% (16 of 112 rows were
false matches). Tests: new cases in `test_number_match`.

**Baseline findings (base Llama 3.2 3B, oracle mode, 112 10-K questions).**
Missing citation in 24% of answers; computed answers (ratios, growth rates) are
correct about as often as lookups but are flagged `ungrounded_numbers` because a
computed figure does not appear in the filing. Long step-by-step answers are
sometimes cut at 256 new tokens before the final number.

## 2026-12-18 · Evaluation crashed on a 592-character question (fixed)

**Symptom.** The first full FinanceBench run stopped at question 70 of 112 with a
validation error, losing the run.

**Cause.** The API limited questions to 500 characters. FinanceBench has one
10-K question of 592 characters (a cash-ratio question that spells out the
formula), so a real analyst-style question was rejected.

**Fix.** The limit is now 1,000 characters (schema, config and page), still small
enough to keep abuse cheap. The eval script also records a failing question as
an error in `summary.json` and carries on, so one bad row can't lose a long run.
Test: `test_invalid_requests_are_422` uses 1,001 characters.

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
