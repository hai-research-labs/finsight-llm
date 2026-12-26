# Product: who it is for, and why each feature exists

This page ties the development of finWren to a customer and a problem. Every feature serves a
requirement below, and every pull request names the requirement it serves.

## Customer

An analyst at an investment firm of one to five people who follows 20 to 40 US listed companies.
There is no team to divide the reading, and no budget for an institutional research terminal.

This profile is an assumption drawn from published research. It has not been confirmed in customer
interviews yet.

## Problem

Each company files a long annual report (10-K) every year, and most of it repeats the year before.
The analyst has to find what changed, compare companies, and trust the numbers.

| Need | Evidence |
|---|---|
| Changes between filings are missed, and they matter | 10-Ks were more than six times longer in 2014 than in 1995. Companies that changed their report wording went on to earn lower returns than companies that did not, and the market did not react when the reports came out ([Cohen, Malloy and Nguyen, "Lazy Prices"](https://www.nber.org/papers/w25084); [NBER Digest](https://www.nber.org/digest/nov18/w25084.shtml)) |
| AI output has to be checked by hand | 59% of 510 US finance professionals verify or re-create AI output by hand all or most of the time ([Hebbia survey](https://www.hebbia.com/resources/diligence-paradox-survey); run by a vendor of AI tools) |
| AI agents still get financial research wrong | The best systems stay below 45% final-answer accuracy on 928 expert-written tasks ([BigFinanceBench](https://arxiv.org/abs/2606.03829)) |
| Comparing is harder than looking up | Across 17 language models, performance falls when a question moves from one filing to several years or several companies ([Fin-RATE](https://arxiv.org/abs/2602.07294)) |

## Requirements

| | The analyst needs to |
|---|---|
| R1 | see at once how far to trust a figure: each one is cited and recomputed, and a label says whether the result was also compared with the company's SEC data. An answer that fails a check is withheld |
| R2 | see what changed since last year's report, in the text and in the figures |
| R3 | compare companies and years on the same definitions |
| R4 | ask in everyday words, and ask follow-up questions |
| R5 | give a whole task ("screen these companies") and get a memo with sources |
| R6 | keep their own work private, on a service whose running cost is known |

## Features

R1 is served today for figures: citations, the calculator, the SEC cross-check, multi-year tables, and three labels:

- **SEC verified:** the result equals what the company filed for the item and year asked.
- **Found in the filing, not SEC verified:** each figure is in the passage it cites, but the result was not
  compared with SEC data: the item is not a standard one, the question was not recognized as asking for it,
  or the SEC could not be reached. The reader should check the passage.
- **Withheld:** an answer was written but failed a check.

Its measurements are in the [README](../README.md#results). Next, in order:

| | Feature | Serves | Measure | Target before the next feature starts |
|---|---|---|---|---|
| A0 | Storage separated by user, metering of each request, loose-wording test set | R4, R6 | isolation tests; accuracy on formal and loose wording | one user can never read another's data; one meter row per request; a full wording result recorded as the baseline |
| A1 | More figures checked against the filing itself (segments, products, regions, management discussion); answers about text with the supporting sentences word for word | R1 | a sealed test on new companies ([data.md](data.md#test-sets-for-a1)); faithfulness scored by a judge model; the 530 number questions | at least 95% of the shown figures right and no fewer shown; at least half of the figure questions in under 2 s; faithfulness of at least 0.80 (now 0.71) with at least 30 of 61 text questions answered (now 20); no significant loss on the 530 |
| A2 | What changed between two annual reports | R2 | changes found, on report pairs labelled by hand | at least 90% of added and removed risk factors found; at least 80% of those reported are real (proposed) |
| A3 | Peer comparison and about 25 ratios | R3 | match with values computed by hand from the filings | at least 98%, every mismatch explained (proposed) |
| A4 | Follow-up questions | R4 | follow-ups rewritten correctly | at least 90%; at least 90% of ambiguous ones ask instead of guessing (proposed) |
| A5 | Agent for screening and memos | R5 | 30 tasks against a large model working alone | no unsupported number; more correct facts than the large model alone (proposed) |
| A6 | Charts | R3 | visual check against the table | every point links to its filing |

After these come quarterly (10-Q) and current (8-K) reports, a watchlist that reports what a new
filing changed, and export of memos with their sources (R2, R5). The watchlist also holds the analyst's own
criteria for each company, such as "gross margin above 70%" or "customer concentration". Each new filing
then shows for each one: met, not met, wording changed, or not enough evidence, with the figure or sentence it
comes from (R1, R2). It does not say whether to buy or sell.

## Not in scope

Investment advice, price forecasts, news and share prices.
