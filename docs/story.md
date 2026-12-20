# The story (draft notes, consolidated into the README at the end)

## The problem

LLMs make up numbers. In finance a confident wrong number is worse than no
answer. The question this project answers:

> Can a small, cheap, self-hosted model answer questions about SEC 10-K filings
> in a way you can verify, and how do you prove it?

**Why small and self-hosted.** Many firms cannot send filings, models or client
questions to an external API (compliance, cost, data residency). A 3B model on
a 2-vCPU CPU is the realistic setup for them. Large hosted models are the easy
case; this project takes the hard one.

## What was built and shown (numbers in docs/engineering-log.md)

- **Every answer is checkable.** It cites the filing passage; code blocks any
  figure that is not in the sources or computable from them. The system prefers
  "insufficient data" to a guess.
- **Measured, not vibes.** 112 FinanceBench 10-K questions, oracle and RAG
  modes. Retrieval recall@4 13% -> 45%; correct answers shown 9 -> 14 from
  guardrail fixes alone, without touching the model.
- **Honest fine-tuning.** The first QLoRA fine-tune lost to the base model
  (20% vs 48%). Diagnosed instead of shipped: data shift (v1), then template
  copying (v2). A prompt "fix" that repaired the demo question was rejected by
  the eval (48.3% -> 41.6%) and reverted. Judgment over wishful thinking.
- **Production discipline.** CI (ruff, mypy, pytest); CD that builds one image,
  smoke-tests it, ships that exact image to the live Space, verifies the new
  commit is serving and answering, and rolls back automatically; a 10-K index
  pinned as a versioned dataset, so images are reproducible from git.
- **Usable by agents.** MCP server (ask_10k, search_filings, list_library):
  an agent such as Claude uses finsight as a grounded evidence source. In a test,
  Claude wrote the answer and checked each figure against the passages finsight
  returned (Microsoft Cloud +22% to $111.6B, FY2023 10-K, all figures verified).

## Who can use it

- Analysts and students checking a figure quickly, with its source.
- Journalists fact-checking company claims against filings.
- AI agents that need filing data they can cite instead of recalling it.

## 30-second interview version

"LLMs hallucinate numbers, which makes them risky for financial documents. I
built a system where a small, self-hosted model answers 10-K questions with
citations, and anything it cannot back up is blocked. Then I measured
everything: retrieval, accuracy, and a fine-tune that failed and why. It is
deployed with CI/CD and exposed as MCP tools for agents."

## Still open (to finish the story)

- SFT: make a fine-tune beat base on the same eval (v3 self-distillation),
  then serve it (FINSIGHT_MODEL_VARIANT=finetuned) on AWS with CD.
- "revenue" vs "net sales" refusals; citation precision (figure must be in the
  cited source).
