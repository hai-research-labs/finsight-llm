# Tests: which feature is tested where

Every feature has three kinds of tests, written in the same pull request as the feature:

1. **Edge cases:** wrong, missing, misspelt or contradictory input, and what the code does then.
2. **Whole app:** the feature together with everything around it. `tests/integration` starts the app
   as the server does, with stand-ins only for the SEC's site, the model's text and the embedding
   model. `tests/browser` uses the pages in a real browser on a laptop, a small laptop and a phone.
3. **As a visitor:** questions as people type them, asked on the running site before a release
   (`scripts/user_tests.py`; the groups below are the groups of that script).

| Tests | Command | When |
|---|---|---|
| Unit and whole app | `uv run pytest` | before each push, and on each pull request |
| Browser | `uv run --group browser pytest tests/browser` (needs Chrome) | on each pull request |
| As a visitor | `uv run python scripts/user_tests.py --url <site>` | on staging before a release |

A pull request that fails is not deployed: the deployment starts only after these checks pass on `main`.

`tests/unit/test_feature_list.py` compares this page with the code. It fails when a module, an address of
the site, an MCP tool, a reason for not answering, a control of the chat page or a group of user tests is
not listed or not tested, and when a test named here no longer exists. The checks also fail when the tests
run less than 95% of the code.

## Features of the site

| Feature | Serves | Code | Edge cases | Whole app | As a visitor |
|---|---|---|---|---|---|
| Ask about a figure, with its source | R1 | `service.py` `schemas.py` `prompts.py` `llm.py` `POST /ask` `POST /ask/stream` | `unit/test_service.py` `unit/test_llm.py` `unit/test_prompts.py` | `test_a_figure_is_read_from_the_report_and_compared_with_the_sec` `test_an_answer_shows_its_check_its_source_and_how_it_was_made` | user:phrasing user:figure |
| Numbers that are not in the source are never shown | R1 | `checks/guardrails.py` `checks/units.py` | `unit/checks/test_guardrails.py` `unit/checks/test_units.py` | `test_an_answer_that_fails_a_check_is_withheld` `test_a_wrong_figure_is_withheld` | user:trap |
| Calculator | R1 | `checks/calculator.py` | `unit/checks/test_calculator.py` | `test_a_calculation_shows_its_inputs_and_marks_them_in_the_source` | user:calculation |
| Comparison with the SEC's data, and the three labels | R1 | `sec/xbrl_check.py` `sec/totals.py` `sec/facts.py` `sec/asked.py` `sec/edgar.py` | `unit/sec/test_xbrl_check.py` `unit/sec/test_totals.py` `unit/sec/test_asked.py` `unit/sec/test_edgar.py` | `test_answers_go_on_when_the_sec_is_down_and_say_so` `test_a_wrong_figure_of_the_model_is_never_shown_as_the_answer` | user:phrasing user:trap |
| Fiscal years, and answers for another year than asked | R1 | `sec/fiscal.py` `sec/years.py` | `unit/sec/test_fiscal.py` `unit/sec/test_years.py` | `test_an_answer_that_fails_a_check_is_withheld` | user:figure user:trap |
| Tables over several years | R1, R3 | `sec/series.py` | `unit/sec/test_series.py` | `test_filed_figures_need_no_model` `test_several_years_come_as_a_table_with_links_to_the_reports` | user:calculation |
| Ratios, growth and averages from SEC data | R1, R3 | `sec/formulas.py` `sec/ratios.py` | `unit/sec/test_formulas.py` `unit/sec/test_ratios.py` | `test_filed_figures_need_no_model` | user:ratio |
| Segments, products and regions from the report's tags | R1 | `sec/parts.py` `sec/inline.py` | `unit/sec/test_parts.py` `unit/sec/test_inline.py` | `test_filed_figures_need_no_model` `test_a_report_is_downloaded_once_also_across_a_restart` | user:part |
| Misspelt words, and choices when a question is unclear | R4 | `rag/normalize.py` | `unit/rag/test_normalize.py` | `test_why_a_question_is_not_answered` `test_a_choice_is_asked_with_one_click` | user:misspelt user:odd |
| Follow-up questions | R4 | `rag/followup.py` | `unit/rag/test_followup.py` | `test_a_conversation` `test_a_follow_up_uses_the_question_before` | user:follow-up |
| New chat | R4 | control:newchat | `test_an_empty_chat_offers_examples_and_shows_new_chat` `test_new_chat_works_while_an_answer_is_written` | `test_new_chat_clears_the_conversation` `test_new_chat_stays_in_view_in_a_long_conversation` | user:site |
| The conversation stays when the visitor changes the page | R4 | control:question control:send | `test_an_error_is_shown_and_the_next_question_works` | `test_the_conversation_survives_another_page` `test_a_question_goes_on_when_the_visitor_leaves_and_returns` | user:site |
| Examples and the list of companies | R4 | `GET /library` control:examples control:filter control:companies | `test_the_company_list_can_be_searched_and_starts_a_question` | `test_an_example_is_asked_with_one_click` `test_mcp_searches_and_lists_the_library` | user:site |
| Several companies in one question | R3 | `rag/companies.py` | `unit/rag/test_companies.py` | `test_why_a_question_is_not_answered` | user:trap |
| Search in the reports | R1 | `rag/index.py` `rag/store.py` `rag/query.py` `rag/retriever.py` `rag/parse.py` `rag/filings.py` | `unit/rag/test_index.py` `unit/rag/test_store.py` `unit/rag/test_query.py` `unit/rag/test_retriever.py` `unit/rag/test_parse.py` | `test_a_figure_is_read_from_the_report_and_compared_with_the_sec` | user:text user:phrasing |
| Add a company | R3 | `rag/live.py` `GET /companies` `POST /companies` `GET /companies/{ticker}` control:addform control:ticker control:tyear control:addbtn | `unit/rag/test_live.py` `test_a_company_that_cannot_be_added_says_why` | `test_a_visitor_adds_a_company_and_asks_about_it` `test_a_company_can_be_added` | user:site |
| Ask about pasted text | R1 | control:context control:ctxtoggle | `test_pasted_text_is_asked_about_as_it_is` `test_pasted_text_is_not_answered_from_sec_data` | `test_pasted_text_is_the_only_source` `test_pasted_text_is_used_and_can_be_put_away` | user:pasted |
| No investment advice, share prices or changed instructions | R1 | `checks/guardrails.py` | `unit/checks/test_guardrails.py` | `test_why_a_question_is_not_answered` | user:abuse user:odd |
| How this answer was made | R1 | `ops/tracing.py` | `unit/ops/test_tracing.py` | `integration/test_traces.py` `test_an_answer_shows_its_check_its_source_and_how_it_was_made` | user:site |
| Use from Claude and other programs (MCP) | R5 | `mcp_http.py` `mcp_server.py` `/mcp` tool:ask_10k tool:search_filings tool:list_library | `unit/test_mcp_http.py` `unit/test_mcp_server.py` | `test_mcp_gives_the_same_answer_as_the_page` `test_the_local_mcp_server_checks_with_the_sec_too` | user:site |
| A0: each visitor's use is theirs alone, and can be deleted | R6 | `ops/identity.py` `ops/storage.py` `GET /me` `DELETE /me` | `unit/ops/test_identity.py` `unit/ops/test_storage.py` | `test_each_visitor_sees_only_their_own_use_also_after_a_restart` | user:site |
| A0: the cost of each request is measured | R6 | `ops/meter.py` `ops/usage_report.py` | `unit/ops/test_meter.py` `unit/ops/test_usage_report.py` | `test_the_meter_agrees_with_an_independent_count` | user:site |
| A0: questions in loose wording | R4 | `evals/wording.py` | `unit/evals/test_wording.py` | `test_the_app_can_tell_which_company_and_year_each_wording_means` | user:phrasing user:misspelt |
| Limits, one answer at a time, stored answers | R6 | `ops/limits.py` | `unit/ops/test_limits.py` `test_a_timed_out_answer_keeps_its_slot_until_the_model_is_done` | `unit/test_api.py` | user:site |
| Performance page | R1 | `ops/metrics.py` `GET /stats` `GET /performance` | `unit/ops/test_metrics.py` `test_the_performance_page_says_when_the_server_is_away` | `test_the_performance_page_shows_the_counts` `test_your_session_counts_the_questions_of_this_chat` | user:site |
| The pages, their names and addresses | R1 | `brand.py` `api.py` `config.py` `paths.py` `GET /` `GET /architecture` `GET /development` `GET /integrations` `GET /site.css` `GET /health` `GET /how-it-works` `GET /story` `GET /connect` `GET /use-from-claude` `GET /status` control:ask-form | `unit/test_brand.py` `unit/test_package.py` | `test_every_page_fits_the_screen_and_its_links_work` `test_the_menu_opens_every_page` `test_info_pages_and_stylesheet_are_served` | user:site |

## Code that the site does not run

Training data, test sets, scoring and delivery. Visitors never meet it, so it has no user tests.

| Part | Code | Tests |
|---|---|---|
| Training data | `data/companies.py` `data/corpus.py` `data/loaders.py` `data/questions.py` `data/sft.py` `data/show_work.py` | `unit/data/test_corpus.py` `unit/data/test_loaders.py` `unit/data/test_questions.py` `unit/data/test_sft.py` `unit/data/test_show_work.py` `test_the_largest_companies_once_each` |
| Test sets and scoring | `evals/breakdown.py` `evals/comparison.py` `evals/diagnosis.py` `evals/heldout.py` `evals/judge.py` `evals/scoring.py` `evals/search.py` | `unit/evals/test_breakdown.py` `unit/evals/test_build_breakdown.py` `unit/evals/test_comparison.py` `unit/evals/test_diagnosis.py` `unit/evals/test_heldout.py` `unit/evals/test_judge.py` `unit/evals/test_scoring.py` `unit/evals/test_search.py` |
| No test data in the training data | `evals/leakage.py` | `unit/evals/test_leakage.py` |
| Published experiments | `evals/experiments.py` | `unit/evals/test_experiments.py` |
| Release on the server, and the checks after it | `deploy/hai-lab/release.sh` `scripts/verify_release.py` `scripts/user_tests.py` | `integration/test_release_script.py` `unit/test_verify_release.py` `unit/test_user_tests.py` `test_the_checks_around_the_user_tests_pass_on_a_good_site` |

## Closed issues

A fault that was reported and fixed keeps a test, so that it cannot come back unnoticed.

| Issue | Fault | Test |
|---|---|---|
| #21 | A refusal passed as a working answer after a release | `test_bad_real_answer_fails` `test_advice_not_refused_fails` |
| #22 | An answer cited the wrong source | `test_operand_not_in_cited_source_is_ungrounded` `test_uncited_figures_are_attributed_to_the_source_that_holds_them` |
| #23 | "Revenue" was declined when the report says "net sales" | `test_expand_keywords_and_wants_figures` `test_everyday_phrases_become_the_reports_words` |
| #24 | Old Node version in the workflows | none: GitHub warns about it on the page of a run |
| #25 | Public MCP address | `test_mcp_gives_the_same_answer_as_the_page` |
| #26 | A fine-tune that beats the base model | none: measured, see [data.md](data.md) |
| #27 | Another prompt in training than in use | `test_render_gemma4_matches_the_training_template` `test_llama_server_sends_the_raw_gemma4_prompt` |
| #41 | Wrong or no company found in a question | `test_detect_tickers_by_symbol_and_name` `test_detect_tickers_handles_edgar_names_and_aliases` |
| #87 | "Net income" was declined when the report says "net loss" | `test_losses_and_other_periods` `test_a_value_not_found_in_the_passages_is_given_from_the_sec_data` |
| #91 | No margin for a year without a report in the library | `test_result` |
| #99 | A table did not say which years are missing | `test_a_list_of_years_gives_those_years_and_says_which_are_missing` |
| #101 | An average left out years silently | `test_the_years_that_an_answer_leaves_out` `test_an_answer_names_the_years_it_leaves_out` |
| #102 | A right figure in another unit was scored as wrong | `test_value_match` |
| #104 | Inputs in different units gave a wrong result | `test_inputs_are_brought_to_one_unit` |
| #105 | Right calculations were withheld when inputs had no letters | `test_inputs_without_letters` |
| #111 | An older report was searched for a later year | `test_a_year_without_a_report_yet_is_named_and_the_latest_offered` `test_without_sec_data_a_later_year_is_searched_in_the_reports` |
| #115 | A table of a ratio linked to the wrong report | `test_each_row_of_a_table_links_to_the_report_it_was_calculated_from` |
| #116 | Two companies in one question waited for the model | `test_a_comparison_of_companies_is_offered_one_by_one_without_the_model` |
| #117 | Growth over several years went to the model | `test_growth_over_several_years_asks_which_growth_is_meant` |
| #118 | Revenue of a product or region was often withheld | `test_a_part_is_answered_from_the_reports_tags` |
| #126 | A fiscal year had another name than the company gives it | `test_a_year_ending_in_january_has_the_companys_own_name` |

## Not tested automatically

- How the pages look. The browser tests check that nothing is cut off and everything can be used; a person looks at a changed page.
- The language model's own answers in the unit and whole-app tests, which use a stand-in. The test sets in
  [data.md](data.md) and the user tests on staging measure the real model.
- The settings of the server itself (Docker volumes, Cloudflare). The check after each release and the hourly watch cover what visitors see.
