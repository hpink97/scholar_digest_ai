# Component benchmark, 2026-11-29

Decision rule, fixed before running: for each role, the highest primary score among eligible models wins. Models within one item's worth of the top are treated as tied, and the cheapest of those wins. Failed calls count as wrong. Mid-tier models are quality ceilings for grading and the pre-check, not eligible there.

12 papers across biology, biomedicine, computer science, chemistry, physics and earth science. Total spend: $1.55.

## Candidate grading

Primary metric: ranking: own paper scored above a same-field and an off-field paper (ties count half).

| model | primary | ranking | own_scored_2plus | off_field_scored_0 | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|---|---|
| upstage/solar-mini-4-5 **(chosen)** | 1.000 | 1.000 | 1 | 1 | 0 | 0.008 | 0.707 |
| decisions:scaledown/classify-1 | 1.000 | 1.000 | 1 | 0.917 | 0 | 0.030 | 0.418 |
| decisions:typesafe/jev-1.14 | 1.000 | 1.000 | 1 | 1 | 0 | 0.033 | 0.280 |
| mistralai/ministral-8b-2512 | 1.000 | 1.000 | 1 | 1 | 0 | 0.080 | 0.571 |
| deepseek/deepseek-v4.1-flash | 1.000 | 1.000 | 1 | 1 | 0 | 0.096 | 0.670 |
| anthropic/claude-haiku-5.5 | 1.000 | 1.000 | 1 | 1 | 0 | 0.101 | 0.959 |
| thinkingmachines/inkling-2-mini | 1.000 | 1.000 | 1 | 1 | 0 | 0.103 | 2.073 |
| openai/gpt-5.4-nano | 1.000 | 1.000 | 1 | 1 | 0 | 0.122 | 0.711 |
| google/gemini-3.1-flash-lite | 1.000 | 1.000 | 1 | 1 | 0 | 0.143 | 0.772 |
| meta/muse-ember | 1.000 | 1.000 | 1 | 1 | 0 | 0.344 | 1.934 |
| openai/gpt-6.2-sol *(reference)* | 1.000 | 1.000 | 1 | 1 | 0 | 1.265 | 1.186 |
| anthropic/claude-sonnet-5.5 *(reference)* | 1.000 | 1.000 | 1 | 1 | 0 | 1.931 | 0.949 |
| qwen/qwen3.5-9b | 0.917 | 0.917 | 0.917 | 1 | 1 | 0.070 | 0.825 |

Chosen: `upstage/solar-mini-4-5` (top eligible score 1.000; tie band 0.042).

## Research pre-check

Primary metric: accuracy on 24 questions (12 answerable from the paper, 12 needing other literature).

| model | primary | accuracy | recall_needs_literature | specificity | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|---|---|
| upstage/solar-mini-4-5 **(chosen)** | 1.000 | 1 | 1 | 1 | 0 | 0.008 | 0.763 |
| google/gemini-3.1-flash-lite | 1.000 | 1 | 1 | 1 | 0 | 0.142 | 0.896 |
| thinkingmachines/inkling-2-mini | 1.000 | 1 | 1 | 1 | 0 | 0.157 | 3.392 |
| deepseek/deepseek-v4.1-flash | 1.000 | 1 | 1 | 1 | 0 | 0.219 | 0.846 |
| meta/muse-ember | 1.000 | 1 | 1 | 1 | 0 | 0.508 | 2.190 |
| anthropic/claude-sonnet-5.5 *(reference)* | 1.000 | 1 | 1 | 1 | 0 | 1.878 | 0.933 |
| decisions:typesafe/jev-1.14 | 0.958 | 0.958 | 1 | 0.917 | 0 | 0.030 | 0.231 |
| anthropic/claude-haiku-5.5 | 0.958 | 0.958 | 1 | 0.917 | 0 | 0.113 | 0.887 |
| openai/gpt-5.4-nano | 0.958 | 0.958 | 1 | 0.917 | 0 | 0.121 | 0.733 |
| openai/gpt-6.2-sol *(reference)* | 0.958 | 0.958 | 0.917 | 1 | 0 | 1.223 | 1.134 |
| qwen/qwen3.5-9b | 0.917 | 0.917 | 0.917 | 0.917 | 0 | 0.076 | 0.876 |
| mistralai/ministral-8b-2512 | 0.917 | 0.917 | 1 | 0.833 | 0 | 0.082 | 0.568 |
| decisions:scaledown/classify-1 | 0.583 | 0.583 | 0.667 | 0.500 | 0 | 0.027 | 0.359 |

Chosen: `upstage/solar-mini-4-5` (top eligible score 1.000; tie band 0.042).

## Claim judging

Primary metric: balanced accuracy on 12 supported and 12 falsified claims.

| model | primary | balanced_accuracy | accepts_supported | rejects_unsupported | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|---|---|
| decisions:typesafe/jev-1.14 **(chosen)** | 1.000 | 1.000 | 1 | 1 | 0 | 0.032 | 0.227 |
| deepseek/deepseek-v4.1-flash | 1.000 | 1.000 | 1 | 1 | 0 | 0.092 | 0.618 |
| thinkingmachines/inkling-2-mini | 1.000 | 1.000 | 1 | 1 | 0 | 0.102 | 5.091 |
| meta/muse-ember | 1.000 | 1.000 | 1 | 1 | 0 | 0.266 | 1.604 |
| openai/gpt-6.2-sol | 1.000 | 1.000 | 1 | 1 | 0 | 1.220 | 1.046 |
| anthropic/claude-sonnet-5.5 | 1.000 | 1.000 | 1 | 1 | 0 | 1.930 | 0.873 |
| qwen/qwen3.5-9b | 0.958 | 0.958 | 1 | 0.917 | 0 | 0.076 | 0.793 |
| anthropic/claude-haiku-5.5 | 0.958 | 0.958 | 1 | 0.917 | 0 | 0.099 | 0.837 |
| google/gemini-3.1-flash-lite | 0.958 | 0.958 | 1 | 0.917 | 0 | 0.149 | 0.727 |
| google/gemini-4-neon | 0.958 | 0.958 | 0.917 | 1 | 1 | 5.092 | 4.004 |
| decisions:scaledown/classify-1 | 0.917 | 0.917 | 1 | 0.833 | 0 | 0.029 | 0.464 |
| openai/gpt-5.4-nano | 0.917 | 0.917 | 1 | 0.833 | 0 | 0.125 | 0.653 |
| upstage/solar-mini-4-5 | 0.875 | 0.875 | 1 | 0.750 | 0 | 0.008 | 0.548 |
| mistralai/ministral-8b-2512 | 0.833 | 0.833 | 1 | 0.667 | 0 | 0.086 | 0.499 |

Chosen: `decisions:typesafe/jev-1.14` (top eligible score 1.000; tie band 0.042).

## Reference reader

Primary metric: mean of quote verified, unrelated source flagged, and a 3-provider panel's faithful and useful votes.

| model | primary | quote_verified | flags_unrelated_source | panel_faithful | panel_useful | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|---|---|---|
| thinkingmachines/inkling-2-mini **(chosen)** | 1.000 | 1 | 1 | 1 | 1 | 0 | 0.233 | 14.032 |
| anthropic/claude-haiku-5.5 | 0.979 | 1 | 1 | 0.917 | 1 | 0 | 0.304 | 1.661 |
| upstage/solar-mini-4-5 | 0.958 | 1 | 1 | 0.833 | 1 | 0 | 0.021 | 1.112 |
| deepseek/deepseek-v4.1-flash | 0.958 | 1 | 1 | 0.833 | 1 | 0 | 0.338 | 1.774 |
| google/gemini-3.1-flash-lite | 0.958 | 1 | 1 | 0.833 | 1 | 0 | 0.486 | 1.102 |
| openai/gpt-5.4-nano | 0.938 | 1 | 1 | 0.750 | 1 | 0 | 0.371 | 1.306 |
| meta/muse-ember | 0.938 | 0.917 | 1 | 0.917 | 0.917 | 1 | 0.762 | 3.474 |
| qwen/qwen3.5-9b | 0.875 | 0.750 | 1 | 0.750 | 1 | 0 | 0.157 | 1.889 |
| mistralai/ministral-8b-2512 | 0.833 | 0.833 | 1 | 0.833 | 0.667 | 0 | 0.201 | 2.460 |

Chosen: `thinkingmachines/inkling-2-mini` (top eligible score 1.000; tie band 0.021).
