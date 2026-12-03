# Component benchmark, 2026-11-29

Decision rule, fixed before running: for each role, the highest primary score among eligible models wins. Models within one item's worth of the top are treated as tied, and the cheapest of those wins. Failed calls count as wrong. Mid-tier models are quality ceilings for grading and the pre-check, not eligible there.

12 papers across biology, biomedicine, computer science, chemistry, physics and earth science. Total spend: $0.46.

## Candidate grading

Primary metric: ranking: own paper scored above a same-field and an off-field paper (ties count half).

| model | primary | ranking | own_scored_2plus | off_field_scored_0 | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|---|---|
| deepseek/deepseek-v4.1-flash | 0.875 | 0.875 | 1 | 0 | 0 | 0.119 | 0.906 |
| upstage/solar-mini-4-5 **(chosen)** | 0.750 | 0.750 | 1 | 0 | 0 | 0.008 | 0.973 |
| decisions:scaledown/classify-1 | 0.750 | 0.750 | 1 | 0 | 0 | 0.028 | 0.658 |
| decisions:typesafe/jev-1.14 | 0.750 | 0.750 | 1 | 0 | 0 | 0.032 | 0.446 |
| qwen/qwen3.5-9b | 0.750 | 0.750 | 1 | 0 | 0 | 0.063 | 0.779 |
| mistralai/ministral-8b-2512 | 0.750 | 0.750 | 1 | 0 | 0 | 0.073 | 0.669 |
| openai/gpt-5.4-nano | 0.750 | 0.750 | 1 | 0 | 0 | 0.117 | 0.706 |
| google/gemini-3.1-flash-lite | 0.750 | 0.750 | 1 | 0 | 0 | 0.134 | 0.838 |
| thinkingmachines/inkling-2-mini | 0.750 | 0.750 | 1 | 0 | 0 | 0.143 | 4.892 |
| anthropic/claude-haiku-5.5 | 0.750 | 0.750 | 1 | 0 | 0 | 0.144 | 1.178 |
| meta/muse-ember | 0.750 | 0.750 | 1 | 0 | 0 | 0.445 | 2.390 |
| openai/gpt-6.2-sol *(reference)* | 0.750 | 0.750 | 1 | 0 | 0 | 1.353 | 1.448 |
| anthropic/claude-sonnet-5.5 *(reference)* | 0.750 | 0.750 | 1 | 0 | 0 | 1.899 | 0.987 |
| google/gemini-4-neon *(reference)* | 0.750 | 0.750 | 1 | 0 | 0 | 10.609 | 6.667 |

Chosen: `upstage/solar-mini-4-5` (top eligible score 0.875; tie band 0.250).

## Research pre-check

Primary metric: accuracy on 24 questions (12 answerable from the paper, 12 needing other literature).

| model | primary | accuracy | recall_needs_literature | specificity | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|---|---|
| decisions:typesafe/jev-1.14 | 1.000 | 1 | 1 | 1 | 0 | 0.029 | 0.210 |
| qwen/qwen3.5-9b | 1.000 | 1 | 1 | 1 | 0 | 0.063 | 0.378 |
| thinkingmachines/inkling-2-mini | 1.000 | 1 | 1 | 1 | 0 | 0.105 | 4.802 |
| openai/gpt-5.4-nano | 1.000 | 1 | 1 | 1 | 0 | 0.114 | 0.762 |
| google/gemini-3.1-flash-lite | 1.000 | 1 | 1 | 1 | 0 | 0.131 | 0.709 |
| anthropic/claude-haiku-5.5 | 1.000 | 1 | 1 | 1 | 0 | 0.133 | 1.305 |
| deepseek/deepseek-v4.1-flash | 1.000 | 1 | 1 | 1 | 0 | 0.173 | 0.991 |
| meta/muse-ember | 1.000 | 1 | 1 | 1 | 0 | 0.379 | 2.550 |
| openai/gpt-6.2-sol *(reference)* | 1.000 | 1 | 1 | 1 | 0 | 1.105 | 1.149 |
| anthropic/claude-sonnet-5.5 *(reference)* | 1.000 | 1 | 1 | 1 | 0 | 1.820 | 0.997 |
| google/gemini-4-neon *(reference)* | 1.000 | 1 | 1 | 1 | 0 | 6.057 | 4.427 |
| upstage/solar-mini-4-5 **(chosen)** | 0.500 | 0.500 | 1 | 0 | 0 | 0.008 | 1.122 |
| decisions:scaledown/classify-1 | 0.500 | 0.500 | 0 | 1 | 0 | 0.025 | 0.528 |
| mistralai/ministral-8b-2512 | 0.500 | 0.500 | 1 | 0 | 0 | 0.075 | 0.582 |

Chosen: `upstage/solar-mini-4-5` (top eligible score 1.000; tie band 0.500).

## Claim judging

Primary metric: balanced accuracy on 12 supported and 12 falsified claims.

| model | primary | balanced_accuracy | accepts_supported | rejects_unsupported | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|---|---|
| decisions:typesafe/jev-1.14 | 1.000 | 1.000 | 1 | 1 | 0 | 0.028 | 0.229 |
| qwen/qwen3.5-9b | 1.000 | 1.000 | 1 | 1 | 0 | 0.061 | 0.578 |
| deepseek/deepseek-v4.1-flash | 1.000 | 1.000 | 1 | 1 | 0 | 0.083 | 0.575 |
| anthropic/claude-haiku-5.5 | 1.000 | 1.000 | 1 | 1 | 0 | 0.087 | 1.104 |
| thinkingmachines/inkling-2-mini | 1.000 | 1.000 | 1 | 1 | 0 | 0.099 | 17.114 |
| meta/muse-ember | 1.000 | 1.000 | 1 | 1 | 0 | 0.245 | 1.332 |
| openai/gpt-6.2-sol | 1.000 | 1.000 | 1 | 1 | 0 | 1.056 | 1.054 |
| anthropic/claude-sonnet-5.5 | 1.000 | 1.000 | 1 | 1 | 0 | 1.746 | 1.160 |
| google/gemini-4-neon | 1.000 | 1.000 | 1 | 1 | 0 | 4.712 | 4.597 |
| upstage/solar-mini-4-5 **(chosen)** | 0.750 | 0.750 | 1 | 0.500 | 0 | 0.007 | 1.051 |
| decisions:scaledown/classify-1 | 0.750 | 0.750 | 1 | 0.500 | 0 | 0.025 | 0.426 |
| mistralai/ministral-8b-2512 | 0.750 | 0.750 | 1 | 0.500 | 0 | 0.070 | 0.516 |
| openai/gpt-5.4-nano | 0.750 | 0.750 | 1 | 0.500 | 0 | 0.108 | 0.685 |
| google/gemini-3.1-flash-lite | 0.750 | 0.750 | 1 | 0.500 | 0 | 0.124 | 0.753 |

Chosen: `upstage/solar-mini-4-5` (top eligible score 1.000; tie band 0.250).

## Reference reader

Primary metric: mean of quote verified, unrelated source flagged, and a 3-provider panel's faithful and useful votes.

| model | primary | quote_verified | flags_unrelated_source | panel_faithful | panel_useful | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|---|---|---|
| thinkingmachines/inkling-2-mini | 0.875 | 1 | 1 | 0.500 | 1 | 0 | 0.288 | 11.061 |
| openai/gpt-5.4-nano | 0.875 | 1 | 0.500 | 1 | 1 | 0 | 0.349 | 1.448 |
| qwen/qwen3.5-9b **(chosen)** | 0.750 | 1 | 0 | 1 | 1 | 0 | 0.186 | 1.559 |
| deepseek/deepseek-v4.1-flash | 0.750 | 1 | 1 | 0 | 1 | 0 | 0.411 | 2.384 |
| google/gemini-3.1-flash-lite | 0.750 | 1 | 0 | 1 | 1 | 0 | 0.566 | 1.349 |
| mistralai/ministral-8b-2512 | 0.625 | 1 | 0.500 | 0.500 | 0.500 | 0 | 0.280 | 5.115 |
| upstage/solar-mini-4-5 | 0.500 | 1 | 0 | 0 | 1 | 0 | 0.019 | 1.545 |
| anthropic/claude-haiku-5.5 | 0.500 | 1 | 0 | 0 | 1 | 0 | 0.266 | 1.953 |
| meta/muse-ember | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 1 | 0.693 | 4.711 |

Chosen: `qwen/qwen3.5-9b` (top eligible score 0.875; tie band 0.125).
