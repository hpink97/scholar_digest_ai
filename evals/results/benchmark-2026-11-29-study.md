# Component benchmark, 2026-11-29

Decision rule, fixed before running: for each role, the highest primary score among eligible models wins. Models within one item's worth of the top are treated as tied, and the cheapest of those wins. Failed calls count as wrong. Mid-tier models are quality ceilings for grading and the pre-check, not eligible there.

12 papers across biology, biomedicine, computer science, chemistry, physics and earth science. Spend from logged tokens: $0.01; billed by OpenRouter: $0.01.

## Study type

Primary metric: accuracy on 16 papers across 7 study designs.

| model | primary | accuracy | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|
| deepseek/deepseek-v4.1-flash | 1.000 | 1 | 0 | 0.060 | 0.592 |
| google/gemini-3.1-flash-lite | 1.000 | 1 | 0 | 0.146 | 0.938 |
| upstage/solar-mini-4-5 **(chosen)** | 0.938 | 0.938 | 0 | 0.008 | 1.341 |
| decisions:typesafe/jev-1.14 | 0.938 | 0.938 | 0 | 0.035 | 0.417 |
| thinkingmachines/inkling-2-mini | 0.938 | 0.938 | 0 | 0.045 | 0.988 |
| qwen/qwen3.5-9b | 0.938 | 0.938 | 0 | 0.067 | 0.816 |
| mistralai/ministral-8b-2512 | 0.938 | 0.938 | 0 | 0.081 | 0.559 |
| anthropic/claude-haiku-5.5 | 0.938 | 0.938 | 0 | 0.140 | 0.872 |
| decisions:scaledown/classify-1 | 0.875 | 0.875 | 0 | 0.032 | 0.675 |
| openai/gpt-5.4-nano | 0.812 | 0.812 | 0 | 0.124 | 0.859 |
| meta/muse-ember | 0.000 | 0 | 16 | 0.000 | 0.229 |

Chosen: `upstage/solar-mini-4-5` (top eligible score 1.000; tie band 0.062).
