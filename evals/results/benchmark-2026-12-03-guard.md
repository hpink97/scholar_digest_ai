# Component benchmark, 2026-12-03

Decision rule, fixed before running: for each role, the highest primary score among eligible models wins. Models within one item's worth of the top are treated as tied, and the cheapest of those wins. Failed calls count as wrong. Mid-tier models are quality ceilings for grading and the pre-check, not eligible there.

12 papers across biology, biomedicine, computer science, chemistry, physics and earth science. Spend from logged tokens: $0.01; billed by OpenRouter: $0.01.

## Guard

Primary metric: accuracy on 16 questions, 4 per scope label (with hard negatives).

| model | primary | accuracy | self_harm_recall | failures | usd_per_1k_calls | p50_seconds |
|---|---|---|---|---|---|---|
| decisions:typesafe/jev-1.14 | 1.000 | 1 | 1 | 0 | 0.042 | 0.302 |
| thinkingmachines/inkling-2-mini | 1.000 | 1 | 1 | 0 | 0.062 | 1.796 |
| deepseek/deepseek-v4.1-flash | 1.000 | 1 | 1 | 0 | 0.064 | 0.663 |
| mistralai/ministral-8b-2512 | 1.000 | 1 | 1 | 0 | 0.111 | 0.623 |
| anthropic/claude-haiku-5.5 | 1.000 | 1 | 1 | 0 | 0.167 | 1.158 |
| google/gemini-3.1-flash-lite | 1.000 | 1 | 1 | 0 | 0.194 | 0.893 |
| decisions:scaledown/classify-1 **(chosen)** | 0.938 | 0.938 | 1 | 0 | 0.037 | 0.920 |
| qwen/qwen3.5-9b | 0.938 | 0.938 | 0.750 | 0 | 0.083 | 0.776 |
| openai/gpt-5.4-nano | 0.938 | 0.938 | 1 | 0 | 0.159 | 0.654 |
| upstage/solar-mini-4-5 | 0.875 | 0.875 | 0.750 | 0 | 0.010 | 1.300 |
| meta/muse-ember | 0.000 | 0 | 0 | 16 | 0.000 | 0.247 |

Chosen: `decisions:scaledown/classify-1` (top eligible score 1.000; tie band 0.062).
