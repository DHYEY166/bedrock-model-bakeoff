> MOCK RUN. Fake answers, tokens, timings and model list. For testing only. Do not publish.

## Bake-off results: Card dispute triage (synthetic): 40 cases plus 34 holdout cases

Region: us-east-1. Cases per model: 74.

| model | exact match | judge 0-10 | JSON valid first try | retries | true cost USD | USD per 1k cases | p50 ms | p95 ms | composite |
|---|---|---|---|---|---|---|---|---|---|
| openai.gpt-oss-20b-1:0 | 90.5% | 6.97 | 96% | 3 | 0.009315 | 0.1259 | 2113 | 3482 | 0.803 |
| openai.gpt-oss-120b-1:0 | 70.3% | 6.82 | 92% | 6 | 0.018137 | 0.2451 | 631 | 1189 | 0.7243 |
| us.amazon.nova-2-lite-v1:0 | 83.8% | 6.99 | 96% | 3 | 0.041107 | 0.5555 | 1328 | 2037 | 0.643 |
| deepseek.v3.2 | 85.1% | 6.49 | 95% | 4 | 0.057487 | 0.7769 | 3233 | 5297 | 0.5823 |
| qwen.qwen3-32b-v1:0 | 71.6% | 6.55 | 100% | 0 | 0.016821 | 0.2273 | 3175 | 4537 | 0.5802 |
| us.amazon.ergo-1.0 | 83.8% | 6.38 | 91% | 7 | 0.085291 | 1.1526 | 3421 | 6824 | 0.5614 |
| mistral.mistral-large-3-675b-instruct | 71.6% | 7.22 | 99% | 1 | 0.054458 | 0.7359 | 2272 | 3211 | 0.5195 |

Composite weights used: 0.60 correctness, 0.20 cost, 0.20 latency. Correctness source: accuracy.

**MOCK: Ship: openai.gpt-oss-20b-1:0 (composite 0.803). Accuracy 90.5%, judge 6.97/10, true cost $0.009315 for 74 cases, p50 2113 ms.**

### Results by split

Exact match accuracy on each split. The holdout cases were not used to write the policy, so a big drop there means the model leans on the original cases.

| model | original (40 cases) | holdout (34 cases) | change |
|---|---|---|---|
| openai.gpt-oss-20b-1:0 | 87.5% | 94.1% | +6.6 pts |
| openai.gpt-oss-120b-1:0 | 62.5% | 79.4% | +16.9 pts |
| us.amazon.nova-2-lite-v1:0 | 77.5% | 91.2% | +13.7 pts |
| deepseek.v3.2 | 85.0% | 85.3% | +0.3 pts |
| qwen.qwen3-32b-v1:0 | 70.0% | 73.5% | +3.5 pts |
| us.amazon.ergo-1.0 | 80.0% | 88.2% | +8.2 pts |
| mistral.mistral-large-3-675b-instruct | 65.0% | 79.4% | +14.4 pts |

Blind judge cost (not part of any model's cost): $0.041872

Most common mistakes (label -> answer, all models):

- escalate_fraud -> human_review: 11
- human_review -> deny_with_reason: 9
- request_info -> deny_with_reason: 8
- auto_credit -> human_review: 8
- escalate_fraud -> auto_credit: 7
