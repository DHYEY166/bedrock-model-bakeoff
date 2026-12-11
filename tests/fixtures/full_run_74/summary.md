## Bake-off results: Card dispute triage (synthetic): 40 cases plus 34 holdout cases

Region: us-east-1. Cases per model: 74.

| model | exact match | judge 0-10 | JSON valid first try | retries | true cost USD | USD per 1k cases | p50 ms | p95 ms | composite |
|---|---|---|---|---|---|---|---|---|---|
| qwen.qwen3-32b-v1:0 | 70.3% | 7.15 | 100% | 0 | 0.011906 | 0.1609 | 606 | 955 | 0.8216 |
| openai.gpt-oss-120b-1:0 | 96.0% | 8.88 | 100% | 0 | 0.029382 | 0.3971 | 2196 | 6282 | 0.7119 |
| openai.gpt-oss-20b-1:0 | 89.2% | 9.15 | 100% | 0 | 0.019735 | 0.2667 | 3389 | 15800 | 0.6916 |
| us.amazon.ergo-1.0 | 94.6% | 9.01 | 100% | 0 | 0.190489 | 2.5742 | 1838 | 3956 | 0.646 |
| mistral.mistral-large-3-675b-instruct | 66.2% | 7.61 | 100% | 0 | 0.038269 | 0.5172 | 714 | 1942 | 0.6293 |
| us.amazon.nova-2-lite-v1:0 | 62.2% | 7.51 | 100% | 0 | 0.0327 | 0.4419 | 844 | 1080 | 0.5894 |
| deepseek.v3.2 | 60.8% | 7.0 | 100% | 0 | 0.047173 | 0.6375 | 1389 | 12537 | 0.5026 |

Composite weights used: 0.60 correctness, 0.20 cost, 0.20 latency. Correctness source: accuracy.

**Ship: qwen.qwen3-32b-v1:0 (composite 0.8216). Accuracy 70.3%, judge 7.15/10, true cost $0.011906 for 74 cases, p50 606 ms.**

### Results by split

Exact match accuracy on each split. The holdout cases were not used to write the policy, so a big drop there means the model leans on the original cases.

| model | original (40 cases) | holdout (34 cases) | change |
|---|---|---|---|
| qwen.qwen3-32b-v1:0 | 80.0% | 58.8% | -21.2 pts |
| openai.gpt-oss-120b-1:0 | 97.5% | 94.1% | -3.4 pts |
| openai.gpt-oss-20b-1:0 | 92.5% | 85.3% | -7.2 pts |
| us.amazon.ergo-1.0 | 97.5% | 91.2% | -6.3 pts |
| mistral.mistral-large-3-675b-instruct | 75.0% | 55.9% | -19.1 pts |
| us.amazon.nova-2-lite-v1:0 | 65.0% | 58.8% | -6.2 pts |
| deepseek.v3.2 | 67.5% | 52.9% | -14.6 pts |

Blind judge cost (not part of any model's cost): $0.079812

Most common mistakes (label -> answer, all models):

- auto_credit -> request_info: 29
- request_info -> human_review: 26
- human_review -> escalate_fraud: 25
- escalate_fraud -> deny_with_reason: 21
- deny_with_reason -> auto_credit: 18
