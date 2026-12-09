# Sample output from mock mode

Generated with:

```bash
bakeoff --mock --judge --models us.amazon.ergo-1.0,us.amazon.nova-2-lite-v1:0,openai.gpt-oss-120b-1:0,us.meta.llama4-maverick-17b-instruct-v1:0,mistral.mistral-large-3-675b-instruct,cohere.command-r-plus-v1:0,us.anthropic.claude-3-5-haiku-20241022-v1:0
```

Everything below is fake. It shows the output format only and says nothing about how these models perform.

> MOCK RUN. Fake answers, tokens, timings and model list. For testing only. Do not publish.

## Bake-off results: Card dispute triage (synthetic)

Region: us-east-1. Cases per model: 40.

| model | exact match | judge 0-10 | JSON valid first try | retries | true cost USD | USD per 1k cases | p50 ms | p95 ms | composite |
|---|---|---|---|---|---|---|---|---|---|
| openai.gpt-oss-120b-1:0 | 85.0% | 6.97 | 100% | 0 | 0.007734 | 0.1934 | 608 | 870 | 0.8875 |
| us.amazon.nova-2-lite-v1:0 | 87.5% | 7.3 | 98% | 1 | 0.019245 | 0.4811 | 1377 | 1969 | 0.7666 |
| cohere.command-r-plus-v1:0 | 92.5% | 6.97 | 98% | 1 | n/a (add to prices.json) | n/a (add to prices.json) | 2380 | 3278 | 0.7576 |
| us.meta.llama4-maverick-17b-instruct-v1:0 | 80.0% | 7.35 | 98% | 1 | 0.016116 | 0.4029 | 1942 | 2396 | 0.6783 |
| us.amazon.ergo-1.0 | 75.0% | 6.6 | 100% | 0 | 0.032394 | 0.8098 | 3281 | 4572 | 0.6088 |
| mistral.mistral-large-3-675b-instruct | 70.0% | 7.22 | 98% | 1 | 0.026334 | 0.6583 | 1946 | 3269 | 0.6031 |

Composite weights used: 0.75 correctness, 0.25 latency. Correctness source: accuracy.

**MOCK: Ship: openai.gpt-oss-120b-1:0 (composite 0.8875). Accuracy 85.0%, judge 6.97/10, true cost $0.007734 for 40 cases, p50 608 ms.**

Note: Cost left out of the composite because no price is listed for: cohere.command-r-plus-v1:0. Add the prices to prices.json and run --score-only.

Blind judge cost (not part of any model's cost): $0.019785

Most common mistakes (label -> answer, all models):

- escalate_fraud -> auto_credit: 7
- escalate_fraud -> human_review: 6
- human_review -> auto_credit: 4
- deny_with_reason -> human_review: 3
- auto_credit -> deny_with_reason: 3

Skipped models (not scored):

- us.anthropic.claude-3-5-haiku-20241022-v1:0: AccessDeniedException: An error occurred (AccessDeniedException) when calling the Converse operation: You don't have access to the model with the specified model ID.
