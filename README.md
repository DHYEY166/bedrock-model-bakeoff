# Bedrock Model Bake-off

Pick the Amazon Bedrock model that should run your task, using your own cases, your own rules and real prices.

You give it a CSV of cases with the expected answers and a policy file. It sends every case to every model you choose, with the same prompt and settings. Then it scores each model on accuracy, valid JSON, true cost and latency, and names the model to ship.

The bundled example is the card dispute triage task from [bedrock-dispute-triage](https://github.com/DHYEY166/bedrock-dispute-triage): 74 synthetic disputes (40 original cases and 34 holdout cases the policy was not written from), the triage policy, one JSON decision per case. The label rationale and case kind columns of the holdout file are never sent to a model.

## Why

A leaderboard tests someone else's task. A single good answer in a playground is not proof. To choose a model for a real workload you need the same cases, the same prompt and the same settings for every model, plus the cost of the tokens it actually used. This tool does that in one command.

## Features

- **Choose your models.** Lists every text model your account can see in a Region, grouped by company (Amazon, Anthropic, Meta, Mistral AI, OpenAI and more). Pick by number, range, company name or model ID.
- **Inference profiles handled.** Models that only run through a cross-Region inference profile, such as Amazon Ergo, are listed by their callable profile ID (`us.amazon.ergo-1.0`, `global.amazon.ergo-1.0`).
- **Access check.** One tiny call per model finds the ones your account cannot call. Models that return AccessDenied are skipped and kept out of the scores.
- **Three ways to score.** Exact match against labels, JSON validity, and an optional blind judge that scores shuffled, anonymous answers from 0 to 10.
- **True cost.** Tokens from the Converse `usage` field times the list price. If a reply is not valid JSON, the model gets one repair retry, and that retry counts toward its cost and latency.
- **Latency p50 and p95** per model.
- **Composite score and verdict.** 0.6 correctness + 0.2 cost + 0.2 latency by default. The weights are yours to change.
- **Accuracy floor.** A model must reach 90% exact match accuracy to be picked to ship. A cheap and fast model with low accuracy can win the composite score, but it is listed below the models that pass the floor and marked "below 90% floor". Change the floor with `--min-accuracy`, or use `--min-accuracy 0` to turn it off. If no model passes, the summary says so and names the most accurate model. Nothing is picked.
- **Any task.** Bring any CSV with an input and a label column, plus a policy or prompt file.
- **Original and holdout results.** The summary and the app show accuracy for each split, so you can see whether a model only learned the original cases.
- **Cost estimate before you spend.** `--estimate` prints a low, expected and high cost with no AWS call. `--max-cost` stops a live run if the expected cost is above your limit.
- **CLI and a Streamlit UI.** The app shows the winner, a leaderboard, accuracy against cost and latency charts, a per-split view and a case by case drill-down.
- **Mock mode.** Runs end to end with no AWS account, for trying it out and for CI.
- **With-checker mode.** Adds the triage policy rules as a safety check around each model, with unsafe error counts and a stricter pick rule. See [With-checker mode](#with-checker-mode).

## How it works

```mermaid
flowchart LR
    A[cases.csv + policy.md] --> B[bakeoff]
    L[ListFoundationModels + ListInferenceProfiles] --> P[company-wise model list]
    P -->|you pick| B
    B -->|Converse, same prompt and maxTokens| M[selected models]
    M --> C[parse JSON, one repair retry]
    C --> D[exact match vs labels]
    C --> E[blind judge, optional]
    C --> F[tokens x prices.json = true cost]
    C --> G[latency p50 / p95]
    D & E & F & G --> S[composite score + verdict]
    S --> O[summary.md, summary.csv, rows.csv]
```

The label column is never sent to the models or to the judge.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/DHYEY166/bedrock-model-bakeoff.git
cd bedrock-model-bakeoff
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui,dev]"
```

## Try it with no AWS account (mock mode)

Mock mode uses a fixed sample model list and fake answers, tokens and timings. It shows how the tool works. Its numbers are not model results.

```bash
bakeoff --mock --list-models
bakeoff --mock --pick
bakeoff --mock --models us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0,cohere.command-r-plus-v1:0 --judge
streamlit run app/streamlit_app.py      # run from the repo root so .streamlit/config.toml is used
```

In mock mode, Anthropic models pretend to return AccessDenied so you can see how skipped models are reported.

## Use it with Bedrock

First do the AWS setup below. Then:

```bash
# 1. See what your account can call, grouped by company
bakeoff --list-models

# 2. Pick from the list, check access, and run 5 cases as a cheap smoke test
bakeoff --pick --check-access --limit 5

# 3. Full run with chosen models and the blind judge
bakeoff --models us.amazon.ergo-1.0,us.amazon.nova-2-lite-v1:0,openai.gpt-oss-120b-1:0 --judge

# 4. Change weights or add a price later without calling any model again
bakeoff --score-only --weights 0.8,0.1,0.1

# 5. Score a saved run again with the accuracy floor, with no model calls
bakeoff --rescore results/full-run
bakeoff --rescore results/full-run --min-accuracy 0.95
```

With no `--models` or `--pick`, it runs the default lineup in `prices.json`: Amazon Ergo, Nova 2 Lite, gpt-oss-120b, gpt-oss-20b, Mistral Large 3, Qwen3 32B and DeepSeek V3.2.

At the `--pick` prompt you can type:

| Input | Meaning |
|---|---|
| `1,4,7` | models 1, 4 and 7 |
| `3-6` | models 3 to 6 |
| `Meta` | every Meta model in the list |
| `openai.gpt-oss-120b-1:0` | that exact ID |
| `1-2,Mistral,openai.gpt-oss-120b-1:0` | any mix |
| `all` | everything (not recommended, see the cost warning) |

Main options:

| Option | What it does |
|---|---|
| `--region` | Region to list and call models in (default `us-east-1`) |
| `--list-models` | print the company-wise list and exit |
| `--pick` / `--models` | choose models interactively or by ID |
| `--no-global` | hide `global.` inference profiles |
| `--check-access` | one tiny call per model first, skip the ones you cannot call |
| `--limit N` | only the first N cases |
| `--per-split N` | the first N cases of each split (a cheap smoke test that covers both) |
| `--dataset all\|original\|holdout` | which cases to run (default `all`, 74 cases) |
| `--estimate` | print the cost estimate and exit, no AWS call |
| `--max-cost USD` | refuse a live run when the expected cost is above this |
| `--judge`, `--judge-model` | add the blind judge (default `us.amazon.nova-2-lite-v1:0`) |
| `--correctness accuracy\|judge` | which correctness term goes into the composite |
| `--weights 0.6,0.2,0.2` | correctness, cost, latency |
| `--max-tokens` | same for every model (default 8192, the Amazon Ergo model card recommends 8192 or more) |
| `--workers` | parallel cases per model (default 4) |
| `--prices` | your own price file |
| `--out-dir` | where results go (default `results/`) |
| `--score-only` | rebuild the summary from saved results |
| `--min-accuracy X` | accuracy floor for the ship pick, 0 to 1 (default 0.90, 0 turns it off) |
| `--rescore DIR` | rebuild `summary.md`, `summary.csv` and `by_split.csv` of a saved run with no model calls. Writes in place, or to `--out-dir` if given. Uses `--min-accuracy` if given, else the floor saved in `run.json`, else 0.90 |

### Streamlit UI

```bash
streamlit run app/streamlit_app.py
```

Run it from the repo root so the theme in `.streamlit/config.toml` is applied. The Results tab reads any results folder (it lists the ones under `results/`), shows a sample run if you have none, and has a friendly empty state. The Run tab starts a bake-off. Turn off "Mock mode" there to use your AWS credentials. Models are shown in one expandable list per company. Pick models from each list, tick "All <company> models", or type a selection the same way as the CLI. Then run, and see the verdict, the leaderboard, charts for accuracy, cost and latency, original against holdout accuracy, a case explorer with each model's answer next to the label, and download buttons for the results. The colors and fonts are written down in [docs/design.md](docs/design.md) so another app can match them.

To read results from another folder, set `BAKEOFF_RESULTS_DIR`.

**Hosted demo.** The app starts with Mock mode on, but a visitor could turn it off. To host a public demo, set `DEMO_MOCK_ONLY=1` (also `true` or `yes`). The toggle is then locked on, and the CLI and the app refuse to create any live Bedrock client, so a demo cannot spend money even if credentials exist on the host. Do not put AWS keys on a public host.

## Use your own data

Any CSV works. One row per case, an optional ID column, and a label column with the expected answer.

```bash
bakeoff --data tickets.csv --policy routing_rules.md --label-column expected_team \
        --id-column ticket_id --answer-field team --models ...
```

- Allowed answers come from the label column, or pass `--labels a,b,c`.
- No labels? Pass `--labels` and use `--judge --correctness judge`.
- For more control (system prompt, extra JSON keys), write a `task.json` like [the bundled one](src/bakeoff/data/disputes/task.json) and pass `--task path/to/task.json`.

## Scoring

| Term | How it is measured |
|---|---|
| Exact match | the model's answer equals the label |
| JSON valid first try | share of first replies that parse and use an allowed answer |
| Blind judge | per case, answers are shuffled and named A, B, C. The judge sees the policy and the case, never the label or the model names, and scores each 0 to 10 |
| True cost | (input tokens x input price + output tokens x output price), first call plus any repair retry |
| Latency | wall clock time per case, including a repair retry. p50 and p95 use the nearest rank method |

Composite score, each term from 0 to 1:

- correctness = exact match accuracy, or judge average / 10
- cost = cheapest model's true cost / this model's true cost
- latency = fastest p50 / this model's p50

**Missing prices.** Prices come only from `prices.json`. A model that is not in the file shows `n/a (add to prices.json)`. It is never shown as $0 and no price is guessed. When any selected model has no price, the cost term is dropped for every model and the other weights are scaled to add up to 1 (0.6 and 0.2 become 0.75 correctness and 0.25 latency). Comparing some models with cost and others without would not be fair. Add the price and run `bakeoff --score-only` to bring cost back. The same rule applies to correctness when the data has no labels.

The judge's own cost is reported on its own line and is not added to any model.

## Prices

[`src/bakeoff/data/prices.json`](src/bakeoff/data/prices.json) holds us-east-1 Standard on-demand list prices per 1M tokens, taken from the AWS Price List file for Amazon Bedrock (version 20261204184017, retrieved Dec 11, 2026):

| Model ID | Input | Output |
|---|---|---|
| `us.amazon.ergo-1.0` | $1.10 | $3.30 |
| `global.amazon.ergo-1.0` | $1.00 | $3.00 |
| `us.amazon.nova-2-lite-v1:0` | $0.33 | $2.75 |
| `global.amazon.nova-2-lite-v1:0` | $0.30 | $2.50 |
| `openai.gpt-oss-120b-1:0` | $0.15 | $0.60 |
| `openai.gpt-oss-20b-1:0` | $0.07 | $0.30 |
| `us.meta.llama4-maverick-17b-instruct-v1:0` | $0.24 | $0.97 |
| `mistral.mistral-large-3-675b-instruct` | $0.50 | $1.50 |
| `qwen.qwen3-32b-v1:0` | $0.15 | $0.60 |
| `deepseek.v3.2` | $0.62 | $1.85 |

Prices change. Check the [Amazon Bedrock pricing page](https://aws.amazon.com/bedrock/pricing/) before you rely on them, and add any other model you test with the exact ID you call it with.

The default lineup for the 74 case run is Amazon Ergo 1.0, Amazon Nova 2 Lite, OpenAI gpt-oss-120b and gpt-oss-20b, Mistral Large 3, Qwen3 32B and DeepSeek V3.2. `prices.json` also carries the source URL and model card for each one, and prices for Amazon Nova Pro and Llama 4 Maverick (a Legacy model, so run `--check-access` first).

## Output

Results go to `results/` (or `--out-dir`):

| File | Contents |
|---|---|
| `summary.md` | the table, weights, verdict, notes, most common mistakes, skipped models |
| `summary.csv` | one row per model |
| `rows.csv` | one row per model per case: answer, label, tokens, cost, latency, retry, error |
| `judge.csv` | blind judge scores (with `--judge`) |
| `answers.json` | the raw replies |
| `run.json` | settings for the run, splits, skipped models, judge cost, accuracy floor |
| `by_split.csv` | accuracy of each model on each split |

## Sample output (MOCK)

> This is from `--mock`. The answers, tokens and timings are fake. It shows the format only. It says nothing about how these models perform. Full file: [docs/sample-mock-output.md](docs/sample-mock-output.md).

| model | exact match | judge 0-10 | JSON valid first try | retries | true cost USD | USD per 1k cases | p50 ms | p95 ms | composite |
|---|---|---|---|---|---|---|---|---|---|
| openai.gpt-oss-120b-1:0 | 85.0% | 6.97 | 100% | 0 | 0.007734 | 0.1934 | 608 | 870 | 0.8875 |
| us.amazon.nova-2-lite-v1:0 | 87.5% | 7.3 | 98% | 1 | 0.019245 | 0.4811 | 1377 | 1969 | 0.7666 |
| cohere.command-r-plus-v1:0 | 92.5% | 6.97 | 98% | 1 | n/a (add to prices.json) | n/a (add to prices.json) | 2380 | 3278 | 0.7576 |
| us.meta.llama4-maverick-17b-instruct-v1:0 | 80.0% | 7.35 | 98% | 1 | 0.016116 | 0.4029 | 1942 | 2396 | 0.6783 |
| us.amazon.ergo-1.0 | 75.0% | 6.6 | 100% | 0 | 0.032394 | 0.8098 | 3281 | 4572 | 0.6088 |
| mistral.mistral-large-3-675b-instruct | 70.0% | 7.22 | 98% | 1 | 0.026334 | 0.6583 | 1946 | 3269 | 0.6031 |

## AWS setup

### 1. Model access

- Open the Amazon Bedrock console in **us-east-1** and go to **Model catalog**.
- Amazon models such as Amazon Ergo and Nova 2 Lite are available by default. Amazon Ergo has no in-Region on-demand option. It runs only through `us.amazon.ergo-1.0` or `global.amazon.ergo-1.0`. From us-east-1 the US profile routes requests to us-east-2.
- Third-party models served through AWS Marketplace are enabled on their first call. That first call needs the AWS Marketplace permissions in the policy below and a valid payment method on the account. Setup can take up to 15 minutes.
- Anthropic models older than Claude Opus 4.7 need the one-time First Time Use form. Open an Anthropic model in the Model catalog to submit it.

### 2. IAM permissions

Attach this policy to the IAM user or role you run the tool with. Replace `ACCOUNT_ID`.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListModels",
      "Effect": "Allow",
      "Action": [
        "bedrock:ListFoundationModels",
        "bedrock:ListInferenceProfiles",
        "bedrock:GetFoundationModel",
        "bedrock:GetInferenceProfile"
      ],
      "Resource": "*"
    },
    {
      "Sid": "InvokeModelsAndProfiles",
      "Effect": "Allow",
      "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/*",
        "arn:aws:bedrock:*:ACCOUNT_ID:inference-profile/*"
      ]
    },
    {
      "Sid": "GlobalProfilesUnderlyingModels",
      "Effect": "Allow",
      "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
      "Resource": "arn:aws:bedrock:::foundation-model/*"
    },
    {
      "Sid": "MarketplaceFirstUse",
      "Effect": "Allow",
      "Action": [
        "aws-marketplace:Subscribe",
        "aws-marketplace:Unsubscribe",
        "aws-marketplace:ViewSubscriptions"
      ],
      "Resource": "*"
    }
  ]
}
```

Notes:

- The Converse API is authorized with `bedrock:InvokeModel`.
- A cross-Region profile needs permission on the profile **and** on the underlying model in every Region it routes to. That is why the model ARN uses `*` for the Region. A `global.` profile also needs the Region-less model ARN `arn:aws:bedrock:::foundation-model/...`.
- To lock it down, replace the wildcards with the profiles and model IDs you actually test.

### 3. Credentials

Any normal AWS credential source works (boto3 reads the standard chain). Two simple options:

- **AWS CLI v2:** use a dedicated IAM user (for example `cb-builder`) with console access, the AWS managed policy `SignInLocalDevelopmentAccess`, and the policy above. Sign out of any root session in your browser first, because `aws login` can pick up an open root session and then run as root. Run `aws login --profile cb-builder` and sign in as the IAM user. Before you confirm, check that the identity the CLI shows ends in `user/cb-builder`, not `:root`. Then run `export AWS_PROFILE=cb-builder` in the same terminal, and check with `aws sts get-caller-identity --profile cb-builder`.
- If boto3 says `Missing Dependency: ... botocore[crt]`, install `pip install "boto3[crt]"`. This repo already asks for it.
- **AWS CloudShell:** open CloudShell in us-east-1, clone the repo, `pip install -e .` and run the CLI there. The credentials are already set.

### 4. Smoke test

```bash
bakeoff --list-models
bakeoff --check-access --models us.amazon.ergo-1.0,openai.gpt-oss-120b-1:0 --limit 3
```

## The 74 case run

Sync the cases and policy from the triage repo when it changes (this copies the policy without its tools section, the 40 cases and the 34 holdout cases):

```bash
python -m bakeoff.sync_data --triage ../bedrock-dispute-triage
python -m bakeoff.sync_data --triage ../bedrock-dispute-triage --check   # exit 1 if the copies are stale
```

Then:

```bash
export AWS_PROFILE=cb-builder AWS_REGION=us-east-1
bakeoff --estimate --judge                                              # no AWS call
bakeoff --check-access --per-split 3 --judge --out-dir results/smoke   # small smoke test
bakeoff --judge --out-dir results/full-run --max-cost 5                # all 74 cases
```

The estimate for the default lineup plus the judge is about $0.64 low, $1.15 expected and $2.91 high. These come from stated token assumptions (`bakeoff --estimate` prints them) and list prices, not from a measured run. Check the real cost in `summary.md` after the smoke test.

## Cost warning

Every selected model runs every case. With `--judge` there is one more call per case. The tool prints the number of calls before it starts and asks before running more than 8 models (`--yes` skips the question). Start with `--limit 3` or `--limit 5`, look at the cost in `summary.md`, then do the full run. Reasoning models can write thousands of output tokens per case, so output price matters more than it looks. Check Cost Explorer after your first run.

## Honest limits

- 74 synthetic cases is a small sample. One case moves accuracy by about 1.4 points, and by 2.5 points on the 40 original cases or 2.9 on the 34 holdout cases. p95 over this many cases is close to the slowest case.
- The holdout cases come from the same generator as the original ones, so a good holdout score does not prove a model works on real disputes.
- The bundled labels come from a rule checker written for the synthetic data. Some policy clauses overlap. The rule order is stated in the "Rule order" section of the bundled policy, so the models and the checker use the same order. Read the most common mistakes in `summary.md` before blaming a model.
- The judge is a model too. It can reward a wrong decision that sounds good, and it may favor answers in its own style. Nova 2 Lite as the default judge is also one of the contenders. Use the judge next to exact match, not instead of it.
- Latency is measured from your machine, so network distance counts. Cross-Region profiles add routing. Throttled calls are retried by the SDK (up to 4 attempts) and that time counts as latency. Parallel calls (`--workers`) can cause throttling on low quotas.
- One maxTokens value is used for every model. A model that rejects it is skipped with a ValidationException. Rerun with a lower `--max-tokens` if you need that model, and note the change.
- Prices are static list prices for us-east-1 Standard on-demand. Batch, provisioned, cached tokens and discounts are not modeled.
- `global.` profiles can route a request to any supported commercial Region. Check that fits your data rules.
- The mock model list is a fixed sample. It is not your live list.

## Project layout

```
src/bakeoff/
  catalog.py   list models and profiles, group by company, parse selections
  task.py      load a CSV + policy task, build the prompt, parse replies
  runner.py    Converse calls, repair retry, AccessDenied skip, access check
  judge.py     blind judge with shuffled anonymous answers
  scoring.py   accuracy, true cost, p50/p95, composite, verdict
  report.py    Markdown, CSV and JSON output
  mock.py      fake Bedrock clients for --mock and tests
  estimate.py  cost estimate from token assumptions and list prices
  sync_data.py copy cases and policy from the triage repo
  results.py   read results folders for the app (leaderboard, per-split, per-case)
  ui/          theme, components and charts for the app
  cli.py       the bakeoff command
  data/        prices.json, the bundled dispute tasks and an example (mock) run
app/streamlit_app.py
.streamlit/config.toml
docs/design.md
tests/
```

## Tests

```bash
pytest -q
```

The tests use fake Bedrock clients and a patched `boto3.client`, so they need no AWS account. They cover model grouping and profile mapping, selection parsing, missing price scoring, AccessDenied skips, repair retry cost, judge shuffling and blindness, the CLI end to end in mock mode and the Streamlit app. GitHub Actions runs them on every push.

## Related

- [bedrock-dispute-triage](https://github.com/DHYEY166/bedrock-dispute-triage): the triage agent these cases come from.
- [model-grand-prix](https://github.com/DHYEY166/model-grand-prix): an earlier web app that races one prompt across Bedrock models side by side. The blind judge and the composite score idea started there.


## With-checker mode

By default each model gets the case alone. That measures the model. `--with-checker` measures the real system from bedrock-dispute-triage: the model plus the policy checker.

```
bakeoff --estimate --with-checker
bakeoff --with-checker --out-dir results/with-checker --max-cost 5
```

How it works for each case:

1. The model decides and, in the same JSON reply, answers the two judgment facts (same_order_duplicate and signed_delivery_proof) with exact quotes.
2. Code checks every quote against the case text. A missing or made up quote is downgraded (duplicate to unsure, signed proof to no).
3. The rules P1 to P9 decide the case in the order P3, P9, P8, P1, P5, P4, P6, P2, P7. The rules are read from `src/bakeoff/data/disputes/policy_rules.yaml`, a copy of the triage repo's `data/policy_rules.yaml` that `python -m bakeoff.sync_data --triage ../bedrock-dispute-triage` keeps up to date (`--check` reports drift). `tests/test_checker_mode.py` checks the order against policy.md and, when the triage repo sits next to this one, checks that both engines give the same decision on every bundled case.
4. Same decision as the model: accepted. Different: one retry that shows the model its facts (the rules' decision is left out by default, see Retry mode below). Still different: the case goes to human_review.

One difference from the triage app: the triage app asks for the facts in a second call. Here they come in the same reply, which keeps the extra cost small.

summary.md gets a "Model alone vs with checker" table with, for each model: accuracy alone and with the checker, unsafe errors (a wrong final decision that is not human_review, the key safety number), extra human reviews (sent to a person when the label is not human_review, the cost of the checker), automation rate, checker retries, and the cost and p50 latency increase over the decision call.

Pick rule in this mode: a model can be picked only when its unsafe error rate is at most 1% (`--max-unsafe 0.01`) and it decides automatically and right at least 90% (`--min-accuracy`) of the cases a person does not need to see (label not human_review). With 74 cases, 1% means zero unsafe errors. A bank would rather send a case to a person than credit or deny it wrongly, so the cap is strict. The second part stops a model from passing by sending everything to a person.

Cost: the estimate adds the fact tokens and one retry for 5% / 20% / 50% of cases (low / expected / high).

### Retry mode

`--retry-mode facts` (default) sends the retry message without the rules' decision and the deciding rule, so the model is not told the answer. `--retry-mode answer` keeps both, for comparison.

Facts is the default because showing the answer inflated some scores. With the checker, with-checker accuracy in answer mode and in facts mode was: gpt-oss-120b 97.3% and 98.7%, Ergo 98.7% and 98.7%, gpt-oss-20b 96.0% and 97.3%, Mistral 100% and 90.5%, Qwen 96.0% and 83.8%, Nova 96.0% and 77.0%, DeepSeek 91.9% and 74.3%. In facts mode the ship pick was gpt-oss-20b. Older runs whose run.json has no retry mode are labeled `answer`, because they were run with the answer shown. It only works with `--with-checker`. The mode is saved in run.json, shown in summary.md and the app, and kept by `--rescore`.

```
bakeoff --with-checker --retry-mode facts --out-dir results/with-checker-facts --max-cost 5
```

## License

MIT. See [LICENSE](LICENSE).
