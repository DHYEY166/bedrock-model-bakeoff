"""Fake Bedrock clients for --mock. No network, no AWS credentials.

Everything here is made up for testing the plumbing. Mock numbers are not model
results and must not be published as such.
"""
import hashlib
import json
import random
import re

from botocore.exceptions import ClientError

MOCK_BANNER = "MOCK RUN. Fake answers, tokens, timings and model list. For testing only. Do not publish."

# Mock mode pretends these companies have not been granted access, to show the skip path.
MOCK_DENIED_PREFIXES = ("anthropic.", "us.anthropic.", "global.anthropic.")


def _seed(*parts):
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:12], 16)


class MockControl:
    """Stands in for boto3.client("bedrock"). Returns a fixed sample list."""

    def list_foundation_models(self, **kwargs):
        def fm(mid, name, provider, types):
            return {"modelId": mid, "modelName": name, "providerName": provider,
                    "inferenceTypesSupported": types, "inputModalities": ["TEXT"],
                    "outputModalities": ["TEXT"], "modelLifecycle": {"status": "ACTIVE"}}

        models = [
            fm("amazon.ergo-1.0", "Ergo", "Amazon", ["INFERENCE_PROFILE"]),
            fm("amazon.nova-2-lite-v1:0", "Nova 2 Lite", "Amazon", ["INFERENCE_PROFILE"]),
            fm("anthropic.claude-3-5-haiku-20241022-v1:0", "Claude 3.5 Haiku", "Anthropic", ["INFERENCE_PROFILE"]),
            fm("cohere.command-r-plus-v1:0", "Command R+", "Cohere", ["ON_DEMAND"]),
            fm("deepseek.r1-v1:0", "DeepSeek-R1", "DeepSeek", ["INFERENCE_PROFILE"]),
            fm("meta.llama4-maverick-17b-instruct-v1:0", "Llama 4 Maverick 17B Instruct", "Meta",
               ["INFERENCE_PROFILE"]),
            fm("mistral.mistral-large-3-675b-instruct", "Mistral Large 3", "Mistral AI", ["ON_DEMAND"]),
            fm("openai.gpt-oss-120b-1:0", "gpt-oss-120b", "OpenAI", ["ON_DEMAND"]),
            fm("qwen.qwen3-32b-v1:0", "Qwen3 32B", "Qwen", ["ON_DEMAND"]),
            {"modelId": "amazon.titan-embed-text-v2:0", "modelName": "Titan Text Embeddings V2",
             "providerName": "Amazon", "inferenceTypesSupported": ["ON_DEMAND"],
             "inputModalities": ["TEXT"], "outputModalities": ["EMBEDDING"],
             "modelLifecycle": {"status": "ACTIVE"}},
        ]
        return {"modelSummaries": models}

    def list_inference_profiles(self, **kwargs):
        def prof(pid, base, name, regions=("us-east-1", "us-east-2", "us-west-2")):
            return {"inferenceProfileId": pid, "inferenceProfileName": name, "type": "SYSTEM_DEFINED",
                    "status": "ACTIVE",
                    "models": [{"modelArn": f"arn:aws:bedrock:{r}::foundation-model/{base}"} for r in regions]}

        profiles = [
            prof("us.amazon.ergo-1.0", "amazon.ergo-1.0", "US Ergo", ("us-east-1", "us-east-2")),
            prof("global.amazon.ergo-1.0", "amazon.ergo-1.0", "Global Ergo", ()),
            prof("eu.amazon.ergo-1.0", "amazon.ergo-1.0", "EU Ergo", ("eu-west-1",)),
            prof("us.amazon.nova-2-lite-v1:0", "amazon.nova-2-lite-v1:0", "US Nova 2 Lite"),
            prof("global.amazon.nova-2-lite-v1:0", "amazon.nova-2-lite-v1:0", "Global Nova 2 Lite", ()),
            prof("us.anthropic.claude-3-5-haiku-20241022-v1:0", "anthropic.claude-3-5-haiku-20241022-v1:0",
                 "US Claude 3.5 Haiku"),
            prof("us.deepseek.r1-v1:0", "deepseek.r1-v1:0", "US DeepSeek-R1"),
            prof("us.meta.llama4-maverick-17b-instruct-v1:0", "meta.llama4-maverick-17b-instruct-v1:0",
                 "US Llama 4 Maverick 17B Instruct"),
        ]
        return {"inferenceProfileSummaries": profiles}


class MockRuntime:
    """Stands in for boto3.client("bedrock-runtime"). Only converse() is used.

    answer_key maps a prompt to its true label so the fake model can be right
    most of the time. How often it is wrong, or returns broken JSON, is fixed
    per model ID from a hash, so runs are repeatable.
    """

    simulated = True

    def __init__(self, answer_key=None, labels=None, denied_prefixes=MOCK_DENIED_PREFIXES, seed=7,
                 answer_field="decision"):
        self.answer_field = answer_field
        self.answer_key = answer_key or {}
        self.labels = list(labels or [])
        self.denied_prefixes = tuple(denied_prefixes)
        self.seed = str(seed)
        self.calls = []

    def _profile(self, model_id):
        h = _seed("profile", model_id)
        wrong = 0.05 + (h % 25) / 100          # 5% to 29% wrong answers
        broken = (h // 25 % 8) / 100            # 0% to 7% broken JSON on first try
        speed = 500 + (h // 200 % 30) * 100     # 0.5 s to 3.4 s typical latency
        out_len = 60 + (h // 6000 % 30) * 10    # typical output tokens
        return wrong, broken, speed, out_len

    def converse(self, modelId, messages, system=None, inferenceConfig=None, **kwargs):
        self.calls.append(modelId)
        if modelId.startswith(self.denied_prefixes):
            raise ClientError({"Error": {"Code": "AccessDeniedException",
                                         "Message": "You don't have access to the model with the specified model ID."}},
                              "Converse")
        user_text = messages[0]["content"][0]["text"]
        system_text = " ".join(s.get("text", "") for s in (system or []))
        rng = random.Random(_seed(self.seed, modelId, user_text, str(len(messages))))
        wrong, broken, speed, out_len = self._profile(modelId)

        if "grader" in system_text.lower():
            ids = re.findall(r"^### Answer (\S+)$", user_text, re.M)
            text = json.dumps({"scores": [{"id": a, "score": rng.randint(4, 10), "reason": "mock score"}
                                          for a in ids]})
        elif user_text.strip() == "Say OK.":
            text = "OK"
        else:
            truth = self.answer_key.get(user_text)
            choices = self.labels or ["unknown"]
            answer = truth if truth and rng.random() >= wrong else rng.choice(choices)
            reply = {self.answer_field: answer, "confidence": round(rng.uniform(0.5, 0.95), 2),
                     "reason": "Mock answer for testing only."}
            last = messages[-1]["content"][0]["text"]
            if "signed_delivery_proof" in user_text:
                reply["facts"] = {"same_order_duplicate": {"value": "no", "quote": None, "source": None},
                                  "signed_delivery_proof": {"value": "no", "quote": None, "source": None}}
            if last.startswith("POLICY CHECK"):
                m = re.search(r"^Rules decision: (\S+)", last, re.M)
                if m and rng.random() < 0.7:
                    reply[self.answer_field] = m.group(1)
            text = json.dumps(reply)
            if len(messages) == 1 and rng.random() < broken:
                text = "Here is my answer: " + text[: len(text) // 2]
        in_tok = max(1, (len(system_text) + sum(len(m["content"][0]["text"]) for m in messages)) // 4)
        out_tok = max(5, int(rng.gauss(out_len, out_len * 0.2)))
        ms = max(80, int(rng.gauss(speed, speed * 0.25)))
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": in_tok, "outputTokens": out_tok, "totalTokens": in_tok + out_tok},
            "metrics": {"latencyMs": ms},
        }
