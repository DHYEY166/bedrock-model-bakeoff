"""Find the Bedrock text models an account can see and group them by company.

Uses the control plane client ("bedrock"):
  - list_foundation_models(byOutputModality="TEXT"), kept when ACTIVE
  - list_inference_profiles(typeEquals="SYSTEM_DEFINED"), so models that only run
    through a cross-Region profile (for example Amazon Ergo) map to an ID that
    Converse accepts.
"""
import re
from collections import defaultdict

PROVIDER_NAMES = {
    "amazon": "Amazon", "anthropic": "Anthropic", "meta": "Meta", "mistral": "Mistral AI",
    "openai": "OpenAI", "cohere": "Cohere", "ai21": "AI21 Labs", "deepseek": "DeepSeek",
    "qwen": "Qwen", "writer": "Writer", "nvidia": "NVIDIA", "google": "Google",
    "minimax": "MiniMax", "moonshot": "Moonshot AI", "moonshotai": "Moonshot AI",
}

# Cross-Region profile prefixes to show for each source Region, in preference order.
GEO_BY_REGION = {
    "us": ["us", "global"],
    "ca": ["us", "global"],
    "eu": ["eu", "global"],
    "ap": ["apac", "jp", "au", "global"],
    "sa": ["us", "global"],
}
ALL_GEOS = {g for geos in GEO_BY_REGION.values() for g in geos} | {"us-gov"}

# Text output models that are not chat models (speech to speech, embeddings, rerank).
SKIP_WORDS = ("embed", "rerank", "sonic")

SOFT_MODEL_CAP = 8


class DiscoveryError(Exception):
    pass


def base_model_of(model_or_profile_id):
    """'us.amazon.ergo-1.0' -> 'amazon.ergo-1.0'. Plain model IDs come back unchanged."""
    head, _, rest = model_or_profile_id.partition(".")
    return rest if rest and head in ALL_GEOS else model_or_profile_id


def company_of(model_id, provider_name=None):
    if provider_name:
        return provider_name
    key = base_model_of(model_id).split(".", 1)[0].lower()
    return PROVIDER_NAMES.get(key, key.capitalize() or "Unknown")


def _paged(call, key, **kwargs):
    out, token = [], None
    while True:
        resp = call(**kwargs, **({"nextToken": token} if token else {}))
        out.extend(resp.get(key, []))
        token = resp.get("nextToken")
        if not token:
            return out


def _profile_bases(profile):
    bases = set()
    for m in profile.get("models", []):
        arn = m.get("modelArn", "")
        if "foundation-model/" in arn:
            bases.add(arn.split("foundation-model/", 1)[1])
    bases.add(base_model_of(profile.get("inferenceProfileId", "")))
    return bases


def build_catalog(foundation_models, profiles, region, prices, include_global=True):
    """Numbered list of callable text models, sorted by company then model.

    Each entry: n, company, name, id (what you pass to Converse), base_model,
    how ("on-demand" or "<geo> profile"), price_known.
    A model with on-demand support is listed by its own ID first. Its matching
    profiles follow. A model with no on-demand support (Amazon Ergo) is listed
    only by its profile IDs.
    """
    geo_order = list(GEO_BY_REGION.get(region.split("-", 1)[0], ["global"]))
    if not include_global and "global" in geo_order:
        geo_order.remove("global")

    by_base = defaultdict(list)
    for p in profiles:
        if p.get("type", "SYSTEM_DEFINED") != "SYSTEM_DEFINED" or p.get("status", "ACTIVE") != "ACTIVE":
            continue
        pid = p.get("inferenceProfileId", "")
        geo = pid.partition(".")[0]
        if geo not in geo_order:
            continue
        for base in _profile_bases(p):
            if pid not in [x["id"] for x in by_base[base]]:
                by_base[base].append({"id": pid, "geo": geo, "name": p.get("inferenceProfileName", "")})

    def geo_rank(geo):
        return geo_order.index(geo) if geo in geo_order else 99

    entries, seen = [], set()
    for fm in foundation_models:
        mid = fm.get("modelId", "")
        if not mid or mid in seen or mid.count(":") > 1:
            continue  # skip context-length variants such as model-v1:0:200k
        if fm.get("modelLifecycle", {}).get("status", "ACTIVE") != "ACTIVE":
            continue
        if "TEXT" not in fm.get("outputModalities", ["TEXT"]):
            continue
        if "TEXT" not in fm.get("inputModalities", ["TEXT"]):
            continue
        name = fm.get("modelName") or mid
        if any(w in (name + " " + mid).lower() for w in SKIP_WORDS):
            continue
        on_demand = "ON_DEMAND" in fm.get("inferenceTypesSupported", [])
        profs = sorted(by_base.get(mid, []), key=lambda x: geo_rank(x["geo"]))
        if not on_demand and not profs:
            continue  # provisioned only: Converse cannot call it on demand
        seen.add(mid)
        company = company_of(mid, fm.get("providerName"))
        if on_demand:
            entries.append({"company": company, "name": name, "id": mid, "base_model": mid,
                            "how": "on-demand"})
        for pr in profs:
            entries.append({"company": company, "name": name, "id": pr["id"], "base_model": mid,
                            "how": f"{pr['geo']} profile"})

    # Profiles whose base model was not returned by list_foundation_models.
    for base, profs in by_base.items():
        if base in seen or any(w in base.lower() for w in SKIP_WORDS):
            continue
        for pr in sorted(profs, key=lambda x: geo_rank(x["geo"])):
            name = re.sub(r"^(US|EU|APAC|Global|GLOBAL|JP|AU)\s+", "", pr["name"] or base)
            entries.append({"company": company_of(base), "name": name, "id": pr["id"],
                            "base_model": base, "how": f"{pr['geo']} profile"})
        seen.add(base)

    def rank(e):
        g = 0 if e["how"] == "on-demand" else 1 + geo_rank(e["how"].split(" ", 1)[0])
        return (e["company"].lower(), e["name"].lower(), e["base_model"], g, e["id"])

    entries.sort(key=rank)
    for i, e in enumerate(entries, 1):
        e["n"] = i
        e["price_known"] = e["id"] in prices
    return entries


def discover(control, region, prices, include_global=True):
    """Call Bedrock and return (catalog, warning or None). control is a boto3 "bedrock" client."""
    try:
        fms = control.list_foundation_models(byOutputModality="TEXT").get("modelSummaries", [])
    except Exception as e:
        raise DiscoveryError(f"list_foundation_models failed: {e}") from e
    warning = None
    try:
        profiles = _paged(control.list_inference_profiles, "inferenceProfileSummaries",
                          typeEquals="SYSTEM_DEFINED")
    except Exception as e:
        profiles = []
        warning = (f"list_inference_profiles failed ({e}). Models that only run through "
                   "inference profiles, such as Amazon Ergo, are missing from the list.")
    return build_catalog(fms, profiles, region, prices, include_global), warning


def group_by_company(entries):
    groups = defaultdict(list)
    for e in entries:
        groups[e["company"]].append(e)
    return dict(sorted(groups.items(), key=lambda kv: kv[0].lower()))


def format_catalog(entries):
    if not entries:
        return "No callable text models found in this Region."
    id_w = max(len(e["id"]) for e in entries)
    name_w = min(max(len(e["name"]) for e in entries), 40)
    lines = []
    for company, items in group_by_company(entries).items():
        lines.append(f"{company} ({len(items)})")
        for e in items:
            price = "price known" if e["price_known"] else "price n/a"
            lines.append(f"  [{e['n']:>3}] {e['name'][:40]:<{name_w}}  {e['id']:<{id_w}}  "
                         f"{e['how']:<15} {price}")
        lines.append("")
    return "\n".join(lines).rstrip()


def parse_selection(text, entries):
    """Parse a selection such as '1,3,5-7', 'Meta', 'all' or model IDs (mixed is fine).

    Returns (selected IDs in order, list of problems).
    """
    by_n = {e["n"]: e for e in entries}
    companies = sorted({e["company"] for e in entries})
    chosen, problems = [], []

    def add(e):
        if e["id"] not in chosen:
            chosen.append(e["id"])

    for tok in [t.strip() for t in text.replace(";", ",").split(",")]:
        if not tok:
            continue
        low = tok.lower()
        if low == "all":
            for e in entries:
                add(e)
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", tok)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            missing = [n for n in range(a, b + 1) if n not in by_n]
            if missing:
                problems.append(f"no model number {missing[0]} (valid: 1 to {len(entries)})")
            for n in range(a, b + 1):
                if n in by_n:
                    add(by_n[n])
            continue
        if tok.isdigit():
            if int(tok) in by_n:
                add(by_n[int(tok)])
            else:
                problems.append(f"no model number {tok} (valid: 1 to {len(entries)})")
            continue
        ids = [e for e in entries if e["id"].lower() == low]
        if ids:
            add(ids[0])
            continue
        exact = [c for c in companies if c.lower() == low]
        match = exact or [c for c in companies if low in c.lower()]
        if len(match) == 1:
            for e in entries:
                if e["company"] == match[0]:
                    add(e)
        elif len(match) > 1:
            problems.append(f"'{tok}' matches more than one company: {', '.join(match)}")
        else:
            problems.append(f"'{tok}' is not a number, range, company or listed model ID")
    return chosen, problems
