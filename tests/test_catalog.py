from unittest import mock

from bakeoff import catalog
from bakeoff.mock import MockControl


def fm(mid, provider, types, out=("TEXT",), status="ACTIVE", name=None):
    return {"modelId": mid, "modelName": name or mid, "providerName": provider,
            "inferenceTypesSupported": list(types), "outputModalities": list(out),
            "inputModalities": ["TEXT"], "modelLifecycle": {"status": status}}


def prof(pid, base):
    return {"inferenceProfileId": pid, "inferenceProfileName": pid, "type": "SYSTEM_DEFINED",
            "status": "ACTIVE", "models": [{"modelArn": f"arn:aws:bedrock:us-east-2::foundation-model/{base}"}]}


def test_groups_by_company_and_maps_profile_only_models():
    fms = [
        fm("amazon.ergo-1.0", "Amazon", ["INFERENCE_PROFILE"]),
        fm("openai.gpt-oss-120b-1:0", "OpenAI", ["ON_DEMAND"]),
        fm("meta.llama4-maverick-17b-instruct-v1:0", "Meta", ["INFERENCE_PROFILE"]),
        fm("amazon.titan-embed-text-v2:0", "Amazon", ["ON_DEMAND"], out=("EMBEDDING",)),
        fm("amazon.old-v1", "Amazon", ["ON_DEMAND"], status="LEGACY"),
        fm("amazon.provisioned-only", "Amazon", ["PROVISIONED"]),
    ]
    profiles = [
        prof("us.amazon.ergo-1.0", "amazon.ergo-1.0"),
        prof("global.amazon.ergo-1.0", "amazon.ergo-1.0"),
        prof("eu.amazon.ergo-1.0", "amazon.ergo-1.0"),
        prof("us.meta.llama4-maverick-17b-instruct-v1:0", "meta.llama4-maverick-17b-instruct-v1:0"),
        {"inferenceProfileId": "my-app", "type": "APPLICATION", "status": "ACTIVE", "models": []},
    ]
    entries = catalog.build_catalog(fms, profiles, "us-east-1", {"us.amazon.ergo-1.0": {"input": 1, "output": 1}})
    ids = [e["id"] for e in entries]
    # Ergo has no on-demand: only its profile IDs are listed, us before global, no eu in us-east-1.
    assert "amazon.ergo-1.0" not in ids
    assert ids.index("us.amazon.ergo-1.0") < ids.index("global.amazon.ergo-1.0")
    assert "eu.amazon.ergo-1.0" not in ids
    # Filters: embeddings, legacy and provisioned-only models are dropped.
    assert not any("embed" in i or "old" in i or "provisioned" in i for i in ids)
    groups = catalog.group_by_company(entries)
    assert list(groups) == ["Amazon", "Meta", "OpenAI"]
    assert [e["n"] for e in entries] == list(range(1, len(entries) + 1))
    by_id = {e["id"]: e for e in entries}
    assert by_id["us.amazon.ergo-1.0"]["price_known"] is True
    assert by_id["openai.gpt-oss-120b-1:0"]["how"] == "on-demand"


def test_eu_region_prefers_eu_profiles():
    fms = [fm("amazon.ergo-1.0", "Amazon", ["INFERENCE_PROFILE"])]
    profiles = [prof("us.amazon.ergo-1.0", "amazon.ergo-1.0"), prof("eu.amazon.ergo-1.0", "amazon.ergo-1.0")]
    ids = [e["id"] for e in catalog.build_catalog(fms, profiles, "eu-west-1", {})]
    assert ids == ["eu.amazon.ergo-1.0"]


def test_discover_with_mocked_boto3_client():
    fake = mock.MagicMock()
    fake.list_foundation_models.return_value = {"modelSummaries": [fm("amazon.ergo-1.0", "Amazon", ["INFERENCE_PROFILE"])]}
    fake.list_inference_profiles.side_effect = [
        {"inferenceProfileSummaries": [prof("us.amazon.ergo-1.0", "amazon.ergo-1.0")], "nextToken": "t"},
        {"inferenceProfileSummaries": [prof("global.amazon.ergo-1.0", "amazon.ergo-1.0")]},
    ]
    with mock.patch("boto3.client", return_value=fake) as client:
        from bakeoff.clients import control_client
        entries, warning = catalog.discover(control_client("us-east-1"), "us-east-1", {})
    client.assert_called_once_with("bedrock", region_name="us-east-1")
    fake.list_foundation_models.assert_called_once_with(byOutputModality="TEXT")
    assert fake.list_inference_profiles.call_count == 2  # follows nextToken
    assert [e["id"] for e in entries] == ["us.amazon.ergo-1.0", "global.amazon.ergo-1.0"]
    assert warning is None


def test_discover_warns_when_profiles_cannot_be_listed():
    fake = mock.MagicMock()
    fake.list_foundation_models.return_value = {"modelSummaries": [fm("openai.gpt-oss-120b-1:0", "OpenAI", ["ON_DEMAND"])]}
    fake.list_inference_profiles.side_effect = RuntimeError("AccessDenied")
    entries, warning = catalog.discover(fake, "us-east-1", {})
    assert [e["id"] for e in entries] == ["openai.gpt-oss-120b-1:0"]
    assert "Ergo" in warning


def test_mock_catalog_spans_several_companies():
    entries, _ = catalog.discover(MockControl(), "us-east-1", {})
    assert len(catalog.group_by_company(entries)) >= 6
    assert "Amazon" in catalog.format_catalog(entries)
