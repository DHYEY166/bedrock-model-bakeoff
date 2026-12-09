"""Create Bedrock clients, real or mock."""
from bakeoff.mock import MockControl, MockRuntime


def control_client(region, mock=False):
    if mock:
        return MockControl()
    import boto3
    return boto3.client("bedrock", region_name=region)


def runtime_client(region, mock=False, answer_key=None, labels=None, seed=7, answer_field="decision"):
    if mock:
        return MockRuntime(answer_key=answer_key, labels=labels, seed=seed, answer_field=answer_field)
    import boto3
    from botocore.config import Config
    # A few adaptive retries for throttling. Retry time is part of the measured latency.
    cfg = Config(retries={"mode": "adaptive", "max_attempts": 4}, read_timeout=300, connect_timeout=10)
    return boto3.client("bedrock-runtime", region_name=region, config=cfg)
