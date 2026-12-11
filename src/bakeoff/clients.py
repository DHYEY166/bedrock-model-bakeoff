"""Create Bedrock clients, real or mock."""
import os

from bakeoff.mock import MockControl, MockRuntime

CREDENTIALS_HELP = (
    "Could not load AWS credentials.\n"
    "  1. Sign in:            aws login --profile <name>\n"
    "  2. Use that profile:   export AWS_PROFILE=<name>\n"
    "  3. If the error mentions botocore[crt], install it:  pip install 'boto3[crt]'\n"
    "Then check with: aws sts get-caller-identity"
)


class CredentialsSetupError(RuntimeError):
    """AWS credentials are missing, the profile does not exist, or botocore[crt] is not installed."""


class LiveModeLocked(CredentialsSetupError):
    """DEMO_MOCK_ONLY is set, so no live Bedrock client can be created."""


LOCKED_HELP = ("Live Bedrock calls are turned off here because DEMO_MOCK_ONLY is set. "
               "Run with --mock, or unset DEMO_MOCK_ONLY on your own machine.")


def mock_only():
    """True when DEMO_MOCK_ONLY is set to 1, true or yes. A hosted demo sets it so nothing can reach Bedrock."""
    return os.environ.get("DEMO_MOCK_ONLY", "").strip().lower() in ("1", "true", "yes")


def _credential_errors():
    from botocore import exceptions as be

    names = ["NoCredentialsError", "MissingDependencyException", "ProfileNotFound",
             "PartialCredentialsError", "UnauthorizedSSOTokenError", "TokenRetrievalError",
             "LoginRefreshRequired", "CredentialRetrievalError"]
    return tuple(getattr(be, n) for n in names if hasattr(be, n))


def _make(service, **kwargs):
    if mock_only():
        raise LiveModeLocked(LOCKED_HELP)
    import boto3

    try:
        return boto3.client(service, **kwargs)
    except _credential_errors() as e:
        raise CredentialsSetupError(CREDENTIALS_HELP + "\nDetails: " + type(e).__name__ + ": " + str(e)) from e



def control_client(region, mock=False):
    if mock:
        return MockControl()
    return _make("bedrock", region_name=region)


def runtime_client(region, mock=False, answer_key=None, labels=None, seed=7, answer_field="decision"):
    if mock:
        return MockRuntime(answer_key=answer_key, labels=labels, seed=seed, answer_field=answer_field)
    from botocore.config import Config
    # A few adaptive retries for throttling. Retry time is part of the measured latency.
    cfg = Config(retries={"mode": "adaptive", "max_attempts": 4}, read_timeout=300, connect_timeout=10)
    return _make("bedrock-runtime", region_name=region, config=cfg)
