from unittest import mock

import pytest
from botocore.exceptions import MissingDependencyException, NoCredentialsError, ProfileNotFound

from bakeoff import clients
from bakeoff.cli import main


@pytest.mark.parametrize("exc", [
    MissingDependencyException(msg='Using the login credential provider requires an additional dependency. '
                                   'You will need to pip install "botocore[crt]" before proceeding.'),
    NoCredentialsError(),
    ProfileNotFound(profile="nope"),
])
def test_client_creation_raises_friendly_error(exc):
    with mock.patch("boto3.client", side_effect=exc):
        with pytest.raises(clients.CredentialsSetupError) as info:
            clients.runtime_client("us-east-1")
        with pytest.raises(clients.CredentialsSetupError):
            clients.control_client("us-east-1")
    text = str(info.value)
    assert "aws login --profile <name>" in text
    assert "export AWS_PROFILE=<name>" in text
    assert "boto3[crt]" in text


def test_cli_prints_friendly_error_and_exits_2(capsys):
    with mock.patch("boto3.client", side_effect=NoCredentialsError()):
        code = main(["--list-models"])
    err = capsys.readouterr().err
    assert code == 2
    assert "Could not load AWS credentials." in err
    assert "Traceback" not in err
