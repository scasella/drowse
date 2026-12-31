from unittest.mock import Mock

import pytest

from drowse.cli.context import CliError
from drowse.cli.local import local_request


@pytest.mark.parametrize(("status", "reason"), [(502, "Bad Gateway"), (500, "Internal Server Error")])
def test_non_json_failure(monkeypatch: pytest.MonkeyPatch, status: int, reason: str) -> None:
    connection = Mock()
    response = connection.getresponse.return_value
    response.status, response.reason = status, reason
    response.read.return_value = b"<html>upstream failure</html>"
    monkeypatch.setattr("drowse.cli.local.HTTPConnection", Mock(return_value=connection))
    with pytest.raises(CliError) as error:
        local_request(8000, "GET", "/drowse/v1/session/health", None)
    assert str(error.value) == reason and error.value.exit_code == 1
