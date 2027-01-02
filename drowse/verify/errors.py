"""Public verification failures. Malformed inputs are distinct from infeasible experiments."""

from drowse.errors import RequestError


class VerifyError(RequestError):
    """An invalid verification request."""


class InvalidEnvelopeError(VerifyError):
    """Invalid scan or thresholds."""


class NullArenaError(VerifyError):
    """The requested target or scorer cannot support a matched comparison."""

    def user_message(self) -> tuple[int, str]:
        return 422, str(self) or type(self).__name__


class IsolationError(VerifyError):
    """The other directions leave nothing of this one."""

    def user_message(self) -> tuple[int, str]:
        return 422, str(self) or type(self).__name__


class CounterbalancedSpecError(VerifyError):
    """Invalid item or counterbalancing design."""


def nonblank(value: object) -> bool:
    """JSON specifications cross the Python boundary without static types."""
    return isinstance(value, str) and bool(value.strip())
