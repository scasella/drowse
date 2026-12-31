"""Errors at the witness boundary."""

from drowse.errors import RequestError


class WitnessError(RequestError):
    """A malformed or unsupported witness request."""


class AuditDenied(WitnessError):
    def user_message(self) -> tuple[int, str]:
        return 403, str(self) or self.__class__.__name__


class WitnessConflict(WitnessError):
    def user_message(self) -> tuple[int, str]:
        return 409, str(self) or self.__class__.__name__
