"""Adapter failures with the same wire semantics for Python, CLI and HTTP."""

from drowse.errors import RequestError


class AdapterError(RequestError):
    def user_message(self) -> tuple[int, str]:
        return 422, str(self) or self.__class__.__name__


class AdapterIncompatibleError(AdapterError):
    """The factors cannot be applied to these projections."""


class AdapterPathError(AdapterError):
    def user_message(self) -> tuple[int, str]:
        return 403, str(self) or self.__class__.__name__


class AdapterNotFoundError(AdapterError):
    def user_message(self) -> tuple[int, str]:
        return 404, str(self) or self.__class__.__name__
