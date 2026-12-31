"""Errors for invalid backend requests and unavailable execution backends."""

from drowse.errors import DrowseError


class BackendError(ValueError, DrowseError):
    """The backend cannot honor the requested configuration or operation (422)."""

    def user_message(self) -> tuple[int, str]:
        return 422, str(self) or self.__class__.__name__


class BackendUnavailableError(RuntimeError, DrowseError):
    """The requested backend is unavailable at runtime (503)."""

    def user_message(self) -> tuple[int, str]:
        return 503, str(self) or self.__class__.__name__
