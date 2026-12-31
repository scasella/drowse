from drowse.errors import DrowseError


class BackendError(ValueError, DrowseError):
    def user_message(self) -> tuple[int, str]:
        return 422, str(self) or self.__class__.__name__


class BackendUnavailableError(RuntimeError, DrowseError):
    def user_message(self) -> tuple[int, str]:
        return 503, str(self) or self.__class__.__name__
