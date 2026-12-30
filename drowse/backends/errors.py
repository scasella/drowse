from drowse.errors import RequestError


class BackendError(RequestError):
    def user_message(self) -> tuple[int, str]:
        return 422, str(self)


class BackendUnavailableError(BackendError):
    def user_message(self) -> tuple[int, str]:
        return 503, str(self)
