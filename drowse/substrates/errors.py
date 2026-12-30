from drowse.errors import RequestError


class SubstrateError(RequestError):
    def user_message(self) -> tuple[int, str]:
        return 422, str(self)
