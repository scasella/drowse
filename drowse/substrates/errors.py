from drowse.errors import DrowseError


class SubstrateError(ValueError, DrowseError):
    def user_message(self) -> tuple[int, str]:
        return 422, str(self) or self.__class__.__name__
