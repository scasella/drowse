"""Errors for invalid readout dictionaries and looped depth grids."""

from drowse.errors import DrowseError


class SubstrateError(ValueError, DrowseError):
    """A substrate definition or lookup violates its domain or depth constraints (422)."""

    def user_message(self) -> tuple[int, str]:
        return 422, str(self) or self.__class__.__name__
