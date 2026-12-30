from drowse.errors import RequestError


class ReflexError(RequestError):
    """Invalid reflex, calibration or replay target."""
