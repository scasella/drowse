"""Request errors for probe distillation and rule export."""

from drowse.errors import RequestError


class CompileError(RequestError):
    """Invalid corpus, teacher or distillation settings."""
