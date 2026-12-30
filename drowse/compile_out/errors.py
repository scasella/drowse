from drowse.errors import RequestError


class CompileError(RequestError):
    """Invalid corpus, teacher or distillation settings."""
