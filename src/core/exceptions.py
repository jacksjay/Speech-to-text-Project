
# Error taxonomy so the API can return the right HTTP status instead of 500 for everything.
class ServiceError(Exception):
    """Base class for all expected errors."""


class InvalidInputError(ServiceError):
    """Client's fault (bad audio, unspeakable text). -> HTTP 422"""


class ModelNotReadyError(ServiceError):
    """Model not loaded yet. -> HTTP 503"""


class InferenceError(ServiceError):
    """Model failed on valid input. -> HTTP 500 (details only in logs)"""


class ServerBusyError(ServiceError):
    """All inference slots are taken. -> HTTP 503 + Retry-After"""


class ProcessingTimeoutError(ServiceError):
    """Inference exceeded request_timeout_s. -> HTTP 504"""
