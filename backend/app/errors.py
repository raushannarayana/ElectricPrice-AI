class AppError(Exception):
    def __init__(self, message: str, status: int = 400, code: str = "bad_request", details: dict | None = None):
        super().__init__(message)
        self.message, self.status, self.code, self.details = message, status, code, details or {}


class NotFound(AppError):
    def __init__(self, message="Resource not found"):
        super().__init__(message, 404, "not_found")
