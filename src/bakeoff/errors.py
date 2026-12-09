"""Small helpers to classify errors from Bedrock calls."""

# Errors that mean "this model cannot run here", so the model is skipped
# instead of being scored as wrong on every case.
MODEL_LEVEL_CODES = {
    "AccessDeniedException",
    "AccessDenied",
    "ResourceNotFoundException",
    "ValidationException",
    "ModelNotReadyException",
    "UnrecognizedClientException",
}


def error_code(exc):
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        code = resp.get("Error", {}).get("Code")
        if code:
            return code
    return type(exc).__name__


def is_no_access(exc):
    code = error_code(exc)
    msg = str(exc).lower()
    return (
        code in ("AccessDeniedException", "AccessDenied")
        or "access denied" in msg
        or "don't have access" in msg
        or "not authorized" in msg
    )


def is_model_level(exc):
    return is_no_access(exc) or error_code(exc) in MODEL_LEVEL_CODES


def short(exc, limit=200):
    return f"{error_code(exc)}: {exc}"[:limit]
