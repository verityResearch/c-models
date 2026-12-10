"""Repository-local pytest reporting hooks; test values and selection are unchanged."""
import hashlib


def pytest_make_parametrize_id(val: object, argname: str) -> str | None:
    """Use a stable content ID for large byte/text parameters instead of their payload."""
    if not isinstance(val, (str, bytes)) or len(val) <= 256:
        return None
    raw = val.encode("utf-8", errors="surrogatepass") if isinstance(val, str) else val
    kind = "str" if isinstance(val, str) else "bytes"
    return f"{argname}-{kind}-len{len(val)}-sha256-{hashlib.sha256(raw).hexdigest()}"
