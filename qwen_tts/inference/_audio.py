import os
import re


def is_probably_base64(value: str) -> bool:
    if value.startswith("data:audio"):
        return True
    # "/" is a Base64 digit. Prefer an existing file when the input is ambiguous.
    if len(value) <= 256 or not re.fullmatch(r"[A-Za-z0-9+/\s]+={0,2}", value.strip()):
        return False
    return not os.path.isfile(value)
