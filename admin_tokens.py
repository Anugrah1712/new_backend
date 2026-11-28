"""Two independent administrator bearer-token identities.

Store SHA-256 token hashes in server-side environment variables.
Never expose raw administrator tokens to public frontend code.
"""
import hashlib
import hmac
import os
import re

ADMIN_HASH_VARIABLES = {
    "admin_1": "ADMIN_TOKEN_SHA256_1",
    "admin_2": "ADMIN_TOKEN_SHA256_2",
}

_SHA256_DIGEST = re.compile(r"[0-9a-f]{64}")


def identify_admin(authorization):
    if not isinstance(authorization, str):
        return None
    scheme, separator, token = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer":
        return None

    token = token.lstrip(" ")
    if (
        not 32 <= len(token) <= 256
        or not token.isascii()
        or not token.isprintable()
        or " " in token
        or "," in token
    ):
        return None

    supplied_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    matches = []

    for identity, variable in ADMIN_HASH_VARIABLES.items():
        expected = os.getenv(variable, "").strip().lower()
        if _SHA256_DIGEST.fullmatch(expected) and hmac.compare_digest(supplied_hash, expected):
            matches.append(identity)
    return matches[0] if len(matches) == 1 else None
