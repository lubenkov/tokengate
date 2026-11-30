from __future__ import annotations

import hmac
from collections.abc import Sequence
from dataclasses import dataclass

from tokengate.config import KeyConfig
from tokengate.errors import AuthenticationError

__all__ = ["KeyAuthenticator", "KeyIdentity", "mask_secret"]

BEARER_PREFIX = "bearer "


@dataclass(frozen=True, slots=True)
class KeyIdentity:
    id: str
    rpm: int
    tpm: int
    daily_cost_usd: float | None
    total_cost_usd: float | None


def mask_secret(secret: str) -> str:
    if len(secret) <= 8:
        return "***"
    return f"{secret[:3]}...{secret[-2:]}"


def extract_bearer_token(header: str | None) -> str:
    if header is None:
        raise AuthenticationError("Missing Authorization header")
    value = header.strip()
    if len(value) <= len(BEARER_PREFIX) or value[: len(BEARER_PREFIX)].lower() != BEARER_PREFIX:
        raise AuthenticationError("Authorization header must use the Bearer scheme")
    token = value[len(BEARER_PREFIX) :].strip()
    if not token:
        raise AuthenticationError("Bearer token must not be empty")
    return token


class KeyAuthenticator:
    """Constant-time virtual key lookup; the set of keys is never exposed."""

    def __init__(self, keys: Sequence[KeyConfig]) -> None:
        if not keys:
            raise ValueError("at least one key must be configured")
        self._entries: tuple[tuple[bytes, KeyIdentity], ...] = tuple(
            (
                key.key.get_secret_value().encode("utf-8"),
                KeyIdentity(
                    id=key.id,
                    rpm=key.rpm,
                    tpm=key.tpm,
                    daily_cost_usd=key.daily_cost_usd,
                    total_cost_usd=key.total_cost_usd,
                ),
            )
            for key in keys
        )

    def authenticate(self, authorization: str | None) -> KeyIdentity:
        token = extract_bearer_token(authorization).encode("utf-8")
        matched: KeyIdentity | None = None
        for candidate, identity in self._entries:
            if hmac.compare_digest(token, candidate):
                matched = identity
        if matched is None:
            raise AuthenticationError
        return matched
