from __future__ import annotations

import pytest
from pydantic import SecretStr

from tokengate.auth import KeyAuthenticator, mask_secret
from tokengate.config import KeyConfig
from tokengate.errors import AuthenticationError


def _keys() -> list[KeyConfig]:
    return [
        KeyConfig(id="alpha", key=SecretStr("sk-alpha-0123456789"), rpm=10, tpm=1000),
        KeyConfig(id="beta", key=SecretStr("sk-beta-9876543210"), rpm=10, tpm=1000),
    ]


def test_authenticate_valid_key() -> None:
    authenticator = KeyAuthenticator(_keys())
    identity = authenticator.authenticate("Bearer sk-beta-9876543210")
    assert identity.id == "beta"
    assert identity.rpm == 10


def test_bearer_scheme_is_case_insensitive() -> None:
    authenticator = KeyAuthenticator(_keys())
    assert authenticator.authenticate("bearer sk-alpha-0123456789").id == "alpha"


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "Bearer",
        "Bearer ",
        "Basic sk-alpha-0123456789",
        "Bearer sk-unknown-key",
        "sk-alpha-0123456789",
    ],
)
def test_invalid_credentials_rejected(header: str | None) -> None:
    authenticator = KeyAuthenticator(_keys())
    with pytest.raises(AuthenticationError) as excinfo:
        authenticator.authenticate(header)
    error = excinfo.value
    assert error.status_code == 401
    assert error.headers["WWW-Authenticate"] == "Bearer"
    assert "sk-alpha" not in error.message
    assert "sk-unknown" not in error.message


def test_error_does_not_reveal_key_list() -> None:
    authenticator = KeyAuthenticator(_keys())
    with pytest.raises(AuthenticationError) as excinfo:
        authenticator.authenticate("Bearer nope")
    text = repr(excinfo.value.payload())
    assert "alpha" not in text
    assert "beta" not in text


def test_duplicate_keys_resolve_to_last_match() -> None:
    keys = [
        KeyConfig(id="first", key=SecretStr("sk-shared"), rpm=1, tpm=10),
        KeyConfig(id="second", key=SecretStr("sk-shared"), rpm=2, tpm=20),
    ]
    identity = KeyAuthenticator(keys).authenticate("Bearer sk-shared")
    assert identity.id == "second"


def test_mask_secret() -> None:
    assert mask_secret("short") == "***"
    assert mask_secret("sk-abcdefghijkl") == "sk-...kl"

