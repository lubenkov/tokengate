from __future__ import annotations

from fastapi import Request

from tokengate.api.state import AppState
from tokengate.auth import KeyIdentity

__all__ = ["get_state", "require_key"]


def get_state(request: Request) -> AppState:
    state: object = getattr(request.app.state, "ctx", None)
    if not isinstance(state, AppState):
        raise RuntimeError("tokengate application state is not initialized")
    return state


def require_key(request: Request) -> KeyIdentity:
    return get_state(request).authenticator.authenticate(request.headers.get("authorization"))
