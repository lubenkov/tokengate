from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST

from tokengate.api.deps import get_state, require_key
from tokengate.auth import KeyIdentity

__all__ = ["router"]

router = APIRouter()


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> Response:
    ctx = get_state(request)
    try:
        ready = await ctx.limiter.ping()
    except Exception:
        ready = False
    if not ready:
        return JSONResponse({"status": "unavailable", "storage": "unreachable"}, status_code=503)
    return JSONResponse({"status": "ready"})


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    ctx = get_state(request)
    return Response(content=ctx.metrics.render(), media_type=CONTENT_TYPE_LATEST)


@router.get("/v1/models")
async def list_models(
    request: Request, identity: Annotated[KeyIdentity, Depends(require_key)]
) -> dict[str, Any]:
    ctx = get_state(request)
    created = int(ctx.started_at)
    data = [
        {
            "id": alias,
            "object": "model",
            "created": created,
            "owned_by": route.owned_by,
        }
        for alias, route in sorted(ctx.config.models.items())
    ]
    return {"object": "list", "data": data}
