from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from typing import Any, Literal

from arctic_platform.inference.server.replica_pool import ReplicaPool
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, model_validator

from arctic_platform.inference.server.config import ModelConfig


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class InitRequest(BaseModel):
    config: ModelConfig
    model_id: str | None = None
    num_replicas: int | None = None


class GenerateRequest(BaseModel):
    model_id: str | None = None
    prompts: list[str | list[int]]
    sampling_params: dict[str, Any] | list[dict[str, Any] | None] | None = None
    routing_key: str | list[str | None] | None = None
    strict: bool = False


class GroupConfig(BaseModel):
    group_id: int
    master_addr: str
    master_port: int
    world_size: int
    replica_ids: list[int]


class SleepRequest(BaseModel):
    model_id: str
    level: int = 1


class WakeUpRequest(BaseModel):
    model_id: str
    tags: list[str] | None = None


class SyncWeightsRequest(BaseModel):
    model_id: str | None = None
    groups: list[GroupConfig] | None = None
    bucket_size: int = 256 * 1024 * 1024
    strategy: Literal["pause", "drain", "skip", "hotswap"] = "pause"
    pause_mode: Literal["keep", "abort"] = "keep"
    clear_cache: bool = False
    engine_only: bool = False
    direct_mode: bool = False
    reverse: bool = False
    w13_layout: Literal["interleaved", "halves"] | None = None

    # Legacy flat fields
    master_addr: str | None = None
    master_port: int | None = None
    world_size: int | None = None


# ---------------------------------------------------------------------------
# Backend – a bare ReplicaPool by default, swapped to Driver by multi_model.py
# ---------------------------------------------------------------------------

backend: Any = ReplicaPool()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await backend.shutdown()


app = FastAPI(title="Arctic Inference", lifespan=lifespan)


@app.post("/init")
async def init_endpoint(request: InitRequest):
    try:
        n = await backend.initialize(
            request.config, model_id=request.model_id,
            num_replicas=request.num_replicas,
        )
        return {"status": "ready", "model_id": request.model_id, "num_replicas": n}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _json_safe_media_item(item: Any) -> Any:
    data = item.get("data") if isinstance(item, dict) else None
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return item
    return {**item, "data": base64.b64encode(bytes(data)).decode("ascii"), "encoding": "base64"}


def _json_safe(results: Any) -> Any:
    """*results* with each media item's file bytes as base64 text, marked ``"encoding": "base64"``.

    JSON has no bytes: FastAPI decodes them as UTF-8, which fails on every PNG and MP4. Callers of the backend over Ray
    keep the raw bytes.
    """
    if not isinstance(results, list):
        return results
    return [
        {**result, "media": [_json_safe_media_item(item) for item in result["media"]]}
        if isinstance(result, dict) and result.get("media")
        else result
        for result in results
    ]


@app.post("/generate")
async def generate_endpoint(request: GenerateRequest):
    try:
        results = await backend.generate(**request.model_dump())
        return {"results": _json_safe(results)}
    except RuntimeError as e:
        msg = str(e).lower()
        if "paused" in msg or "cancelled" in msg:
            raise HTTPException(status_code=503, detail=str(e))
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sleep")
async def sleep_endpoint(request: SleepRequest):
    """Free GPU memory for a model (drain in-flight requests first)."""
    try:
        return await backend.sleep(request.model_id, level=request.level)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/wake_up")
async def wake_up_endpoint(request: WakeUpRequest):
    """Restore GPU memory for a model and resume serving."""
    try:
        return await backend.wake_up(request.model_id, tags=request.tags)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/weights_info")
async def weights_info_endpoint(model_id: str | None = None):
    try:
        infos = backend.get_weights_info(model_id=model_id)
        return {"weights_info": infos, "count": len(infos)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sync_weights")
async def sync_weights_endpoint(request: SyncWeightsRequest):
    try:
        kwargs = request.model_dump()
        if kwargs["w13_layout"] is None:
            del kwargs["w13_layout"]
        return await backend.sync_weights(**kwargs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/close_weight_sync")
async def close_weight_sync_endpoint(model_id: str | None = None):
    try:
        return await backend.close_weight_sync(model_id=model_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/status")
async def status_endpoint():
    try:
        return await backend.get_status()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def metrics_endpoint(model_id: str | None = None):
    """Drain per-replica snapshots and per-request records.

    Each call empties the server-side ring buffers, so consumers see only
    metrics produced since their previous call.
    """
    try:
        return await backend.drain_metrics(model_id=model_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/shutdown")
async def shutdown_endpoint(model_id: str | None = None):
    try:
        await backend.shutdown(model_id=model_id)
        return {"status": "shutdown", "model_id": model_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
