from __future__ import annotations

import asyncio
import queue
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .metrics import ServiceMetrics
from .scheduler import InferenceScheduler, sse_event_lines


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str
    system_prompt: str | None = None
    max_new_tokens: int = Field(default=256, ge=1)
    stream: bool = False
    use_chat_template: bool = True
    stop_token_ids: list[int] = Field(default_factory=list)
    stop_strings: list[str] = Field(default_factory=list)
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0


def build_app(
    *,
    scheduler: InferenceScheduler,
    metrics: ServiceMetrics,
    request_timeout_sec: float,
) -> FastAPI:
    app = FastAPI(title="H100-4 Qwen Runtime", version="0.1.0")
    ui_dir = Path(__file__).resolve().parent / "webui"
    if ui_dir.exists():
        app.mount("/_ui", StaticFiles(directory=ui_dir), name="ui_assets")

    @app.get("/", include_in_schema=False, response_class=HTMLResponse)
    async def ui_root():
        index_file = ui_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="UI assets are missing")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/ui", include_in_schema=False, response_class=HTMLResponse)
    async def ui_page():
        index_file = ui_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="UI assets are missing")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/healthz")
    async def healthz():
        return scheduler.health()

    @app.get("/metrics")
    async def metrics_endpoint():
        payload, content_type = metrics.render()
        return Response(content=payload, media_type=content_type)

    @app.post("/v1/generate")
    async def generate(request: GenerateRequest):
        if request.temperature != 0.0 or request.top_p != 1.0 or request.top_k != 0:
            raise HTTPException(status_code=400, detail="v1 仅支持 greedy decoding（temperature=0, top_p=1, top_k=0）")
        try:
            handle = scheduler.submit(
                prompt=request.prompt,
                system_prompt=request.system_prompt,
                max_new_tokens=request.max_new_tokens,
                stream=request.stream,
                use_chat_template=request.use_chat_template,
                stop_token_ids=set(request.stop_token_ids),
                stop_strings=request.stop_strings,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if not request.stream:
            try:
                result = await asyncio.to_thread(handle.wait, request_timeout_sec)
            except TimeoutError as exc:
                raise HTTPException(status_code=504, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            return JSONResponse(result)

        async def event_iter():
            while True:
                try:
                    event = await asyncio.to_thread(handle.events.get, True, 0.2)
                except queue.Empty:
                    if handle.done.is_set():
                        break
                    continue
                yield sse_event_lines(event)
                if event["event"] in {"done", "error"}:
                    break

        return StreamingResponse(event_iter(), media_type="text/event-stream")

    return app
