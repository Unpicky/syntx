#!/usr/bin/env python3
"""
Simple FastAPI server that exposes the fine-tuned QLoRA adapter over HTTP and serves a demo UI.

Run:
    python server.py \
        --base_model_name_or_path models/llama-base \
        --adapter_path models/cybermentor-lora-v1 \
        --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inference import generate_response, load_model_and_tokenizer

LOG = logging.getLogger("qlora_server")


@dataclass
class ServerConfig:
    base_model_name_or_path: str
    adapter_path: str
    use_bf16: bool
    frontend_dir: Optional[Path]
    allowed_origins: List[str]


class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="User prompt text (template added automatically).")
    max_new_tokens: int = Field(
        256,
        ge=1,
        le=1024,
        description="Maximum number of new tokens to generate.",
    )
    temperature: float = Field(
        0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (0 = greedy).",
    )
    top_p: float = Field(
        0.9,
        ge=0.0,
        le=1.0,
        description="Top-p nucleus sampling cutoff.",
    )
    do_sample: bool = Field(
        True,
        description="Whether to sample (True) or use greedy decoding (False).",
    )


class GenerateResponse(BaseModel):
    response: str


def create_app(config: ServerConfig) -> FastAPI:
    app = FastAPI(title="QLoRA Inference Server", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.allowed_origins or ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.model = None
    app.state.tokenizer = None
    app.state.config = config

    @app.on_event("startup")
    async def _load_model() -> None:
        LOG.info("Loading base model from %s", config.base_model_name_or_path)
        model, tokenizer = load_model_and_tokenizer(
            config.base_model_name_or_path,
            config.adapter_path,
            use_bf16=config.use_bf16,
        )
        app.state.model = model
        app.state.tokenizer = tokenizer
        LOG.info("Model and tokenizer loaded; ready to serve requests.")

    @app.post("/api/generate", response_model=GenerateResponse)
    async def generate_endpoint(payload: GenerateRequest) -> GenerateResponse:
        if app.state.model is None or app.state.tokenizer is None:
            raise HTTPException(status_code=503, detail="Model is still loading.")

        prompt = payload.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Prompt must not be empty.")

        try:
            text = generate_response(
                app.state.model,
                app.state.tokenizer,
                prompt,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                top_p=payload.top_p,
                do_sample=payload.do_sample,
                apply_prompt_template=True,
            )
        except Exception as exc:  # pragma: no cover - surface errors to clients
            LOG.exception("Generation failed", exc_info=exc)
            raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

        return GenerateResponse(response=text)

    if config.frontend_dir and config.frontend_dir.exists():
        # Serve / with index.html for convenience.
        index_file = config.frontend_dir / "index.html"
        if index_file.exists():

            @app.get("/", include_in_schema=False)
            async def frontend_index() -> FileResponse:
                return FileResponse(index_file)

        app.mount(
            "/static",
            StaticFiles(directory=str(config.frontend_dir), html=True),
            name="static",
        )
        LOG.info("Serving static assets from %s", config.frontend_dir)
    else:
        LOG.warning(
            "Frontend directory %s not found; only the API endpoint will be available.",
            config.frontend_dir,
        )

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the fine-tuned QLoRA adapter via FastAPI.")
    parser.add_argument(
        "--base_model_name_or_path",
        type=str,
        default="models/llama-base",
        help="Path or name of the 4-bit base model weights.",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="models/cybermentor-lora-v1",
        help="Directory containing the trained LoRA adapter.",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--use_bf16", action="store_true", help="Use bfloat16 compute if available.")
    parser.add_argument(
        "--frontend_dir",
        type=str,
        default="web",
        help="Directory with static frontend assets to serve (default: ./web).",
    )
    parser.add_argument(
        "--allow_origins",
        type=str,
        default="*",
        help="Comma-separated list of allowed CORS origins (default: *).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()

    frontend_dir = Path(args.frontend_dir).resolve()
    allowed_origins = [origin.strip() for origin in args.allow_origins.split(",") if origin.strip()]

    config = ServerConfig(
        base_model_name_or_path=args.base_model_name_or_path,
        adapter_path=args.adapter_path,
        use_bf16=args.use_bf16,
        frontend_dir=frontend_dir,
        allowed_origins=allowed_origins or ["*"],
    )
    app = create_app(config)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
