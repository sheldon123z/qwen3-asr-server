"""
Qwen3-ASR OpenAI-Compatible Server
===================================
提供 OpenAI Whisper API 兼容的 /v1/audio/transcriptions 端点，
供 VoiceInk 等客户端通过局域网调用。

用法:
    python server.py [--host 0.0.0.0] [--port 8200] [--backend vllm|transformers]

Prompt 配置:
    服务器端默认 prompt 通过 --prompt-file 参数指定（纯文本文件），
    客户端也可以在请求中通过 prompt 字段传入额外上下文。
    两者会合并：server_prompt + 客户端 prompt。
"""

import argparse
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("qwen3-asr-server")

# Global references
asr_model = None
server_prompt = ""  # 服务器端默认 prompt（作为 system context）

# ISO 639-1 / OpenAI Whisper 短代码 → Qwen3-ASR 完整语言名映射
LANG_CODE_MAP = {
    "zh": "Chinese", "cn": "Chinese", "chinese": "Chinese",
    "en": "English", "english": "English",
    "yue": "Cantonese", "cantonese": "Cantonese",
    "ar": "Arabic", "arabic": "Arabic",
    "de": "German", "german": "German",
    "fr": "French", "french": "French",
    "es": "Spanish", "spanish": "Spanish",
    "pt": "Portuguese", "portuguese": "Portuguese",
    "id": "Indonesian", "indonesian": "Indonesian",
    "it": "Italian", "italian": "Italian",
    "ko": "Korean", "korean": "Korean",
    "ru": "Russian", "russian": "Russian",
    "th": "Thai", "thai": "Thai",
    "vi": "Vietnamese", "vietnamese": "Vietnamese",
    "ja": "Japanese", "japanese": "Japanese",
    "tr": "Turkish", "turkish": "Turkish",
    "hi": "Hindi", "hindi": "Hindi",
    "ms": "Malay", "malay": "Malay",
    "nl": "Dutch", "dutch": "Dutch",
    "sv": "Swedish", "swedish": "Swedish",
    "da": "Danish", "danish": "Danish",
    "fi": "Finnish", "finnish": "Finnish",
    "pl": "Polish", "polish": "Polish",
    "cs": "Czech", "czech": "Czech",
    "fil": "Filipino", "tl": "Filipino", "filipino": "Filipino",
    "fa": "Persian", "persian": "Persian",
    "el": "Greek", "greek": "Greek",
    "ro": "Romanian", "romanian": "Romanian",
    "hu": "Hungarian", "hungarian": "Hungarian",
    "mk": "Macedonian", "macedonian": "Macedonian",
}


def normalize_language(language: str | None) -> str | None:
    """将各种语言代码格式转换为 Qwen3-ASR 支持的完整语言名。"""
    if not language or not language.strip():
        return None
    lang = language.strip()
    mapped = LANG_CODE_MAP.get(lang.lower())
    if mapped:
        return mapped
    capitalized = lang.capitalize()
    if capitalized in LANG_CODE_MAP.values():
        return capitalized
    logger.warning(f"Unknown language code '{language}', falling back to auto-detect")
    return None


def build_context(client_prompt: str | None) -> str:
    """合并服务器端默认 prompt 和客户端请求中的 prompt。"""
    parts = []
    if server_prompt:
        parts.append(server_prompt)
    if client_prompt and client_prompt.strip():
        parts.append(client_prompt.strip())
    return "\n".join(parts)


def load_model(backend: str, model_path: str):
    """Load the Qwen3-ASR model with specified backend."""
    from qwen_asr import Qwen3ASRModel

    logger.info(f"Loading model from {model_path} with {backend} backend...")
    start = time.time()

    if backend == "vllm":
        model = Qwen3ASRModel.LLM(
            model=model_path,
            gpu_memory_utilization=0.3,
            max_inference_batch_size=32,
            max_new_tokens=4096,
        )
    else:
        model = Qwen3ASRModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            max_inference_batch_size=32,
            max_new_tokens=4096,
        )

    elapsed = time.time() - start
    logger.info(f"Model loaded in {elapsed:.1f}s")
    return model


def create_app(backend: str, model_path: str) -> FastAPI:
    """Create the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        global asr_model
        asr_model = load_model(backend, model_path)
        logger.info("Server ready to accept requests")
        if server_prompt:
            logger.info(f"Default prompt loaded ({len(server_prompt)} chars)")
        yield
        logger.info("Shutting down...")

    app = FastAPI(
        title="Qwen3-ASR Server",
        description="OpenAI Whisper API compatible ASR server powered by Qwen3-ASR",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/v1/models")
    async def list_models():
        """List available models (OpenAI compatible)."""
        return {
            "object": "list",
            "data": [
                {
                    "id": "qwen3-asr-1.7b",
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "qwen",
                }
            ],
        }

    @app.post("/v1/audio/transcriptions")
    async def transcribe(
        file: UploadFile = File(...),
        model: str = Form(default="qwen3-asr-1.7b"),
        language: str = Form(default=None),
        response_format: str = Form(default="json"),
        temperature: float = Form(default=0.0),
        prompt: str = Form(default=None),
    ):
        """
        OpenAI Whisper API compatible transcription endpoint.

        prompt 字段会与服务器端默认 prompt 合并，
        作为 Qwen3-ASR 的 system context 传入模型。
        """
        start = time.time()
        context = build_context(prompt)
        logger.info(
            f"Transcription request: file={file.filename}, "
            f"language={language}, format={response_format}, "
            f"context_len={len(context)}"
        )

        # Read uploaded audio to a temp file
        audio_data = await file.read()
        suffix = os.path.splitext(file.filename or ".wav")[1]
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_data)
            tmp_path = tmp.name

        try:
            lang = normalize_language(language)
            logger.info(f"Normalized language: {language!r} → {lang!r}")
            results = asr_model.transcribe(
                audio=tmp_path,
                context=context,
                language=lang,
            )
            text = results[0].text if results else ""
            detected_lang = results[0].language if results else ""
        finally:
            os.unlink(tmp_path)

        elapsed = time.time() - start
        logger.info(
            f"Transcription completed in {elapsed:.2f}s: "
            f"lang={detected_lang}, chars={len(text)}"
        )

        if response_format == "text":
            return JSONResponse(content=text, media_type="text/plain")
        elif response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": detected_lang,
                "duration": elapsed,
                "text": text,
            }
        else:
            return {"text": text}

    @app.get("/health")
    async def health():
        """Health check endpoint."""
        return {
            "status": "ok",
            "model": "qwen3-asr-1.7b",
            "prompt_loaded": bool(server_prompt),
            "prompt_length": len(server_prompt),
        }

    @app.get("/prompt")
    async def get_prompt():
        """查看当前生效的服务器端默认 prompt。"""
        return {"prompt": server_prompt}

    @app.get("/")
    async def root():
        return {
            "service": "Qwen3-ASR Server",
            "version": "1.1.0",
            "endpoints": {
                "transcription": "/v1/audio/transcriptions",
                "models": "/v1/models",
                "health": "/health",
                "prompt": "/prompt (查看当前 prompt)",
            },
        }

    return app


def main():
    global server_prompt

    parser = argparse.ArgumentParser(description="Qwen3-ASR OpenAI-compatible Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8200, help="Bind port (default: 8200)")
    parser.add_argument(
        "--backend",
        choices=["vllm", "transformers"],
        default="transformers",
        help="Inference backend (default: transformers)",
    )
    parser.add_argument(
        "--model",
        default="/home/zhengxiaodong/exps/models/Qwen3-ASR-1.7B",
        help="Model path or HuggingFace repo ID",
    )
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="Path to a text file containing the default system prompt/context",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Inline default system prompt/context (--prompt-file takes priority)",
    )
    args = parser.parse_args()

    # Load server-side default prompt
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            server_prompt = f.read().strip()
        logger.info(f"Loaded prompt from {args.prompt_file} ({len(server_prompt)} chars)")
    elif args.prompt:
        server_prompt = args.prompt.strip()
        logger.info(f"Using inline prompt ({len(server_prompt)} chars)")

    app = create_app(backend=args.backend, model_path=args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
