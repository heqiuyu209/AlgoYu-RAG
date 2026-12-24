"""Internal HTTP transport. Never loads provider keys or the personal .env.

One worker owns the local Qdrant directory. HOJ owns the durable job queue;
HTTP ingestion is synchronous to that worker, asynchronous to the browser.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from learning_os.hoj.auth import RequestAuth, check_deadline
from learning_os.hoj.contracts import DocumentStatus, Ingest, Retrieve, ServiceError, VersionRef, VideoAsset, VideoSlice
from learning_os.hoj.video_extract import VideoExtractor
from learning_os.hoj.index import KnowledgeIndex
from learning_os.hoj.pdf_extract import extract_pdf
from learning_os.hoj.progress import subscriber
from learning_os.hoj.pdf_text import MAX_PDF_BYTES, MAX_PDF_INGEST_BYTES

logger = logging.getLogger(__name__)
MAX_BODY = 1048576
DOC_STATUS_PATH = re.compile(r"^/internal/v1/documents/[a-f0-9]{32}/status$")


def service_key() -> str:
    value = os.environ.get("HOJ_RAG_SHARED_KEY", "")
    file = os.environ.get("HOJ_RAG_SHARED_KEY_FILE", "")
    if value and file:
        raise ValueError("Configure one service identity source, not both")
    if file:
        try:
            path = Path(file)
            if path.stat().st_size > 128:
                raise ValueError()
            return path.read_text(encoding="ascii").strip()
        except Exception:
            raise ValueError("Internal service identity file unavailable") from None
    return value


def create_app(index: KnowledgeIndex, auth: RequestAuth, video: VideoExtractor | None = None) -> FastAPI:
    video = video or VideoExtractor.from_env()
    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            try:
                video.close()
            finally:
                try:
                    index.client.close()
                finally:
                    close = getattr(index.embedder, 'close', None)
                    if callable(close):
                        close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    # At most one HTTP ingestion can occupy a worker slot. Reserve the other
    # for retrieval/deletion while bounded document batches yield the model.
    capacity = threading.BoundedSemaphore(2)
    ingest_capacity = threading.BoundedSemaphore(1)
    pdf_capacity = threading.BoundedSemaphore(1)
    video_capacity = threading.BoundedSemaphore(1)
    progress_lock = threading.Lock()
    live_ingest = {}

    def ingest_input(ref):
        return ref.documentId, ref.version, ref.contentHash

    def track_ingestion(body, deadline):
        key = ingest_input(body)

        def update(progress):
            with progress_lock:
                live_ingest[key] = progress
        update({"stage": "STARTING", "done": 0, "total": 0})
        token = subscriber.set(update)
        try:
            return index.ingest(body, deadline)
        finally:
            subscriber.reset(token)
            with progress_lock:
                live_ingest.pop(key, None)

    @app.exception_handler(ServiceError)
    async def service_error(_request, error):
        return JSONResponse({"code": error.code}, status_code=error.status)

    @app.middleware("http")
    async def authenticated_body(request: Request, call_next):
        allowed_path = request.url.path in {
            "/internal/v1/ingest", "/internal/v1/ingest-progress", "/internal/v1/retrieve",
            "/internal/v1/delete", "/internal/v1/extract-pdf", "/internal/v1/extract-pdf-ocr",
            "/internal/v1/probe-video", "/internal/v1/transcribe-video",
        } or bool(DOC_STATUS_PATH.fullmatch(request.url.path))
        if request.method != "POST" or not allowed_path:
            return JSONResponse({"code": "NOT_FOUND"}, status_code=404)
        pdf_request = request.url.path in {"/internal/v1/extract-pdf", "/internal/v1/extract-pdf-ocr"}
        expected_type = "application/pdf" if pdf_request else "application/json"
        if request.url.query or request.headers.get("content-type", "").split(";")[0].strip() != expected_type:
            return JSONResponse({"code": "INVALID_REQUEST"}, status_code=400)
        raw = bytearray()
        limit = MAX_PDF_BYTES if pdf_request else MAX_PDF_INGEST_BYTES if request.url.path == "/internal/v1/ingest" else MAX_BODY
        async for chunk in request.stream():
            if len(raw) + len(chunk) > limit:
                return JSONResponse({"code": "BODY_TOO_LARGE"}, status_code=413)
            raw.extend(chunk)
        try:
            request.state.body = bytes(raw)
            del raw
            request.state.deadline = auth.verify(request.url.path, request.headers, request.state.body)
        except ServiceError as error:
            return JSONResponse({"code": error.code}, status_code=error.status)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    def run(request, contract, action):
        try:
            body = contract.model_validate_json(request.state.body)
        except ValidationError:
            # Pydantic's detailed error includes input excerpts. Never reflect it.
            raise ServiceError(400, "INVALID_CONTRACT") from None
        if isinstance(body, Retrieve) and (
                (body.allowedVersions is not None and not body.allowedVersions)
                or (body.documentIds is not None and not body.documentIds)):
            check_deadline(request.state.deadline)
            return {"items": []}
        ingest_slot = isinstance(body, Ingest)
        if ingest_slot and not ingest_capacity.acquire(blocking=False):
            raise ServiceError(429, "SERVICE_BUSY")
        try:
            if not capacity.acquire(blocking=False):
                raise ServiceError(429, "SERVICE_BUSY")
            try:
                check_deadline(request.state.deadline)
                return action(body, request.state.deadline)
            except ServiceError:
                raise
            except Exception as error:
                # Upstream exceptions can contain paths, snippets or HTTP bodies.
                logger.warning("HOJ RAG operation failed (%s)", type(error).__name__)
                raise ServiceError(503, "INDEX_UNAVAILABLE") from None
            finally:
                capacity.release()
        finally:
            if ingest_slot:
                ingest_capacity.release()

    @app.post("/internal/v1/ingest")
    def ingest(request: Request):
        return run(request, Ingest, track_ingestion)

    @app.post("/internal/v1/ingest-progress")
    def ingest_progress(request: Request):
        try:
            ref = VersionRef.model_validate_json(request.state.body)
        except ValidationError:
            raise ServiceError(400, "INVALID_CONTRACT") from None
        check_deadline(request.state.deadline)
        with progress_lock:
            return live_ingest.get(ingest_input(ref), {"stage": "WAITING", "done": 0, "total": 0})

    @app.post("/internal/v1/retrieve")
    def retrieve(request: Request):
        return run(request, Retrieve, index.retrieve)

    @app.post("/internal/v1/delete")
    def delete(request: Request):
        return run(request, VersionRef, index.delete)

    @app.post("/internal/v1/documents/{doc_id}/status")
    def document_status(doc_id: str, request: Request):
        return run(request, DocumentStatus, lambda body, deadline: index.update_document_status(doc_id, body, deadline))

    @app.post("/internal/v1/extract-pdf")
    @app.post("/internal/v1/extract-pdf-ocr")
    def pdf(request: Request):
        if not pdf_capacity.acquire(blocking=False):
            raise ServiceError(429, "SERVICE_BUSY")
        try:
            if request.url.path.endswith("-ocr"):
                return extract_pdf(request.state.body, request.state.deadline, ocr=True)
            return extract_pdf(request.state.body, request.state.deadline)
        finally:
            pdf_capacity.release()

    @app.post("/internal/v1/probe-video")
    @app.post("/internal/v1/transcribe-video")
    def media(request: Request):
        contract = VideoSlice if request.url.path.endswith("/transcribe-video") else VideoAsset
        try:
            body = contract.model_validate_json(request.state.body)
        except ValidationError:
            raise ServiceError(400,"INVALID_CONTRACT") from None
        if not video_capacity.acquire(blocking=False):
            raise ServiceError(429,"SERVICE_BUSY")
        try:
            return video.extract(body,request.state.deadline)
        except ServiceError:
            raise
        except Exception as error:
            logger.warning("HOJ video operation failed (%s)",type(error).__name__)
            raise ServiceError(503,"VIDEO_ASR_UNAVAILABLE") from None
        finally:
            video_capacity.release()

    return app


def from_env() -> FastAPI:
    """Uvicorn factory: no remote model names, URLs, or auto-download fallback."""
    retrieval_mode = os.environ.get("HOJ_RAG_RETRIEVAL_MODE", "dense")
    if retrieval_mode not in {"dense", "hybrid"}:
        raise ValueError("HOJ_RAG_RETRIEVAL_MODE must be dense or hybrid")
    embed_engine = os.environ.get("HOJ_RAG_EMBED_ENGINE", "pytorch")
    embed_graph = os.environ.get("HOJ_RAG_EMBED_GRAPH_PATH", "")
    if embed_engine not in {"pytorch", "onnx"}:
        raise ValueError("HOJ_RAG_EMBED_ENGINE must be pytorch or onnx")
    if embed_engine == "onnx" and (not embed_graph or os.environ.get("HOJ_RAG_DEVICE", "cpu") != "cpu"):
        raise ValueError("ONNX embedding requires a local graph and cpu device")
    if embed_graph and embed_engine != "onnx":
        raise ValueError("HOJ_RAG_EMBED_GRAPH_PATH requires the onnx embedding engine")
    rerank_path = os.environ.get("HOJ_RAG_RERANK_MODEL_PATH", "")
    rerank_engine = os.environ.get("HOJ_RAG_RERANK_ENGINE", "pytorch")
    graph_path = os.environ.get("HOJ_RAG_RERANK_GRAPH_PATH", "")
    context_projection = os.environ.get("HOJ_RAG_CONTEXT_PROJECTION", "0")
    min_score_raw = os.environ.get("HOJ_RAG_MIN_SCORE", "").strip()
    min_score = None
    if min_score_raw:
        try:
            min_score = float(min_score_raw)
        except ValueError:
            raise ValueError("HOJ_RAG_MIN_SCORE must be a finite number between -1.0 and 1.0") from None
        if not math.isfinite(min_score) or not -1.0 <= min_score <= 1.0:
            raise ValueError("HOJ_RAG_MIN_SCORE must be a finite number between -1.0 and 1.0")
    if rerank_engine not in {"pytorch", "onnx"}:
        raise ValueError("HOJ_RAG_RERANK_ENGINE must be pytorch or onnx")
    if context_projection not in {"0", "1"}:
        raise ValueError("HOJ_RAG_CONTEXT_PROJECTION must be 0 or 1")
    if rerank_engine == "onnx" and (not rerank_path or not graph_path):
        raise ValueError("ONNX requires local HOJ_RAG_RERANK_MODEL_PATH and HOJ_RAG_RERANK_GRAPH_PATH")
    if graph_path and rerank_engine != "onnx":
        raise ValueError("HOJ_RAG_RERANK_GRAPH_PATH requires the onnx engine")
    if context_projection == "1" and (retrieval_mode != "dense" or rerank_engine != "onnx"):
        raise ValueError("Context projection requires dense retrieval and the pinned ONNX reranker")
    if rerank_path and retrieval_mode != "dense":
        raise ValueError("Passage reranking requires dense retrieval")
    from qdrant_client import QdrantClient
    from learning_os.infrastructure.embedders.bge_m3_embedder import BGEM3Embedder

    directory = Path(os.environ.get("HOJ_RAG_DATA", "data/hoj")).resolve()
    auth = RequestAuth(service_key(), directory / "state.sqlite3")
    model = Path(os.environ.get("HOJ_RAG_MODEL_PATH", "")).resolve()
    if not os.environ.get("HOJ_RAG_MODEL_PATH") or not model.is_dir():
        raise ValueError("HOJ_RAG_MODEL_PATH must point to an installed local BGE-M3 model directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    reranker = None
    if rerank_path:
        if rerank_engine == "onnx":
            from learning_os.hoj.onnx_reranker import OnnxPassageReranker
            reranker = OnnxPassageReranker(Path(rerank_path).resolve(), Path(graph_path).absolute())
        else:
            from learning_os.hoj.reranker import PassageReranker
            reranker = PassageReranker(Path(rerank_path).resolve())
    if embed_engine == "onnx":
        from learning_os.hoj.onnx_embedder import OnnxBGEM3Embedder
        embedder = OnnxBGEM3Embedder(model, Path(embed_graph).absolute())
    else:
        embedder = BGEM3Embedder(model_name=str(model), device=os.environ.get("HOJ_RAG_DEVICE", "cpu"), batch_size=8)
    client = None
    try:
        # A cold model load must finish before the service accepts timed requests.
        embedder.embed_query("算法学习")
        if reranker is not None:
            from learning_os.hoj.auth import now_ms
            from learning_os.hoj.runtime import inference_owner
            reranker.score("What is a prefix sum?", ["A prefix sum accumulates an array."],
                           now_ms() + 120000, inference_owner(embedder))
        client = QdrantClient(path=str(directory / "qdrant"))
        if context_projection == "1":
            from learning_os.hoj.dual_index import ContextIndex, CONTEXT_PROJECTION_REVISION
            from learning_os.hoj.paired_index import PairedKnowledgeIndex
            revision = CONTEXT_PROJECTION_REVISION
            context = ContextIndex(client, embedder, directory / f"context-r{revision}.sqlite3",
                collection=f"hoj_knowledge_context_r{revision}")
            index = PairedKnowledgeIndex(client, embedder, directory / "state.sqlite3",
                context=context, retrieval_mode=retrieval_mode, reranker=reranker, min_score=min_score)
        else:
            index = KnowledgeIndex(client, embedder, directory / "state.sqlite3",
                retrieval_mode=retrieval_mode, reranker=reranker, min_score=min_score)
        return create_app(index, auth)
    except BaseException:
        try:
            if client is not None:
                client.close()
        finally:
            close = getattr(embedder, 'close', None)
            if callable(close):
                close()
        raise
