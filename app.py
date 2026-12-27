import asyncio
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.rag_engine import ask_question, load_rag_chain
from main import run_pipeline

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "downloads" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CuePoint Video Assistant API", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory job store: job_id -> {status, stage, error, result, rag_chain}
JOBS: Dict[str, Dict[str, Any]] = {}
LATEST_JOB_ID: Optional[str] = None


class ChatRequest(BaseModel):
    question: str
    job_id: Optional[str] = None


def _run_pipeline_sync(job_id: str, source: str, language: str) -> None:
    global LATEST_JOB_ID
    try:
        JOBS[job_id]["stage"] = "Processing audio, transcribing & building RAG index..."
        result = run_pipeline(source, language=language)
        rag_chain = result.pop("rag_chain", None)
        JOBS[job_id]["rag_chain"] = rag_chain
        JOBS[job_id]["result"] = {
            "title": result.get("title", ""),
            "summary": result.get("summary", ""),
            "action_items": result.get("action_items", ""),
            "decisions": result.get("decisions", ""),
            "questions": result.get("questions", ""),
        }
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["stage"] = "Ready"
        LATEST_JOB_ID = job_id
    except Exception as exc:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(exc)
        JOBS[job_id]["stage"] = "Failed"


@app.get("/")
async def serve_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI file not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/process")
async def process_video(
    url: Optional[str] = Form(default=None),
    language: str = Form(default="english"),
    file: Optional[UploadFile] = File(default=None),
):
    source: Optional[str] = None

    if file is not None and file.filename:
        safe_name = f"{uuid.uuid4().hex[:8]}_{Path(file.filename).name}"
        dest_path = UPLOAD_DIR / safe_name
        with dest_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        source = str(dest_path)
    elif url and url.strip():
        source = url.strip()
    else:
        raise HTTPException(
            status_code=400,
            detail="Please provide a YouTube URL, local file path, or upload a video/audio file.",
        )

    lang = (language or "english").strip().lower()
    if lang not in {"english", "hinglish"}:
        lang = "english"

    job_id = uuid.uuid4().hex
    JOBS[job_id] = {
        "status": "processing",
        "stage": "Starting pipeline...",
        "error": None,
        "result": None,
        "rag_chain": None,
    }

    asyncio.create_task(asyncio.to_thread(_run_pipeline_sync, job_id, source, lang))
    return JSONResponse({"job_id": job_id, "status": "processing"})


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "job_id": job_id,
        "status": job["status"],
        "stage": job["stage"],
        "error": job["error"],
        "result": job["result"],
    }


@app.post("/api/chat")
async def chat_with_video(payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    rag_chain = None
    if payload.job_id and payload.job_id in JOBS:
        rag_chain = JOBS[payload.job_id].get("rag_chain")
    elif LATEST_JOB_ID and LATEST_JOB_ID in JOBS:
        rag_chain = JOBS[LATEST_JOB_ID].get("rag_chain")

    if rag_chain is None:
        # Fallback to persisted vector store if available
        try:
            rag_chain = await asyncio.to_thread(load_rag_chain)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"No active video index found. Please process a video first. ({exc})",
            )

    try:
        answer = await asyncio.to_thread(ask_question, rag_chain, question)
        return {"answer": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {exc}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
