# ─────────────────────────────────────────────
#  server.py  –  FastAPI backend for the MAVERICK web UI
#  Run with: python server.py
# ─────────────────────────────────────────────

import sys
import threading
import webbrowser

import numpy as np
import uvicorn
import ollama

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import (
    AGENT_NAME, AGENT_LONG, AGENT_TAGLINE, USER_NAME, WHISPER_MODEL_SIZE,
    OLLAMA_MODEL, MODES, DEFAULT_MODE,
)
import survival
from brain import MaverickBrain
from model_router import ROUTER

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ── Startup checks ────────────────────────────────────────────────────────────

def check_ollama():
    try:
        available = [m.model for m in ollama.list().models]
    except Exception:
        print("\n  X  Ollama is NOT running.")
        print("     Fix: open a terminal and run ->  ollama serve")
        sys.exit(1)

    if not available:
        print(f"\n  X  No models installed.")
        print(f"     Fix: run ->  ollama pull {OLLAMA_MODEL}")
        sys.exit(1)

    print(f"  OK  Ollama running - {len(available)} model(s) available.")


# ── App setup ─────────────────────────────────────────────────────────────────

print(f"\n{'=' * 66}")
print(f"   {AGENT_NAME}  -  {AGENT_LONG}")
print(f"{'=' * 66}\n")

print("Checking Ollama...")
check_ollama()

print("\n" + ROUTER.status() + "\n")

print("Initialising brain + memory...")
brain = MaverickBrain()
_mem_ok, _mem_err = brain.memory.healthy()
print("  OK  Brain ready." if _mem_ok else
      f"  !!  Memory is NOT working — nothing will be remembered:\n      {_mem_err}")

print(f"Loading Whisper '{WHISPER_MODEL_SIZE}' model...")
from faster_whisper import WhisperModel
whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
print("  OK  Whisper ready.")

app = FastAPI(title=AGENT_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Serialisation ─────────────────────────────────────────────────────────────

def stage_json(s) -> dict:
    return {
        "kind":    s.kind,
        "role":    s.role,
        "model":   s.model,
        "text":    s.text,
        "round":   s.round,
        "seconds": round(s.seconds, 1),
        "objections": [
            {"severity": o.severity, "text": o.text,
             "verdict": o.verdict, "response": o.response,
             "target": getattr(o, "target", 0),
             "novelty": getattr(o, "novelty", None)}
            for o in s.objections
        ],
        "data":    getattr(s, "data", {}) or {},
    }


def delib_json(d) -> dict:
    out = {
        "response":   d.answer,
        "mode":       getattr(d, "mode", "assistant"),
        "stance":     getattr(d, "stance", ""),
        "escalated":  d.escalated,
        "reasons":    d.reasons,
        "confidence": d.confidence,
        "robustness": round(d.robustness, 1),
        "residual":   d.residual,
        "metrics":    d.metrics(),
        "stages":     [stage_json(s) for s in d.stages],
        "route":      route_json(),
        "coupling":   getattr(d, "coupling", {}) or {},
    }
    # A survival answer that computed a route carries it, so the web map can
    # draw the same line the prose describes.
    r = getattr(d, "route_result", None)
    if r is not None:
        o, dd = d.route_origin, d.route_dest
        out["geo_route"] = {
            "found": r.found, "note": r.note, "summary": r.summary(),
            "profile": r.profile,
            "distance_m": round(r.distance_m, 1),
            "points": [[round(p[0], 6), round(p[1], 6)] for p in r.points],
            "origin": o.json() if o else None,
            "dest":   dd.json() if dd else None,
        }
    return out


def route_json() -> dict:
    d = ROUTER.evaluate()
    return {
        "tier":         d.tier,
        "proposer":     d.proposer,
        "adversary":    d.adversary,
        "arbiter":      d.arbiter,
        "diverse":      d.diverse,
        "available_gb": round(d.available_gb, 1),
        "total_gb":     round(d.total_gb, 1),
        "installed":    d.installed,
        "notes":        d.notes,
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    # No-store, or the browser keeps serving a stale page after index.html is
    # edited and the change looks like it silently failed.
    return FileResponse("static/index.html",
                        headers={"Cache-Control": "no-store, must-revalidate"})


@app.get("/status")
async def get_status():
    return {
        "status":  "online",
        "name":    AGENT_NAME,
        "long":    AGENT_LONG,
        "tagline": AGENT_TAGLINE,
        "user":    USER_NAME,
        "mode":    brain.mode,
        "route":   route_json(),
    }


@app.get("/models")
async def get_models():
    """Live routing decision — the web UI polls this for its RAM readout."""
    return route_json()


class ModeRequest(BaseModel):
    mode: str


@app.post("/mode")
async def set_mode(req: ModeRequest):
    return {"mode": brain.set_mode(req.mode)}


class ChatRequest(BaseModel):
    message: str


# A debate is minutes of blocking CPU work. These endpoints are declared `def`
# rather than `async def` so FastAPI runs them in a worker thread — otherwise a
# deliberation freezes the event loop and the UI's own /models polling hangs
# behind it. The lock keeps two overlapping requests from interleaving on the
# single brain instance.
_brain_lock = threading.Lock()


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.message.strip():
        return {"response": ""}
    try:
        with _brain_lock:
            delib = brain.deliberate(req.message)
        return delib_json(delib)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/triage")
def triage(req: ChatRequest):
    """What will happen to this message, before committing to the wait."""
    return brain.preview(req.message)


@app.get("/modes")
async def get_modes():
    return {"modes": MODES, "current": brain.mode, "default": DEFAULT_MODE}


@app.get("/position")
async def get_position():
    return survival.POSITION.json()


class PositionRequest(BaseModel):
    lon: float
    lat: float
    label: str = ""
    kind:  str = "here"


@app.post("/position")
def set_position(req: PositionRequest):
    """The web map posts here so chat answers know where the user is."""
    if req.kind == "destination":
        survival.POSITION.set_destination(req.lon, req.lat, req.label, "map")
    else:
        survival.POSITION.set_here(req.lon, req.lat, req.label, "map")
    return survival.POSITION.json()


@app.get("/mapinfo")
def mapinfo():
    """Where the embedded map lives; started on demand so the 2.3 GB tile set
    is only opened for users who actually use survival mode."""
    try:
        import map_server
        port, ok = map_server.start_server()
        return {"port": port, "ok": ok, "url": f"http://127.0.0.1:{port}/"}
    except Exception as e:
        return {"port": None, "ok": False, "error": str(e)}


@app.post("/transcribe")
async def transcribe(request: Request):
    """
    Receives raw IEEE 754 float32 PCM audio at 16 kHz as the binary request body.
    The browser resamples to 16 kHz before sending, so no server-side resampling.
    """
    body = await request.body()
    if not body:
        return {"transcript": ""}

    audio = np.frombuffer(body, dtype=np.float32).copy()
    if len(audio) < 3200:          # < 0.2 s - ignore
        return {"transcript": ""}

    def _run():
        segments, _ = whisper_model.transcribe(
            audio, beam_size=3, language="en", vad_filter=False)
        return " ".join(seg.text.strip() for seg in segments).strip()

    try:
        # Whisper is blocking too — keep it off the event loop.
        return {"transcript": await run_in_threadpool(_run)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"transcript": "", "error": str(e)})


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    url = "http://localhost:8000"
    print(f"\n  OK  All systems ready.")
    print(f"  ->  Opening browser at {url}\n")
    webbrowser.open(url)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
