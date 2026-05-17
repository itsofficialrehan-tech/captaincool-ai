"""
main.py — CaptainCool AI v3.0
FastAPI server with clean environment loading, diagnostics endpoint, and SSE streaming.
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env FIRST — before any google imports
load_dotenv(Path(__file__).parent / ".env")

# Validate key exists
_api_key = os.getenv("GEMINI_API_KEY", "")
if not _api_key:
    print("[FATAL] GEMINI_API_KEY not found in .env — aborting.", file=sys.stderr)
    sys.exit(1)

print(f"[STARTUP] Gemini API key loaded: {_api_key[:12]}…")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Dict, Any

from orchestrator import run_debate
from gemini_manager import get_health_status

# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="CaptainCool AI", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost",
        "http://127.0.0.1",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MatchState(BaseModel):
    match_state: Dict[str, Any]


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "3.0"}


@app.get("/api/diagnostics")
async def diagnostics():
    """Live Gemini health and token stats for the frontend diagnostics panel."""
    return get_health_status()


@app.get("/api/demo-state")
async def demo_state():
    return {
        "match_state": {
            "batting_team":        "Mumbai Indians",
            "bowling_team":        "Chennai Super Kings",
            "innings":             2,
            "runs":                127,
            "wickets":             4,
            "overs_completed":     14.2,
            "target":              185,
            "striker":             "Rohit Sharma",
            "striker_runs":        67,
            "striker_balls":       52,
            "non_striker":         "Tim David",
            "non_striker_runs":    18,
            "current_bowler":      "Ravindra Jadeja",
            "current_bowler_overs": 3,
            "current_bowler_runs": 22,
            "available_bowlers":   ["Jasprit Bumrah", "Ravindra Jadeja", "Deepak Chahar", "Mitchell Santner"],
            "venue":               "Wankhede Stadium, Mumbai",
            "pitch_type":          "batting",
            "dew_factor":          "heavy",
            "time_of_day":         "night",
            "impact_player_available": True,
            "impact_player_name":  "Hardik Pandya",
        }
    }


@app.post("/api/analyze")
async def analyze(payload: MatchState):
    return StreamingResponse(
        run_debate(payload.match_state),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
