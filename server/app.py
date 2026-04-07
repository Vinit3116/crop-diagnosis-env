"""
server/app.py — FastAPI REST server for the Crop Diagnosis RL Environment.

Endpoints:
  GET  /        → root health (HF Spaces renders this)
  GET  /health  → simple health check
  POST /reset   → start new episode (handles empty body {})
  POST /step    → execute one action
  GET  /state   → full hidden state for grader/validator

IMPORTANT:
  - /reset MUST handle empty body {} — validator pings it with no body
  - /state returns hidden truth (not visible to agent via /reset or /step)
  - Server runs via: uvicorn server.app:app --host 0.0.0.0 --port 7860
"""

import sys
import os

# Allow imports from project root when running inside Docker
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from models import CropAction
from server.environment import CropDiagnosisEnvironment

app = FastAPI(
    title="Crop Diagnosis RL Environment",
    description="Adaptive Diagnostic Agent — OpenEnv Hackathon 2026",
    version="1.0.0",
)

# Allow all origins (needed for HF Spaces iframe / API access)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single shared environment instance
env = CropDiagnosisEnvironment()


# ── Root — HF Spaces pings this first ────────────────────────────────

@app.get("/")
def root():
    """Root endpoint — HF Spaces renders this on the App tab."""
    return {
        "status":  "ready",
        "env":     "crop-diagnosis-env",
        "version": "1.0.0",
        "tasks":   ["easy_diagnosis", "medium_diagnosis", "hard_diagnosis"],
        "endpoints": {
            "reset": "POST /reset",
            "step":  "POST /step",
            "state": "GET  /state",
        },
    }


# ── Health check ─────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


# ── Reset — MUST handle empty body {} ────────────────────────────────

@app.post("/reset")
def reset(params: dict = {}):
    """
    Start a new episode.
    params (optional):
      task_id: str  — "easy_diagnosis" | "medium_diagnosis" | "hard_diagnosis"
      seed:    int  — for reproducibility
    Handles empty body {} by defaulting task_id to "easy_diagnosis".
    The validation script calls POST /reset with {} to check liveness.
    """
    seed    = params.get("seed", None)
    task_id = params.get("task_id", "easy_diagnosis")

    # Guard against invalid task_id values
    valid_tasks = ["easy_diagnosis", "medium_diagnosis", "hard_diagnosis"]
    if task_id not in valid_tasks:
        task_id = "easy_diagnosis"

    obs = env.reset(seed=seed, task_id=task_id)
    return {"observation": obs.dict()}


# ── Step ──────────────────────────────────────────────────────────────

@app.post("/step")
def step(payload: dict):
    """
    Execute one agent action.
    payload: {"action": {"command": "...", "args": {...}}}
    Returns: {observation, reward, done, info}
    info["grader_score"] is always present when done=True.
    """
    raw_action = payload.get("action", payload)
    try:
        action = CropAction(**raw_action)
    except Exception:
        # Malformed action — treat as invalid
        action = CropAction(command="__invalid__", args={})

    result = env.step(action)
    return {
        "observation": result["observation"].dict(),
        "reward":      result["reward"],
        "done":        result["done"],
        "info":        result.get("info", {}),
    }


# ── State — hidden truth for grader/validator ─────────────────────────

@app.get("/state")
def state():
    """
    Full episode state including hidden truth (true_disease, true_treatment).
    Used by the grader and validator — NOT accessible to the agent.
    """
    return {"state": env.get_state().dict()}
