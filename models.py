"""
models.py — Pydantic type contracts for the Crop Diagnosis RL Environment.

Three models:
  CropAction      — what the agent sends (command + args)
  CropObservation — what the agent sees (never includes hidden state)
  CropState       — full episode state (server-only, exposed via GET /state)
"""

from pydantic import BaseModel
from typing import Dict, List, Any, Optional


class CropAction(BaseModel):
    """Agent action. Two valid commands:
      ask_symptom        — non-terminal, reveals one symptom
      diagnose_and_treat — terminal, ends the episode
    """
    command: str
    args: Dict[str, Any] = {}


class CropObservation(BaseModel):
    """What the agent observes each step.
    NEVER includes true_disease or true_treatment — those are hidden state.
    """
    known_symptoms: Dict[str, str]       # symptom → "yes" / "no" / "unknown"
    step: int
    max_steps: int
    available_actions: List[str]
    message: str = ""


class CropState(BaseModel):
    """Full episode state — exposed only via GET /state.
    true_disease and true_treatment are hidden from the agent's observation.
    """
    episode_id: str = ""
    step_count: int = 0
    max_steps: int = 10
    done: bool = False
    task_id: str = "easy_diagnosis"
    true_disease: Optional[str] = None
    true_treatment: Optional[str] = None
