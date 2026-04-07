"""
server/environment.py — Core RL environment logic.

Contains:
  DISEASE_DB   — 8 diseases with symptom profiles and treatments
  TASK_CONFIG  — maps task_id → disease pool + max_steps
  CropDiagnosisEnvironment — reset(), step(), get_state(), grader
"""

import uuid
import random
from typing import Optional

from models import CropAction, CropObservation, CropState


# ────────────────────────────────────────────────────────────────────
# Disease database — 8 diseases supporting all 3 task difficulties
# ────────────────────────────────────────────────────────────────────

DISEASE_DB = {
    # ── Easy pool (3 diseases — fully distinct symptom profiles)
    "early_blight": {
        "symptoms": {
            "yellow_leaves": True,  "dark_spots":   True,  "wilting":     False,
            "stem_rot":      False, "powdery_coat": False, "stunted":     False,
            "leaf_curl":     False, "root_smell":   False,
        },
        "treatment": "copper_fungicide",
    },
    "powdery_mildew": {
        "symptoms": {
            "yellow_leaves": False, "dark_spots":   False, "wilting":     False,
            "stem_rot":      False, "powdery_coat": True,  "stunted":     False,
            "leaf_curl":     False, "root_smell":   False,
        },
        "treatment": "sulfur_spray",
    },
    "root_rot": {
        "symptoms": {
            "yellow_leaves": True,  "dark_spots":   False, "wilting":     True,
            "stem_rot":      True,  "powdery_coat": False, "stunted":     True,
            "leaf_curl":     False, "root_smell":   True,
        },
        "treatment": "drainage_improvement",
    },
    # ── Medium adds (5 total — overlapping symptoms require smarter questions)
    "leaf_blight": {
        "symptoms": {
            "yellow_leaves": True,  "dark_spots":   True,  "wilting":     True,
            "stem_rot":      False, "powdery_coat": False, "stunted":     False,
            "leaf_curl":     False, "root_smell":   False,
        },
        "treatment": "mancozeb_spray",
    },
    "fusarium_wilt": {
        "symptoms": {
            "yellow_leaves": True,  "dark_spots":   False, "wilting":     True,
            "stem_rot":      True,  "powdery_coat": False, "stunted":     True,
            "leaf_curl":     False, "root_smell":   False,
        },
        "treatment": "soil_fumigation",
    },
    # ── Hard adds (8 total — noisy data, fewer steps)
    "mosaic_virus": {
        "symptoms": {
            "yellow_leaves": True,  "dark_spots":   False, "wilting":     False,
            "stem_rot":      False, "powdery_coat": False, "stunted":     True,
            "leaf_curl":     True,  "root_smell":   False,
        },
        "treatment": "insecticide_aphid",
    },
    "bacterial_wilt": {
        "symptoms": {
            "yellow_leaves": False, "dark_spots":   False, "wilting":     True,
            "stem_rot":      False, "powdery_coat": False, "stunted":     False,
            "leaf_curl":     False, "root_smell":   True,
        },
        "treatment": "copper_bactericide",
    },
    "anthracnose": {
        "symptoms": {
            "yellow_leaves": False, "dark_spots":   True,  "wilting":     False,
            "stem_rot":      False, "powdery_coat": False, "stunted":     False,
            "leaf_curl":     True,  "root_smell":   False,
        },
        "treatment": "carbendazim_spray",
    },
}

# ────────────────────────────────────────────────────────────────────
# Task configuration — task_id controls disease pool AND max_steps
# ────────────────────────────────────────────────────────────────────

TASK_CONFIG = {
    "easy_diagnosis": {
        "pool":      ["early_blight", "powdery_mildew", "root_rot"],
        "max_steps": 10,
    },
    "medium_diagnosis": {
        "pool":      ["early_blight", "powdery_mildew", "root_rot",
                      "leaf_blight", "fusarium_wilt"],
        "max_steps": 8,
    },
    "hard_diagnosis": {
        "pool":      list(DISEASE_DB.keys()),   # all 8
        "max_steps": 6,
    },
}


# ────────────────────────────────────────────────────────────────────
# Environment
# ────────────────────────────────────────────────────────────────────

class CropDiagnosisEnvironment:
    """
    Adaptive Diagnostic RL Environment.

    Models cost-aware decision making under uncertainty:
      - Each question costs a step (penalty)
      - Agent must ask the most discriminating symptom first
      - Reward = accuracy * efficiency
    """

    def __init__(self) -> None:
        self._state: CropState = CropState()
        self._hidden: dict = {}
        self._known_symptoms: dict = {}

    # ── reset ────────────────────────────────────────────────────────

    def reset(
        self,
        seed: Optional[int] = None,
        task_id: str = "easy_diagnosis",
    ) -> CropObservation:
        """
        Start a new episode.
        task_id MUST control which disease pool and max_steps are used.
        """
        if seed is not None:
            random.seed(seed)

        config    = TASK_CONFIG.get(task_id, TASK_CONFIG["easy_diagnosis"])
        disease   = random.choice(config["pool"])
        max_steps = config["max_steps"]

        self._hidden = {
            "true_disease":   disease,
            "true_treatment": DISEASE_DB[disease]["treatment"],
            "symptoms":       DISEASE_DB[disease]["symptoms"].copy(),
        }

        # Hard mode: flip one random symptom to add noise
        if task_id == "hard_diagnosis":
            flip_key = random.choice(list(self._hidden["symptoms"].keys()))
            self._hidden["symptoms"][flip_key] = not self._hidden["symptoms"][flip_key]

        self._known_symptoms = {s: "unknown" for s in self._hidden["symptoms"]}

        self._state = CropState(
            episode_id     = str(uuid.uuid4()),
            step_count     = 0,
            max_steps      = max_steps,
            done           = False,
            task_id        = task_id,
            true_disease   = disease,
            true_treatment = self._hidden["true_treatment"],
        )

        return self._build_observation()

    # ── step ─────────────────────────────────────────────────────────

    def step(self, action: CropAction) -> dict:
        """
        Execute one agent action.
        Returns: {observation, reward, done, info}
        info["grader_score"] is always present when done=True.
        """
        self._state.step_count += 1

        # ── Action validation — never crash on unknown commands
        valid_commands = ["ask_symptom", "diagnose_and_treat"]
        if action.command not in valid_commands:
            return {
                "observation": self._build_observation(),
                "reward":      -1.0,
                "done":        False,
                "info":        {"error": f"unknown_command:{action.command}"},
            }

        # ── ask_symptom (non-terminal)
        if action.command == "ask_symptom":
            symptom = action.args.get("symptom", "")
            error   = None

            if symptom not in self._known_symptoms:
                # Completely unknown symptom name — penalise
                reward = -1.0
                error  = f"unknown_symptom:{symptom}"
            elif self._known_symptoms[symptom] != "unknown":
                # Already revealed — penalise redundant question
                reward = -1.0
                error  = f"redundant_symptom:{symptom}"
            else:
                # New useful symptom — reveal it
                val = self._hidden["symptoms"].get(symptom, False)
                self._known_symptoms[symptom] = "yes" if val else "no"
                reward = 1.0

            reward -= 0.2   # per-step cost (encourages efficiency)
            done    = False
            info    = {"error": error} if error else {}

        # ── diagnose_and_treat (terminal)
        else:
            pred_disease   = action.args.get("disease", "")
            pred_treatment = action.args.get("treatment", "")
            diag_ok        = pred_disease   == self._hidden["true_disease"]
            treat_ok       = pred_treatment == self._hidden["true_treatment"]

            if diag_ok and treat_ok:
                reward = 10.0
            elif diag_ok:
                reward = 5.0
            else:
                reward = -5.0

            done             = True
            self._state.done = True

            grader_score = self._grade({
                "diagnosis_correct": diag_ok,
                "treatment_correct": treat_ok,
                "steps_used":        self._state.step_count,
            })

            info = {
                "grader_score":      grader_score,
                "diagnosis_correct": diag_ok,
                "treatment_correct": treat_ok,
                "true_disease":      self._hidden["true_disease"],
                "true_treatment":    self._hidden["true_treatment"],
            }

        # ── Max steps exceeded without a terminal action
        if self._state.step_count >= self._state.max_steps and not done:
            reward          -= 5.0
            done             = True
            self._state.done = True
            info             = {
                "grader_score": 0.0,
                "forced_end":   True,
                "error":        "max_steps_exceeded",
            }

        return {
            "observation": self._build_observation(),
            "reward":      round(reward, 4),
            "done":        done,
            "info":        info,
        }

    # ── state ────────────────────────────────────────────────────────

    def get_state(self) -> CropState:
        """Return full episode state (hidden truth included).
        Exposed via GET /state for grader/validator — NOT in observation.
        """
        return self._state

    # ── internal helpers ─────────────────────────────────────────────

    def _build_observation(self) -> CropObservation:
        """Build the observation the agent sees.
        CRITICAL: true_disease and true_treatment NEVER appear here.
        """
        return CropObservation(
            known_symptoms    = self._known_symptoms.copy(),
            step              = self._state.step_count,
            max_steps         = self._state.max_steps,
            available_actions = ["ask_symptom", "diagnose_and_treat"],
            message           = "A farmer reports a sick crop. Investigate and diagnose.",
        )

    def _grade(self, result: dict) -> float:
        """
        Grader score — MUST return float in [0.0, 1.0].
        Never use raw reward values here — validator rejects values outside [0,1].

        Scoring:
          50%  correct diagnosis
          30%  correct treatment
          20%  efficiency bonus (fewer steps = higher score)
        """
        score = 0.0
        if result.get("diagnosis_correct"):
            score += 0.50
        if result.get("treatment_correct"):
            score += 0.30

        steps_used = result.get("steps_used", self._state.max_steps)
        efficiency = 1.0 - (steps_used / self._state.max_steps)
        score     += 0.20 * max(0.0, efficiency)

        return round(min(max(score, 0.0), 1.0), 4)
