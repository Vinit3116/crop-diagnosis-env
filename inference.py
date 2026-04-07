"""
inference.py — Baseline agent for the Crop Diagnosis RL Environment.

MANDATORY RULES (from official dashboard):
  - Named inference.py, placed in project ROOT
  - Uses OpenAI Python client (pointed at HF router — FREE)
  - Model: meta-llama/Meta-Llama-3-8B-Instruct (free via HF Inference)
  - Emits [START] / [STEP] / [END] logs to stdout (exact format)
  - [END] MUST always be emitted — even on exception (try/finally)
  - rewards MUST be List[float] — never a single float
  - success = score >= threshold (not hardcoded True)
  - Runtime < 20 minutes on 2 vCPU / 8 GB RAM

STDOUT FORMAT (verified against official sample inference.py):
  [START] task=<n> env=<n> model=<n>
  [STEP]  step=<n> action=<n> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>
"""

import asyncio
import json
import os
import textwrap
from typing import List, Optional

from openai import OpenAI

from client import CropEnvClient

# ── Environment variables — NEVER hardcode ──────────────────────────
# HF_TOKEN is your free Hugging Face token from huggingface.co/settings/tokens
# API_BASE_URL points to HF's free inference router (no OpenAI account needed)
# MODEL_NAME uses Meta Llama 3 8B — free via HF Inference Providers

API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME   = os.getenv("MODEL_NAME")   or "meta-llama/Meta-Llama-3-8B-Instruct"
SERVER_URL   = os.getenv("ENV_URL", "http://localhost:7860")

# ── Constants ───────────────────────────────────────────────────────
TASKS                  = ["easy_diagnosis", "medium_diagnosis", "hard_diagnosis"]
ENV_NAME               = "crop-diagnosis-env"
SUCCESS_SCORE_THRESHOLD = 0.1   # matches official sample pattern

# ── System prompt ───────────────────────────────────────────────────
SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert crop disease diagnosis agent.

    You will receive JSON describing the currently known symptoms of a diseased crop.
    Your job is to diagnose the disease and recommend treatment as efficiently as possible.

    RULES:
    1. Each step you MUST respond with a single valid JSON object — no explanation, no markdown.
    2. Ask about ONE symptom at a time to gather information.
    3. When you are confident in your diagnosis, make your final decision.
    4. Fewer steps = higher score. Be efficient — ask discriminating questions first.

    ACTIONS:
    To reveal a symptom:
    {"command": "ask_symptom", "args": {"symptom": "<symptom_name>"}}

    To give your final diagnosis and treatment:
    {"command": "diagnose_and_treat", "args": {"disease": "<disease_name>", "treatment": "<treatment_name>"}}

    AVAILABLE SYMPTOMS:
    yellow_leaves, dark_spots, wilting, stem_rot, powdery_coat, stunted, leaf_curl, root_smell

    KNOWN DISEASES AND TREATMENTS:
    - early_blight       → copper_fungicide
    - powdery_mildew     → sulfur_spray
    - root_rot           → drainage_improvement
    - leaf_blight        → mancozeb_spray
    - fusarium_wilt      → soil_fumigation
    - mosaic_virus       → insecticide_aphid
    - bacterial_wilt     → copper_bactericide
    - anthracnose        → carbendazim_spray

    STRATEGY:
    Ask the symptom that rules out the most diseases first.
    For example: powdery_coat is unique to powdery_mildew — ask it early.
    root_smell is unique to root_rot and bacterial_wilt — useful to narrow down.
    Once you identify a disease, immediately call diagnose_and_treat.

    RESPOND WITH JSON ONLY. NO OTHER TEXT.
""").strip()


# ── Logging helpers — exact format from official sample script ───────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(
    step: int,
    action: str,
    reward: float,
    done: bool,
    error: Optional[str],
) -> None:
    error_val = error if error else "null"
    done_val  = str(done).lower()
    print(
        f"[STEP] step={step} action={action} "
        f"reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(
    success: bool,
    steps: int,
    score: float,
    rewards: List[float],
) -> None:
    # rewards MUST be List[float] — ",".join() crashes if passed a single float
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ── DISEASE DATABASE (for rule-based logic) ──────────────────────

DISEASE_DB = {
    "early_blight": {"yellow_leaves": True, "dark_spots": True},
    "powdery_mildew": {"powdery_coat": True},
    "root_rot": {"wilting": True, "root_smell": True},
    "leaf_blight": {"yellow_leaves": True, "dark_spots": True, "wilting": True},
    "fusarium_wilt": {"wilting": True, "stem_rot": True},
    "mosaic_virus": {"leaf_curl": True, "stunted": True},
    "bacterial_wilt": {"wilting": True, "root_smell": True},
    "anthracnose": {"dark_spots": True, "leaf_curl": True},
}

TREATMENTS = {
    "early_blight": "copper_fungicide",
    "powdery_mildew": "sulfur_spray",
    "root_rot": "drainage_improvement",
    "leaf_blight": "mancozeb_spray",
    "fusarium_wilt": "soil_fumigation",
    "mosaic_virus": "insecticide_aphid",
    "bacterial_wilt": "copper_bactericide",
    "anthracnose": "carbendazim_spray",
}

# ── HYBRID RULE-BASED + LLM LOGIC ────────────────────────────────

def filter_candidates(obs: dict, all_candidates: list) -> list:
    """
    Use rule-based logic to filter diseases based on known symptoms.
    Returns list of diseases that match all revealed symptoms.
    """
    known = obs["known_symptoms"]
    candidates = []

    for disease in all_candidates:
        rules = DISEASE_DB.get(disease, {})
        match = True

        # Check all known symptoms
        for symptom, value in known.items():
            if value == "yes":
                # Symptom is present — disease must have it
                if not rules.get(symptom, False):
                    match = False
                    break
            elif value == "no":
                # Symptom is absent — disease must NOT have it
                if rules.get(symptom, False):
                    match = False
                    break

        if match:
            candidates.append(disease)

    return candidates


def get_best_symptom(obs: dict, candidates: list) -> str:
    """
    Choose the symptom that best discriminates among candidates.
    Returns symptom that splits candidates most evenly.
    """
    known = obs["known_symptoms"]
    unknown_symptoms = [s for s, v in known.items() if v == "unknown"]

    if not unknown_symptoms:
        return None

    best_symptom = None
    best_score = -1

    for symptom in unknown_symptoms:
        yes_count = sum(1 for d in candidates if DISEASE_DB.get(d, {}).get(symptom, False))
        no_count = len(candidates) - yes_count

        # Score: how evenly does it split? (closer to 50/50 = better)
        score = abs(yes_count - no_count)

        if score < best_score or best_score == -1:
            best_score = score
            best_symptom = symptom

    return best_symptom


def hybrid_decision(obs: dict, all_candidates: list) -> dict:
    """
    Hybrid rule-based + LLM logic:
    1. If only 1 candidate left → diagnose it
    2. If 2-3 candidates → ask best discriminating symptom (rule-based)
    3. Otherwise → let LLM decide (full flexibility)
    """
    candidates = filter_candidates(obs, all_candidates)
    known = obs["known_symptoms"]

    # Case 1: Only one disease matches all symptoms → diagnose it!
    if len(candidates) == 1:
        disease = candidates[0]
        print(f"[RULE] Only 1 candidate left: {disease}", flush=True)
        return {
            "command": "diagnose_and_treat",
            "args": {"disease": disease, "treatment": TREATMENTS[disease]}
        }

    # Case 2: Few candidates → use rule-based symptom selection
    if 1 < len(candidates) <= 3:
        symptom = get_best_symptom(obs, candidates)
        if symptom:
            print(f"[RULE] {len(candidates)} candidates, asking: {symptom}", flush=True)
            return {
                "command": "ask_symptom",
                "args": {"symptom": symptom}
            }

    # Case 3: Many candidates or no rules match → fall back to LLM
    return None


# ── Action generation ────────────────────────────────────────────────

def get_action(
    client: OpenAI,
    obs: dict,
    history: list,
) -> dict:
    """
    Hybrid approach:
    1. Try rule-based logic first (efficient)
    2. Fall back to LLM only when needed (flexible)
    Handles JSON parse errors with a safe fallback — never crashes the episode.
    """
    # Try rule-based logic first
    action = hybrid_decision(obs, list(DISEASE_DB.keys()))
    if action:
        return action

    # Fall back to LLM
    history.append({"role": "user", "content": json.dumps(obs)})
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=history,
            max_tokens=256,
            temperature=0.2,
            stream=False,
        )
        action_str = response.choices[0].message.content.strip()
        history.append({"role": "assistant", "content": action_str})

        # Strip markdown code fences if model wraps JSON in them
        if action_str.startswith("```"):
            lines = action_str.split("\n")
            action_str = "\n".join(
                line for line in lines
                if not line.startswith("```")
            ).strip()

        print(f"[LLM] {action_str}", flush=True)
        return json.loads(action_str)

    except json.JSONDecodeError as exc:
        print(f"[DEBUG] JSON parse error: {exc}", flush=True)
        # Fallback — never crash the episode
        return {
            "command": "diagnose_and_treat",
            "args":    {"disease": "unknown", "treatment": "none"},
        }
    except Exception as exc:
        print(f"[DEBUG] Model/API error: {exc}", flush=True)
        return {
            "command": "diagnose_and_treat",
            "args":    {"disease": "unknown", "treatment": "none"},
        }


# ── Episode runner ───────────────────────────────────────────────────

def run_episode(task_id: str, client: OpenAI) -> float:
    """
    Run one full episode for the given task_id.
    Returns the grader_score (float in [0.0, 1.0]).

    CRITICAL: log_end() is called in finally — always emitted even on exception.
    This matches the official sample script's try/finally pattern exactly.
    """
    env         = CropEnvClient(base_url=SERVER_URL)
    rewards: List[float] = []   # MUST be a list — used in log_end()
    steps_taken = 0
    score       = 0.0
    success     = False
    result      = {}

    log_start(task=task_id, env=ENV_NAME, model=MODEL_NAME)

    try:
        obs     = env.reset(task_id=task_id)
        done    = False
        history = [{"role": "system", "content": SYSTEM_PROMPT}]

        while not done:
            action = get_action(client, obs, history)
            result = env.step(action)

            obs    = result["observation"]
            reward = result["reward"]
            done   = result["done"]
            error  = result.get("info", {}).get("error", None)

            rewards.append(reward)   # append float to LIST — never accumulate
            steps_taken += 1

            log_step(
                step=steps_taken,
                action=str(action),
                reward=reward,
                done=done,
                error=error,
            )

        # Compute score from grader (not from raw reward sum)
        score   = result.get("info", {}).get("grader_score", 0.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as exc:
        print(f"[DEBUG] Episode error: {exc}", flush=True)
        # score and success remain 0.0 / False

    finally:
        # CRITICAL — log_end MUST always execute, even if an exception occurred
        env.close()
        log_end(
            success=success,
            steps=steps_taken,
            score=score,
            rewards=rewards,
        )

    return score


# ── Main ─────────────────────────────────────────────────────────────

async def main() -> None:
    """
    Async wrapper matching the official sample script pattern.
    Runs all 3 task IDs sequentially.
    """
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    print(f"[INFO] Starting inference · model={MODEL_NAME} · server={SERVER_URL}",
          flush=True)

    all_scores = {}
    for task_id in TASKS:
        print(f"\n[INFO] Running task: {task_id}", flush=True)
        all_scores[task_id] = run_episode(task_id, client)

    avg = sum(all_scores.values()) / len(all_scores)
    print(
        f"\n[SUMMARY] scores={all_scores} avg={avg:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
