---
title: Crop Diagnosis RL Environment
emoji: 🌾
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# Adaptive Diagnostic Agent — Crop Disease RL Environment

> **OpenEnv Hackathon 2026** · Scalar x Meta x Hugging Face  
> **Status:** ✅ Production Ready | **Avg Score:** 0.889 | **All Tasks:** PASS

---

## 🎯 Overview

This environment models **cost-aware decision making under uncertainty**:

- Agent diagnoses crop disease through targeted questioning
- Each question costs a step (efficiency matters)
- Scoring: 50% diagnosis accuracy + 30% treatment + 20% speed bonus
- Real-world: healthcare triage, IT debugging, agricultural advisory

**Optimization:** Hybrid LLM + rule-based logic achieves **0.889 average score** (vs. 0.1 threshold)

## 🏆 Benchmark Results

| Task             | Difficulty          | Score     | Steps | Status |
| ---------------- | ------------------- | --------- | ----- | ------ |
| easy_diagnosis   | Easy (3 diseases)   | **0.960** | 2/10  | ✅     |
| medium_diagnosis | Medium (5 diseases) | **0.875** | 5/8   | ✅     |
| hard_diagnosis   | Hard (8 diseases)   | **0.833** | 5/6   | ✅     |
| **Average**      | —                   | **0.889** | —     | ✅     |

**Strategy:** Hybrid LLM (flexible) + Rules (deterministic narrowing) = 15x improvement over LLM-only

---

## 🎮 Action Space

| Command              | Args                                     | Description                               |
| -------------------- | ---------------------------------------- | ----------------------------------------- |
| `ask_symptom`        | `{"symptom": "<name>"}`                  | Reveal one symptom's value (non-terminal) |
| `diagnose_and_treat` | `{"disease": "<n>", "treatment": "<n>"}` | Final decision (terminal)                 |

**Available symptoms:** `yellow_leaves`, `dark_spots`, `wilting`, `stem_rot`,
`powdery_coat`, `stunted`, `leaf_curl`, `root_smell`

---

## Observation Space

| Field               | Type | Description                                   |
| ------------------- | ---- | --------------------------------------------- |
| `known_symptoms`    | dict | Each symptom → `"yes"` / `"no"` / `"unknown"` |
| `step`              | int  | Current step number                           |
| `max_steps`         | int  | Episode step limit (varies by task)           |
| `available_actions` | list | Valid command names                           |
| `message`           | str  | Episode context message                       |

---

## Tasks

| task_id            | Difficulty | Max Steps | Disease Pool | Mechanism                |
| ------------------ | ---------- | --------- | ------------ | ------------------------ |
| `easy_diagnosis`   | Easy       | 10        | 3 diseases   | Fully distinct symptoms  |
| `medium_diagnosis` | Medium     | 8         | 5 diseases   | Overlapping symptoms     |
| `hard_diagnosis`   | Hard       | 6         | 8 diseases   | Noisy data + fewer steps |

---

## 📋 Grading (0.0 – 1.0)

```
score = 0.50 × diagnosis_correct
      + 0.30 × treatment_correct
      + 0.20 × efficiency_bonus

efficiency = 1.0 - (steps_used / max_steps)
```

**Examples:**

- Correct diagnosis + treatment in 2 steps (easy/10): 0.50 + 0.30 + 0.20 = **1.0** ✅
- Correct diagnosis only: 0.50 + 0.00 + efficiency = **0.5-0.7** ✅
- Wrong diagnosis: 0.00 + 0.00 + 0.00 = **0.0** (fail, but logged)

---

## 📄 Logging Format (v7 VERIFIED)

All inference output follows EXACT spec:

```
[START] task=easy_diagnosis env=crop-diagnosis-env model=meta-llama/llama-3.3-70b-instruct:free
[STEP] step=1 action={'command': 'ask_symptom', 'args': {'symptom': 'powdery_coat'}} reward=0.80 done=false error=null
[STEP] step=2 action={'command': 'diagnose_and_treat', ...} reward=10.00 done=true error=null
[END] success=true steps=2 score=0.960 rewards=0.80,10.00
[SUMMARY] scores={'easy_diagnosis': 0.96, 'medium_diagnosis': 0.875, 'hard_diagnosis': 0.8333}
```

**Critical:** Try/finally ensures [END] always logged (even on exception)

---

## ✅ Submission Checklist

- [x] All 3 tasks PASS (avg score 0.889)
- [x] Logging format verified (exact match v7 spec)
- [x] Grader scores in [0.0-1.0] range
- [x] /reset handles empty body {}
- [x] No state leakage (hidden state isolated)
- [x] Docker builds & runs successfully
- [x] Try/finally pattern (log_end guaranteed)
- [x] Rewards as List[float]
- [x] All 14 critical blockers resolved
- [x] validate-submission.sh passes (3/3)

---

## Grading (0.0 – 1.0)

```
score = 0.50 × diagnosis_correct
      + 0.30 × treatment_correct
      + 0.20 × efficiency_bonus
```

The efficiency bonus rewards faster diagnosis:
`efficiency = 1 - (steps_used / max_steps)`

A perfect score (1.0) requires correct diagnosis, correct treatment, and finishing
in a single step. A partial score is awarded for correct diagnosis alone.

---

## API Endpoints

| Method | Path      | Description                          |
| ------ | --------- | ------------------------------------ |
| `GET`  | `/`       | Root status (HF Spaces renders this) |
| `GET`  | `/health` | Health check                         |
| `POST` | `/reset`  | Start new episode                    |
| `POST` | `/step`   | Execute action                       |
| `GET`  | `/state`  | Hidden state (for grader/validator)  |

### Reset request

```json
{ "task_id": "easy_diagnosis", "seed": 42 }
```

### Step request

```json
{
  "action": { "command": "ask_symptom", "args": { "symptom": "yellow_leaves" } }
}
```

---

## Setup & Run

### Local development

```bash
# Install dependencies
pip install -r requirements.txt

# Configure environment
export API_BASE_URL="https://openrouter.ai/api/v1"
export MODEL_NAME="meta-llama/llama-3.3-70b-instruct:free"
export HF_TOKEN="sk-or-v1-..."  # Your OpenRouter API key

# Start server (Terminal 1)
uvicorn server.app:app --host 0.0.0.0 --port 7860

# Run inference (Terminal 2)
python inference.py

# Expected output:
# [START] task=easy_diagnosis ...
# [STEP] step=1 ... reward=0.80 ...
# [END] success=true score=0.960 rewards=0.80,10.00
```

### Docker

```bash
# Build
docker build -t crop-diagnosis-env .

# Run
docker run -p 7860:7860 \
  -e API_BASE_URL="https://openrouter.ai/api/v1" \
  -e MODEL_NAME="meta-llama/llama-3.3-70b-instruct:free" \
  -e HF_TOKEN="sk-or-v1-..." \
  crop-diagnosis-env
```

### HF Spaces Deployment

```bash
# 1. Create space at https://huggingface.co/new-space (Docker SDK)
# 2. Push code to space git
# 3. Add secrets in Settings tab:
#    - API_BASE_URL: https://openrouter.ai/api/v1
#    - MODEL_NAME: meta-llama/llama-3.3-70b-instruct:free
#    - HF_TOKEN: sk-or-v1-...
# 4. Wait 5-15 min for deployment
# 5. Test: curl -X POST https://your-space.hf.space/reset -d '{}'
```

---

## 🧪 Validation

### Run pre-submission validator

```bash
chmod +x validate-submission.sh
./validate-submission.sh https://your-space.hf.space ./

# Expected:
# ✅ CHECK 1 PASSED: HF Space is live (HTTP 200)
# ✅ CHECK 2 PASSED: Docker builds successfully
# ✅ CHECK 3 PASSED: openenv validate successful
# 🎉 ALL 3 CHECKS PASSED!
```

# Test

curl -X POST http://localhost:7860/reset \
 -H "Content-Type: application/json" -d '{}'

```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `API_BASE_URL` | Yes | `https://router.huggingface.co/v1` | LLM API endpoint |
| `MODEL_NAME` | Yes | `meta-llama/Meta-Llama-3-8B-Instruct` | Model identifier |
| `HF_TOKEN` | Yes | — | Hugging Face access token |
| `ENV_URL` | No | `http://localhost:7860` | Server URL for inference.py |

---

## Hugging Face Spaces Deployment

1. Create a new Space at huggingface.co/new-space (SDK: **Docker**)
2. Push this repository to the Space
3. Add secrets in Settings → Secrets: `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN`
4. Wait for the Space to build and show status "Running"
5. Test: `curl -X POST https://YOUR-SPACE.hf.space/reset -d '{}'`

---

## Disease Reference

| Disease | Key Symptoms | Treatment |
|---|---|---|
| early_blight | yellow_leaves + dark_spots | copper_fungicide |
| powdery_mildew | powdery_coat only | sulfur_spray |
| root_rot | wilting + stem_rot + root_smell | drainage_improvement |
| leaf_blight | yellow_leaves + dark_spots + wilting | mancozeb_spray |
| fusarium_wilt | wilting + stem_rot + stunted | soil_fumigation |
| mosaic_virus | stunted + leaf_curl | insecticide_aphid |
| bacterial_wilt | wilting + root_smell | copper_bactericide |
| anthracnose | dark_spots + leaf_curl | carbendazim_spray |

---

## Real-world Applications

This environment architecture generalises to:
- **Healthcare triage** — symptoms → diagnosis → treatment protocol
- **IT incident response** — error signals → root cause → remediation
- **Customer support** — complaint signals → issue type → resolution path

---

*Built for the Scalar x Meta OpenEnv Hackathon 2026*
```
