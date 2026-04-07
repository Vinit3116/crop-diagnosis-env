#!/bin/bash
# validate-submission.sh — Official OpenEnv Submission Validator
# This script runs the 3 mandatory checks that the official grader uses
#
# Usage: ./validate-submission.sh <SPACE_URL> <REPO_PATH>
#
# Example: ./validate-submission.sh https://huggingface.co/spaces/username/crop-diagnosis-env ./

set -e

SPACE_URL="${1:?ERROR: Missing SPACE_URL. Usage: $0 <SPACE_URL> <REPO_PATH>}"
REPO_PATH="${2:-.}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo "════════════════════════════════════════════════════════════"
echo "  🧪 OpenEnv Submission Validator v7"
echo "════════════════════════════════════════════════════════════"
echo ""
echo "Space URL: $SPACE_URL"
echo "Repo Path: $REPO_PATH"
echo ""

# ── CHECK 1: HF Space is Live ────────────────────────────────────
echo -e "${YELLOW}[1/3] Checking HF Space is live...${NC}"
echo "Running: POST $SPACE_URL/reset with {}"

if curl -s -X POST "$SPACE_URL/reset" \
    -H "Content-Type: application/json" \
    -d '{}' \
    -w "\n%{http_code}" \
    -m 30 | tail -1 | grep -q '^200$'; then
    echo -e "${GREEN}✅ CHECK 1 PASSED: HF Space is live (HTTP 200)${NC}"
    CHECK1_PASS=1
else
    echo -e "${RED}❌ CHECK 1 FAILED: HF Space not responding or not 200${NC}"
    CHECK1_PASS=0
fi
echo ""

# ── CHECK 2: Docker builds in repo ───────────────────────────────
echo -e "${YELLOW}[2/3] Checking Docker build in repository...${NC}"
echo "Running: docker build -t crop-diagnosis-env:validate . (in $REPO_PATH)"

cd "$REPO_PATH"
if docker build -t crop-diagnosis-env:validate . > /tmp/docker_build.log 2>&1; then
    echo -e "${GREEN}✅ CHECK 2 PASSED: Docker builds successfully${NC}"
    CHECK2_PASS=1
else
    echo -e "${RED}❌ CHECK 2 FAILED: Docker build failed${NC}"
    tail -20 /tmp/docker_build.log
    CHECK2_PASS=0
fi
echo ""

# ── CHECK 3: openenv validate passes ────────────────────────────
echo -e "${YELLOW}[3/3] Checking openenv validate...${NC}"
echo "Running: openenv validate --path ."

if openenv validate --path . > /tmp/openenv_validate.log 2>&1; then
    echo -e "${GREEN}✅ CHECK 3 PASSED: openenv validate successful${NC}"
    CHECK3_PASS=1
else
    echo -e "${RED}❌ CHECK 3 FAILED: openenv validate failed${NC}"
    cat /tmp/openenv_validate.log
    CHECK3_PASS=0
fi
echo ""

# ── SUMMARY ──────────────────────────────────────────────────────
echo "════════════════════════════════════════════════════════════"
if [ "$CHECK1_PASS" -eq 1 ] && [ "$CHECK2_PASS" -eq 1 ] && [ "$CHECK3_PASS" -eq 1 ]; then
    echo -e "${GREEN}🎉 ALL 3 CHECKS PASSED! Ready to submit!${NC}"
    echo "════════════════════════════════════════════════════════════"
    exit 0
else
    echo -e "${RED}⚠️  SOME CHECKS FAILED. See details above.${NC}"
    echo "════════════════════════════════════════════════════════════"
    exit 1
fi
