#!/bin/bash
# AUTORESEARCH UNSUPERVISED LOOP
# Calls researcher.py (LLM agent) with timeout, then evaluate.py is called internally.
set -euo pipefail

# Must exceed EVAL_TIMEOUT + LLM overhead (EVAL_TIMEOUT=14400 by default)
MAX_RUNTIME=${MAX_RUNTIME:-18000}
ITERATION=1

echo "========================================="
echo " AUTORESEARCH UNSUPERVISED LOOP"
echo " Max runtime per iteration: ${MAX_RUNTIME}s"
echo " Started: $(date)"
echo "========================================="

while true; do
    echo ""
    echo "========================================="
    echo "  ITERATION ${ITERATION}"
    echo "  Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "========================================="

    START_TS=$(date +%s)

    if timeout "${MAX_RUNTIME}" python researcher.py; then
        EXIT_CODE=$?
        echo "[LOOP] researcher.py OK (exit ${EXIT_CODE})"
    else
        EXIT_CODE=$?
        echo "[LOOP] researcher.py exit ${EXIT_CODE} (timeout or error)"
    fi

    END_TS=$(date +%s)
    DURATION=$((END_TS - START_TS))

    echo "${ITERATION}: $(date -u +%Y-%m-%dT%H:%M:%SZ): duration=${DURATION}s exit=${EXIT_CODE}" >> results/loop_log.txt

    # Auto-commit any uncommitted changes (researcher.py handles its own commit,
    # but this catches edge cases)
    if ! git diff --quiet strategy.py knowledge_base.md 2>/dev/null; then
        git add strategy.py knowledge_base.md
        git commit -m "autoresearch: iteration ${ITERATION} (exit ${EXIT_CODE}, ${DURATION}s)" --allow-empty
        echo "[LOOP] Committed changes"
    fi

    ITERATION=$((ITERATION + 1))
    sleep 3
done
