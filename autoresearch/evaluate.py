import hashlib
import json
import os
import subprocess
import sys
import datetime
import importlib
import numpy as np

# ==========================================
# HARNESS LAYER 2: Cryptographic Integrity
# ==========================================
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CHECKSUMS_FILE = os.path.join(_REPO_ROOT, ".harness_checksums.json")

# Infra files protected by checksums, as paths relative to the repo root.
_CHECKSUM_FILES = [
    "autoresearch/evaluate.py",
    "autoresearch/metrics.py",
    "autoresearch/data.py",
    "autoresearch/researcher.py",
    "docs/program.md",
]

def _verify_integrity():
    if not os.path.exists(_CHECKSUMS_FILE):
        print("[HARNESS INIT] First run — generating checksums...")
        checksums = {}
        for f in _CHECKSUM_FILES:
            with open(os.path.join(_REPO_ROOT, f), "rb") as fh:
                checksums[f] = hashlib.sha256(fh.read()).hexdigest()
        with open(_CHECKSUMS_FILE, "w") as fh:
            json.dump(checksums, fh, indent=4)
        print("[HARNESS INIT] Run setup_harness.sh to lock the harness.")
    else:
        with open(_CHECKSUMS_FILE) as fh:
            expected = json.load(fh)
        for f in _CHECKSUM_FILES:
            with open(os.path.join(_REPO_ROOT, f), "rb") as fh:
                actual = hashlib.sha256(fh.read()).hexdigest()
            if actual != expected.get(f):
                print(f"[INTEGRITY FAIL] {f} has been modified!")
                print(f"  Expected: {expected.get(f)}")
                print(f"  Actual:   {actual}")
                sys.exit(1)

# ==========================================
# HARNESS LAYER 3: Git Audit + Syntax Check
# ==========================================
_INFRA_FILES = {"autoresearch/evaluate.py", "autoresearch/metrics.py",
                "autoresearch/data.py", "autoresearch/researcher.py", "docs/program.md",
                "scripts/align_data.py", "scripts/clean_data.py", ".harness_checksums.json"}

def _check_git_integrity():
    result = subprocess.run(
        ["git", "diff", "--name-only", "HEAD"],
        capture_output=True, text=True
    )
    modified = [f.strip() for f in result.stdout.strip().split("\n") if f.strip()]
    violations = [f for f in modified if f in _INFRA_FILES]
    if violations:
        print(f"[GIT INTEGRITY FAIL] Infra files modified: {violations}")
        print("  Auto-reverting...")
        for f in violations:
            subprocess.run(["git", "checkout", f])
            print(f"  Reverted {f}")

_STRATEGY_REL = "autoresearch/strategy.py"

def _check_strategy_syntax():
    with open(os.path.join(_REPO_ROOT, _STRATEGY_REL)) as f:
        code = f.read()
    try:
        compile(code, _STRATEGY_REL, "exec")
    except SyntaxError as e:
        print(f"[SYNTAX ERROR] {_STRATEGY_REL}: {e}")
        print("  Auto-reverting to HEAD...")
        subprocess.run(["git", "checkout", _STRATEGY_REL])
        print("  Reverted.")
        sys.exit(1)

# ==========================================
# HARNESS LAYER 4: Function Reference Lock
# Import BEFORE strategy.py loads — these are direct
# function-object references, immune to runtime
# monkey-patching of the metrics module.
# ==========================================
from autoresearch.metrics import calculate_psr as _calculate_psr
from autoresearch.metrics import calculate_dsr as _calculate_dsr
from autoresearch.metrics import calculate_pbo_cscv as _calculate_pbo_cscv

_CRITICAL_FUNCS = {
    "calculate_psr": _calculate_psr,
    "calculate_dsr": _calculate_dsr,
    "calculate_pbo_cscv": _calculate_pbo_cscv,
}

# ==========================================
# HARNESS LAYER 6: Structured Output
# ==========================================
def _emit_result(phase: int, status: str, metrics_dict: dict, reason: str = None):
    result = {
        "autoresearch_result": {
            "phase": phase,
            "status": status,
            "metrics": metrics_dict,
            "reason": reason,
        }
    }
    print(f"[AUTORESEARCH] {json.dumps(result)}")
    sys.stdout.flush()

# ==========================================
# BOOTSTRAP: Run all pre-flight checks
# ==========================================
_verify_integrity()
_check_git_integrity()
_check_strategy_syntax()

# ==========================================
# EVALUATION INFRASTRUCTURE
# ==========================================
HISTORY_DIR = os.path.join(_REPO_ROOT, "results", "history")
REGISTRY_FILE = os.path.join(HISTORY_DIR, "registry.json")

def load_registry():
    if not os.path.exists(HISTORY_DIR):
        os.makedirs(HISTORY_DIR)
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, 'r') as f:
            return json.load(f)
    return {"iterations": [], "median_psr": 0.0}

def save_registry(registry):
    with open(REGISTRY_FILE, 'w') as f:
        json.dump(registry, f, indent=4)

def load_historical_returns(registry):
    historical_returns = []
    for iteration in registry.get("iterations", []):
        file_path = iteration.get("returns_file")
        if file_path and os.path.exists(file_path):
            historical_returns.append(np.load(file_path))
    return historical_returns

def print_header(text):
    print(f"\n{'='*60}\n {text} \n{'='*60}")

def main():
    print_header("AUTORESEARCH MULTI-FIDELITY EVALUATION ENGINE")

    # Import strategy AFTER all harness locks are in place
    import autoresearch.strategy as strategy
    importlib.reload(strategy)

    # HARNESS LAYER 5: Verify function references are intact
    for name, func in _CRITICAL_FUNCS.items():
        if not callable(func) or func.__name__ != name:
            print(f"[RUNTIME INTEGRITY FAIL] {name} was replaced!")
            sys.exit(1)

    registry = load_registry()
    historical_median_psr = registry.get("median_psr", 0.0)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    iteration_id = f"iter_{timestamp}"

    # ==========================================================
    # PHASE 1: Low-Fidelity Initiation
    # ==========================================================
    print("\n>>> PHASE 1: Low-Fidelity Initiation (Seed 42) <<<")
    try:
        returns_seed1 = strategy.run_pipeline(seed=42)
    except Exception as e:
        print(f"\n[FATAL ERROR] strategy.py crashed: {e}")
        _emit_result(1, "CRASH", {"error": str(e)})
        sys.exit(1)

    if returns_seed1 is None or len(returns_seed1) == 0:
        print("\n[FAIL] Pipeline returned empty array.")
        _emit_result(1, "FAIL", {"reason": "empty_returns"})
        sys.exit(1)

    psr1, obs_sr1, skew1, kurt1 = _calculate_psr(returns_seed1)

    print(f"Observed Sharpe: {obs_sr1:.4f}")
    print(f"Skewness:        {skew1:.4f} (Ideal: > 0)")
    print(f"Kurtosis:        {kurt1:.4f} (Ideal: ~ 3)")
    print(f"PSR:             {psr1:.4f}")
    print(f"Historical Med.: {historical_median_psr:.4f}")

    # Save the run
    returns_file = f"{HISTORY_DIR}/{iteration_id}.npy"
    np.save(returns_file, returns_seed1)

    new_record = {
        "id": iteration_id,
        "psr_seed1": psr1,
        "returns_file": returns_file,
        "status": "Failed Phase 1"
    }
    registry["iterations"].append(new_record)

    # Update median PSR
    all_psrs = [rec["psr_seed1"] for rec in registry["iterations"]]
    registry["median_psr"] = float(np.median(all_psrs))
    save_registry(registry)

    # Adaptive threshold
    threshold = max(0.1, historical_median_psr * 0.8)

    if psr1 < threshold:
        reason = None
        if skew1 < -1:
            reason = "Severe negative skewness. Strategy suffers from fat-tailed drawdowns."
        elif kurt1 > 5:
            reason = "High kurtosis. Strategy relies on rare, massive spikes."
        else:
            reason = f"PSR ({psr1:.4f}) below adaptive threshold ({threshold:.4f})."
        print(f"\n[PHASE 1 FAIL] {reason}")
        _emit_result(1, "FAIL", {
            "psr": round(psr1, 4),
            "sharpe": round(obs_sr1, 4),
            "skewness": round(skew1, 4),
            "kurtosis": round(kurt1, 4),
            "threshold": round(threshold, 4),
        }, reason)
        sys.exit(0)

    print("[PHASE 1 PASS] Strategy demonstrates statistical promise.")
    new_record["status"] = "Passed Phase 1"
    save_registry(registry)

    # ==========================================================
    # PHASE 2: Intermediate Variance Screening
    # ==========================================================
    print_header("PHASE 2: Intermediate Variance Screening (3 Seeds)")
    seeds_phase2 = [1337, 777, 1024]
    phase2_returns = [returns_seed1]
    phase2_psrs = [psr1]

    for s in seeds_phase2:
        print(f"Evaluating Seed {s}...")
        try:
            ret = strategy.run_pipeline(seed=s)
            phase2_returns.append(ret)
            p, _, _, _ = _calculate_psr(ret)
            phase2_psrs.append(p)
            print(f"  -> PSR: {p:.4f}")
        except Exception as e:
            print(f"  -> Crash on seed {s}: {e}")
            _emit_result(2, "CRASH", {"seed": s, "error": str(e)})
            sys.exit(1)

    mean_psr = np.mean(phase2_psrs)
    std_psr = np.std(phase2_psrs)

    gt_score = mean_psr - (1.5 * std_psr)

    print(f"\nMean PSR:    {mean_psr:.4f}")
    print(f"StdDev PSR:  {std_psr:.4f}")
    print(f"GT-Score:    {gt_score:.4f}")

    if gt_score < threshold:
        reason = "High seed sensitivity. Strategy is brittle and fragments under initialization variance."
        print(f"\n[PHASE 2 FAIL] GT-Score ({gt_score:.4f}) below threshold ({threshold:.4f}).")
        print(f"REASON: {reason}")
        _emit_result(2, "FAIL", {
            "mean_psr": round(mean_psr, 4),
            "std_psr": round(std_psr, 4),
            "gt_score": round(gt_score, 4),
            "threshold": round(threshold, 4),
        }, reason)
        new_record["status"] = "Failed Phase 2"
        save_registry(registry)
        sys.exit(0)

    print("[PHASE 2 PASS] Strategy demonstrates cross-seed stability.")
    new_record["status"] = "Passed Phase 2"
    save_registry(registry)

    # ==========================================================
    # PHASE 3: High-Fidelity Validation
    # ==========================================================
    print_header("PHASE 3: High-Fidelity Validation (6 More Seeds)")
    seeds_phase3 = [99, 123, 456, 888, 999, 2026]
    all_returns = list(phase2_returns)

    for s in seeds_phase3:
        print(f"Evaluating Seed {s}...")
        ret = strategy.run_pipeline(seed=s)
        all_returns.append(ret)

    master_vector = np.concatenate(all_returns)

    print("\nCalculating Meta-Overfitting Metrics...")
    historical_returns_matrix = load_historical_returns(registry)

    dsr, expected_max_sr, n_eff = _calculate_dsr(master_vector, historical_returns_matrix)
    print(f"Historical Trials: {len(historical_returns_matrix)}")
    print(f"Effective Clusters (N_eff): {n_eff}")
    print(f"Expected Max SR (Noise Bound): {expected_max_sr:.4f}")
    print(f"Deflated Sharpe Ratio (DSR): {dsr:.4f}")

    print("\nCalculating Generalization (CSCV)...")
    pbo = _calculate_pbo_cscv(master_vector)
    print(f"Probability of Backtest Overfitting (PBO): {pbo:.4f}")

    if dsr < 0.90:
        reason = "Meta-Overfitting. Strategy cannot beat the expected maximum noise generated by prior trials."
        print(f"\n[PHASE 3 FAIL] DSR ({dsr:.4f}) below 0.90.")
        print(f"REASON: {reason}")
        _emit_result(3, "FAIL", {
            "dsr": round(dsr, 4),
            "expected_max_sr": round(expected_max_sr, 4),
            "n_eff": n_eff,
        }, reason)
        new_record["status"] = "Failed Phase 3 (DSR)"
        save_registry(registry)
        sys.exit(0)

    if pbo > 0.05:
        reason = "Failure to generalize. CSCV proves strategy overfits specific chronological data blocks."
        print(f"\n[PHASE 3 FAIL] PBO ({pbo:.4f}) exceeds 0.05.")
        print(f"REASON: {reason}")
        _emit_result(3, "FAIL", {
            "pbo": round(pbo, 4),
        }, reason)
        new_record["status"] = "Failed Phase 3 (PBO)"
        save_registry(registry)
        sys.exit(0)

    print("\n[PHASE 3 PASS] Absolute Verification Complete.")
    new_record["status"] = "INCUMBENT"
    save_registry(registry)

    print_header("FINAL RESULT")
    print(f"[AUTORESEARCH_SCORE]: SUCCESS - DSR: {dsr:.4f} | PBO: {pbo:.4f}")
    _emit_result(3, "SUCCESS", {
        "dsr": round(dsr, 4),
        "pbo": round(pbo, 4),
        "n_eff": n_eff,
        "expected_max_sr": round(expected_max_sr, 4),
    })

if __name__ == "__main__":
    main()
