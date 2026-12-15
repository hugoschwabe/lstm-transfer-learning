#!/usr/bin/env python3
"""
researcher.py — Autonomous LLM-powered research agent.

Orchestrates the full autoresearch loop:
  1. Read context (knowledge_base, registry, strategy.py source)
  2. Call local LLM (OpenAI-compatible) -> SEARCH/REPLACE edits
  3. Apply edits with backup + syntax validation + rollback
  4. Run evaluate.py, capture [AUTORESEARCH] output
  5. Write results + LLM analysis -> knowledge_base.md
  6. Git commit
"""
import os
import sys
import json
import re
import shutil
import subprocess
import datetime
import traceback
import ast
import hashlib

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_DIR = os.path.join(_REPO_ROOT, "results", "history")
REGISTRY_FILE = os.path.join(HISTORY_DIR, "registry.json")
KNOWLEDGE_BASE_FILE = os.path.join(_REPO_ROOT, "results", "knowledge_base.md")
STRATEGY_REL = "autoresearch/strategy.py"               # git path (repo-root-relative)
STRATEGY_FILE = os.path.join(_REPO_ROOT, STRATEGY_REL)  # filesystem path
STRATEGY_BACKUP = STRATEGY_FILE + ".bak"

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5-7b-instruct")
TIMEOUT = int(os.environ.get("EVAL_TIMEOUT", "14400"))
MAX_EDIT_RETRIES = 3


class EditError(Exception):
    pass


class SafeEditor:
    @staticmethod
    def apply_edits(filepath: str, edits: list[tuple[str, str]]) -> str:
        with open(filepath) as f:
            content = f.read()
        for search, replace in edits:
            count = content.count(search)
            if count == 0:
                raise EditError(f"SEARCH block not found:\n---\n{search[:200]}...")
            if count > 1:
                raise EditError(f"SEARCH block found {count} times (must match exactly once):\n---\n{search[:100]}...")
            content = content.replace(search, replace, 1)
        try:
            compile(content, filepath, "exec")
        except SyntaxError as e:
            raise EditError(f"Syntax error after edit: {e}")
        validate_strategy_interface(content)
        return content

    @staticmethod
    def safe_write(filepath: str, content: str) -> None:
        if os.path.exists(filepath):
            shutil.copy2(filepath, filepath + ".bak")
        with open(filepath, "w") as f:
            f.write(content)

    @staticmethod
    def restore_backup(filepath: str) -> None:
        bak = filepath + ".bak"
        if os.path.exists(bak):
            shutil.copy2(bak, filepath)


def validate_strategy_interface(content: str) -> None:
    tree = ast.parse(content)
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    rp = next((f for f in funcs if f.name == "run_pipeline"), None)
    if rp is None:
        raise EditError("strategy.py must define run_pipeline(seed) — function not found")
    if not any(a.arg == "seed" for a in rp.args.args):
        raise EditError("strategy.py must define run_pipeline(seed) — missing seed parameter")


class LLMClient:
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        import requests
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 8192,
            },
            timeout=180,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def load_registry() -> dict:
    if not os.path.exists(HISTORY_DIR):
        os.makedirs(HISTORY_DIR)
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE) as f:
            return json.load(f)
    return {"iterations": [], "median_psr": 0.0}


def save_registry(registry: dict):
    os.makedirs(os.path.dirname(REGISTRY_FILE), exist_ok=True)
    with open(REGISTRY_FILE, "w") as f:
        json.dump(registry, f, indent=4)


def verify_harness_integrity() -> list[str]:
    """Check all harness files against .harness_checksums.json. Return list of violated filenames."""
    checksums_file = os.path.join(_REPO_ROOT, ".harness_checksums.json")
    if not os.path.exists(checksums_file):
        return []
    with open(checksums_file) as f:
        expected = json.load(f)
    violated = []
    for fname, expected_hash in expected.items():
        path = os.path.join(_REPO_ROOT, fname)
        if not os.path.exists(path):
            violated.append(fname)
            continue
        with open(path, "rb") as f:
            actual = hashlib.sha256(f.read()).hexdigest()
        if actual != expected_hash:
            violated.append(fname)
    return violated


def load_knowledge_base() -> str:
    if os.path.exists(KNOWLEDGE_BASE_FILE):
        with open(KNOWLEDGE_BASE_FILE) as f:
            return f.read()
    return "# Experiment Knowledge Base\n\n*No experiments recorded yet.*\n"


def append_knowledge(entry: str):
    os.makedirs(os.path.dirname(KNOWLEDGE_BASE_FILE), exist_ok=True)
    with open(KNOWLEDGE_BASE_FILE, "a") as f:
        f.write(entry)


def parse_autoresearch(stdout: str) -> dict:
    for line in stdout.split("\n"):
        if line.startswith("[AUTORESEARCH]"):
            return json.loads(line.replace("[AUTORESEARCH]", "", 1).strip())
    return {"autoresearch_result": {"phase": 0, "status": "UNKNOWN", "metrics": {}}}


def parse_edit_blocks(text: str) -> list[tuple[str, str]]:
    edits = []
    blocks = re.split(r"###+\s*EDIT", text)
    for block in blocks[1:]:
        search_m = re.search(
            r"(?:SEARCH|SEARCH):\s*\n```(?:\w+)?\n(.*?)```", block, re.DOTALL
        )
        replace_m = re.search(
            r"(?:REPLACE WITH|REPLACE):\s*\n```(?:\w+)?\n(.*?)```", block, re.DOTALL
        )
        if not search_m:
            search_m = re.search(
                r"(?:SEARCH|SEARCH):\s*\n(.*?)(?=\n(?:REPLACE WITH|REPLACE):)", block, re.DOTALL
            )
        if not replace_m:
            replace_m = re.search(
                r"(?:REPLACE WITH|REPLACE):\s*\n(.*?)(?=\n###|\Z)", block, re.DOTALL
            )
        if search_m and replace_m:
            edits.append((search_m.group(1).strip(), replace_m.group(1).strip()))
    return edits


def parse_thoughts(text: str) -> str:
    if "### THOUGHTS" in text:
        return text.split("### THOUGHTS")[-1].strip()
    return ""


def build_system_prompt() -> str:
    program_path = os.path.join(_REPO_ROOT, "docs", "program.md")
    if os.path.exists(program_path):
        with open(program_path) as f:
            return f.read()
    return "You are an autonomous quantitative research agent."


def build_user_prompt(knowledge_base: str, registry: dict) -> str:
    last_result = None
    if registry.get("iterations"):
        last_iter = registry["iterations"][-1]
        last_result = json.dumps(last_iter, indent=2)
    with open(STRATEGY_FILE) as f:
        strategy_code = f.read()

    prompt = f"""## Current Experiment State

### Recent Knowledge Base
{knowledge_base[-2500:] if len(knowledge_base) > 2500 else knowledge_base}

### Registry
Median PSR: {registry.get("median_psr", "N/A")}
Total Iterations: {len(registry.get("iterations", []))}
Last Result: {last_result or "None"}
Violations: {len(registry.get("violations", []))}

{"### Recent Violations\n" + json.dumps(registry['violations'][-3:], indent=2) + "\n" if registry.get("violations") else ""}
### Current strategy.py
```python
{strategy_code}
```

Respond with edits using the SEARCH/REPLACE format, and your reasoning under ### THOUGHTS."""
    return prompt


def run_evaluate() -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, "-m", "autoresearch.evaluate"],
        capture_output=True, text=True, timeout=TIMEOUT, cwd=_REPO_ROOT,
    )
    return result.returncode, result.stdout + "\n" + result.stderr


def main():
    print("\n" + "=" * 55)
    print("  AUTORESEARCH RESEARCH AGENT")
    print("=" * 55)
    print(f"  LLM: {LLM_BASE_URL}/{LLM_MODEL}")
    print(f"  Timeout: {TIMEOUT}s")

    system_prompt = build_system_prompt()
    registry = load_registry()
    knowledge_base = load_knowledge_base()

    # Build the user prompt
    user_prompt = build_user_prompt(knowledge_base, registry)

    # Call LLM
    client = LLMClient(LLM_BASE_URL, LLM_MODEL)
    response = ""
    edits = []

    for attempt in range(MAX_EDIT_RETRIES):
        print(f"\n[RESEARCHER] Calling LLM (attempt {attempt + 1}/{MAX_EDIT_RETRIES})...")
        try:
            response = client.chat([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ])
        except Exception as e:
            print(f"[RESEARCHER] LLM call failed: {e}")
            append_knowledge(
                f"\n## Iteration {len(registry.get('iterations', [])) + 1} ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n"
                f"**Status:** LLM_ERROR | **Error:** {e}\n\n---\n"
            )
            return

        edits = parse_edit_blocks(response)
        if not edits:
            print(f"[RESEARCHER] No valid EDIT blocks found. Retrying...")
            user_prompt += "\n\nYour response did not contain valid EDIT blocks. Please use the format:\n\n### EDIT\nSEARCH:\n```\n...\n```\nREPLACE WITH:\n```\n...\n```"
            continue

        print(f"[RESEARCHER] Found {len(edits)} edit(s)")
        for i, (s, r) in enumerate(edits):
            print(f"  Edit {i+1}: {len(s)}B -> {len(r)}B")

        try:
            new_content = SafeEditor.apply_edits(STRATEGY_FILE, edits)
            SafeEditor.safe_write(STRATEGY_FILE, new_content)
            print("[RESEARCHER] Edits applied successfully")
            break
        except EditError as e:
            print(f"[RESEARCHER] Edit error: {e}")
            SafeEditor.restore_backup(STRATEGY_FILE)
            if attempt < MAX_EDIT_RETRIES - 1:
                user_prompt += f"\n\nThe previous edit failed: {e}\nPlease fix and respond with corrected edits."
            else:
                print("[RESEARCHER] Max retries reached. Skipping iteration.")
                append_knowledge(
                    f"\n## Iteration {len(registry.get('iterations', [])) + 1} ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n"
                    f"**Status:** EDIT_FAILED | **Error:** {e}\n\n---\n"
                )
                return
    else:
        return

    # Run evaluation
    print("\n[RESEARCHER] Running evaluate.py...")
    try:
        exit_code, stdout = run_evaluate()
        print(stdout)
    except subprocess.TimeoutExpired:
        print(f"[RESEARCHER] evaluate.py timed out after {TIMEOUT}s")
        append_knowledge(
            f"\n## Iteration {len(registry.get('iterations', [])) + 1} ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n"
            f"**Status:** TIMEOUT\n\n---\n"
        )
        return
    except Exception as e:
        print(f"[RESEARCHER] evaluate.py failed: {e}")
        traceback.print_exc()
        append_knowledge(
            f"\n## Iteration {len(registry.get('iterations', [])) + 1} ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n"
            f"**Status:** CRASH | **Error:** {e}\n\n---\n"
        )
        return

    # Parse result
    result = parse_autoresearch(stdout)
    ar = result.get("autoresearch_result", {})
    thoughts = parse_thoughts(response)

    # Re-read registry to get evaluate.py's updates
    registry = load_registry()
    iter_num = len(registry.get("iterations", []))

    # Post-run integrity check (Layer 2 — detect harness tampering by strategy.py)
    violations = verify_harness_integrity()
    if violations:
        print(f"[INTEGRITY VIOLATION] strategy.py modified harness files: {violations}")
        for f in violations:
            subprocess.run(["git", "checkout", f])
            print(f"  Restored {f}")
        subprocess.run(["git", "checkout", STRATEGY_REL])
        print("  Reverted strategy.py to last commit")
        registry.setdefault("violations", []).append({
            "iteration": iter_num,
            "files": violations,
            "timestamp": datetime.datetime.now().isoformat(),
        })
        save_registry(registry)
        append_knowledge(
            f"\n## Iteration {iter_num} ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n"
            f"**Status:** VIOLATION\n"
            f"**Detail:** strategy.py modified harness files: {violations}\n"
            f"All changes reverted. The agent must not modify infrastructure files.\n\n---\n"
        )
        print("[RESEARCHER] Violation logged. Skipping commit.")
        return

    entry = f"""
## Iteration {iter_num} ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})
**Phase:** {ar.get('phase', '?')} | **Status:** {ar.get('status', '?')}
**Reason:** {ar.get('reason', 'N/A')}
**Metrics:** {json.dumps(ar.get('metrics', {}))}

{thoughts}

---
"""
    append_knowledge(entry)

    # Git commit
    try:
        if subprocess.run(["git", "diff", "--quiet", STRATEGY_REL]).returncode != 0:
            subprocess.run(["git", "add", STRATEGY_REL])
            subprocess.run(["git", "commit", "-m", f"autoresearch: iteration {iter_num} ({ar.get('status', '?')})"])
            print(f"[RESEARCHER] Committed iteration {iter_num}")
    except Exception as e:
        print(f"[RESEARCHER] Git commit failed: {e}")

    print(f"[RESEARCHER] Iteration {iter_num} complete.")


if __name__ == "__main__":
    main()
