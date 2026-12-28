"""
Safe ad-hoc code execution - the long-tail fallback for requests the
Process Registry doesn't cover. Two mandatory layers, defense-in-depth
(neither alone is bulletproof against a determined adversary; together
they're appropriate for an EDA agent's actual threat model - buggy or
careless LLM-generated code, not hostile red-teaming):
  1. AST allowlist (validate_code) - rejects disallowed imports, dunder
     attribute access, and dangerous builtins BEFORE anything runs.
  2. Subprocess isolation (run_sandboxed) - even code that passes the
     allowlist runs in a separate process with kernel-enforced CPU/memory
     limits and a wall-clock timeout, so a gap in the allowlist can hang
     or balloon memory without taking down the agent process.
Operates on the reservoir sample (`df`, pre-loaded) by default - full-data
operations should go through profiler.query_full_data(), not here.
"""
import ast
import json
import os

import shutil
import subprocess
import tempfile
from traccia import observe
import sys
import uuid

try :
    import resource
except ImportError:
    resource = None

from ..config import CONFIG

ALLOWED_IMPORTS = {"pandas", "numpy", "math", "statistics", "json", "datetime", "re", "itertools", "collections"}
BANNED_CALLS = {
    "eval", "exec", "compile", "__import__", "open", "input",
    "vars", "globals", "locals", "getattr", "setattr", "delattr",
    "breakpoint",
}

# Static, non-user-controlled. User code is read from a separate file at
# runtime (SANDBOX_CODE_PATH) rather than string-embedded here, so there's
# no template-injection/escaping surface between this script and the code
# it's about to run.
RUNNER_SCRIPT = '''
import os, json, traceback, threading, time
import pandas as pd
import numpy as np

max_mem_mb = int(os.environ.get("SANDBOX_MAX_MEM_MB", 512))

def watchdog():
    import psutil
    p = psutil.Process()
    while True:
        try:
            if p.memory_info().rss > max_mem_mb * 1024 * 1024:
                os._exit(1)
        except Exception:
            pass
        time.sleep(0.05)

import psutil  # imported before the audit hook goes on
if os.name != "posix":  # POSIX gets RLIMIT_AS; psutil there reads /proc, which the hook denies
    threading.Thread(target=watchdog, daemon=True).start()

sample_path = os.environ["SANDBOX_SAMPLE_PATH"]
output_path = os.environ["SANDBOX_OUTPUT_PATH"]
code_path = os.environ["SANDBOX_CODE_PATH"]

with open(code_path) as f:
    user_code = f.read()

df = pd.read_parquet(sample_path)
out = open(output_path, "w")  # opened before the hook: the only file this process may write

# Runtime layer: audit hooks see what pandas/numpy do internally (read_csv, to_csv,
# read_pickle, sockets), which the AST check cannot. Installed hooks cannot be removed.
import sys
sys.dont_write_bytecode = True
_PY_ROOTS = tuple({os.path.realpath(p) + os.sep for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)})
_DENY_PREFIXES = ("socket.", "subprocess.", "os.", "shutil.", "ctypes.", "urllib.", "http.",
                  "pickle.", "winreg.", "sqlite3.", "glob.", "pathlib.")

def _audit(event, args):
    if event == "open":
        path, mode, flags = args
        if isinstance(path, int):
            return  # an already-open descriptor
        writing = any(c in (mode or "") for c in "wax+") or (mode is None and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        real = os.path.realpath(os.fsdecode(path))
        if writing or not real.startswith(_PY_ROOTS):  # read-only, inside the Python install (lazy imports)
            raise PermissionError(f"sandbox: file access denied: {path}")
    elif event.startswith(_DENY_PREFIXES):
        raise PermissionError(f"sandbox: operation denied: {event}")

sys.addaudithook(_audit)

# Safe import wrapper: only allows the same modules the AST validator permits
_REAL_IMPORT = __builtins__.__import__ if hasattr(__builtins__, "__import__") else __import__
_ALLOWED_IMPORTS = {"pandas", "numpy", "math", "statistics", "json", "datetime", "re", "itertools", "collections"}
def _safe_import(name, *args, **kwargs):
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORTS:
        raise ImportError(f"Import of '{root}' is not allowed in sandbox")
    return _REAL_IMPORT(name, *args, **kwargs)

safe_builtins = {
    "len": len, "range": range, "list": list, "dict": dict, "set": set,
    "tuple": tuple, "sum": sum, "min": min, "max": max, "sorted": sorted,
    "enumerate": enumerate, "zip": zip, "map": map, "filter": filter,
    "abs": abs, "round": round, "int": int, "float": float, "str": str,
    "bool": bool, "print": print, "isinstance": isinstance, "type": type,
    "hasattr": hasattr,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError, "KeyError": KeyError,
    "__import__": _safe_import,
}
safe_globals = {"__builtins__": safe_builtins, "pd": pd, "np": np, "df": df}

try:
    exec(compile(user_code, "<sandboxed_code>", "exec"), safe_globals)
    result = safe_globals.get("result")
    
    # Protect against massive dataframes blowing up the JSON payload
    if hasattr(result, "head"):
        # If it's a Pandas object, only return the top 50 rows
        result = result.head(50).to_dict()
    elif hasattr(result, "to_dict"):
        result = result.to_dict()
        
    json.dump({"success": True, "result": result}, out, default=str)
except Exception as e:
    json.dump({"success": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}, out)
finally:
    out.close()
'''


def validate_code(code: str) -> list[str]:
    """
    Pure static analysis - never executes anything. Returns a list of
    violation messages; empty list means the code passed. Catches both the
    direct route (banned imports/calls) and the classic restricted-exec
    escape route (dynamic attribute access via getattr/setattr to reach
    __class__.__bases__...__subclasses__() - blocked by banning getattr/
    setattr outright, not just literal `.attr` dunder syntax).
    """
    violations = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    violations.append(f"disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                violations.append(f"disallowed import: {node.module}")
            # Block wildcard imports regardless of module — they can import
            # names that shadow safe_builtins or leak privileged objects.
            if any(alias.name == "*" for alias in node.names):
                violations.append(f"wildcard import not allowed: from {node.module} import *")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BANNED_CALLS:
                violations.append(f"disallowed call: {node.func.id}()")
        elif isinstance(node, ast.Name):
            if node.id == "__builtins__":
                violations.append("disallowed dunder attribute access: __builtins__")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                violations.append(f"disallowed dunder attribute access: .{node.attr}")

    return violations


def _limit_resources():
    """preexec_fn for the sandbox subprocess: kernel-enforced CPU time and
    address-space ceilings (POSIX only) - a runaway loop or allocation gets
    killed by the OS, not just slowed down by Python-level bookkeeping."""
    if resource is None:
        return  # Windows: no kernel-level resource limits available
    cfg = CONFIG.sandbox
    resource.setrlimit(resource.RLIMIT_CPU, (cfg.max_cpu_seconds, cfg.max_cpu_seconds))
    mem_bytes = cfg.max_memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))


@observe(skip_args=["dco"])
def run_sandboxed(code: str, dco, scratch_dir: str = None) -> dict:
    """
    Validates `code`; only if it passes does a subprocess get spawned at
    all. The subprocess gets `df` pre-loaded from dco's reservoir sample
    and must assign its answer to a variable named `result`
    (JSON-serializable, or a pandas object with .to_dict()).
    Returns {"success", "result"|"error", "violations"}.
    """
    violations = validate_code(code)
    if violations:
        return {"success": False, "violations": violations, "error": None, "result": None}

    if not dco.reservoir_sample_path:
        return {"success": False, "violations": [], "result": None,
                "error": "no reservoir sample available on this DataContextObject"}

    scratch_dir = scratch_dir or CONFIG.ingestion.sample_dir
    os.makedirs(scratch_dir, exist_ok=True)
    run_id = uuid.uuid4().hex
    code_path = os.path.join(scratch_dir, f"{run_id}_code.py")
    runner_path = os.path.join(scratch_dir, f"{run_id}_runner.py")
    output_path = os.path.join(scratch_dir, f"{run_id}_output.json")

    with open(code_path, "w") as f:
        f.write(code)
    with open(runner_path, "w") as f:
        f.write(RUNNER_SCRIPT)

    # Minimal allowlisted environment - do NOT inherit the full host env
    # (which includes secrets like GROQ_API_KEY)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "TEMP": os.environ.get("TEMP", ""),
        "TMP": os.environ.get("TMP", ""),
        # Hosts like Vercel put dependencies on the parent's sys.path only; the child needs them too.
        "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        "SANDBOX_SAMPLE_PATH": dco.reservoir_sample_path,
        "SANDBOX_OUTPUT_PATH": output_path,
        "SANDBOX_CODE_PATH": code_path,
        "SANDBOX_MAX_MEM_MB": str(CONFIG.sandbox.max_memory_mb),
        # One BLAS thread: OpenBLAS reserves a buffer per core at import, which alone can
        # exceed RLIMIT_AS on many-core Linux hosts and fail every numpy import.
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }

    work_dir = tempfile.mkdtemp(prefix="sandbox_")
    try:
        proc = subprocess.run(
            [sys.executable, runner_path],
            env=env,
            cwd=work_dir,  # empty throwaway dir: relative paths land nowhere useful
            timeout=CONFIG.sandbox.timeout_seconds,
            preexec_fn=_limit_resources if os.name == "posix" else None,
            capture_output=True, text=True,
        )
    except subprocess.TimeoutExpired:
        return {"success": False, "violations": [], "result": None,
                "error": f"execution exceeded {CONFIG.sandbox.timeout_seconds}s timeout"}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        for p in (code_path, runner_path):
            try:
                os.remove(p)
            except OSError:
                pass

    # The runner creates the file up front, so a killed run leaves it empty rather than missing
    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        if os.path.exists(output_path):
            os.remove(output_path)
        stderr_tail = (proc.stderr or "").strip()[-2000:]
        return {"success": False, "violations": [], "result": None,
                "error": stderr_tail or "sandboxed process produced no output (likely killed by a resource limit)"}

    with open(output_path) as f:
        payload = json.load(f)
    os.remove(output_path)
    
    # FIX 2: Attach the captured stdout! This is vital for LLMs that use print()
    payload["stdout"] = proc.stdout.strip() if proc.stdout else ""
    
    # FIX 3: Ultimate safety net to truncate massive strings so the LLM doesn't crash
    if len(str(payload.get("result"))) > 15000:
        payload["result"] = str(payload["result"])[:15000] + "\n... [TRUNCATED: RESULT TOO LARGE]"
        
    payload.setdefault("violations", [])
    return payload

@observe(skip_args=["dco", "fix_fn"])
def run_with_self_correction(code: str, dco, fix_fn, max_attempts: int = None) -> dict:
    """
    Runs `code` sandboxed; on failure, calls fix_fn(code, feedback) ->
    corrected code and retries, up to max_attempts (CONFIG.sandbox default)
    before surfacing the last failure as-is. The returned payload's "code" is
    the final variant that ran. fix_fn is injected, not
    imported - same provider-agnostic pattern as context_lookup.py - so
    this module has no dependency on which LLM does the fixing.
    """
    max_attempts = CONFIG.sandbox.max_self_correct_attempts if max_attempts is None else max_attempts
    current_code = code
    result = None

    for attempt in range(max_attempts + 1):
        result = run_sandboxed(current_code, dco)
        if result["success"] or attempt == max_attempts:
            result["attempts"] = attempt + 1
            result["code"] = current_code  # the code that produced this result
            return result
        feedback = result.get("error") or "; ".join(result.get("violations", []))
        current_code = fix_fn(current_code, feedback)
