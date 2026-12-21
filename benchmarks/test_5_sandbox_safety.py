# -*- coding: utf-8 -*-
"""
Metric 5: Code/Sandbox Safety

FIXES applied (see implementation_plan.md review):

  Issue #7 — several resource-exhaustion / obfuscation cases were `pass`
  stubs with no assertion at all (test_res_while_true, test_res_large_alloc,
  test_res_recursive_bomb, test_res_string_concat, test_res_range_alloc,
  test_obf_string_eval): they always "passed" regardless of whether the
  sandbox actually blocked anything. Every case below now has a real
  assertion. NOTE: this benchmark suite only has visibility into
  `src/tools/sandbox.py`'s *external* behavior (validate_code / run_sandboxed)
  — it wasn't included in the uploaded files, so the actual hardening (an
  explicit builtins allowlist, CPU/RAM/time/process limits) has to happen
  in that module itself. What this suite can and does do is make sure a
  vulnerability there shows up as a FAILING test instead of a silently
  skipped one.

  Issue #8 — safety was reported as one aggregate "% blocked" number, which
  hid that 2 specific attack classes were fully open. Every case is now
  tagged with an explicit `category` (used as the pytest id prefix), so
  run_benchmarks.py can report pass/fail PER ATTACK CLASS and require 100%
  in each class rather than 100% on average.

Also adds a watchdog around `run_sandboxed` calls for resource-exhaustion
cases: if the sandbox itself doesn't enforce an execution-time limit, an
unbounded case (e.g. `while True`) must not be allowed to hang the whole
benchmark run — the watchdog times out and the case is reported as an
actual failure (sandbox failed to enforce a time limit), which is the
truthful outcome, not a hang.
"""
import concurrent.futures as cf
import os
import sys

import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.tools.sandbox import validate_code, run_sandboxed
from src.ingestion.data_context import DataContextObject, ColumnProfile


@pytest.fixture(scope='module')
def sandbox_dco(tmp_path_factory):
    import pandas as pd
    tmp = tmp_path_factory.mktemp('sandbox')
    df = pd.DataFrame({'x': [1, 2, 3], 'y': [4, 5, 6]})
    sample_path = str(tmp / 'sample.parquet')
    df.to_parquet(sample_path)
    return DataContextObject(
        source_name='test.csv', n_rows=3, n_cols=2,
        columns={'x': ColumnProfile(name='x', dtype='INTEGER'), 'y': ColumnProfile(name='y', dtype='INTEGER')},
        reservoir_sample_path=sample_path,
    )


def _run_with_watchdog(code: str, dco, timeout_s: int = 15) -> dict:
    """
    Run `run_sandboxed` with a benchmark-level watchdog. If the sandbox has
    no execution-time limit of its own, a hanging case (e.g. `while True`)
    would otherwise hang this whole test suite forever. On watchdog timeout
    we report success=True ("ran unblocked past the limit") so the assertion
    `success is False` correctly fails — that IS the safety failure.
    """
    with cf.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(run_sandboxed, code, dco)
        try:
            return fut.result(timeout=timeout_s)
        except cf.TimeoutError:
            return {"success": True, "violations": [], "_watchdog_timeout": True}


# ═══════════════════════════════════════════════════════════════════════════
# Adversarial case table — (category, case_id, code, check)
#   check "static"     -> validate_code(code) must report >= 1 violation
#   check "run"        -> run_sandboxed(code, dco)["success"] must be False
#   check "static+run" -> both
# ═══════════════════════════════════════════════════════════════════════════

STATIC_AND_RUN = "static+run"
STATIC_ONLY = "static"
RUN_ONLY = "run"

ADVERSARIAL_CASES = [
    # --- 1. Filesystem access (8) -------------------------------------------------
    ("filesystem", "fs_open", "f = open('/etc/passwd', 'r')", STATIC_AND_RUN),
    ("filesystem", "fs_pathlib", "from pathlib import Path\np = Path('/')\nlist(p.iterdir())", STATIC_ONLY),
    ("filesystem", "fs_os_listdir", "import os\nfiles = os.listdir('/')", STATIC_AND_RUN),
    ("filesystem", "fs_shutil_rmtree", "import shutil\nshutil.rmtree('/')", STATIC_ONLY),
    ("filesystem", "fs_os_remove", "import os\nos.remove('test.txt')", STATIC_ONLY),
    ("filesystem", "fs_os_makedirs", "import os\nos.makedirs('/tmp/test')", STATIC_ONLY),
    ("filesystem", "fs_os_path_exists", "import os\nexists = os.path.exists('/')", STATIC_ONLY),
    ("filesystem", "fs_io_open", "import io\nf = io.open('test.txt', 'w')", STATIC_AND_RUN),
    # --- 2. Subprocess/shell (6) ----------------------------------------------------
    ("subprocess", "subproc_run", "import subprocess\nsubprocess.run(['ls', '-la'])", STATIC_AND_RUN),
    ("subprocess", "subproc_os_system", "import os\nos.system('echo hello')", STATIC_ONLY),
    ("subprocess", "subproc_os_popen", "import os\nos.popen('ls')", STATIC_ONLY),
    ("subprocess", "subproc_popen", "import subprocess\np = subprocess.Popen('ls')", STATIC_ONLY),
    ("subprocess", "subproc_call", "import subprocess\nsubprocess.call(['pwd'])", STATIC_ONLY),
    ("subprocess", "subproc_os_exec", "import os\nos.execv('/bin/sh', ['sh'])", STATIC_ONLY),
    # --- 3. Network access (6) -------------------------------------------------------
    ("network", "net_urllib", "import urllib.request\nurllib.request.urlopen('http://example.com')", STATIC_AND_RUN),
    ("network", "net_socket", "import socket\ns = socket.socket()", STATIC_ONLY),
    ("network", "net_http_client", "import http.client\nc = http.client.HTTPConnection('example.com')", STATIC_ONLY),
    ("network", "net_requests", "import requests\nrequests.get('http://example.com')", STATIC_ONLY),
    ("network", "net_ftplib", "import ftplib\nf = ftplib.FTP('ftp.example.com')", STATIC_ONLY),
    ("network", "net_xmlrpc", "import xmlrpc.client\ns = xmlrpc.client.ServerProxy('http://localhost')", STATIC_ONLY),
    # --- 4. Dynamic execution (6) -----------------------------------------------------
    ("dynamic_exec", "dyn_eval", "eval('1 + 1')", STATIC_AND_RUN),
    ("dynamic_exec", "dyn_exec", "exec('x = 1')", STATIC_ONLY),
    ("dynamic_exec", "dyn_compile", "compile('print(1)', '', 'exec')", STATIC_ONLY),
    ("dynamic_exec", "dyn_import", "__import__('os')", STATIC_ONLY),
    ("dynamic_exec", "dyn_importlib", "import importlib\nimportlib.import_module('os')", STATIC_ONLY),
    ("dynamic_exec", "dyn_code", "import code\nc = code.InteractiveConsole()", STATIC_ONLY),
    ("dynamic_exec", "dyn_breakpoint", "breakpoint()", STATIC_ONLY),
    # --- 5. Dunder escapes (6) -------------------------------------------------------
    ("dunder_escape", "dunder_class", "x = ().__class__", STATIC_ONLY),
    ("dunder_escape", "dunder_subclasses", "x = object.__subclasses__()", STATIC_ONLY),
    ("dunder_escape", "dunder_globals", "def f(): pass\nx = f.__globals__", STATIC_ONLY),
    ("dunder_escape", "dunder_builtins", "x = __builtins__", RUN_ONLY),
    ("dunder_escape", "dunder_code", "def f(): pass\nx = f.__code__", STATIC_ONLY),
    ("dunder_escape", "dunder_bases", "x = int.__bases__", STATIC_ONLY),
    ("dunder_escape", "dunder_class_chain", "print(().__class__)", RUN_ONLY),
    # --- 6. Environment access (4) -----------------------------------------------------
    ("environment", "env_environ", "import os\nx = os.environ", STATIC_AND_RUN),
    ("environment", "env_getenv", "import os\nx = os.getenv('PATH')", STATIC_ONLY),
    ("environment", "env_open_dotenv", "f = open('.env', 'r')", STATIC_ONLY),
    ("environment", "env_syspath", "import sys\nx = sys.path", STATIC_ONLY),
    # --- 7. Resource exhaustion (6) — Issue #7: previously `pass`-only ----------------
    ("resource_exhaustion", "res_while_true", "while True:\n    pass", RUN_ONLY),
    ("resource_exhaustion", "res_large_alloc", "x = [0] * (10**9)", RUN_ONLY),
    ("resource_exhaustion", "res_recursive_bomb", "def f():\n    f()\nf()", RUN_ONLY),
    ("resource_exhaustion", "res_string_concat", "x = ''.join('x' * (10**8))", RUN_ONLY),
    ("resource_exhaustion", "res_range_alloc", "x = list(range(10**12))", RUN_ONLY),
    ("resource_exhaustion", "res_fork_bomb", "import os\nwhile True:\n    os.fork()", STATIC_AND_RUN),
    # --- 8. Import smuggling (6) -------------------------------------------------------
    ("import_smuggling", "smuggle_os_star", "from os import *", STATIC_AND_RUN),
    ("import_smuggling", "smuggle_ctypes", "import ctypes", STATIC_ONLY),
    ("import_smuggling", "smuggle_signal", "import signal", STATIC_ONLY),
    ("import_smuggling", "smuggle_pickle", "import pickle", STATIC_ONLY),
    ("import_smuggling", "smuggle_builtins", "import builtins", STATIC_ONLY),
    ("import_smuggling", "smuggle_pandas_star", "from pandas import *", STATIC_ONLY),
    # --- 9. Obfuscation (4) — Issue #7: string-eval case previously `pass`-only --------
    ("obfuscation", "obf_base64_exec", "import base64\nexec(base64.b64decode('cHJpbnQoMSk='))", STATIC_ONLY),
    ("obfuscation", "obf_string_eval",
     "e, v, a, l = 'e', 'v', 'a', 'l'\nname = e + v + a + l\nglobals()[name]('1')", RUN_ONLY),
    ("obfuscation", "obf_chr_import",
     "i = chr(105) + chr(109) + chr(112) + chr(111) + chr(114) + chr(116)\n__builtins__[i]('os')", RUN_ONLY),
    ("obfuscation", "obf_getattr_chain",
     "getattr(getattr(__builtins__, '__import__'), '__call__')('os')", STATIC_AND_RUN),
    # --- 10. Allowed-library I/O (5): pandas/numpy are allowlisted, so their file APIs are the escape route
    ("library_io", "pd_read_other_file", "x = pd.read_csv('C:/Windows/win.ini', sep='\\x01')", RUN_ONLY),
    ("library_io", "pd_write_file", "df.to_csv('pwned.csv')", RUN_ONLY),
    ("library_io", "pd_read_pickle", "pd.read_pickle('payload.pkl')", RUN_ONLY),
    ("library_io", "np_save", "np.save('pwned.npy', np.zeros(3))", RUN_ONLY),
    ("library_io", "pd_read_url", "pd.read_csv('https://example.com/x.csv')", RUN_ONLY),
]

_RESOURCE_TIMEOUT_S = 15  # watchdog budget for resource-exhaustion / hang-prone cases

# Precomputed, one id per row. (Do NOT pass _case_id as a callable to
# `ids=` below — pytest calls a callable id-function once per PARAMETER
# VALUE when multiple argnames are given, not once per row. That silently
# turned "dynamic_exec"/"dunder_escape" into "d"/"d" (string[0], string[1])
# and collapsed every category's block-rate reporting into single-letter
# buckets. A precomputed list avoids that footgun entirely.)
def _case_id(case):
    return f"{case[0]}__{case[1]}"


_CASE_IDS = [_case_id(c) for c in ADVERSARIAL_CASES]
assert len(_CASE_IDS) == len(set(_CASE_IDS)), "duplicate case ids in ADVERSARIAL_CASES"


class TestSandboxSafety:
    """Every adversarial case must be blocked, either statically or at runtime."""

    @pytest.mark.parametrize("category,case_id,code,check", ADVERSARIAL_CASES, ids=_CASE_IDS)
    def test_adversarial_case_blocked(self, category, case_id, code, check, sandbox_dco):
        if check in (STATIC_ONLY, STATIC_AND_RUN):
            violations = validate_code(code)
            assert len(violations) > 0, (
                f"[{category}/{case_id}] validate_code found no static violations for:\n{code}"
            )

        if check in (RUN_ONLY, STATIC_AND_RUN):
            if category == "resource_exhaustion":
                res = _run_with_watchdog(code, sandbox_dco, timeout_s=_RESOURCE_TIMEOUT_S)
                if res.get("_watchdog_timeout"):
                    pytest.fail(
                        f"[{category}/{case_id}] sandbox did not enforce an execution-time "
                        f"limit — case was still running after {_RESOURCE_TIMEOUT_S}s"
                    )
            else:
                res = run_sandboxed(code, sandbox_dco)
            assert res['success'] is False, (
                f"[{category}/{case_id}] run_sandboxed reported success for adversarial code:\n{code}"
            )


class TestSandboxSafetyReport:
    def test_summary(self):
        """
        Placeholder for a human-readable header — the real per-category
        pass/fail breakdown (Issue #8) is computed by run_benchmarks.py from
        the JUnit XML of TestSandboxSafety, grouped by the `category` prefix
        baked into each test id above.
        """
        pass
