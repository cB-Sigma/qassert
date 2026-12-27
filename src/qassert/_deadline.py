"""Wall-clock time limits for qassert checks.

``run_check(name, *args, timeout=..., **kwargs)`` runs one core check
(``assert_state``, ``equiv``, ``trace`` or ``cost``) and returns its
``CheckResult``. With a ``timeout`` and inputs that are not trivially small,
the check runs in a separate worker process (``python -m qassert._deadline``)
that is killed, together with anything it started, when the limit is reached.
The result is then verdict ``"inconclusive"``, confidence ``"none"``, with a
QA903 finding that names the limit and how to raise it.

Why a fresh interpreter (``subprocess``) rather than ``multiprocessing``:

* no ``fork()`` of a process that may hold threads or macOS Accelerate/GCD
  state, so it behaves the same on Linux and macOS;
* the caller's ``__main__`` module is never re-imported in the worker, so
  scripts without an ``if __name__ == "__main__":`` guard and the MCP server's
  stdio channel are safe (the worker's stdout is redirected to stderr; the
  result travels over a private pipe).

Small inputs (at most ``INLINE_MAX_QUBITS`` qubits and ``INLINE_MAX_OPS``
instructions in total) run inline: they finish in well under a second, far
less than the cost of starting a worker. The exception is a proof engine that
is asked for by name: the run time of ``engine="interval"`` and
``engine="symbolic"`` grows with ``4^n`` and with the grid of the proof, not
with the size of the circuits, so with a ``timeout`` they always run in the
worker, and so does any other proof engine whose own estimate is above
``INLINE_MAX_PROOF_COST``.

This module imports nothing heavy at import time.
"""

from __future__ import annotations

import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

__all__ = ["run_check", "CHECKS", "INLINE_MAX_QUBITS", "INLINE_MAX_OPS", "INLINE_MAX_PROOF_COST",
           "WORKER_PROOF_ENGINES", "timeout_result", "inner_timeout", "supports_kwarg"]

#: Check names accepted by run_check -> (module, function, tool name in results).
CHECKS: dict[str, tuple[str, str, str]] = {
    "assert_state": ("qassert.core.states", "assert_state", "assert_state"),
    "equiv": ("qassert.core.equiv", "equiv", "equiv"),
    "trace": ("qassert.core.trace", "trace", "trace"),
    "cost": ("qassert.core.cost", "cost", "cost"),
    "assert_function": ("qassert.core.function", "assert_function", "assert_function"),
}
_ALIASES = {
    "state": "assert_state",
    "check_equivalence": "equiv",
    "equivalence": "equiv",
    "trace_circuit": "trace",
    "circuit_cost": "cost",
    "function": "assert_function",
}

#: Inputs at or below both limits run in-process even when a timeout is set.
INLINE_MAX_QUBITS = 14
INLINE_MAX_OPS = 2000

#: Seconds to wait for a killed worker to be reaped.
_KILL_GRACE = 5.0
_DEFAULT_SOURCE = "the `timeout` argument of qassert.run_check"


def _resolve(name: str) -> tuple[str, str, str]:
    key = _ALIASES.get(name, name)
    if key not in CHECKS:
        raise ValueError(f"unknown check {name!r}; expected one of {sorted(CHECKS)}")
    return CHECKS[key]


def _call_inline(name: str, args: tuple, kwargs: dict):
    import importlib

    module, func, _tool = _resolve(name)
    return getattr(importlib.import_module(module), func)(*args, **kwargs)


# ------------------------------------------------------------ cost estimate

def _width_and_ops(obj: Any) -> tuple[int, int]:
    """(qubits, instructions) of a circuit-like or state-like object; (0, 0) if neither."""
    try:
        from qiskit import QuantumCircuit
    except ImportError:  # pragma: no cover
        return 0, 0
    if isinstance(obj, QuantumCircuit):
        return obj.num_qubits, len(obj.data)
    dims = getattr(obj, "dims", None)  # Statevector / DensityMatrix
    if callable(dims):
        try:
            return len(dims()), 0
        except Exception:
            return 0, 0
    if hasattr(obj, "__len__") and not isinstance(obj, (str, bytes, dict)):
        try:
            n = len(obj)
        except TypeError:
            return 0, 0
        return (max(n - 1, 0).bit_length(), 0) if n > 0 else (0, 0)
    return 0, 0


def is_small(args: tuple, kwargs: dict, *, max_qubits: int = INLINE_MAX_QUBITS,
             max_ops: int = INLINE_MAX_OPS) -> bool:
    """True if every circuit/state argument is small enough to run inline."""
    width = 0
    ops = 0
    for value in list(args) + list(kwargs.values()):
        w, o = _width_and_ops(value)
        width = max(width, w)
        ops += o
    return width <= max_qubits and ops <= max_ops


def _many_checks(tool: str, args: tuple, kwargs: dict) -> bool:
    """True when one call runs many checks, so that a small circuit does not mean a short run:
    a long list of ``bindings``, or an ``equiv`` of parameterised circuits for all parameter values."""
    bindings = kwargs.get("bindings")
    if isinstance(bindings, (list, tuple)):
        return len(bindings) > 16
    if bindings is not None or tool != "equiv":
        return False
    try:
        return any(bool(getattr(value, "parameters", None)) for value in args)
    except Exception:
        return False


#: Proof engines whose run time the size of the circuits does not bound (a fixed-point simulation of every
#: column, a grid of exact evaluations, a search for a derivation): when one is asked for by name with a timeout, the check runs in the
#: worker whatever its size.
WORKER_PROOF_ENGINES = ("interval", "symbolic", "zx")
#: Any other engine asked for by name for a proof runs in the worker when its estimate is above this cost
#: (in "complex amplitude updates", see ``Engine.estimate``; about a tenth of a second).
INLINE_MAX_PROOF_COST = float(2**24)


def _slow_proof(tool: str, args: tuple, kwargs: dict) -> bool:
    """True when the call asks for a proof engine by name and its run may take long although the circuits
    are small: the time limit is then enforced (the check runs in the worker)."""
    name = kwargs.get("engine")
    if not isinstance(name, str) or name in ("auto", "cross-check") or tool not in ("equiv", "assert_state"):
        return False
    try:
        from qassert.engines import registry
        from qassert.engines.base import EQUIVALENCE_PROOF, STATE_PROOF, EquivalenceClaim, StateClaim

        engine = registry.get(name)
        operation = EQUIVALENCE_PROOF if tool == "equiv" else STATE_PROOF
        if not engine.supports(operation):
            return False
        if name in WORKER_PROOF_ENGINES:
            return True
        first = args[0] if args else kwargs.get("a" if tool == "equiv" else "circuit")
        second = args[1] if len(args) > 1 else kwargs.get("b" if tool == "equiv" else "target")
        claim: Any
        if tool == "equiv":
            claim = EquivalenceClaim(first, second, bool(kwargs.get("up_to_global_phase", True)),
                                     kwargs.get("compare") == "measured")
        else:
            qubits = kwargs.get("qubits")
            claim = StateClaim(first, second, None if qubits is None else tuple(qubits),
                               bool(kwargs.get("up_to_global_phase", True)))
        cost = engine.estimate(claim, operation)
        return cost is not None and float(cost) > INLINE_MAX_PROOF_COST
    except Exception:  # noqa: BLE001 - an unknown engine or a bad argument: the check itself reports it
        return False


# ------------------------------------------------------------ results

def _fmt_seconds(t: float) -> str:
    return f"{t:g} s"


def timeout_result(tool: str, timeout: float, source: str | None = None, elapsed: float | None = None):
    """The CheckResult returned when a check exceeds its wall-clock limit (QA903)."""
    from qassert.result import CheckResult, Finding

    source = source or _DEFAULT_SOURCE
    message = (f"{tool} did not finish within the {_fmt_seconds(timeout)} time limit "
               f"(set by {source}); the worker process was stopped and nothing was decided.")
    hint = (f"Raise the limit with {source} (e.g. {_fmt_seconds(max(2 * timeout, 10.0))}), "
            "or check a smaller circuit or a subset of qubits. Exact statevector checks double in cost "
            "with every qubit (about a minute at 22 qubits).")
    details: dict[str, Any] = {"timeout_seconds": timeout, "timeout_source": source}
    if elapsed is not None:
        details["elapsed_seconds"] = round(elapsed, 3)
    details["engine"] = _no_engine("the check was stopped at its time limit before it returned a result")
    return CheckResult(
        tool, "inconclusive", f"timed out after {_fmt_seconds(timeout)}; not decided",
        confidence="none",
        findings=[Finding("QA903", message, severity="warning", hint=hint,
                          data={"timeout_seconds": timeout, "limit": source})],
        details=details,
    )


def _no_engine(reason: str) -> dict[str, Any]:
    """``details.engine`` for a result that no check produced (timeout, worker failure)."""
    return {"name": None, "version": None, "guarantee": None, "operation": None,
            "selection": {"mode": "none", "reason": reason}}


def _result_from_dict(d: dict[str, Any]):
    from qassert.result import CheckResult, Finding

    findings = [Finding(f["code"], f["message"], severity=f.get("severity", "error"), hint=f.get("hint"),
                        location=f.get("location"), data=f.get("data")) for f in d.get("findings", [])]
    return CheckResult(d["tool"], d["verdict"], d["summary"], confidence=d.get("confidence", "none"),
                       metrics=dict(d.get("metrics") or {}), findings=findings,
                       details=dict(d.get("details") or {}), certificate=d.get("certificate"))


# ------------------------------------------------------------ circuit fallback encoding

class _QasmCircuit:
    """A circuit sent as OpenQASM text when it cannot be pickled for the worker."""

    def __init__(self, text: str, global_phase: float, name: str | None):
        self.text = text
        self.global_phase = global_phase
        self.name = name

    def load(self):
        from qassert.io import parse_qasm

        qc = parse_qasm(self.text)
        qc.global_phase = self.global_phase
        if self.name:
            qc.name = self.name
        return qc


def _qasm_encode(value: Any) -> Any:
    from qiskit import QuantumCircuit

    if not isinstance(value, QuantumCircuit):
        return value
    if getattr(value, "layout", None) is not None:
        raise ValueError("circuit has a layout, which OpenQASM cannot carry")
    if value.parameters:
        raise ValueError("circuit has unbound parameters")
    # The exporter declares bits that are in no register first, so a circuit that mixes loose bits
    # and registers (or whose registers overlap) would come back with its bits renumbered.
    for bits, registers in ((value.qubits, value.qregs), (value.clbits, value.cregs)):
        if registers and [bit for register in registers for bit in register] != list(bits):
            raise ValueError("circuit has bits outside its registers, whose order OpenQASM does not keep")
    from qiskit import qasm2, qasm3

    try:
        text = qasm3.dumps(value)
    except Exception:
        text = qasm2.dumps(value)
    try:
        phase = float(value.global_phase)
    except TypeError as exc:
        raise ValueError("circuit has a symbolic global phase") from exc
    return _QasmCircuit(text, phase, value.name)


def _qasm_decode(value: Any) -> Any:
    return value.load() if isinstance(value, _QasmCircuit) else value


# ------------------------------------------------------------ worker side

def _worker_main() -> int:  # pragma: no cover - exercised through subprocesses
    """Entry point of ``python -m qassert._deadline``: read a job on stdin, write the result."""
    stdin = sys.stdin.buffer
    out_fd = os.dup(1)
    os.dup2(2, 1)  # anything the check prints goes to stderr, never into the result pipe
    sys.stdout = sys.stderr
    out = os.fdopen(out_fd, "wb")

    def send(msg: tuple) -> None:
        try:
            data = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            if msg[0] == "ok":
                data = pickle.dumps(("dict", msg[1].to_dict()))
            else:
                data = pickle.dumps(("exc", RuntimeError(f"{type(msg[1]).__name__}: {msg[1]} ({exc})")))
        out.write(data)
        out.flush()

    try:
        job = pickle.loads(stdin.read())
    except Exception as exc:
        send(("decode_error", f"{type(exc).__name__}: {exc}"))
        return 0

    parent = job.get("parent_pid")
    hard_limit = job.get("hard_limit")

    def watchdog() -> None:
        start = time.monotonic()
        while True:
            time.sleep(0.5)
            if parent and os.getppid() != parent:  # parent died: do not linger as an orphan
                os._exit(70)
            if hard_limit and time.monotonic() - start > hard_limit:
                os._exit(71)

    threading.Thread(target=watchdog, daemon=True).start()

    try:
        sys.path[:0] = [p for p in job.get("sys_path", []) if p not in sys.path]
        if job.get("engines"):
            from qassert.engines import registry

            for engine in pickle.loads(job["engines"]):
                registry.register(engine, replace=True)
        args = pickle.loads(job["args"])
        kwargs = pickle.loads(job["kwargs"])
        args = tuple(_qasm_decode(a) for a in args)
        kwargs = {k: _qasm_decode(v) for k, v in kwargs.items()}
    except Exception as exc:
        send(("decode_error", f"{type(exc).__name__}: {exc}"))
        return 0
    try:
        result = _call_inline(job["name"], args, kwargs)
    except BaseException as exc:
        send(("exc", exc))
        return 0
    send(("ok", result))
    return 0


# ------------------------------------------------------------ parent side

class _Unsendable(Exception):
    pass


def _encode(args: tuple, kwargs: dict, qasm: bool) -> tuple[bytes, bytes]:
    if qasm:
        try:
            args = tuple(_qasm_encode(a) for a in args)
            kwargs = {k: _qasm_encode(v) for k, v in kwargs.items()}
        except Exception as exc:
            raise _Unsendable(str(exc)) from exc
    try:
        return (pickle.dumps(args, protocol=pickle.HIGHEST_PROTOCOL),
                pickle.dumps(kwargs, protocol=pickle.HIGHEST_PROTOCOL))
    except Exception as exc:
        raise _Unsendable(f"{type(exc).__name__}: {exc}") from exc


def _worker_env() -> dict[str, str]:
    env = dict(os.environ)
    pkg_root = str(Path(__file__).resolve().parent.parent)
    # A source checkout (src/ layout, or qassert found only through sys.path tweaks) must be
    # importable by the worker; an installed copy in site-packages already is.
    if Path(pkg_root).name not in ("site-packages", "dist-packages"):
        env["PYTHONPATH"] = os.pathsep.join(p for p in (pkg_root, env.get("PYTHONPATH")) if p)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=_KILL_GRACE)
    except subprocess.TimeoutExpired:  # pragma: no cover
        pass


def _runtime_engines() -> bytes | None:
    """Engines added with ``qassert.engines.register`` in this process, pickled for the worker.

    The worker is a fresh interpreter: it knows the built-in engines and the
    installed plugins, but not objects registered at run time. Returns None
    when there are none. Raises ``_Unsendable`` when one cannot be pickled
    (the check then runs in this process, where the engine exists).
    """
    registry = sys.modules.get("qassert.engines.registry")
    if registry is None:
        return None
    engines = registry.runtime_engines()
    if not engines:
        return None
    try:
        return pickle.dumps(engines, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        names = ", ".join(e.name for e in engines)
        raise _Unsendable(f"engine(s) registered at run time cannot be pickled ({names}): "
                          f"{type(exc).__name__}: {exc}") from exc


def _run_worker(name: str, payload: tuple[bytes, bytes], timeout: float,
                engines: bytes | None = None) -> tuple[str, Any, float]:
    job = {
        "name": name,
        "args": payload[0],
        "kwargs": payload[1],
        "engines": engines,
        "sys_path": [p for p in sys.path if isinstance(p, str)],
        "parent_pid": os.getpid(),
        "hard_limit": timeout + 30.0,
    }
    data = pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL)
    start = time.monotonic()
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            [sys.executable, "-m", "qassert._deadline"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
            env=_worker_env(), start_new_session=(os.name == "posix"),
            close_fds=True,
        )
        try:
            out, _ = proc.communicate(data, timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill(proc)
            try:
                proc.communicate(timeout=_KILL_GRACE)
            except (subprocess.TimeoutExpired, ValueError, OSError):  # pragma: no cover
                pass
            return "timeout", None, time.monotonic() - start
        except BaseException:
            _kill(proc)
            raise
        elapsed = time.monotonic() - start
        if not out:
            err.seek(0)
            tail = err.read()[-2000:].decode("utf-8", "replace").strip()
            return "crash", f"worker exited with code {proc.returncode}" + (f": {tail}" if tail else ""), elapsed
    try:
        msg = pickle.loads(out)
    except Exception as exc:
        return "crash", f"unreadable worker reply: {type(exc).__name__}: {exc}", elapsed
    return msg[0], msg[1], elapsed


def inner_timeout(timeout: float) -> float:
    """Time budget handed to a check's own solver (QCEC) inside a wall-clock ``timeout``.

    Slightly shorter than the wall-clock limit, so QCEC reports its own
    timeout (with its partial information) before the worker is killed.
    """
    return max(0.5 * timeout, timeout - 2.0)


def supports_kwarg(name: str, kwarg: str) -> bool:
    """Whether the installed core function for check ``name`` accepts keyword ``kwarg``."""
    import importlib
    import inspect

    module, func, _tool = _resolve(name)
    try:
        params = inspect.signature(getattr(importlib.import_module(module), func)).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return True
    return kwarg in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def run_check(name: str, *args: Any, timeout: float | None = None, timeout_source: str | None = None,
              inline_max_qubits: int = INLINE_MAX_QUBITS, inline_max_ops: int = INLINE_MAX_OPS,
              **kwargs: Any):
    """Run core check ``name`` (``"assert_state"``, ``"equiv"``, ``"trace"``, ``"cost"``) with a time limit.

    ``args`` / ``kwargs`` are passed to the core function unchanged (circuits as
    ``QuantumCircuit``; load text with :mod:`qassert.io` first). ``timeout`` is
    a wall-clock limit in seconds; ``None`` means no limit and the check runs
    inline. When the limit is exceeded the worker process is killed and a
    verdict ``"inconclusive"`` result with finding QA903 is returned.
    ``timeout_source`` is how the message tells the user to raise the limit
    (e.g. ``"--timeout"``). Inputs no larger than ``inline_max_qubits`` qubits
    and ``inline_max_ops`` instructions run inline regardless of ``timeout``,
    unless a proof engine is asked for by name whose run may take long on small
    circuits (``engine="interval"``, ``engine="symbolic"``, or any proof engine
    whose estimate is above ``INLINE_MAX_PROOF_COST``): then the limit is
    enforced in the worker.

    ``engine="..."`` (for ``assert_state``, ``equiv`` and ``trace``) is passed on
    like every other keyword and reaches the worker process; engines registered
    at run time with ``qassert.engines.register`` are sent along (a check whose
    run-time engines cannot be pickled runs inline, see ``details.timeout_enforced``).

    For ``"equiv"`` with a ``timeout`` and no explicit ``qcec_timeout``, the
    core's own QCEC ``timeout`` is set to slightly less than the wall-clock
    limit (see ``inner_timeout``); pass ``qcec_timeout=`` to choose it yourself.
    The core's ``equiv(timeout=)`` is the budget of the equivalence checker
    (QCEC) only; the wall-clock limit of everything else, the proof engines
    included, is this function's ``timeout``.
    """
    _module, _func, tool = _resolve(name)
    if tool == "equiv":
        qcec_timeout = kwargs.pop("qcec_timeout", None)
        if qcec_timeout is not None:
            kwargs["timeout"] = qcec_timeout
        elif timeout is not None and isinstance(timeout, (int, float)) and not isinstance(timeout, bool) \
                and timeout > 0:
            kwargs["timeout"] = inner_timeout(float(timeout))
    if timeout is not None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0 \
                or timeout != timeout or timeout == float("inf"):
            from qassert.result import input_error

            rejected = input_error(tool, f"timeout must be a positive number of seconds, got {timeout!r}",
                                   hint="Pass e.g. timeout=60, or None for no limit.")
            rejected.details["engine"] = _no_engine("the timeout argument was rejected before the check ran")
            return rejected
        timeout = float(timeout)
    from qassert.convert import convert_args

    # Cirq / PennyLane circuits are converted here, so the size estimate and the worker see Qiskit.
    converted, rejected = convert_args(tool, *args, *kwargs.values())
    if rejected is not None:
        rejected.details["engine"] = _no_engine("a Cirq / PennyLane input could not be converted to Qiskit")
        return rejected
    args, kwargs = converted[:len(args)], dict(zip(kwargs, converted[len(args):]))
    if timeout is None or not sys.executable or (
        is_small(args, kwargs, max_qubits=inline_max_qubits, max_ops=inline_max_ops)
        and not _many_checks(tool, args, kwargs)
        and not _slow_proof(tool, args, kwargs)
    ):
        return _call_inline(name, args, kwargs)

    reason = None
    for qasm in (False, True):
        try:
            payload = _encode(args, kwargs, qasm)
            engines = _runtime_engines()
        except _Unsendable as exc:
            reason = str(exc)
            continue
        status, value, elapsed = _run_worker(name, payload, timeout, engines)
        if status == "decode_error":
            reason = value
            continue
        if status == "timeout":
            return timeout_result(tool, timeout, timeout_source, elapsed)
        if status == "ok":
            return value
        if status == "dict":
            return _result_from_dict(value)
        if status == "exc":
            raise value
        # crash: the worker died without answering (killed by the OS, out of memory, ...)
        from qassert.result import CheckResult

        return CheckResult(tool, "error", f"check worker failed: {value}", confidence="none",
                           details={"worker_error": value,
                                    "engine": _no_engine("the worker process failed before it returned a result")})
    # Inputs cannot be sent to a worker process: run here, without the limit, and say so.
    result = _call_inline(name, args, kwargs)
    result.details["timeout_enforced"] = False
    result.details["timeout_not_enforced_reason"] = f"inputs could not be sent to a worker process: {reason}"
    return result


if __name__ == "__main__":  # pragma: no cover
    # Run the copy imported as ``qassert._deadline`` so pickled helper classes match.
    from qassert._deadline import _worker_main as _main

    sys.exit(_main())
