"""Running a check through the engine system.

``run(tool, engine, body)`` is the single entry used by ``assert_state``,
``equiv`` and ``trace``. It validates the ``engine`` argument, gives the check
(``body``) a :class:`Session` to select engines with, applies the verdict rule
(:func:`qassert.engines.verdict.decide`) to what the check returns and records
``details.engine``. ``engine="cross-check"`` runs the check with two
independent engines and compares the verdicts.

This module imports nothing heavy.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from qassert.engines import registry, select
from qassert.engines.base import PROOF_OPERATIONS, Engine, EngineUnsupported, guarantee_rank
from qassert.engines.select import Candidate, Strategy
from qassert.engines.verdict import decide
from qassert.result import CheckResult, Finding

AUTO = "auto"
CROSS_CHECK = "cross-check"


class EngineRefused(Exception):
    """The requested engine cannot run this input (becomes verdict "error" with QA906)."""

    def __init__(self, message: str, hint: str, data: dict[str, Any]) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.data = data


class EngineFailure(Exception):
    """A third-party engine raised while running an operation (becomes verdict "error" with QA906)."""

    def __init__(self, engine: str, operation: str, error: BaseException) -> None:
        super().__init__(f"engine '{engine}' failed in {operation}(): {type(error).__name__}: {error}")
        self.engine = engine
        self.operation = operation
        self.error = error


#: A dense result of an engine that reports no error bound must be normalised (a statevector) or
#: have normalised columns (a unitary) to within this; with a bound, to within the bound plus this.
NORM_TOLERANCE = 1e-9


class _Guarded:
    """Proxy for a third-party engine.

    Any exception of an operation other than :class:`EngineUnsupported`, and a
    result that is not what the operation must return (wrong type or shape,
    non-finite entries, a statevector that is not normalised, trajectory items
    that are not the circuit's operations in order), is reported as an
    :class:`EngineFailure` (verdict "error", QA906) instead of escaping the
    check as a traceback or deciding it. ``weaker`` is called when a result
    carries a non-zero error bound (``Bounded``): that result is ``bounded``
    whatever the engine declares.
    """

    def __init__(self, engine: Engine, weaker: Callable[[], None] | None = None) -> None:
        object.__setattr__(self, "_engine", engine)
        object.__setattr__(self, "_weaker", weaker)

    def _note(self, result: Any) -> None:
        from qassert.engines.base import Bounded

        if isinstance(result, Bounded) and not result.error_bound == 0 and self._weaker is not None:
            self._weaker()

    def __getattr__(self, attr: str) -> Any:
        value = getattr(self._engine, attr)
        if attr.startswith("_") or not callable(value) or attr in ("supports", "guarantee", "describe", "estimate"):
            return value
        engine = self._engine

        def guarded(step: Callable[[], Any]) -> Any:
            try:
                return step()
            except (EngineUnsupported, EngineFailure, StopIteration):
                raise
            except Exception as exc:  # noqa: BLE001
                raise EngineFailure(engine.name, attr, exc) from exc

        def call(*args: Any, **kwargs: Any) -> Any:
            result = guarded(lambda: value(*args, **kwargs))
            prepared = args[0] if args else None
            width = getattr(prepared, "num_qubits", None)
            if attr == "trajectory":
                iterator = guarded(lambda: iter(result))
                expected = list(getattr(prepared, "ops", []) or [])

                def steps() -> Any:
                    count = 0
                    while True:
                        try:
                            item = guarded(lambda: next(iterator))
                        except StopIteration:
                            guarded(lambda: _check_trajectory_end(count, len(expected)))
                            return
                        guarded(lambda: _check_trajectory_item(item, count, expected, width))
                        self._note(item[1])
                        count += 1
                        yield item

                return steps()
            if attr in ("statevector", "unitary") and args:
                from_zero = attr == "unitary" or (len(args) < 2 and kwargs.get("initial") is None) or (
                    len(args) >= 2 and args[1] is None
                )
                guarded(lambda: _check_shape(result, attr, width, normalised=from_zero))
            elif attr == "equivalence":
                guarded(lambda: _check_outcome(result))
            self._note(result)
            return result

        return call


def _check_shape(result: Any, operation: str, num_qubits: int | None, *, normalised: bool = True) -> None:
    """Raise when a dense result is not an array of the right shape with finite entries and unit norm
    (``normalised``: a statevector from |0...0>, or the columns of a unitary)."""
    import numpy as np

    from qassert.engines.base import unwrap

    value, bound = unwrap(result)
    if num_qubits is None:
        return
    dim = 2 ** int(num_qubits)
    expected = (dim,) if operation == "statevector" else (dim, dim)
    array = np.asarray(value)
    if array.shape != expected:
        raise ValueError(f"{operation}() returned shape {array.shape}, expected {expected}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{operation}() returned NaN or infinite entries")
    if not normalised:
        return
    norms = np.linalg.norm(array, axis=0)
    worst = float(np.max(np.abs(norms - 1.0)))
    if not worst <= bound + NORM_TOLERANCE:
        what = "a statevector of norm" if operation == "statevector" else "a matrix with a column of norm"
        raise ValueError(
            f"{operation}() returned {what} {float(norms.flat[int(np.argmax(np.abs(norms - 1.0)))]):.12g}, "
            f"not 1 (reported error bound: {bound:g})"
        )


def _check_trajectory_item(item: Any, position: int, expected: list[Any], num_qubits: int | None) -> None:
    if not isinstance(item, tuple) or len(item) != 2:
        raise ValueError(f"trajectory() yielded {type(item).__name__}, expected a pair (op, statevector)")
    if position >= len(expected) or item[0] is not expected[position]:
        raise ValueError(f"trajectory() item {position} is not operation {position} of the circuit")
    _check_shape(item[1], "statevector", num_qubits)


def _check_trajectory_end(count: int, expected: int) -> None:
    if count != expected:
        raise ValueError(f"trajectory() yielded {count} states for {expected} operations")


def _check_outcome(result: Any) -> None:
    from qassert.engines.base import EquivalenceOutcome

    if not isinstance(result, EquivalenceOutcome) or not isinstance(result.criterion, str):
        raise ValueError(f"equivalence() returned {result!r}, expected an EquivalenceOutcome")


class Choice:
    """The engine selected for a check: ``engine`` runs ``operation`` at ``guarantee``.

    ``guarantee`` is the declared one. ``weakened`` becomes True when the engine returns a result
    with a non-zero error bound: a single result can be weaker than the declaration, never stronger.
    """

    def __init__(self, candidate: Candidate) -> None:
        self.candidate = candidate
        engine = candidate.engine
        self.name: str = engine.name
        self.operation: str = candidate.operation
        self.guarantee: str = candidate.guarantee
        self.weakened = False
        self.engine: Any = engine if registry.source(engine.name) == "builtin" else _Guarded(engine, self._weaker)

    def _weaker(self) -> None:
        self.weakened = True

    def effective_guarantee(self) -> str:
        """The declared guarantee, or ``bounded`` when a result came with an error bound and the
        declaration is stronger."""
        if self.weakened and guarantee_rank(self.guarantee) < guarantee_rank("bounded"):
            return "bounded"
        return self.guarantee


class Session:
    """What one run of a check knows about engines.

    The check calls :meth:`select` at the point where it knows what has to be
    computed. It may call :meth:`back` when the verdict rests on something
    other than the selected engine's declared guarantee (a weaker result of
    that engine, or an exact post-check), and :meth:`evidence` to report the
    numbers a ``bounded`` engine needs.
    """

    def __init__(self, tool: str, requested: str = AUTO, *, mode: str | None = None, collect_all: bool = False,
                 budget: float | None = None) -> None:
        self.tool = tool
        self.requested = requested
        self.forced = requested not in (AUTO, CROSS_CHECK)
        self.mode = mode or ("forced" if self.forced else "auto")
        self.collect_all = collect_all
        self.budget = select.auto_budget() if budget is None else budget
        self.choice: Choice | None = None
        self.evaluation: select.Evaluation | None = None
        #: with ``collect_all``: every candidate of every strategy, `auto`-only width limits ignored
        self.pool: select.Evaluation | None = None
        self.reason: str = "no engine was run"
        self._backing: tuple[str, str | None] | None = None
        self._evidence: dict[str, float | None] = {}
        #: proof engines that were run for this check and did not decide: ``{name, operation, reason}``
        self.undecided: list[dict[str, Any]] = []

    # ---- used by the checks

    def select(self, strategies: Sequence[Strategy], *, only: str | None = None,
               last_resort: bool = False) -> Choice | None:
        """Choose the engine for one of ``strategies`` (most informative first).

        Returns None when ``auto`` finds no engine that supports the input: the
        check then reports that itself (typically "inconclusive", QA902).
        Raises :class:`EngineRefused` when a forced engine cannot run it.
        A later call replaces the choice of an earlier one. ``only`` restricts
        ``auto`` to the strategies of that operation (the pool of a cross-check
        still holds every strategy). Engines recorded by :meth:`retry` are not
        chosen again. ``last_resort``: ``auto`` chooses among the engines it keeps
        for the end (``Capability.auto_last_resort``) instead of the others; a
        check passes it when nothing else has decided.
        """
        engines = [registry.get(name) for name in registry.names()]
        self._backing = None
        self._evidence = {}
        tried = [entry["name"] for entry in self.undecided]
        if self.forced:
            evaluation = select.evaluate(strategies, engines, respect_auto_limit=False)
            candidate = select.choose_forced(evaluation, self.requested)
            self.evaluation = evaluation
            if candidate is None:
                self.choice = None
                raise self._refusal(strategies, evaluation)
            self.reason = f"engine '{candidate.name}' was requested; it runs '{candidate.operation}'"
        else:
            evaluation = select.evaluate(
                strategies, engines, respect_auto_limit=True, budget=self.budget,
                stop_at_first=not self.collect_all, only=only, without=tried, last_resort=last_resort,
            )
            self.evaluation = evaluation
            if self.collect_all:
                self.pool = select.evaluate(strategies, engines, respect_auto_limit=False, budget=self.budget,
                                            respect_auto_cost=True)
            candidate = select.choose_auto(evaluation)
            if candidate is None:
                self.choice = None
                self.reason = "no engine supports this input: " + (
                    "; ".join(f"{r.name}: {r.reason}" for r in evaluation.rejections) or "no engine offers "
                    + " or ".join(f"'{s.operation}'" for s in strategies)
                )
                return None
            rivals = [c for c in evaluation.candidates if c.strategy == candidate.strategy and c is not candidate]
            self.reason = _auto_reason(candidate, rivals)
        self.choice = Choice(candidate)
        return self.choice

    def retry(self, strategies: Sequence[Strategy], reason: str, *, only: str | None = None) -> Choice | None:
        """The selected (proof) engine did not decide: record that and choose again without it.

        Returns the next choice, or None when there is none. A forced engine has no
        successor: None is returned and the choice stays (the check reports
        "inconclusive" for that engine).
        """
        choice = self.choice
        if choice is not None:
            self.undecided.append({"name": choice.name, "operation": choice.operation, "reason": str(reason)[:500]})
        if self.forced:
            # nothing was proved: the engine's declared guarantee backs no result of this check
            self.back("heuristic", by="the proof engine did not decide")
            return None
        return self.select(strategies, only=only)

    def snapshot(self) -> tuple[Any, ...]:
        """The selection as it stands, for :meth:`restore` (a check that tries a proof engine after its own
        engine did not decide puts the first selection back when the proof engine does not decide either)."""
        return (self.choice, self.evaluation, self.pool, self.reason, self._backing, dict(self._evidence))

    def restore(self, saved: tuple[Any, ...]) -> None:
        self.choice, self.evaluation, self.pool, self.reason, self._backing, self._evidence = saved

    def back(self, guarantee: str, by: str | None = None) -> None:
        """State the guarantee of the result the verdict rests on (``by`` names what produced it)."""
        guarantee_rank(guarantee)
        self._backing = (guarantee, by)

    def evidence(self, *, atol: float | None = None, distance: float | None = None,
                 error_bound: float | None = None) -> None:
        """Report the tolerance, the measured distance and the engine's error bound (same norm)."""
        self._evidence = {"atol": atol, "distance": distance, "error_bound": error_bound}

    # ---- used by run()

    def guarantee(self) -> str | None:
        """Guarantee of the engine result that backs the verdict (None: no engine ran)."""
        if self._backing is not None:
            return self._backing[0]
        return None if self.choice is None else self.choice.effective_guarantee()

    def describe(self) -> dict[str, Any]:
        """The ``details.engine`` record."""
        choice = self.choice
        info: dict[str, Any] = {
            "name": None if choice is None else choice.name,
            "version": None if choice is None else choice.candidate.engine.version,
            "guarantee": self.guarantee(),
            "operation": None if choice is None else choice.operation,
        }
        if self._backing is not None and self._backing[1]:
            info["backed_by"] = self._backing[1]
        if self._evidence.get("error_bound"):
            info["error_bound"] = self._evidence["error_bound"]
        selection: dict[str, Any] = {"mode": self.mode, "requested": self.requested, "reason": self.reason}
        if self.evaluation is not None:
            selection["candidates"] = [c.to_dict() for c in sorted(self.evaluation.candidates, key=select.auto_key)]
            if self.evaluation.rejections:
                selection["rejected"] = [r.to_dict() for r in self.evaluation.rejections]
        if self.undecided:
            selection["undecided"] = [dict(entry) for entry in self.undecided]
        info["selection"] = selection
        return info

    def _refusal(self, strategies: Sequence[Strategy], evaluation: select.Evaluation) -> EngineRefused:
        name = self.requested
        operations = [s.operation for s in strategies]
        mine = [r for r in evaluation.rejections if r.name == name]
        usable = sorted({c.name for c in evaluation.candidates})
        if mine:
            why = "; ".join(dict.fromkeys(r.reason for r in mine))
        else:
            offered = sorted(registry.get(name).capabilities)
            why = (
                f"it provides {', '.join(repr(o) for o in offered)}, but this input needs "
                + " or ".join(repr(o) for o in operations)
            )
        message = f"Engine '{name}' cannot handle this input: {why}."
        if usable:
            hint = "Engines that can: " + ", ".join(usable) + ". Use engine='auto' to let qassert choose."
        else:
            hint = "No registered engine can handle this input; engine='auto' reports why."
        data = {
            "engine": name,
            "operations_needed": operations,
            "engines_that_can": usable,
            "rejected": [r.to_dict() for r in evaluation.rejections],
        }
        return EngineRefused(message, hint, data)


def _auto_reason(chosen: Candidate, rivals: list[Candidate]) -> str:
    text = f"'{chosen.name}' runs '{chosen.operation}' with guarantee '{chosen.guarantee}'"
    if not rivals:
        return text + "; no other engine supports this input that way"
    stronger = [c for c in rivals if guarantee_rank(c.guarantee) > guarantee_rank(chosen.guarantee)]
    if len(stronger) == len(rivals):
        return text + ", the strongest among " + ", ".join(sorted({chosen.name} | {c.name for c in rivals}))
    tied = sorted(c.name for c in rivals if c.guarantee == chosen.guarantee)
    return text + f"; tie on guarantee with {', '.join(tied)} broken by lower estimated cost, then built-in first, then by name"


# --------------------------------------------------------------------------- entry points


def _engine_error(tool: str, exc: EngineRefused) -> CheckResult:
    return CheckResult(
        tool,
        "error",
        exc.message,
        confidence="none",
        findings=[Finding("QA906", exc.message, hint=exc.hint, data=exc.data)],
    )


def _failure_error(tool: str, exc: EngineFailure) -> CheckResult:
    message = f"Engine '{exc.engine}' failed while running {exc.operation}(): {type(exc.error).__name__}: {exc.error}"
    return CheckResult(
        tool,
        "error",
        message,
        confidence="none",
        findings=[
            Finding(
                "QA906",
                message,
                hint="This is a fault in the engine, not in the circuit. Use engine='auto' or a built-in engine, "
                "and report it to the engine's author.",
                data={"engine": exc.engine, "operation": exc.operation, "exception": type(exc.error).__name__},
            )
        ],
    )


def _run_body(session: Session, body: Callable[[Session], CheckResult]) -> CheckResult:
    try:
        return body(session)
    except EngineRefused as exc:
        session.choice = None
        session._backing = None
        session.reason = exc.message
        return _engine_error(session.tool, exc)
    except EngineFailure as exc:
        session.choice = None
        session._backing = None
        session.reason = str(exc)
        return _failure_error(session.tool, exc)


def finalize(result: CheckResult, session: Session) -> CheckResult:
    """Apply the verdict rule to ``result`` and record ``details.engine``."""
    decision = decide(result.verdict, result.confidence, session.guarantee(), **session._evidence)
    if decision.changed:
        was = result.verdict
        name = session.choice.name if session.choice is not None else None
        if decision.verdict == "error":
            message = f"Internal error in qassert: {decision.reason}. Please report this."
            finding = Finding("QA908", message, data={"verdict_before": was})
        else:
            message = f"Not decided: {decision.reason}."
            finding = Finding(
                "QA908",
                message,
                severity="warning",
                hint="Use an engine with a stronger guarantee (engine='auto' prefers them), a larger atol, or a "
                "smaller instance.",
                data={"engine": name, "guarantee": session.guarantee(), "verdict_before": was, **session._evidence},
            )
        result.summary = f"{message} (The engine's own comparison said: {result.summary})"
        result.findings = [finding] + list(result.findings)
        result.verdict = decision.verdict  # type: ignore[assignment]
    result.confidence = decision.confidence  # type: ignore[assignment]
    result.details["engine"] = session.describe()
    return result


def undecided_result(tool: str, engine: str, reason: str, metrics: dict[str, Any], details: dict[str, Any],
                     findings: Sequence[Finding] = ()) -> CheckResult:
    """The result of a check whose (forced) proof engine did not decide: "inconclusive", QA908."""
    message = f"Engine '{engine}' did not decide the check: {reason}."
    finding = Finding(
        "QA908",
        message,
        severity="warning",
        hint="A proof engine reports pass or fail only when its method proves it. Use engine='auto' to let "
        "qassert try the other engines.",
        data={"engine": engine, "reason": reason},
    )
    return CheckResult(tool, "inconclusive", message, confidence="none", metrics=metrics,
                       findings=[finding] + list(findings), details=details)


def no_engine(result: CheckResult, reason: str, requested: str | None = None) -> CheckResult:
    """Record ``details.engine`` on a result no engine was involved in."""
    selection: dict[str, Any] = {"mode": "none", "reason": reason}
    if requested is not None:
        selection["requested"] = requested
    result.details["engine"] = {"name": None, "version": None, "guarantee": None, "operation": None,
                                "selection": selection}
    return result


def _request_error(tool: str, engine: Any) -> CheckResult | None:
    """QA904 result for an ``engine`` argument that names nothing usable (None when it is fine)."""
    from qassert.result import input_error

    if not isinstance(engine, str):
        return input_error(
            tool, f"engine must be a string, got {engine!r}",
            hint="Use 'auto', 'cross-check' or one of: " + ", ".join(registry.names()) + ".",
        )
    if engine in (AUTO, CROSS_CHECK):
        return None
    try:
        registry.get(engine)
    except registry.EngineNotFound as exc:
        hint = "Use 'auto', 'cross-check' or one of: " + ", ".join(registry.names()) + "."
        failed = [f for f in registry.available(details=True) if f.get("status") == "error" and f.get("name") == engine]
        if failed:
            hint += f" An engine of that name failed to load: {failed[0].get('error')}"
        text = f"unknown engine {engine!r}" if exc.reason is None else str(exc)
        return input_error(tool, text, hint=hint)
    return None


def run(tool: str, engine: Any, body: Callable[[Session], CheckResult]) -> CheckResult:
    """Run check ``body`` with the requested engine and return its final result."""
    problem = _request_error(tool, engine)
    if problem is not None:
        return no_engine(problem, "the engine argument was rejected", requested=str(engine))
    global _running
    _forget_memories()
    _running += 1
    try:
        if engine == CROSS_CHECK:
            return _cross_check(tool, body)
        session = Session(tool, engine)
        return finalize(_run_body(session, body), session)
    finally:
        _running -= 1
        _forget_memories()


#: Checks in progress (a proof engine may run a check of its own inside one).
_running = 0


def checking() -> bool:
    """True while a check is running. Only then do the proof engines remember a circuit they have read
    (between the estimate and the run): outside a check nothing says when a circuit object was changed."""
    return _running > 0


def _forget_memories() -> None:
    """Empty what the proof engines remember about circuit objects between an estimate and a run: a check
    reads the circuits it is given, also when the same objects were changed since the last check, and
    nothing is kept when it ends."""
    import sys

    module = sys.modules.get("qassert.core._cert11")
    if module is not None:
        module.forget_lowered()


# --------------------------------------------------------------------------- cross-check


def _member(result: CheckResult, session: Session) -> dict[str, Any]:
    info = session.describe()
    return {
        "name": info["name"],
        "version": info["version"],
        "guarantee": info["guarantee"],
        "operation": info["operation"],
        "verdict": result.verdict,
        "confidence": result.confidence,
        "summary": result.summary,
    }


def _cross_check(tool: str, body: Callable[[Session], CheckResult]) -> CheckResult:
    probe = Session(tool, AUTO, mode=CROSS_CHECK, collect_all=True)
    probe.requested = CROSS_CHECK
    first = finalize(_run_body(probe, body), probe)
    if probe.choice is None or probe.pool is None:
        # rejected before any engine ran (bad input), or no engine supports the input
        first.details["engine"]["cross_check"] = {"engines": [], "agree": None, "status": "not_run"}
        return first
    auto_name = probe.choice.name
    # A proof engine may not decide. One that did not is not a member of the pair: the next candidate takes
    # its place (the ones `auto` already tried are left out from the start).
    skipped = {entry["name"] for entry in probe.undecided}
    done: dict[str, tuple[CheckResult, Session]] = {}
    replaced: list[dict[str, Any]] = [dict(entry) for entry in probe.undecided]
    # A proof engine that `auto` chose and that decided is a member: its proof is not set aside for the
    # results of two other engines. (Where no proof engine decided, the pair is what it was without them.)
    lead = None
    if probe.choice.operation in PROOF_OPERATIONS and first.verdict in ("pass", "fail"):
        lead = (auto_name, probe.choice.operation)
    while True:
        one, two = select.choose_pair(probe.pool, without=skipped, lead=lead)
        if one is None:
            # every candidate was a proof engine that did not decide
            first.details["engine"]["cross_check"] = {"engines": [], "agree": None, "status": "not_run",
                                                      "undecided": replaced}
            return first
        if two is None:
            break
        runs: list[tuple[CheckResult, Session]] = []
        again = False
        for candidate in (one, two):
            if candidate.name == auto_name and candidate.operation == probe.choice.operation:
                runs.append((first, probe))
                continue
            if candidate.name not in done:
                session = Session(tool, candidate.name, mode=CROSS_CHECK)
                done[candidate.name] = (finalize(_run_body(session, body), session), session)
            result, session = done[candidate.name]
            if candidate.operation in PROOF_OPERATIONS and result.verdict == "inconclusive":
                skipped.add(candidate.name)
                replaced.append({"name": candidate.name, "operation": candidate.operation,
                                 "reason": result.summary[:500]})
                again = True
                break
            runs.append((result, session))
        if not again:
            break

    if two is None:
        engine_info = first.details["engine"]
        engine_info["cross_check"] = {"engines": [_member(first, probe)], "agree": None, "status": "single_engine"}
        if replaced:
            engine_info["cross_check"]["undecided"] = replaced
        if first.verdict == "error":
            return first
        others = sorted({c.name for c in probe.pool.candidates} - {auto_name})
        why = (
            f"the other engine(s) that support it ({', '.join(others)}) share its implementation"
            + (" or did not decide" if replaced else "")
            if others
            else "no other engine supports it"
        )
        message = (
            f"Cross-check not possible: only engine '{auto_name}' can check this input independently ({why}). "
            f"Its own result was '{first.verdict}': {first.summary}"
        )
        finding = Finding(
            "QA908",
            message,
            severity="warning",
            hint=f"Use engine='auto' (or engine='{auto_name}') to accept the single engine's result.",
            data={"engine": auto_name, "verdict": first.verdict, "confidence": first.confidence},
        )
        first.verdict = "inconclusive"
        first.confidence = "none"
        first.summary = message
        first.findings = [finding] + list(first.findings)
        return first

    # report on the result of the engine `auto` would have used when it is one of the two
    order = sorted(range(2), key=lambda i: (runs[i][1] is not probe, i))
    (primary, primary_session), (secondary, secondary_session) = runs[order[0]], runs[order[1]]
    members = [_member(primary, primary_session), _member(secondary, secondary_session)]
    verdicts = (primary.verdict, secondary.verdict)
    engine_info = primary.details["engine"]
    engine_info["selection"]["mode"] = CROSS_CHECK
    engine_info["selection"]["requested"] = CROSS_CHECK
    engine_info["selection"]["reason"] = (
        f"cross-check of the two strongest independent engines that support this input: "
        f"'{members[0]['name']}' ({members[0]['guarantee']}) and '{members[1]['name']}' ({members[1]['guarantee']})"
    )
    block: dict[str, Any] = {"engines": members, "agree": verdicts[0] == verdicts[1], "status": "run"}
    if replaced:
        block["undecided"] = replaced
    engine_info["cross_check"] = block

    if set(verdicts) == {"pass", "fail"}:
        message = (
            f"Engines disagree: '{members[0]['name']}' says {members[0]['verdict']}, "
            f"'{members[1]['name']}' says {members[1]['verdict']}. This is a bug in qassert or in an engine, "
            "not a property of the circuit."
        )
        block["status"] = "disagreement"
        details = dict(primary.details)
        return CheckResult(
            tool,
            "error",
            message,
            confidence="none",
            metrics=primary.metrics,
            findings=[
                Finding(
                    "QA907",
                    message,
                    hint="Please report the circuits and both results. Do not rely on either verdict.",
                    data={"results": [_stripped(primary), _stripped(secondary)]},
                )
            ],
            details=details,
        )
    if verdicts[0] == verdicts[1]:
        if primary.verdict in ("pass", "fail"):
            primary.summary += f" (cross-checked: engines '{members[0]['name']}' and '{members[1]['name']}' agree)"
        return primary
    # one engine decided, the other did not
    block["status"] = "incomplete"
    message = (
        f"Cross-check incomplete: '{members[0]['name']}' says {members[0]['verdict']} ({members[0]['summary']}) "
        f"but '{members[1]['name']}' says {members[1]['verdict']} ({members[1]['summary']})"
    )
    finding = Finding(
        "QA908",
        message,
        severity="warning",
        hint="A cross-check passes or fails only when both engines decide and agree. Use engine='auto' to accept "
        "one engine's result.",
        data={"engines": members},
    )
    primary.verdict = "inconclusive"
    primary.confidence = "none"
    primary.summary = message
    primary.findings = [finding] + list(primary.findings) + [
        f for f in secondary.findings if f.code in ("QA906", "QA901", "QA902", "QA903", "QA905", "QA908")
    ]
    return primary


def _stripped(result: CheckResult) -> dict[str, Any]:
    """A result as a dict, without the bulky per-step details."""
    data = result.to_dict()
    details = data.get("details")
    if isinstance(details, dict) and "steps" in details:
        details = dict(details)
        details["steps"] = f"<{len(details['steps'])} steps omitted>"
        data["details"] = details
    return data
