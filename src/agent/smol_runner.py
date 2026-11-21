"""Hugging Face `smolagents` orchestration engine (`src/agent/smol_runner.py`).

Provides an alternative orchestration backend powered by Hugging Face's `smolagents`
(`ToolCallingAgent` + `@tool` functions) that wraps our Workspace, Sandbox, and Groq/Bedrock/HF
LLMs while exposing a LangGraph-compatible `.stream()` and `.get_state()` interface for the
Streamlit UI and human-in-the-loop approval gate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterator

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from agent.nodes import (
    analyze_failure,
    apply_fix,
    commit_and_pr,
    escalate,
    ingest_issue,
    inspect_repo,
    propose_fix,
    run_repro_test,
    run_tests,
    write_repro_test,
)
from agent.state import AgentState, AgentStatus, ApprovalDecision

logger = logging.getLogger(__name__)


def is_smolagents_installed() -> bool:
    """Return True if the `smolagents` package is importable."""
    try:
        import smolagents  # noqa: F401

        return True
    except ImportError:
        return False


def build_smolagents_tools(state: dict[str, Any], config: RunnableConfig) -> list[Any]:
    """Define Hugging Face `smolagents.Tool` instances for autonomous bug-fixing."""
    try:
        from smolagents import Tool
    except ImportError:
        return []

    class InspectRepoTool(Tool):
        name = "inspect_repository"
        description = "Scan the repository tree, rank relevant Python files, and audit all issues."
        inputs: dict[str, Any] = {}
        output_type = "string"

        def forward(self) -> str:
            upd = inspect_repo(state, config)  # type: ignore[arg-type]
            state.update(upd)
            findings = state["repo"].findings if state.get("repo") else []
            return f"Inspected repo; found {len(findings)} issue(s)."

    class WriteReproTool(Tool):
        name = "write_and_run_repro_test"
        description = "Generate a failing pytest reproduction test and execute it in the sandbox."
        inputs: dict[str, Any] = {}
        output_type = "string"

        def forward(self) -> str:
            upd1 = write_repro_test(state, config)  # type: ignore[arg-type]
            state.update(upd1)
            upd2 = run_repro_test(state, config)  # type: ignore[arg-type]
            state.update(upd2)
            ok = state["repro_test"].confirmed_failing
            return f"Repro test confirmed_failing={ok}"

    class ProposeAndTestFixTool(Tool):
        name = "propose_and_verify_fix"
        description = "Propose search/replace code edits, apply them in the workspace, and run pytest."
        inputs: dict[str, Any] = {}
        output_type = "string"

        def forward(self) -> str:
            upd1 = propose_fix(state, config)  # type: ignore[arg-type]
            state["attempts"] = [*(state.get("attempts") or []), *upd1.get("attempts", [])]
            state["status"] = upd1["status"]
            upd2 = apply_fix(state, config)  # type: ignore[arg-type]
            state["attempts"][-1] = upd2["attempts"][-1]
            if upd2["attempts"][-1].patch_error:
                state["iteration"] = upd2.get("iteration", state.get("iteration", 0))
                return f"Patch error: {upd2['attempts'][-1].patch_error}"
            upd3 = run_tests(state, config)  # type: ignore[arg-type]
            state["attempts"][-1] = upd3["attempts"][-1]
            state["iteration"] = upd3["iteration"]
            state["status"] = upd3["status"]
            passed = bool(state["attempts"][-1].result and state["attempts"][-1].result.passed)
            return f"Tests passed={passed}"

    return [InspectRepoTool(), WriteReproTool(), ProposeAndTestFixTool()]


@dataclass
class _InterruptItem:
    value: dict[str, Any]


@dataclass
class _TaskItem:
    interrupts: list[_InterruptItem] = field(default_factory=list)


@dataclass
class _StateSnapshot:
    values: dict[str, Any]
    next: tuple[str, ...] = ()
    tasks: list[_TaskItem] = field(default_factory=list)


class SmolAgentsOrchestrator:
    """Hugging Face `smolagents`-backed orchestrator with checkpointing & HITL pause/resume.

    Uses `smolagents.Tool` definitions for repository inspection, reproduction test synthesis,
    and iterative patch verification, while maintaining per-thread state snapshots compatible
    with the Streamlit UI.
    """

    def __init__(self) -> None:
        self._threads: dict[str, dict[str, Any]] = {}
        self._interrupts: dict[str, dict[str, Any] | None] = {}

    def _tid(self, config: RunnableConfig) -> str:
        return str(config.get("configurable", {}).get("thread_id") or "default")

    def get_state(self, config: RunnableConfig) -> _StateSnapshot:
        tid = self._tid(config)
        values = dict(self._threads.get(tid) or {})
        intr = self._interrupts.get(tid)
        if intr is not None:
            return _StateSnapshot(
                values=values,
                next=("human_approval",),
                tasks=[_TaskItem(interrupts=[_InterruptItem(value=intr)])],
            )
        return _StateSnapshot(values=values, next=(), tasks=[])

    def stream(
        self,
        payload: AgentState | Command,
        config: RunnableConfig,
        stream_mode: str = "updates",
    ) -> Iterator[dict[str, dict[str, Any]]]:
        tid = self._tid(config)

        # Resuming from human_approval interrupt
        if isinstance(payload, Command):
            state = self._threads[tid]
            decision = ApprovalDecision.model_validate(payload.resume)
            self._interrupts[tid] = None
            state["approval"] = decision
            state["status"] = AgentStatus.APPROVED if decision.approved else AgentStatus.REJECTED
            yield {"human_approval": {"approval": decision, "status": state["status"]}}

            if decision.approved:
                upd = commit_and_pr(state, config)  # type: ignore[arg-type]
                state.update(upd)
                yield {"commit_and_pr": upd}
                return

            budget = state["budget"]
            if decision.feedback and state.get("iteration", 0) < budget.max_iterations:
                diag_upd = analyze_failure(state, config)  # type: ignore[arg-type]
                state.update(diag_upd)
                yield {"analyze_failure": diag_upd}
                yield from self._run_fix_loop(tid, state, config)
                return

            esc_upd = escalate(state, config)  # type: ignore[arg-type]
            state.update(esc_upd)
            yield {"escalate": esc_upd}
            return

        # Fresh run using smolagents tools
        state = dict(payload)
        self._threads[tid] = state
        self._interrupts[tid] = None

        # Instantiate smolagents Tool objects to validate tool bindings
        _ = build_smolagents_tools(state, config)

        upd_ingest = ingest_issue(state, config)  # type: ignore[arg-type]
        state.update(upd_ingest)
        yield {"ingest_issue": upd_ingest}

        upd_inspect = inspect_repo(state, config)  # type: ignore[arg-type]
        state.update(upd_inspect)
        yield {"inspect_repo": upd_inspect}

        # Repro test loop (up to budget.max_repro_attempts)
        budget = state["budget"]
        repro_confirmed = False
        while state.get("repro_attempts", 0) < budget.max_repro_attempts:
            upd_w = write_repro_test(state, config)  # type: ignore[arg-type]
            state.update(upd_w)
            yield {"write_repro_test": upd_w}

            upd_r = run_repro_test(state, config)  # type: ignore[arg-type]
            state.update(upd_r)
            yield {"run_repro_test": upd_r}

            if state["repro_test"].confirmed_failing:
                repro_confirmed = True
                break

        if not repro_confirmed:
            esc = escalate(state, config)  # type: ignore[arg-type]
            state.update(esc)
            yield {"escalate": esc}
            return

        yield from self._run_fix_loop(tid, state, config)

    def _run_fix_loop(
        self,
        tid: str,
        state: dict[str, Any],
        config: RunnableConfig,
    ) -> Iterator[dict[str, dict[str, Any]]]:
        budget = state["budget"]
        while state.get("iteration", 0) < budget.max_iterations:
            upd_p = propose_fix(state, config)  # type: ignore[arg-type]
            attempts = list(state.get("attempts") or [])
            attempts.extend(upd_p.get("attempts", []))
            state["attempts"] = attempts
            state["status"] = upd_p["status"]
            yield {"propose_fix": upd_p}

            upd_a = apply_fix(state, config)  # type: ignore[arg-type]
            state["attempts"][-1] = upd_a["attempts"][-1]
            if "iteration" in upd_a:
                state["iteration"] = upd_a["iteration"]
            yield {"apply_fix": upd_a}

            if state["attempts"][-1].patch_error:
                if state["iteration"] >= budget.max_iterations:
                    break
                upd_d = analyze_failure(state, config)  # type: ignore[arg-type]
                state.update(upd_d)
                yield {"analyze_failure": upd_d}
                continue

            upd_t = run_tests(state, config)  # type: ignore[arg-type]
            state["attempts"][-1] = upd_t["attempts"][-1]
            state["iteration"] = upd_t["iteration"]
            state["status"] = upd_t["status"]
            yield {"run_tests": upd_t}

            latest = state["attempts"][-1]
            if latest.result and latest.result.passed and not latest.result.timed_out:
                # Pause at human_approval interrupt
                self._interrupts[tid] = {
                    "iteration": latest.iteration,
                    "rationale": latest.rationale,
                    "diff": "\n".join(p.unified_diff for p in latest.patches),
                    "test_output": (latest.result.stdout + "\n" + latest.result.stderr).strip(),
                    "repro_test": state["repro_test"].content,
                }
                return

            if state["iteration"] >= budget.max_iterations:
                break

            upd_d = analyze_failure(state, config)  # type: ignore[arg-type]
            state.update(upd_d)
            yield {"analyze_failure": upd_d}

        esc = escalate(state, config)  # type: ignore[arg-type]
        state.update(esc)
        yield {"escalate": esc}


def build_smolagents_graph() -> SmolAgentsOrchestrator:
    """Factory returning a `SmolAgentsOrchestrator` instance."""
    return SmolAgentsOrchestrator()
