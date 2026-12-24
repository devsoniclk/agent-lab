"""
agent_lab.eval: Autonomous OSS benchmark and LLM code evaluation pipeline.
Implements Pass@k estimators, deterministic AST syntax checking,
trajectory tool-use scoring (precision/recall/F1, loops, sequence rules),
and statistical confidence intervals.
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess  # nosec B404 - runs candidates in a child interpreter on purpose
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class BenchmarkTask:
    """A benchmark coding task with evaluation unit tests."""
    task_id: str
    prompt: str
    entry_point: str
    test_code: str
    canonical_solution: Optional[str] = None
    tags: List[str] = field(default_factory=list)


class StatisticalInterval:
    """Statistical bounds and confidence intervals for stochastic evaluation metrics."""

    @staticmethod
    def wilson_score_interval(
        successes: int,
        trials: int,
        confidence: float = 0.95,
    ) -> Tuple[float, float]:
        """
        Calculate the Wilson score confidence interval for a binomial proportion.
        Zero external dependencies, robust even with small sample sizes.
        """
        if trials <= 0:
            return (0.0, 0.0)
        if successes < 0 or successes > trials:
            raise ValueError(f"successes={successes} must be between 0 and trials={trials}")

        if not 0.0 < confidence < 1.0:
            raise ValueError(f"confidence={confidence} must be between 0 and 1")

        # Two-tailed standard normal quantile for the requested level
        z = NormalDist().inv_cdf(0.5 + confidence / 2.0)

        p = successes / trials
        denominator = 1.0 + (z ** 2) / trials
        center = p + (z ** 2) / (2.0 * trials)
        std_err = math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * trials)) / trials)

        lower = max(0.0, (center - z * std_err) / denominator)
        upper = min(1.0, (center + z * std_err) / denominator)
        return (round(lower, 4), round(upper, 4))


class PassAtKEstimator:
    """Unbiased Pass@k estimator using Chen et al. (2021) iterative formulation."""

    @staticmethod
    def estimate(n: int, c: int, k: int) -> float:
        """
        Calculate unbiased pass@k: 1 - prod_{i=1}^k ((n - c - k + i) / (n - k + i))
        where n = total samples, c = correct samples, k = evaluations.
        """
        if k < 1:
            raise ValueError(f"k={k} must be at least 1")
        if n < k:
            raise ValueError(f"Total samples n={n} must be >= k={k}")
        if c < 0 or c > n:
            raise ValueError(f"Correct samples c={c} must be between 0 and n={n}")

        if n - c < k:
            return 1.0

        # Iterative product to prevent combinatorial overflow
        prob = 1.0
        for i in range(1, k + 1):
            prob *= (n - c - k + i) / (n - k + i)

        return float(1.0 - prob)

    @staticmethod
    def compute_all(n: int, c: int, k_values: List[int]) -> Dict[str, float]:
        """Compute pass@k for all specified k values where k <= n."""
        results: Dict[str, float] = {}
        for k in k_values:
            if k <= n:
                results[f"pass@{k}"] = round(PassAtKEstimator.estimate(n, c, k), 4)
        return results


class ASTVerifier:
    """Deterministic AST-based static syntax parsing and security linting."""

    @staticmethod
    def verify(code: str, expected_entry_point: Optional[str] = None) -> Dict[str, Any]:
        """Verify code syntax, entry point presence, and complexity."""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {
                "valid": False,
                "error": f"SyntaxError at line {e.lineno}: {e.msg}",
                "entry_point_found": False,
                "cyclomatic_complexity": 0,
            }

        # Check entry point presence
        entry_found = False
        if expected_entry_point:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name == expected_entry_point:
                        entry_found = True
                        break

        # Calculate basic cyclomatic complexity
        complexity = 1
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.While, ast.For, ast.ExceptHandler, ast.With)):
                complexity += 1
            elif isinstance(node, ast.BoolOp):
                complexity += len(node.values) - 1

        return {
            "valid": True,
            "error": None,
            "entry_point_found": entry_found if expected_entry_point else True,
            "cyclomatic_complexity": complexity,
        }


class TrajectoryEvaluator:
    """
    Evaluates multi-step tool call trajectories for autonomous agents.
    Calculates Tool-Selection Precision/Recall/F1, sequence ordering adherence,
    repetition/loop detection, and step efficiency.
    """

    @staticmethod
    def evaluate(
        trajectory: List[Dict[str, Any]],
        expected_tools: List[str],
        sequence_rules: Optional[List[Tuple[str, str]]] = None,
        max_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a sequence of tool calls against target expectations.
        - trajectory: list of dicts with at least {"tool": str, ...}
        - expected_tools: list of tool names expected in the trajectory
        - sequence_rules: list of (prerequisite, dependent) tuples
        - max_steps: budget cap for execution steps
        """
        valid_steps = [step for step in trajectory if isinstance(step, dict) and "tool" in step]
        called_tools = [step["tool"] for step in valid_steps]

        # 1. Precision, Recall, F1 via multiset matching
        called_counts = Counter(called_tools)
        expected_counts = Counter(expected_tools)

        overlap = sum((called_counts & expected_counts).values())
        total_called = len(called_tools)
        total_expected = len(expected_tools)

        precision = (overlap / total_called) if total_called > 0 else (1.0 if total_expected == 0 else 0.0)
        recall = (overlap / total_expected) if total_expected > 0 else 1.0

        if precision + recall > 0:
            f1_score = 2.0 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0

        # 2. Sequence ordering rules: prerequisite must appear before dependent
        sequence_violations: List[str] = []
        if sequence_rules:
            for prereq, dep in sequence_rules:
                if dep in called_tools:
                    dep_first_idx = called_tools.index(dep)
                    if prereq not in called_tools:
                        sequence_violations.append(
                            f"Rule violation: '{dep}' called without required prerequisite '{prereq}'"
                        )
                    else:
                        prereq_first_idx = called_tools.index(prereq)
                        if prereq_first_idx > dep_first_idx:
                            sequence_violations.append(
                                f"Order violation: '{prereq}' must be called before '{dep}' (indices {prereq_first_idx} > {dep_first_idx})"
                            )

        # 3. Loop and repetition detection (>= 3 consecutive identical tool calls or identical call signatures)
        loop_detected = False
        loop_details: List[str] = []
        consecutive_same_count = 1
        for i in range(1, len(valid_steps)):
            prev_call = valid_steps[i - 1]
            curr_call = valid_steps[i]
            prev_sig = (prev_call.get("tool"), json.dumps(prev_call.get("args", {}), sort_keys=True))
            curr_sig = (curr_call.get("tool"), json.dumps(curr_call.get("args", {}), sort_keys=True))

            if prev_sig == curr_sig:
                consecutive_same_count += 1
                if consecutive_same_count >= 3 and not loop_detected:
                    loop_detected = True
                    loop_details.append(
                        f"Infinite loop detected: tool '{curr_call.get('tool')}' invoked 3+ times with identical args"
                    )
            else:
                consecutive_same_count = 1

        # 4. Step efficiency
        actual_steps = len(called_tools)
        step_efficiency = round((total_expected / actual_steps), 4) if actual_steps > 0 else 1.0
        exceeded_max = bool(max_steps and actual_steps > max_steps)

        is_valid = (
            len(sequence_violations) == 0
            and not loop_detected
            and not exceeded_max
            and (f1_score > 0.0 or total_expected == 0)
        )

        return {
            "valid": is_valid,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4),
            "called_tools": called_tools,
            "expected_tools": expected_tools,
            "step_count": actual_steps,
            "step_efficiency": step_efficiency,
            "has_loop": loop_detected,
            "loop_details": loop_details,
            "sequence_violations": sequence_violations,
            "exceeded_max_steps": exceeded_max,
        }


class RegressionTracker:
    """Diffs candidate benchmarks against baselines to catch regressions."""

    @staticmethod
    def compare(
        baseline: Dict[str, bool],  # task_id -> passed
        candidate: Dict[str, bool], # task_id -> passed
    ) -> Dict[str, Any]:
        """Compare task outcomes between baseline and candidate benchmark runs."""
        regressions: List[str] = []
        improvements: List[str] = []
        unchanged: List[str] = []

        all_tasks = set(baseline.keys()).union(candidate.keys())

        for task_id in sorted(all_tasks):
            base_passed = baseline.get(task_id, False)
            cand_passed = candidate.get(task_id, False)

            if base_passed and not cand_passed:
                regressions.append(task_id)
            elif not base_passed and cand_passed:
                improvements.append(task_id)
            else:
                unchanged.append(task_id)

        return {
            "has_regressions": len(regressions) > 0,
            "regression_count": len(regressions),
            "regressions": regressions,
            "improvement_count": len(improvements),
            "improvements": improvements,
            "unchanged_count": len(unchanged),
            "total_tasks": len(all_tasks),
        }


# Runs inside a fresh "python -I" child. It reads the candidate and its tests
# from stdin and writes the outcome to the file named in argv[1], so whatever
# the candidate prints cannot be mistaken for a result.
_CANDIDATE_RUNNER = r"""
import json, sys
payload = json.load(sys.stdin)
outcome = {"passed": True, "error": None}
try:
    namespace = {"__name__": "__candidate__"}
    exec(compile(payload["code"], "<candidate>", "exec"), namespace)
    exec(compile(payload["tests"], "<tests>", "exec"), namespace)
except BaseException as exc:
    outcome = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump(outcome, fh)
"""

DEFAULT_CANDIDATE_TIMEOUT = 10.0


def _child_env() -> Dict[str, str]:
    """Only what an interpreter needs to start, so API keys in the parent stay out of reach."""
    keep = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL")
    return {k: os.environ[k] for k in keep if k in os.environ}


def _cpu_limit(seconds: float) -> Optional[Callable[[], None]]:
    """A POSIX CPU-time cap as a backstop to the wall-clock timeout."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    limit = int(math.ceil(seconds)) + 1

    def _apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))

    return _apply


def run_candidate(code: str, tests: str, timeout: float = DEFAULT_CANDIDATE_TIMEOUT) -> Dict[str, Any]:
    """Run candidate code and its tests in a separate interpreter.

    The child runs in isolated mode in an empty temporary directory with a
    minimal environment, and is killed after ``timeout`` seconds. This keeps an
    endless loop, a crash or ``os._exit`` from taking the harness down, and
    keeps the candidate away from the harness's own state. It is not a security
    sandbox: the child still has the user's file system and network access.
    """
    with tempfile.TemporaryDirectory(prefix="agentlab-candidate-") as workdir:
        result_path = os.path.join(workdir, "result.json")
        try:
            proc = subprocess.run(  # nosec B603 - fixed argv, no shell
                [sys.executable, "-I", "-c", _CANDIDATE_RUNNER, result_path],
                input=json.dumps({"code": code, "tests": tests}),
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=workdir,
                env=_child_env(),
                preexec_fn=_cpu_limit(timeout),  # noqa: PLW1509
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "error": f"Timeout: exceeded {timeout:g}s", "timed_out": True}

        try:
            with open(result_path, "r", encoding="utf-8") as fh:
                outcome = json.load(fh)
        except (OSError, ValueError):
            tail = (proc.stderr or "").strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            return {
                "passed": False,
                "error": f"Candidate process ended without a result: {tail[0]}",
                "timed_out": False,
            }
        return {"passed": bool(outcome.get("passed")), "error": outcome.get("error"), "timed_out": False}


class BenchmarkHarness:
    """Full evaluation orchestrator executing benchmark suites and estimating metrics."""

    def __init__(
        self,
        tasks: Optional[List[BenchmarkTask]] = None,
        timeout: float = DEFAULT_CANDIDATE_TIMEOUT,
    ) -> None:
        self.tasks: List[BenchmarkTask] = tasks or []
        self.timeout = timeout

    @staticmethod
    def _read_tasks(file_path: str) -> List[BenchmarkTask]:
        path = Path(file_path).resolve()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tasks_raw = data if isinstance(data, list) else data.get("tasks", [])
        return [
            BenchmarkTask(
                task_id=item["task_id"],
                prompt=item.get("prompt", ""),
                entry_point=item.get("entry_point", ""),
                test_code=item.get("test_code", ""),
                canonical_solution=item.get("canonical_solution"),
                tags=item.get("tags", []),
            )
            for item in tasks_raw
        ]

    def load_from_json(self, file_path: str) -> int:
        """Add the benchmark tasks in a JSON file to this harness's tasks."""
        loaded = self._read_tasks(file_path)
        self.tasks.extend(loaded)
        return len(loaded)

    def evaluate_candidate(
        self,
        task_id: str,
        generated_code: str,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Check the candidate's syntax, then run it and the task's tests in a child interpreter.

        See :func:`run_candidate` for what the child is and is not kept from.
        """
        matches = [t for t in self.tasks if t.task_id == task_id]
        if not matches:
            return {"task_id": task_id, "passed": False, "error": "Task not found"}
        if len(matches) > 1:
            # Picking one would grade the code against tests it may not be for.
            return {
                "task_id": task_id,
                "passed": False,
                "error": f"{len(matches)} tasks share the id '{task_id}'",
            }
        return self._evaluate_task(matches[0], generated_code, timeout)

    def _evaluate_task(
        self,
        task: BenchmarkTask,
        generated_code: str,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        task_id = task.task_id
        # 1. AST syntax check
        ast_result = ASTVerifier.verify(generated_code, expected_entry_point=task.entry_point)
        if not ast_result["valid"] or not ast_result["entry_point_found"]:
            return {
                "task_id": task_id,
                "passed": False,
                "error": ast_result.get("error") or f"Entry point '{task.entry_point}' not found",
                "ast": ast_result,
            }

        # 2. Run candidate and tests in a separate, time-limited interpreter
        outcome = run_candidate(
            generated_code,
            task.test_code,
            timeout=self.timeout if timeout is None else timeout,
        )
        return {
            "task_id": task_id,
            "passed": outcome["passed"],
            "error": outcome["error"],
            "timed_out": outcome["timed_out"],
            "ast": ast_result,
        }

    def run_suite(
        self,
        tasks_file: Optional[str] = None,
        candidate_generator: Optional[Callable[[BenchmarkTask], str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute an entire benchmark suite, running candidates or canonical solutions.
        Returns accuracy, pass counts, task-by-task results, and confidence interval.

        With ``tasks_file``, the suite is the tasks in that file: they replace
        the harness's tasks, so running the same file again runs it once more
        rather than twice over.
        """
        if tasks_file:
            self.tasks = self._read_tasks(tasks_file)

        results: List[Dict[str, Any]] = []
        passed_count = 0

        for task in self.tasks:
            if candidate_generator:
                code = candidate_generator(task)
            elif task.canonical_solution:
                code = f"{task.prompt}\n{task.canonical_solution}"
            else:
                code = task.prompt

            # Grade against this task's own tests, even if another task has the same id.
            eval_res = self._evaluate_task(task, code)
            results.append(eval_res)
            if eval_res.get("passed"):
                passed_count += 1

        total = len(self.tasks)
        pass_rate = round(passed_count / total, 4) if total > 0 else 0.0
        ci_lower, ci_upper = StatisticalInterval.wilson_score_interval(passed_count, total)

        return {
            "total": total,
            "passed": passed_count,
            "failed": total - passed_count,
            "pass_rate": pass_rate,
            "confidence_interval_95": [ci_lower, ci_upper],
            "results": results,
        }
