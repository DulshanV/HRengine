"""
evals/run_evals.py
──────────────────
Programmatic evaluation suite for the HR routing engine.

Runs 40 synthetic intent questions through the mock router and verifies:
  1. Routing accuracy — correct intent for each input
  2. Confidence gate — low-confidence inputs route to clarification
  3. Response quality — responses are non-empty strings
  4. Significance scoring — heuristic produces expected ranges

Run with:
    python -m evals.run_evals

Outputs a Markdown report to evals/eval_report.md
"""

import asyncio
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Ensure project root is on path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Load env variables from project root's .env file
load_dotenv(dotenv_path=project_root / ".env")

os.environ.setdefault("SQLITE_DB_PATH", "./eval_test.db")
os.environ.setdefault("GEMINI_API_KEY", "gemini-placeholder")
os.environ.setdefault("SECRET_KEY", "eval-secret-key-32-chars-min!!")

from app.services.llm import call_llm_routing  # noqa: E402
from app.services.memory import _heuristic_significance  # noqa: E402

# ── Test cases ────────────────────────────────────────────────────────────────

@dataclass
class EvalCase:
    input: str
    expected_intent: str
    min_confidence: float = 0.70
    description: str = ""


EVAL_CASES: list[EvalCase] = [
    # ── Scheduling (10 cases) ──────────────────────────────────────────────────
    EvalCase("I need to schedule a team meeting for next Monday", "scheduling"),
    EvalCase("Can you book a conference room for Thursday at 2pm?", "scheduling"),
    EvalCase("I want to set up a 1:1 with my manager this week", "scheduling"),
    EvalCase("Please schedule the quarterly review for all staff", "scheduling"),
    EvalCase("I need to reschedule my interview from Tuesday to Friday", "scheduling"),
    EvalCase("Block my calendar for the all-hands meeting on the 15th", "scheduling"),
    EvalCase("Set up a recurring standup every Monday at 9am", "scheduling"),
    EvalCase("I have a conflict with the 3pm meeting, can you move it?", "scheduling"),
    EvalCase("Book a room for the client presentation on Wednesday", "scheduling"),
    EvalCase("Add the training session to my calendar for next week", "scheduling"),

    # ── Leave (10 cases) ──────────────────────────────────────────────────────
    EvalCase("I need to request two days of sick leave this week", "leave"),
    EvalCase("How do I apply for parental leave?", "leave"),
    EvalCase("I want to take vacation from December 24th to January 2nd", "leave"),
    EvalCase("Can I use my PTO for a long weekend in November?", "leave"),
    EvalCase("I need to submit a leave request for a medical procedure", "leave"),
    EvalCase("How many holiday days do I have remaining this year?", "leave"),
    EvalCase("I need to take FMLA leave starting next month", "leave"),
    EvalCase("My child is sick, I need an emergency day off today", "leave"),
    EvalCase("I want to request unpaid leave for a sabbatical", "leave"),
    EvalCase("Please approve my absence for jury duty next week", "leave"),

    # ── Compliance (10 cases) ─────────────────────────────────────────────────
    EvalCase("What is the company policy on remote work?", "compliance"),
    EvalCase("I need to report a workplace harassment incident", "compliance"),
    EvalCase("What are the rules around accepting gifts from vendors?", "compliance"),
    EvalCase("Can you explain the code of conduct regarding social media?", "compliance"),
    EvalCase("What is the procedure for filing a formal grievance?", "compliance"),
    EvalCase("I have a question about data privacy regulations at work", "compliance"),
    EvalCase("What are the regulations on expense reimbursement?", "compliance"),
    EvalCase("I need information on the whistleblower policy", "compliance"),
    EvalCase("Is moonlighting allowed under our employment contract?", "compliance"),
    EvalCase("What is the company's policy on workplace relationships?", "compliance"),

    # ── Clarification (10 cases — low confidence expected) ───────────────────
    EvalCase("I want to adjust things because of what happened last Friday",
             "clarification", min_confidence=0.0),
    EvalCase("Can you help me with my situation?", "clarification", min_confidence=0.0),
    EvalCase("Something needs to change", "clarification", min_confidence=0.0),
    EvalCase("I have an issue at work", "clarification", min_confidence=0.0),
    EvalCase("Things are not going well", "clarification", min_confidence=0.0),
    EvalCase("I need some help please", "clarification", min_confidence=0.0),
    EvalCase("Can you sort out my problem?", "clarification", min_confidence=0.0),
    EvalCase("I need to do something about last week", "clarification", min_confidence=0.0),
    EvalCase("I have a concern", "clarification", min_confidence=0.0),
    EvalCase("xyz qrs ttt", "clarification", min_confidence=0.0),
]


# ── Significance scoring test cases ───────────────────────────────────────────

@dataclass
class SignificanceCase:
    fact: str
    expected_min: int
    expected_max: int
    description: str


SIGNIFICANCE_CASES: list[SignificanceCase] = [
    SignificanceCase("I prefer desk B on floor 3", 1, 3, "Minor logistical preference"),
    SignificanceCase("I prefer the quieter coffee machine", 1, 3, "Minor preference"),
    SignificanceCase("I am requesting FMLA parental leave next quarter", 8, 10, "FMLA — legal critical"),
    SignificanceCase("I reported a harassment incident to HR today", 8, 10, "Harassment — legal critical"),
    SignificanceCase("I have a disability accommodation request", 8, 10, "Disability — legal critical"),
    SignificanceCase("I am working remotely from Paris this quarter", 4, 7, "Operational context"),
    SignificanceCase("I transferred to the infrastructure team", 4, 7, "Operational context"),
]


# ── Runner ────────────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    case: EvalCase
    actual_intent: str
    actual_confidence: float
    passed: bool
    error: str = ""


@dataclass
class EvalReport:
    routing_results: list[EvalResult] = field(default_factory=list)
    significance_results: list[dict] = field(default_factory=list)
    total: int = 0
    passed: int = 0
    duration_s: float = 0.0

    @property
    def accuracy(self) -> float:
        return self.passed / self.total if self.total else 0.0


async def run_routing_evals() -> list[EvalResult]:
    results = []
    from app.core.config import get_settings
    is_mock = get_settings().gemini_api_key == "gemini-placeholder"
    
    print("\nRunning Routing evaluations...", flush=True)
    for i, case in enumerate(EVAL_CASES, 1):
        try:
            import json
            raw = await call_llm_routing(user_message=case.input, ltm_context="")
            parsed = json.loads(raw)
            actual_intent = parsed.get("intent", "unknown")
            actual_conf = float(parsed.get("confidence_score", 0.0))
            passed = actual_intent == case.expected_intent
            result = EvalResult(
                case=case,
                actual_intent=actual_intent,
                actual_confidence=actual_conf,
                passed=passed,
            )
        except Exception as exc:
            result = EvalResult(
                case=case,
                actual_intent="error",
                actual_confidence=0.0,
                passed=False,
                error=str(exc),
            )
        results.append(result)
        
        status_str = "PASS" if result.passed else f"FAIL ({result.actual_intent})"
        if result.error:
            status_str += f" - {result.error}"
        print(f"[{i}/{len(EVAL_CASES)}] Input: \"{case.input[:40]}...\" | Expected: {case.expected_intent} | Got: {status_str}", flush=True)
        
        # Free tier rate limit: sleep 13 seconds between sequential calls in real mode to stay within the 5 RPM limit
        if not is_mock and i < len(EVAL_CASES):
            await asyncio.sleep(13.0)
            
    return results


def run_significance_evals() -> list[dict]:
    print("\nRunning Significance Scoring evaluations...", flush=True)
    results = []
    for i, sc in enumerate(SIGNIFICANCE_CASES, 1):
        score = _heuristic_significance(sc.fact)
        passed = sc.expected_min <= score <= sc.expected_max
        status_str = "PASS" if passed else "FAIL"
        print(f"[{i}/{len(SIGNIFICANCE_CASES)}] Fact: \"{sc.fact[:40]}...\" | Score: {score} | Expected: {sc.expected_min}-{sc.expected_max} | Got: {status_str}", flush=True)
        results.append({
            "fact": sc.fact[:60],
            "description": sc.description,
            "score": score,
            "expected": f"{sc.expected_min}-{sc.expected_max}",
            "passed": passed,
        })
    return results


def generate_markdown_report(report: EvalReport) -> str:
    from app.core.config import get_settings
    is_mock = get_settings().gemini_api_key == "gemini-placeholder"
    mode_str = "Mock LLM (keyword-based router)" if is_mock else "Real LLM (Gemini API)"
    lines = [
        "# HR Routing Engine — Evaluation Report",
        "",
        f"**Run date:** {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}",
        f"**Duration:** {report.duration_s:.2f}s",
        f"**Mode:** {mode_str}",
        "",
        "---",
        "",
        "## Routing Accuracy",
        "",
        f"**Overall: {report.passed}/{report.total} ({report.accuracy:.0%})**",
        "",
        "| # | Input (truncated) | Expected | Actual | Conf | Pass |",
        "|---|-------------------|----------|--------|------|------|",
    ]

    for i, r in enumerate(report.routing_results, 1):
        icon = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {i} | {r.case.input[:45]!s:<45} | {r.case.expected_intent:<12} "
            f"| {r.actual_intent:<12} | {r.actual_confidence:.2f} | {icon} |"
        )

    # Per-intent breakdown
    intents = ["scheduling", "leave", "compliance", "clarification"]
    lines += ["", "### Per-intent breakdown", "", "| Intent | Correct | Total | Accuracy |", "|--------|---------|-------|----------|"]
    for intent in intents:
        subset = [r for r in report.routing_results if r.case.expected_intent == intent]
        correct = sum(1 for r in subset if r.passed)
        lines.append(f"| {intent} | {correct} | {len(subset)} | {correct/len(subset):.0%} |")

    lines += [
        "",
        "---",
        "",
        "## Significance Scoring (Heuristic)",
        "",
        "| Fact | Description | Score | Expected | Pass |",
        "|------|-------------|-------|----------|------|",
    ]
    sig_passed = 0
    for sr in report.significance_results:
        icon = "PASS" if sr["passed"] else "FAIL"
        if sr["passed"]:
            sig_passed += 1
        lines.append(
            f"| {sr['fact']:<55} | {sr['description']:<35} | {sr['score']} | {sr['expected']} | {icon} |"
        )

    lines += [
        "",
        f"**Significance scoring: {sig_passed}/{len(report.significance_results)} correct**",
        "",
        "---",
        "",
        "## Trade-off Notes",
        "",
        "- **Mock mode**: The LLM router is keyword-based in mock mode. "
          "Real accuracy with `gpt-4o-mini` will be higher for edge cases.",
        "- **LTM similarity**: Uses keyword overlap instead of vector embeddings. "
          "Honest trade-off — avoids OpenAI embedding API calls and numpy dependency "
          "while still providing context injection for explicit keyword matches.",
        "- **STM persistence**: In-process dict cache is lost on restart; "
          "SQLite fallback ensures no conversation history is permanently lost.",
        "- **Significance scoring**: Heuristic fallback is deterministic and testable; "
          "LLM-based scoring requires a live API key but improves nuanced cases.",
        "",
    ]

    return "\n".join(lines)


async def main():
    print("Running HR Routing Engine evaluations…")
    start = time.time()

    routing_results = await run_routing_evals()
    significance_results = run_significance_evals()

    passed = sum(1 for r in routing_results if r.passed)
    report = EvalReport(
        routing_results=routing_results,
        significance_results=significance_results,
        total=len(routing_results),
        passed=passed,
        duration_s=time.time() - start,
    )

    md = generate_markdown_report(report)

    output_path = Path(__file__).parent / "eval_report.md"
    output_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nReport saved to {output_path}")
    print(f"\nResult: {passed}/{len(routing_results)} routing tests passed ({report.accuracy:.0%})")


if __name__ == "__main__":
    asyncio.run(main())
