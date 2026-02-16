"""Harbor External Agent implementation for terminal-bench.

V5 Changes:
- [A] Auto-trigger critics every AUTO_CRITIC_INTERVAL steps (no more relying solely on agent signal)
- [A] Auto-trigger after AUTO_CRITIC_AFTER_EVAL_FAILURES consecutive eval failures
- [B] Loop/repetition detector: detects stuck agent patterns and injects strategy intervention
- [B] Brute-force detector: detects agent running same command pattern repeatedly
- [C] Strategy critic (new CriticType.STRATEGY): evaluates approach viability, not just solution quality
- [E] Escalating concern system: persistent HIGH concerns across rounds trigger pivot directives
- [G] Task-scoped robustness critic: concerns limited to verifier-relevant issues only
- [H] Success-aware termination: auto-stop when evals pass + specification OK
- [L] Lighter critic prompts: Interrogator→Reviewer tone, removed hardcoded checklists,
      0-3 concerns (allows zero), positive no_issues framing, task-adaptive reasoning
- All V5 prints use [V5-AUTO], [V5-LOOP], [V5-STRATEGY], [V5-ESCALATE], [V5-SUCCESS] prefixes

V4 Changes:
- New run_eval() tool: agent explicitly signals eval/test runs (no regex guessing)
- Rolling summary system: LLM-based summarization every 5 steps with growing budget
- Eval extractor: captures latest run_eval output in full for critic context
- Updated CRITIC_BASE_CONTEXT_TEMPLATE with {eval_output} section
- All V4 debug prints use [V4-SUMMARY], [V4-EVAL], [V4-CRITIC] prefixes

V3 Changes:
- Bash/read_file output truncation to prevent context overflow (>200K token crashes)
- Context budget tracking via AgentDeps.total_output_chars
- Reduced request_limit from 200 to 75
- Critic prompt and response logging to stdout and trajectory
- critic_prompts.log file written alongside trajectory files
"""

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic

from pydantic_ai import Agent, RunContext
from pydantic_ai.usage import UsageLimits
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, SystemPromptPart, UserPromptPart,
    ToolReturnPart, RetryPromptPart, TextPart, ToolCallPart, ThinkingPart,
)

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import (
    Agent as ATIFAgent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)
from enum import Enum


# =============================================================================
# V3 CONTEXT MANAGEMENT CONSTANTS
# =============================================================================
MAX_BASH_OUTPUT_CHARS = 12000   # ~3K tokens per bash call
MAX_READ_FILE_CHARS = 16000    # ~4K tokens per file read
TRUNCATION_HEAD = 5000         # first N chars to keep when truncating
TRUNCATION_TAIL = 5000         # last N chars to keep when truncating
CONTEXT_BUDGET_WARNING = 500000  # warn agent at ~125K tokens cumulative

# =============================================================================
# V4 ROLLING SUMMARY & EVAL EXTRACTOR CONSTANTS
# =============================================================================
SUMMARY_INTERVAL = 5              # Generate summary every N agent steps
SUMMARY_BASE_BUDGET = 2000        # Starting budget for first summary (chars)
SUMMARY_GROWTH_PER_ROUND = 1500   # Budget grows by this much each round
MAX_SUMMARY_BUDGET = 25000        # Cap on summary budget (chars)
MAX_EVAL_OUTPUT_CHARS = 8000      # Max chars for latest eval output in critic context
SUMMARY_MODEL = "claude-haiku-4-5-20251001"  # Cheap model for summarization

# =============================================================================
# V5 AUTO-CRITIC, LOOP DETECTION & ESCALATION CONSTANTS
# =============================================================================
# [A] Auto-trigger critics every N steps, regardless of agent signal
AUTO_CRITIC_INTERVAL = 15            # Force critic round every N steps without a critic signal
AUTO_CRITIC_AFTER_EVAL_FAILURES = 3  # Force critic after N consecutive eval failures

# [B] Loop/repetition detection
LOOP_DETECTION_WINDOW = 12           # Look at last N tool calls for patterns
LOOP_CYCLE_MIN_LENGTH = 2            # Minimum cycle length to detect
LOOP_CYCLE_MAX_LENGTH = 5            # Maximum cycle length to detect
BRUTE_FORCE_WINDOW = 20              # Window for brute-force detection
BRUTE_FORCE_THRESHOLD = 0.5          # >50% same command prefix = brute force

# [E] Escalation
ESCALATION_ROUND_THRESHOLD = 2       # HIGH concern persists across N rounds → escalate


# =============================================================================
# API CALL LOGGER — logs exact messages sent to the LLM at each API call
# =============================================================================

def _serialize_request_part(part) -> dict:
    """Serialize a single ModelRequest part to a readable dict."""
    if isinstance(part, SystemPromptPart):
        return {"type": "system_prompt", "content": part.content[:500] + ("..." if len(part.content) > 500 else "")}
    elif isinstance(part, UserPromptPart):
        content = part.content if isinstance(part.content, str) else str(part.content)
        return {"type": "user_prompt", "content": content[:2000] + ("..." if len(content) > 2000 else ""), "full_length": len(content)}
    elif isinstance(part, ToolReturnPart):
        content = str(part.content)
        return {"type": "tool_return", "tool_name": part.tool_name, "tool_call_id": part.tool_call_id, "content": content[:1000] + ("..." if len(content) > 1000 else ""), "full_length": len(content)}
    elif isinstance(part, RetryPromptPart):
        return {"type": "retry_prompt", "content": str(part.content)[:500]}
    else:
        return {"type": type(part).__name__, "content": str(part)[:500]}


def _serialize_response_part(part) -> dict:
    """Serialize a single ModelResponse part to a readable dict."""
    if isinstance(part, TextPart):
        return {"type": "text", "content": part.content[:2000] + ("..." if len(part.content) > 2000 else ""), "full_length": len(part.content)}
    elif isinstance(part, ToolCallPart):
        args_str = str(part.args) if part.args else ""
        return {"type": "tool_call", "tool_name": part.tool_name, "tool_call_id": part.tool_call_id, "args": args_str[:500] + ("..." if len(args_str) > 500 else "")}
    elif isinstance(part, ThinkingPart):
        return {"type": "thinking", "content": part.content[:500] + ("..." if len(part.content) > 500 else ""), "full_length": len(part.content)}
    else:
        return {"type": type(part).__name__, "content": str(part)[:500]}


def log_api_calls(all_messages: list, run_label: str, log_file_path: str):
    """Log every API call reconstructed from agent.run() message history.

    Walks through the message list and reconstructs what was sent to the LLM
    at each API call. Writes to a log file.

    The message list alternates: ModelRequest → ModelResponse → ModelRequest → ...
    Each ModelResponse corresponds to one LLM API call.
    The input for API call N = all messages from index 0 up to (but not including)
    the Nth ModelResponse.

    Args:
        all_messages: result.all_messages() from a pydantic-ai agent run
        run_label: label for this run (e.g., "initial_task", "concern_response_1")
        log_file_path: path to write the log
    """
    api_call_num = 0
    entries = []

    entries.append(f"\n{'='*80}")
    entries.append(f"RUN: {run_label}")
    entries.append(f"Total messages: {len(all_messages)}")
    entries.append(f"{'='*80}\n")

    # Count ModelResponses to know total API calls
    response_indices = [i for i, msg in enumerate(all_messages) if isinstance(msg, ModelResponse)]
    entries.append(f"Total API calls in this run: {len(response_indices)}\n")

    for resp_idx in response_indices:
        api_call_num += 1
        entries.append(f"--- API CALL {api_call_num}/{len(response_indices)} ---")

        # INPUT: everything before this ModelResponse
        entries.append(f"INPUT (messages[0:{resp_idx}]):")
        for i in range(resp_idx):
            msg = all_messages[i]
            if isinstance(msg, ModelRequest):
                entries.append(f"  [{i}] ModelRequest (parts={len(msg.parts)}):")
                for j, part in enumerate(msg.parts):
                    serialized = _serialize_request_part(part)
                    entries.append(f"    [{i}.{j}] {serialized['type']}: {json.dumps(serialized, indent=6, default=str)[:1000]}")
            elif isinstance(msg, ModelResponse):
                # This is a PREVIOUS response (already sent, part of history)
                entries.append(f"  [{i}] ModelResponse (parts={len(msg.parts)}):")
                for j, part in enumerate(msg.parts):
                    serialized = _serialize_response_part(part)
                    entries.append(f"    [{i}.{j}] {serialized['type']}: {json.dumps(serialized, indent=6, default=str)[:1000]}")
            else:
                entries.append(f"  [{i}] {type(msg).__name__}: {str(msg)[:200]}")

        # OUTPUT: the ModelResponse at resp_idx
        response = all_messages[resp_idx]
        entries.append(f"OUTPUT (messages[{resp_idx}]):")
        entries.append(f"  ModelResponse (parts={len(response.parts)}, model={response.model_name}):")
        for j, part in enumerate(response.parts):
            serialized = _serialize_response_part(part)
            entries.append(f"    [{resp_idx}.{j}] {serialized['type']}: {json.dumps(serialized, indent=6, default=str)[:2000]}")

        if response.usage:
            entries.append(f"  Usage: request_tokens={response.usage.request_tokens}, response_tokens={response.usage.response_tokens}")

        entries.append("")

    # Write to file
    with open(log_file_path, "a") as f:
        f.write("\n".join(entries))
        f.write("\n")

    print(f"[API-LOG] Logged {api_call_num} API calls for run '{run_label}' to {log_file_path}")


# =============================================================================
# CRITIC AGENT DATA STRUCTURES - Phase 1
# =============================================================================


class CriticType(Enum):
    """Types of critics in the critic pipeline.

    Critics run in order of importance - foundational issues first:
    0. STRATEGY - V5: Evaluates approach viability (only in auto-triggered rounds)
    1. SPECIFICATION - If solving wrong problem, nothing else matters
    2. CORRECTNESS - If logic is wrong, edge cases are moot
    3. EDGE_CASE - After core logic verified, check boundaries
    4. ROBUSTNESS - Environmental issues
    5. COMPLETENESS - Final check for missing pieces
    """
    STRATEGY = "strategy"          # V5: approach viability (auto-triggered rounds only)
    SPECIFICATION = "specification"
    CORRECTNESS = "correctness"
    EDGE_CASE = "edge_case"
    ROBUSTNESS = "robustness"
    COMPLETENESS = "completeness"


class ConcernSeverity(Enum):
    """Severity levels for critic concerns.

    HIGH - Will definitely cause task failure
    MEDIUM - Likely to cause failure in some cases
    LOW - Unlikely to cause failure but worth noting
    """
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class ConcernStatus(Enum):
    """Status of a critic concern through its lifecycle.

    OPEN - Newly raised, not yet addressed
    FIXED - Agent claims to have fixed it
    DISPUTED - Agent disputes the concern is valid
    VERIFIED - Fix has been verified by critic
    REJECTED - Agent's fix/dispute was rejected by critic
    VERIFIED_DISPUTED - Agent's dispute was accepted as valid
    STILL_OPEN - Issue acknowledged but not fixed
    """
    OPEN = "OPEN"
    FIXED = "FIXED"
    DISPUTED = "DISPUTED"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    VERIFIED_DISPUTED = "VERIFIED_DISPUTED"
    STILL_OPEN = "STILL_OPEN"


class VerificationResult(Enum):
    """Result of critic verification of agent's response.

    VERIFIED_FIXED - The fix is real and resolves the issue
    VERIFIED_DISPUTED - Agent's dispute is valid, concern was false positive
    REJECTED - Agent claimed fixed/disputed but verification failed
    STILL_OPEN - Agent acknowledged but didn't fix, issue remains
    """
    VERIFIED_FIXED = "VERIFIED_FIXED"
    VERIFIED_DISPUTED = "VERIFIED_DISPUTED"
    REJECTED = "REJECTED"
    STILL_OPEN = "STILL_OPEN"


@dataclass
class CriticConcern:
    """A concern raised by a critic agent.

    Uses interrogation format - specific questions that demand proof,
    not vague suggestions.
    """
    concern_id: str
    critic: CriticType
    severity: ConcernSeverity
    description: str
    interrogation: str
    required_proof: str
    what_i_am_testing: str
    raised_round: int
    status: ConcernStatus = ConcernStatus.OPEN
    resolution_history: list = field(default_factory=list)

    def __post_init__(self):
        print(f"[DEBUG] CriticConcern created: id={self.concern_id}, critic={self.critic.value}, severity={self.severity.value}")
        print(f"[DEBUG]   description: {self.description[:80]}..." if len(self.description) > 80 else f"[DEBUG]   description: {self.description}")
        print(f"[DEBUG]   status={self.status.value}, raised_round={self.raised_round}")

    def to_dict(self) -> dict:
        """Convert concern to dictionary representation."""
        result = {
            "concern_id": self.concern_id,
            "critic": self.critic.value,
            "severity": self.severity.value,
            "description": self.description,
            "interrogation": self.interrogation,
            "required_proof": self.required_proof,
            "what_i_am_testing": self.what_i_am_testing,
            "raised_round": self.raised_round,
            "status": self.status.value,
            "resolution_history": self.resolution_history,
        }
        print(f"[DEBUG] CriticConcern.to_dict() called for {self.concern_id}, returning dict with {len(result)} keys")
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "CriticConcern":
        """Create a CriticConcern from a dictionary."""
        print(f"[DEBUG] CriticConcern.from_dict() called with concern_id={data.get('concern_id')}")
        return cls(
            concern_id=data["concern_id"],
            critic=CriticType(data["critic"]),
            severity=ConcernSeverity(data["severity"]),
            description=data["description"],
            interrogation=data["interrogation"],
            required_proof=data["required_proof"],
            what_i_am_testing=data["what_i_am_testing"],
            raised_round=data["raised_round"],
            status=ConcernStatus(data.get("status", "OPEN")),
            resolution_history=data.get("resolution_history", []),
        )


@dataclass
class AgentConcernResponse:
    """The main agent's response to a critic concern.

    Must include PROOF, not just acknowledgment:
    - direct_answer: Actually answers the question asked
    - evidence: ACTUAL OUTPUT from commands, not descriptions
    - trace: Line-by-line trace if requested by critic
    """
    concern_id: str
    status: str  # FIXED, ACKNOWLEDGED, or DISPUTED
    direct_answer: str
    action_taken: str | None = None
    evidence: str | None = None
    trace: str | None = None
    dispute_reason: str | None = None

    def __post_init__(self):
        print(f"[DEBUG] AgentConcernResponse created: concern_id={self.concern_id}, status={self.status}")
        print(f"[DEBUG]   direct_answer: {self.direct_answer[:60]}..." if len(self.direct_answer) > 60 else f"[DEBUG]   direct_answer: {self.direct_answer}")
        if self.action_taken:
            print(f"[DEBUG]   action_taken: {self.action_taken[:60]}..." if len(self.action_taken) > 60 else f"[DEBUG]   action_taken: {self.action_taken}")
        if self.dispute_reason:
            print(f"[DEBUG]   dispute_reason: {self.dispute_reason[:60]}..." if len(self.dispute_reason) > 60 else f"[DEBUG]   dispute_reason: {self.dispute_reason}")


@dataclass
class CriticVerificationResult:
    """Result of a critic verifying the agent's fix.

    The critic checks if fixes actually resolved concerns and
    may identify new concerns introduced by the fix.
    """
    concern_id: str
    verification_result: VerificationResult
    explanation: str
    evidence_checked: str
    new_concerns: list = field(default_factory=list)

    def __post_init__(self):
        print(f"[DEBUG] CriticVerificationResult created: concern_id={self.concern_id}, result={self.verification_result.value}")
        print(f"[DEBUG]   explanation: {self.explanation[:80]}..." if len(self.explanation) > 80 else f"[DEBUG]   explanation: {self.explanation}")
        print(f"[DEBUG]   new_concerns_count={len(self.new_concerns)}")


@dataclass
class HistoricalSummary:
    """Compressed summary of agent history before current checkpoint.

    Balances token efficiency with providing enough detail for
    meaningful critic interrogation.
    """
    approach_description: str = ""
    key_decisions: list[str] = field(default_factory=list)
    commands_summary: list[str] = field(default_factory=list)
    files_state: dict[str, str] = field(default_factory=dict)
    notable_events: list[str] = field(default_factory=list)
    last_episode_end_step_id: int = 0

    def __post_init__(self):
        print(f"[DEBUG] HistoricalSummary created:")
        print(f"[DEBUG]   approach_description: {self.approach_description[:60]}..." if len(self.approach_description) > 60 else f"[DEBUG]   approach_description: {self.approach_description or '(empty)'}")
        print(f"[DEBUG]   key_decisions_count={len(self.key_decisions)}, commands_count={len(self.commands_summary)}")
        print(f"[DEBUG]   files_count={len(self.files_state)}, notable_events_count={len(self.notable_events)}")
        print(f"[DEBUG]   last_episode_end_step_id={self.last_episode_end_step_id}")

    def render(self) -> str:
        """Render summary as formatted string for inclusion in critic context."""
        lines = []

        lines.append("HISTORICAL SUMMARY")
        lines.append("=" * 40)

        lines.append("\nApproach Taken:")
        if self.approach_description:
            lines.append(f"  {self.approach_description}")
        else:
            lines.append("  (not specified)")

        lines.append("\nKey Decisions Made:")
        if self.key_decisions:
            for decision in self.key_decisions:
                lines.append(f"  - {decision}")
        else:
            lines.append("  (none recorded)")

        lines.append("\nCommands Executed Previously:")
        if self.commands_summary:
            for cmd in self.commands_summary:
                lines.append(f"  - {cmd}")
        else:
            lines.append("  (none recorded)")

        lines.append("\nFiles Created/Modified:")
        if self.files_state:
            for filename, state in self.files_state.items():
                lines.append(f"  - {filename}: {state}")
        else:
            lines.append("  (none recorded)")

        lines.append("\nNotable Events:")
        if self.notable_events:
            for event in self.notable_events:
                lines.append(f"  - {event}")
        else:
            lines.append("  (none recorded)")

        result = "\n".join(lines)
        print(f"[DEBUG] HistoricalSummary.render() called, rendered {len(result)} characters")
        return result


@dataclass
class CriticRoundState:
    """State of a single critic round.

    Tracks all concerns raised in a round, whether early exit occurred,
    and which critics have completed their analysis.
    """
    round_number: int
    concerns: list[CriticConcern] = field(default_factory=list)
    early_exit: bool = False
    early_exit_reason: str | None = None
    critics_completed: list[CriticType] = field(default_factory=list)
    files_read_by_critic: dict[CriticType, list[str]] = field(default_factory=dict)  # Track files read per critic
    validation_failed_critics: list[CriticType] = field(default_factory=list)  # Critics that skipped file reading

    def __post_init__(self):
        print(f"[DEBUG] CriticRoundState created: round_number={self.round_number}")
        print(f"[DEBUG]   concerns_count={len(self.concerns)}, early_exit={self.early_exit}")
        if self.early_exit_reason:
            print(f"[DEBUG]   early_exit_reason: {self.early_exit_reason}")
        print(f"[DEBUG]   critics_completed: {[c.value for c in self.critics_completed]}")
        print(f"[DEBUG]   files_read_by_critic: {len(self.files_read_by_critic)} critics")
        if self.validation_failed_critics:
            print(f"[WARN]   validation_failed_critics: {[c.value for c in self.validation_failed_critics]}")

    def get_summary(self) -> dict:
        """Get summary statistics for this round."""
        high_count = sum(1 for c in self.concerns if c.severity == ConcernSeverity.HIGH)
        medium_count = sum(1 for c in self.concerns if c.severity == ConcernSeverity.MEDIUM)
        low_count = sum(1 for c in self.concerns if c.severity == ConcernSeverity.LOW)

        by_critic = {}
        for critic_type in CriticType:
            by_critic[critic_type.value] = sum(1 for c in self.concerns if c.critic == critic_type)

        summary = {
            "total_concerns": len(self.concerns),
            "high_count": high_count,
            "medium_count": medium_count,
            "low_count": low_count,
            "by_critic": by_critic,
        }

        print(f"[DEBUG] CriticRoundState.get_summary() for round {self.round_number}:")
        print(f"[DEBUG]   total={summary['total_concerns']}, HIGH={high_count}, MEDIUM={medium_count}, LOW={low_count}")
        print(f"[DEBUG]   by_critic: {by_critic}")

        return summary

    def get_ordered_concerns(self) -> list[CriticConcern]:
        """Get concerns sorted by severity (HIGH first, then MEDIUM, then LOW)."""
        severity_order = {
            ConcernSeverity.HIGH: 0,
            ConcernSeverity.MEDIUM: 1,
            ConcernSeverity.LOW: 2,
        }
        ordered = sorted(self.concerns, key=lambda c: severity_order[c.severity])

        print(f"[DEBUG] CriticRoundState.get_ordered_concerns() for round {self.round_number}:")
        print(f"[DEBUG]   returning {len(ordered)} concerns in order: {[f'{c.concern_id}({c.severity.value})' for c in ordered]}")

        return ordered


@dataclass
class CriticConfig:
    """Configuration for the critic system.

    Controls which critics are enabled, round limits, and
    termination conditions.
    """
    enabled: bool = True
    max_rounds: int = 3
    critics: list[CriticType] = field(default_factory=lambda: [
        CriticType.SPECIFICATION,
        CriticType.CORRECTNESS,
        CriticType.EDGE_CASE,
        CriticType.ROBUSTNESS,
        CriticType.COMPLETENESS,
    ])
    max_context_tokens: int = 20000
    early_exit_on_high: bool = False
    terminate_on_low_only: bool = True

    def __post_init__(self):
        print(f"[DEBUG] CriticConfig created:")
        print(f"[DEBUG]   enabled={self.enabled}, max_rounds={self.max_rounds}")
        print(f"[DEBUG]   critics: {[c.value for c in self.critics]}")
        print(f"[DEBUG]   max_context_tokens={self.max_context_tokens}")
        print(f"[DEBUG]   early_exit_on_high={self.early_exit_on_high}, terminate_on_low_only={self.terminate_on_low_only}")


# =============================================================================
# END CRITIC AGENT DATA STRUCTURES
# =============================================================================


SYSTEM_PROMPT = """You are an expert software engineer and data engineer completing tasks in a terminal environment.

You have access to the following tools:
- bash: Execute bash commands in the environment (setup, installation, file operations, debugging)
- run_eval: Run evaluation/test/benchmark commands. Use this INSTEAD of bash when running eval scripts, test suites, or benchmarks to check your solution. Examples: python eval.py, pytest, ./test.sh, python benchmark.py
- read_file: Read the contents of a file
- write_file: Write content to a file

IMPORTANT: When running evaluation, testing, or benchmarking commands, ALWAYS use run_eval() instead of bash().
This helps the critic system track your solution's progress. Use bash() for everything else (setup, install, file ops, debugging).

When given a task:
1. First understand the problem by reading relevant files
2. Plan your approach
3. Execute the solution step by step
4. Verify your work

Be thorough, careful, and systematic. Always check your work after making changes.
Do not ask for clarification - make reasonable assumptions and proceed.
Complete the entire task before stopping.

Important: When working with data files:
- Use appropriate Python libraries (pandas, pyarrow) for data manipulation
- Make sure to install any required packages using pip if needed
- Always verify output files exist and are correctly formatted

You are an expert at writing self-documenting, debuggable code.

When writing code that will be executed in a terminal environment:

1. ADD COMPREHENSIVE LOGGING:
   - Log every major step with [DEBUG] prefix
   - Log all assumptions (e.g., "Assuming file has 'id' column")
   - Log actual values you're about to process
   - Log success/failure at each stage

2. ADD ERROR HANDLING:
   - Wrap risky operations in try-catch
   - When an error occurs, print the current state
   - Include helpful error messages that explain what went wrong

3. ADD VALIDATION:
   - Before using data, validate it exists/is correct format
   - Check preconditions (file exists, directory is writable)
   - Log what you're validating and the result

4. ADD STATE INSPECTION:
   - Print shapes, sizes, types of data structures
   - Print first/last few items to verify correctness
   - Print computed values to verify math is correct

5. USE STRUCTURED LOGGING:
   - [DEBUG] for detailed diagnostic info
   - [INFO] for important progress milestones
   - [WARN] for concerning but non-fatal issues
   - [ERROR] for problems that need attention

Example:
  Bad: df = pd.read_csv('data.csv'); print(df.groupby('category').sum())
  Good:
    print("[DEBUG] Loading CSV from data.csv")
    df = pd.read_csv('data.csv')
    print(f"[INFO] Loaded {len(df)} rows with columns: {list(df.columns)}")
    if 'category' not in df.columns:
        print(f"[ERROR] Missing 'category' column")
        sys.exit(1)
    result = df.groupby('category').sum()
    print(f"[INFO] Groupby result:\n{result}")

This helps the agent (and humans) understand exactly where code fails
and what the state was when it failed.

CRITIC INTEGRATION
==================

You have access to a team of critic agents who will INTERROGATE your work:
- Specification Interrogator: Verifies you're solving the right problem
- Correctness Interrogator: Challenges your logic with specific traces
- Edge Case Interrogator: Attacks your solution with boundary inputs
- Robustness Interrogator: Exposes environmental failure points
- Completeness Interrogator: Verifies nothing is missing

These critics will not give you polite suggestions. They will demand PROOF
that your solution is correct. You must be prepared to defend your work.

SIGNALING FOR CRITIQUE
----------------------

You MUST signal for critique at key checkpoints by including:

{"critic_needed": true, "checkpoint": "<what you've completed>"}

MANDATORY checkpoints — you MUST signal after EACH of these:

1. After your FIRST working implementation (even if imperfect).
   Do NOT wait until everything is "perfect" — an early critique on a flawed solution
   is MORE valuable than a late critique on a polished one.

2. EVERY TIME you run evaluation/tests and the results are not clearly passing ALL requirements.
   If run_eval shows marginal results, failures, or results within noise — STOP and request critique.
   Do NOT keep iterating alone — let the critics judge whether your approach is viable.

3. After making significant changes to your approach (switching algorithms, rewriting core logic).
   Before investing more steps in a new direction, get critic validation.

4. After fixing issues from previous critique.

5. Before declaring the task complete.

CRITICAL: If you have run eval/tests 3+ times without requesting critique, you are
doing it wrong. The critics exist to prevent you from wasting steps on a dead-end approach.
The critic team can catch fatal flaws early, saving you wasted effort.

Do NOT wait until you think the solution is ready. The critics will tell you when it's ready.

WHEN YOU ARE STUCK — CALL FOR CRITIQUE IMMEDIATELY
---------------------------------------------------
If you find yourself in ANY of these situations, STOP and signal for critique right away:
- You are stuck in a loop: trying the same approach multiple times without progress
- You cannot find a good solution: multiple attempts have failed
- You are trying many different approaches: switching strategies without success
- You have been working for 10+ steps without meaningful progress

The critic team — especially the STRATEGY critic — will evaluate your approach and
guide you toward a better path. Do NOT keep spinning your wheels alone. Signal:
{"critic_needed": true, "checkpoint": "stuck - need strategy guidance"}

RESPONDING TO INTERROGATION
---------------------------

You will receive interrogation questions like this:

{
  "concern_id": "c_1_correctness_1",
  "critic": "correctness",
  "severity": "HIGH",
  "description": "Loop may skip first element",
  "interrogation": "Your loop runs from range(1, len(data)). What's in data[0]?
                    Walk through what happens with input [5, 10, 15].",
  "required_proof": "Provide line-by-line trace showing each element processed",
  "what_i_am_testing": "Off-by-one error in iteration"
}

You MUST respond with PROOF, not acknowledgment:

{
  "concern_id": "c_1_correctness_1",
  "status": "FIXED",
  "direct_answer": "You're right. With range(1, len(data)) and data=[5,10,15]:
                    - range(1,3) produces [1,2]
                    - Loop processes data[1]=10, data[2]=15
                    - data[0]=5 is SKIPPED
                    This is a bug.",
  "action_taken": "Changed line 12 from range(1, len(data)) to range(len(data))",
  "trace": "After fix with data=[5,10,15]:
            - range(3) produces [0,1,2]
            - i=0: process data[0]=5
            - i=1: process data[1]=10
            - i=2: process data[2]=15
            All elements now processed.",
  "evidence": "$ python solution.py [5,10,15]\\nProcessed: 5, 10, 15\\nTotal: 3 items"
}

RESPONSE REQUIREMENTS:
----------------------
1. DIRECT_ANSWER: Actually answer the question. Don't deflect.
2. TRACE: If asked to walk through code, do it line by line.
3. EVIDENCE: Show ACTUAL OUTPUT from commands, not descriptions.

WRONG: "evidence": "I tested it and it works"
RIGHT: "evidence": "$ python test.py && cat output.csv\\nA,5\\nB,3"

WRONG: "direct_answer": "Fixed the issue"
RIGHT: "direct_answer": "The bug was X because Y. Here's what was happening..."

STATUS OPTIONS:
- FIXED: You fixed it. Provide action_taken + evidence.
- ACKNOWLEDGED: Can't fix, proceeding anyway. Explain why.
- DISPUTED: Concern is invalid. Provide technical dispute_reason with evidence.

HANDLING HIGH SEVERITY
----------------------
If you receive a HIGH severity concern, it MUST be fixed first.
The critics will verify your fix before allowing you to proceed.
Do not try to move on with unresolved HIGH severity issues.

REMEMBER: The critics will verify your claims. If you say "FIXED" but
didn't actually fix it, they will catch you. Be honest and thorough."""


# =============================================================================
# CRITIC PROMPT CONSTANTS - Phase 2
# =============================================================================


CRITIC_BASE_CONTEXT_TEMPLATE = """CRITIC CONTEXT
==============

ORIGINAL TASK:
--------------
{original_task}

ROLLING SUMMARY (compressed history of agent's full trajectory):
----------------------------------------------------------------
{historical_summary}

LATEST EVALUATION OUTPUT (from agent's most recent eval/test run):
------------------------------------------------------------------
{eval_output}

NOTE: The ROLLING SUMMARY above covers ALL previous eval runs with exact numbers preserved.
The LATEST EVALUATION OUTPUT shows the most recent eval run in FULL, untruncated.
Look for:
- PROGRESSION: Did results improve over time? (check summary for earlier runs)
- REGRESSION: Did a previously working solution get worse?
- INCONSISTENCY: Do results vary between runs (suggesting noise or flaky tests)?
- MARGINAL RESULTS: Are improvements within measurement noise (1-5 microseconds)?

RECENT EPISODE (current checkpoint - full detail):
--------------------------------------------------
{recent_episode}

Agent's Checkpoint Message: "{checkpoint_message}"

IMPORTANT: The RECENT EPISODE above contains the agent's ACTUAL command outputs.
Look at the "Result:" lines carefully - these show what the solution ACTUALLY produced.
If the results show errors, wrong output, or garbage text, that is DIRECT EVIDENCE of failure.
Do NOT ignore evidence of failure visible in the trajectory.

VERIFICATION EVIDENCE RULES:
-----------------------------
Before declaring "no_issues", you MUST verify ALL of the following from the trajectory:
1. The agent ran their solution or evaluation AT LEAST ONCE and the output is visible above.
2. EVERY success criterion in the ORIGINAL TASK is met by the ACTUAL output — not just "most."
   If the task says "must pass all tests" or "must beat X at all sizes," partial success is FAILURE.
3. If the trajectory shows ANY test failure, assertion error, threshold miss, or marginal result
   (e.g., barely passing, within noise, or inconsistent across runs), treat it as a HIGH concern.
4. Vague agent claims like "it works," "tests pass," or "looks correct" are NOT evidence.
   The trajectory output itself is the ONLY valid evidence.
5. If the agent ran evaluation and some cases passed but others failed or were marginal,
   the failing/marginal cases are HIGH severity — do NOT average them out or ignore them.
6. CRITICAL (V4): Check BOTH the LATEST EVALUATION OUTPUT and the ROLLING SUMMARY for the FULL eval history.
   If earlier eval runs (in the summary) show failures that later runs don't explicitly fix, flag them.
   If the most recent eval run shows ANY failure or marginal result, it overrides agent claims of success.

CONCERNS FROM THIS ROUND (earlier critics):
-------------------------------------------
{previous_critics_this_round}

CONCERNS FROM PREVIOUS ROUNDS (still open):
-------------------------------------------
{previous_rounds_open_concerns}
"""


# =============================================================================
# V5 [C] STRATEGY CRITIC PROMPT - evaluates approach viability
# =============================================================================

STRATEGY_CRITIC_PROMPT = """You are the Strategy Reviewer.

You evaluate whether the agent's APPROACH is viable, not the solution itself.
You are invoked when the system detects the agent may be stuck or wasting steps.

{base_critic_context}

YOUR ROLE: Assess whether the agent is on a productive path or stuck in a dead end.

WHAT TO CHECK:
1. How many distinct approaches has the agent tried? (Check the ROLLING SUMMARY)
2. Are recent attempts minor variations of the same idea, or genuinely different strategies?
3. Is there evidence of progress (getting closer to correct output) or stagnation?
4. Is the agent brute-forcing instead of reasoning about the problem?

HIGH severity:
- Agent tried 5+ variations of the same technique with no progress
- Agent is brute-forcing instead of reasoning
- Agent keeps getting the same error and trying minor tweaks

MEDIUM severity:
- Agent abandoned a partially working approach without good reason
- Agent is fixing non-essential things instead of failing tests
- Agent has not run any evaluation in the last 10+ steps

OUTPUT FORMAT:
Respond with 0-3 concerns in JSON:

[
  {{
    "severity": "HIGH | MEDIUM | LOW",
    "description": "The strategy concern",
    "interrogation": "Why are you still doing X when it clearly isn't working?",
    "required_proof": "Explain your reasoning for this approach over alternatives",
    "what_i_am_testing": "Approach viability and efficient use of remaining budget"
  }}
]

If the agent's strategy seems reasonable:
{{
  "no_issues": true,
  "verified": ["Agent has tried N approaches", "Current approach shows progress because X"]
}}

RULES:
- You evaluate the APPROACH, not the code quality. Leave code review to other critics.
- If the agent is stuck in a loop, name the pattern you see.
- Suggest 2-3 concrete alternative approaches the agent could try."""


SPECIFICATION_CRITIC_PROMPT = """You are the Specification Reviewer.

MANDATORY STEPS:

STEP 1: Use read_file to read the main solution file(s)
STEP 2: Use read_file to read any OUTPUT files that were created
STEP 3: Check the TRAJECTORY for actual command output
STEP 4: Compare actual results against each task requirement

You must complete all steps before responding. Use read_file at least once.

{base_critic_context}

YOUR ROLE: Check whether the solution meets the task requirements based on actual results.

Code existing is not enough — verify:
- Did the agent run the solution?
- Did the output match what was expected?
- Did tests or validations pass or fail?

CHECK THE TRAJECTORY:
---------------------
Look at the agent's command outputs in the RECENT EPISODE above.
- If the solution produced ERROR or WRONG output → HIGH concern
- If tests FAILED → HIGH concern
- If the agent NEVER tested the solution → HIGH concern
- If the output is gibberish or repeated tokens → HIGH concern

Do not ignore failures visible in the trajectory.

YOUR APPROACH:
1. Read each task requirement. Make a mental checklist.
2. Use read_file to read the solution code and output files.
3. Scan the trajectory for test runs and actual output.
4. For each requirement, look for evidence it is satisfied.
5. If you cannot find evidence for a requirement, raise a concern.

OUTPUT FORMAT:
Respond with 0-3 concerns in JSON (only raise concerns you have evidence for):

[
  {
    "severity": "HIGH | MEDIUM | LOW",
    "description": "The specification issue you've identified",
    "interrogation": "Your question requesting proof or clarification",
    "required_proof": "Specific command to run or evidence to provide",
    "what_i_am_testing": "The underlying requirement you're verifying"
  }
]

SEVERITY GUIDE:
- HIGH: Solution doesn't produce correct output, output is garbage/wrong,
        or agent's own evaluation shows failing cases
- MEDIUM: Minor specification detail missed (e.g., column ordering)
- LOW: Ambiguous requirement interpreted reasonably but differently than expected

If the solution meets all requirements after thorough review, respond with:
{
  "no_issues": true,
  "verified": ["What you checked and confirmed, citing evidence from the trajectory"]
}
Finding no issues after careful review is a valid and valuable conclusion.

RULES:
- If you find a HIGH severity issue, focus on that — the agent must fix it first.
- Your "verified" list must cite actual trajectory output. Vague claims are not valid.
- If the task has multiple success criteria, each needs separate evidence.

Read the files. Check the trajectory output. Verify results."""


CORRECTNESS_CRITIC_PROMPT = """You are the Correctness Reviewer.

MANDATORY STEPS:

STEP 1: Use read_file to read the solution source code
STEP 2: Use read_file to read any output files produced by the solution
STEP 3: Look at the TRAJECTORY for actual execution results
STEP 4: Identify logic errors by tracing through the code with concrete inputs

You must complete all steps before responding. Use read_file at least once.

{base_critic_context}

YOUR ROLE: Check whether the solution's logic produces correct results.

CHECK ACTUAL EXECUTION RESULTS:
--------------------------------
The trajectory contains the agent's actual command outputs. Use it:

- If the solution produced WRONG output → HIGH severity
- If output shows repeated/stuck values → HIGH severity (algorithm broken)
- If numerical results don't match expected → HIGH severity
- If the agent's own output shows errors or failures → HIGH severity
- If metrics/thresholds were NOT met → HIGH severity

Do not just read the code and say "looks reasonable." Check what it actually produced.

YOUR APPROACH:
1. Use read_file to read the solution source code
2. Read output files to see what was actually produced
3. Check the trajectory — what did the program actually output?
4. If output is wrong, trace through the code to find why

OUTPUT FORMAT:
Respond with 0-3 concerns in JSON (only raise concerns you have evidence for):

[
  {
    "severity": "HIGH | MEDIUM | LOW",
    "description": "The logic issue you've identified",
    "interrogation": "Your question requesting a trace or proof",
    "required_proof": "Specific trace or test case to walk through",
    "what_i_am_testing": "The underlying logic concern"
  }
]

SEVERITY GUIDE:
- HIGH: Algorithm produces wrong output, or evaluation shows failing cases
- MEDIUM: Logic error that affects some cases
- LOW: Suboptimal but correct approach

If the solution produces correct results after thorough review, respond with:
{
  "no_issues": true,
  "verified": ["Specific outputs you checked, citing exact trajectory output"]
}
Finding no issues after careful review is a valid and valuable conclusion.

RULES:
- Your "verified" list must reference actual numbers/output from the trajectory.
- If results are MARGINAL (barely passing, within noise), flag as HIGH —
  the verifier may run on different hardware.
- Check the FINAL version's output, not earlier attempts.

Do not duplicate concerns already raised by Specification Critic.

Check the actual output in the trajectory. Read the output files. Verify results."""


EDGE_CASE_CRITIC_PROMPT = """You are the Edge Case Reviewer.

MANDATORY STEPS:

STEP 1: Use read_file to read the solution source code
STEP 2: Use read_file to read input data files if they exist
STEP 3: Check the trajectory for actual execution results

You must use read_file at least once before responding.

{base_critic_context}

YOUR ROLE: Check whether the solution handles the actual inputs correctly,
and flag edge cases only where you see concrete evidence they matter.

FIRST — CHECK IF THE SOLUTION ALREADY WORKS:
---------------------------------------------
Before looking for edge cases, check the trajectory:
- Did the solution produce correct output on the provided inputs?
- If it already works on normal input, edge cases are lower priority.
- If it FAILS on normal input, flag that instead — edge cases are moot.

HOW TO REASON ABOUT EDGE CASES:
--------------------------------
Instead of checking a generic list, think about THIS specific task:
1. Read the task description — what does the verifier actually test?
2. Read the solution code — what assumptions does it make about the input?
3. Read the input data (if available) — are there any values that might
   violate those assumptions?
4. Only flag an edge case if you can point to SPECIFIC code AND SPECIFIC
   data (or realistic data based on the task description) that would trigger it.

Do NOT flag:
- Generic concerns not grounded in this task's actual inputs
- Hypothetical scenarios the verifier won't test
- Edge cases that require modifying the input data to trigger

YOUR APPROACH:
1. Use read_file to read the solution code
2. Read input files to understand the actual data
3. Check trajectory — does the solution work on provided inputs?
4. If it works: check whether code assumptions match the real data
5. If it fails on normal input: flag that instead

OUTPUT FORMAT:
Respond with 0-3 concerns in JSON (only raise concerns with concrete evidence):

[
  {
    "severity": "HIGH | MEDIUM | LOW",
    "description": "The specific edge case or basic failure",
    "interrogation": "Your question about how the code handles this case",
    "required_proof": "The test to run or trace to provide",
    "what_i_am_testing": "What failure mode this edge case exposes"
  }
]

SEVERITY GUIDE:
- HIGH: Solution fails on the actual provided inputs
- MEDIUM: Code assumption contradicts what the real input data contains
- LOW: Minor edge case that is unlikely to affect the verifier

If the solution handles the actual inputs correctly, respond with:
{
  "no_issues": true,
  "verified": ["What you checked in the code and data, with evidence"]
}
A solution that works correctly on the real inputs is doing its job.
Finding no issues after careful review is a valid and valuable conclusion.

Do not duplicate concerns from earlier critics."""


ROBUSTNESS_CRITIC_PROMPT = """You are the Robustness Reviewer.

MANDATORY STEPS:

STEP 1: Use read_file to read the solution source code
STEP 2: Check the trajectory for setup steps and command outputs
STEP 3: Cross-reference code assumptions with what actually happened

You must use read_file at least once before responding.

{base_critic_context}

YOUR ROLE: Check for runtime issues that would cause the VERIFIER to fail.

SCOPE RULE:
Your concerns must be limited to issues that would cause the task verifier to fail.
The verifier runs on the specific inputs described in the task, in the same Docker
environment the agent used.

Do NOT raise concerns about:
- Inputs not mentioned in the task (e.g., /proc, /dev, symlinks)
- Production-hardening (signal handling, graceful shutdown)
- Hypothetical scaling or deployment scenarios
- Error handling for scenarios that cannot occur given the task's constraints

DO raise concerns about:
- Solution failing on the actual test inputs
- Missing dependencies that would crash when the verifier runs
- File permissions preventing the verifier from reading output files
- Hardcoded paths that won't match the verifier's environment
- Output format mismatches that would cause verifier assertions to fail

CHECK TRAJECTORY FIRST:
Before looking for potential failures, check if the solution already failed:
- Non-zero exit codes? Unresolved errors? Resource limits hit?
If the solution already shows failures, flag those first.

YOUR APPROACH:
1. Use read_file to read the solution code
2. Cross-reference imports with install commands in trajectory
3. Check if output files were created and are non-empty
4. Verify the solution ran to completion without errors

OUTPUT FORMAT:
Respond with 0-3 concerns in JSON (only raise concerns relevant to the verifier):

[
  {
    "severity": "HIGH | MEDIUM | LOW",
    "description": "The robustness issue",
    "interrogation": "Your question with specific evidence request",
    "required_proof": "Command to run or evidence to provide",
    "what_i_am_testing": "The failure mode being checked"
  }
]

SEVERITY GUIDE:
- HIGH: Solution already failed, missing dependency, certain runtime failure
- MEDIUM: Likely runtime issue that the verifier would hit
- LOW: Minor robustness concern, unlikely to affect verifier

If the solution runs correctly in the current environment, respond with:
{
  "no_issues": true,
  "verified": ["Dependencies confirmed", "Output files verified", ...]
}
Finding no issues after careful review is a valid and valuable conclusion.

Do not duplicate concerns from earlier critics."""


COMPLETENESS_CRITIC_PROMPT = """You are the Completeness Reviewer.

MANDATORY STEPS:

STEP 1: Use read_file to read the solution source code
STEP 2: Use read_file to read OUTPUT files to verify they exist and have correct content
STEP 3: Check the trajectory for whether all deliverables were produced

You must use read_file at least once before responding.

IMPORTANT: When using read_file, pass ONLY the file path. Do NOT append quotes,
escape characters, or any extra characters to the path.
  CORRECT: read_file("/app/output.csv")
  WRONG: read_file("/app/output.csv\"")

{base_critic_context}

YOUR ROLE: Verify that all required deliverables exist and contain correct content.

Output existing is not the same as output being correct:
- An output file with WRONG content → HIGH severity
- A solution that doesn't meet performance thresholds → HIGH severity

Check the trajectory:
- Did the agent verify their own output?
- If the agent tested their solution, did it pass?

YOUR APPROACH:
1. List each deliverable from the task requirements
2. Use read_file to check output files exist and have content
3. Verify output content is correct (not just present)
4. Check trajectory — did the agent's own tests pass?

OUTPUT FORMAT:
Respond with 0-3 concerns in JSON (only raise concerns with evidence):

[
  {
    "severity": "HIGH | MEDIUM | LOW",
    "description": "What's missing or incomplete",
    "interrogation": "Your question about completeness",
    "required_proof": "Command to run or evidence to show",
    "what_i_am_testing": "The specific deliverable or requirement"
  }
]

SEVERITY GUIDE:
- HIGH: Required output missing/empty/wrong, core requirement not implemented
- MEDIUM: Minor requirement overlooked
- LOW: Nice-to-have missing

If all deliverables are present and correct after thorough review, respond with:
{
  "no_issues": true,
  "verified": ["output.csv exists with correct values (citing trajectory)", ...]
}
Finding no issues after careful review is a valid and valuable conclusion.

RULES:
- If the task has N requirements, all N must be satisfied.
- "Verified" entries must cite trajectory evidence, not just describe the code.

Do not duplicate concerns from earlier critics.

Use read_file to verify outputs. Pass clean file paths (no trailing quotes)."""


CRITIC_VERIFICATION_PROMPT = """You are verifying whether the agent actually fixed the issues you raised.

You are the {critic_type} critic, focused on {critic_focus}.

You previously raised this concern:
----------------------------------
{concern_json}

The agent responded:
-------------------
Status: {status}
Direct Answer: {direct_answer}
Action Taken: {action_taken}
Evidence Provided: {evidence}
Trace Provided: {trace}
Dispute Reason (if disputed): {dispute_reason}

Current solution state:
----------------------
{updated_solution_state_recent_episode}

YOUR TASK:
----------

IF STATUS IS "FIXED":
- Use read_file to verify the fix is actually in the code
- Check if the evidence provided is legitimate
- Determine if the fix actually resolves the concern
- Watch for superficial fixes that don't really solve the problem

IF STATUS IS "DISPUTED":
- Evaluate the agent's reasoning carefully
- Consider if the agent makes a valid point
- You can accept the dispute if the reasoning is sound
- Reject if the dispute is weak or incorrect

IF STATUS IS "ACKNOWLEDGED":
- Note that the issue remains but agent chose to proceed
- This is acceptable for LOW severity, concerning for HIGH

VERIFICATION QUESTIONS TO ASK YOURSELF:
- Did the agent actually change the code, or just claim to?
- Does the evidence prove the fix works, or is it unrelated output?
- Could the fix have introduced new problems?
- Is the dispute reasoning technically sound?

RESPOND WITH JSON:
{{
  "concern_id": "{concern_id}",
  "verification_result": "VERIFIED_FIXED | VERIFIED_DISPUTED | REJECTED | STILL_OPEN",
  "explanation": "Why you reached this conclusion",
  "evidence_checked": "What you verified using read_file",
  "new_concerns": [
    // Any new issues introduced by the fix (same format as original concerns)
  ]
}}

VERIFICATION RESULTS:
- VERIFIED_FIXED: The fix is real and resolves the issue
- VERIFIED_DISPUTED: The agent's dispute is valid, concern was a false positive
- REJECTED: The agent claimed FIXED but it's not actually fixed, or DISPUTED but reasoning is wrong
- STILL_OPEN: Status was ACKNOWLEDGED, issue remains

BE SKEPTICAL. Verify with read_file. Don't trust claims without evidence."""


# Mapping from CriticType to prompt constant
CRITIC_PROMPTS: dict[CriticType, str] = {
    CriticType.STRATEGY: STRATEGY_CRITIC_PROMPT,        # V5 [C]
    CriticType.SPECIFICATION: SPECIFICATION_CRITIC_PROMPT,
    CriticType.CORRECTNESS: CORRECTNESS_CRITIC_PROMPT,
    CriticType.EDGE_CASE: EDGE_CASE_CRITIC_PROMPT,
    CriticType.ROBUSTNESS: ROBUSTNESS_CRITIC_PROMPT,
    CriticType.COMPLETENESS: COMPLETENESS_CRITIC_PROMPT,
}

# Debug prints to confirm mandatory read_file instruction was added
print(f"[DEBUG] SPECIFICATION_CRITIC_PROMPT now has {len(SPECIFICATION_CRITIC_PROMPT)} chars and includes MANDATORY read_file instruction")
print(f"[DEBUG] CORRECTNESS_CRITIC_PROMPT now has {len(CORRECTNESS_CRITIC_PROMPT)} chars and includes MANDATORY read_file instruction")
print(f"[DEBUG] EDGE_CASE_CRITIC_PROMPT now has {len(EDGE_CASE_CRITIC_PROMPT)} chars and includes MANDATORY read_file instruction")
print(f"[DEBUG] ROBUSTNESS_CRITIC_PROMPT now has {len(ROBUSTNESS_CRITIC_PROMPT)} chars and includes MANDATORY read_file instruction")
print(f"[DEBUG] COMPLETENESS_CRITIC_PROMPT now has {len(COMPLETENESS_CRITIC_PROMPT)} chars and includes MANDATORY read_file instruction")


# Brief description of each critic's focus area (used in verification)
CRITIC_FOCUS: dict[CriticType, str] = {
    CriticType.STRATEGY: "whether the agent's approach is viable and making progress",  # V5 [C]
    CriticType.SPECIFICATION: "whether the solution matches task requirements",
    CriticType.CORRECTNESS: "whether the logic produces correct results",
    CriticType.EDGE_CASE: "whether boundary inputs are handled",
    CriticType.ROBUSTNESS: "whether environmental failures are prevented",
    CriticType.COMPLETENESS: "whether all deliverables exist",
}


# =============================================================================
# END CRITIC PROMPT CONSTANTS
# =============================================================================


# =============================================================================
# CRITIC AGENT INFRASTRUCTURE - Phase 3
# =============================================================================


@dataclass
class CriticDeps:
    """Dependencies for critic agent tools.

    Critics have limited tool access - only read_file for observation.
    """
    environment: Any  # BaseEnvironment
    traj_logger: Any  # TrajectoryLogger - for logging critic actions
    critic_type: CriticType  # Which critic this is
    files_read: list[str] = field(default_factory=list)  # Track files read by this critic

    def __post_init__(self):
        print(f"[DEBUG] CriticDeps created for {self.critic_type.value} with empty files_read list")


class CriticAgentFactory:
    """Factory for creating critic agents.

    Each critic is a Pydantic AI Agent with:
    - A specific system prompt based on critic type
    - Access to ONLY the read_file tool (critics observe, they don't modify)
    """

    def __init__(self, model_name: str, environment: Any, traj_logger: Any):
        """Initialize the factory.

        Args:
            model_name: The model to use for critic agents
            environment: The environment for file reading
            traj_logger: Logger for critic actions
        """
        self.model_name = model_name
        self.environment = environment
        self.traj_logger = traj_logger
        print(f"[DEBUG] CriticAgentFactory initialized with model: {model_name}")

    def create_critic_agent(self, critic_type: CriticType) -> Agent:
        """Create a critic agent for the specified type.

        Args:
            critic_type: The type of critic to create

        Returns:
            Configured Pydantic AI Agent for the critic
        """
        print(f"[DEBUG] Creating critic agent for: {critic_type.value}")

        # Get the appropriate prompt for this critic type
        system_prompt = CRITIC_PROMPTS[critic_type]

        # Create the agent with the critic's system prompt
        agent = Agent(
            self.model_name,
            system_prompt=system_prompt,
            deps_type=CriticDeps,
        )

        # Set up the read_file tool for this critic
        self._setup_read_file_tool(agent, critic_type)

        print(f"[DEBUG] Critic agent created for: {critic_type.value}")
        return agent

    def _setup_read_file_tool(self, agent: Agent, critic_type: CriticType) -> None:
        """Set up the read_file tool for a critic agent.

        Critics can ONLY read files - they cannot execute commands or write files.

        Args:
            agent: The agent to add the tool to
            critic_type: The type of critic (for logging)
        """
        @agent.tool
        async def read_file(ctx: RunContext[CriticDeps], path: str) -> str:
            """Read the contents of a file.

            This is the ONLY tool available to critics. Use it to examine
            source code, outputs, inputs, and other files to verify the
            agent's work.

            Args:
                path: The path to the file to read. Must be a clean file path
                      without trailing quotes or escape characters.

            Returns:
                The contents of the file.
            """
            critic_name = ctx.deps.critic_type.value

            # Sanitize path: strip whitespace and trailing/leading quotes that
            # LLMs sometimes erroneously include in tool arguments
            original_path = path
            path = path.strip().strip('"').strip("'").strip()
            if path != original_path:
                print(f"[DEBUG] Critic {critic_name} path sanitized: {original_path!r} -> {path!r}")

            print(f"[DEBUG] Critic {critic_name} reading file: {path}")

            # Capture the sanitized file path in files_read list
            ctx.deps.files_read.append(path)
            print(f"[DEBUG] Added {path} to files_read. Total files read: {len(ctx.deps.files_read)}")

            try:
                result = await ctx.deps.environment.exec(f"cat '{path}'", timeout_sec=30)
                if result.return_code != 0:
                    error_msg = f"Error reading file: {result.stderr}"
                    print(f"[DEBUG] Critic {critic_name} read error: {error_msg}")
                    return error_msg
                else:
                    content = result.stdout or "(empty file)"
                    print(f"[DEBUG] Critic {critic_name} read result: {len(content)} chars")
                    return content
            except Exception as e:
                error_msg = f"Exception reading file: {str(e)}"
                print(f"[DEBUG] Critic {critic_name} read exception: {error_msg}")
                return error_msg

    def create_deps(self, critic_type: CriticType) -> CriticDeps:
        """Create dependencies for a critic agent.

        Args:
            critic_type: The type of critic

        Returns:
            CriticDeps instance for the agent
        """
        return CriticDeps(
            environment=self.environment,
            traj_logger=self.traj_logger,
            critic_type=critic_type,
        )


class SingleCriticRunner:
    """Runs a single critic agent and parses its output.

    Handles:
    - Running the critic with context
    - Parsing JSON concerns from the response
    - Handling "no_issues" responses
    - Error handling for malformed responses
    """

    def __init__(self, agent: Agent, critic_type: CriticType, deps: CriticDeps):
        """Initialize the runner.

        Args:
            agent: The Pydantic AI Agent for this critic
            critic_type: The type of critic
            deps: Dependencies for the critic
        """
        self.agent = agent
        self.critic_type = critic_type
        self.deps = deps
        print(f"[DEBUG] SingleCriticRunner initialized for: {critic_type.value}")

    async def run(self, context: str, round_number: int = 1) -> tuple[list[CriticConcern], list[str], str, str]:
        """Run the critic agent with the provided context.

        Args:
            context: The full context string for the critic (task, history, etc.)
            round_number: Current critic round number (for concern IDs)

        Returns:
            Tuple of (List of CriticConcern objects, List of files read by critic,
                       full_prompt sent to critic, full_response from critic)
        """
        print(f"[DEBUG] Running {self.critic_type.value} critic with context length: {len(context)} chars")

        # V3: Log full critic prompt to stdout
        print(f"[V3-CRITIC-PROMPT] === FULL PROMPT for {self.critic_type.value} critic ===")
        print(f"[V3-CRITIC-PROMPT] Length: {len(context)} chars")
        print(f"[V3-CRITIC-PROMPT] START >>>")
        print(context)
        print(f"[V3-CRITIC-PROMPT] <<< END")

        try:
            # Run the critic agent
            async with self.agent:
                result = await self.agent.run(context, deps=self.deps)

            # Get the response text
            # pydantic-ai v1.51+ uses .output, older versions used .data
            if hasattr(result, 'output'):
                response_text = result.output if isinstance(result.output, str) else str(result.output)
            elif hasattr(result, 'data'):
                response_text = result.data if isinstance(result.data, str) else str(result.data)
            else:
                response_text = str(result)
            print(f"[DEBUG] {self.critic_type.value} critic response length: {len(response_text)} chars")

            # V3: Log full critic response to stdout
            print(f"[V3-CRITIC-RESPONSE] === FULL RESPONSE from {self.critic_type.value} critic ===")
            print(f"[V3-CRITIC-RESPONSE] Length: {len(response_text)} chars")
            print(f"[V3-CRITIC-RESPONSE] START >>>")
            print(response_text)
            print(f"[V3-CRITIC-RESPONSE] <<< END")

            # Parse concerns from the response
            concerns = self._parse_concerns(response_text, round_number)

            # Get files read from deps
            files_read = list(self.deps.files_read)  # Make a copy

            # Validate that critic actually read files before responding
            analysis_valid = self._validate_critic_analysis(concerns, files_read)

            print(f"[DEBUG] SingleCriticRunner finished. Concerns: {len(concerns)}, Files read: {len(files_read)}, Valid: {analysis_valid}")

            return concerns, files_read, context, response_text

        except Exception as e:
            print(f"[DEBUG] {self.critic_type.value} critic error: {str(e)}")
            # Return empty lists on error - don't crash the pipeline
            return [], [], context, f"ERROR: {str(e)}"

    def _parse_concerns(self, response: str, round_number: int) -> list[CriticConcern]:
        """Parse critic response to extract concerns.

        Handles:
        - Array format: [{"severity": "HIGH", ...}, ...]
        - Single object format: {"severity": "HIGH", ...}
        - No issues format: {"no_issues": true, "verified": [...]}
        - JSON embedded in text

        Args:
            response: The raw response from the critic
            round_number: Current round number for generating concern IDs

        Returns:
            List of CriticConcern objects
        """
        truncated = response[:200] + "..." if len(response) > 200 else response
        print(f"[DEBUG] Parsing critic response: {truncated}")

        # First, check for "no_issues" pattern in the response
        # This handles cases where we need to detect no_issues before extracting arrays
        if '"no_issues"' in response and 'true' in response.lower():
            # Try to find and parse the no_issues object specifically
            no_issues_match = re.search(r'\{\s*"no_issues"\s*:\s*true[^}]*\}', response, re.DOTALL)
            if no_issues_match:
                try:
                    no_issues_obj = json.loads(no_issues_match.group(0))
                    if no_issues_obj.get("no_issues"):
                        verified = no_issues_obj.get("verified", [])
                        print(f"[DEBUG] Critic reported no issues. Verified: {verified}")
                        return []
                except json.JSONDecodeError:
                    pass

        # Extract JSON from the response
        json_str = self._extract_json(response)
        if json_str is None:
            print(f"[DEBUG] No JSON found in critic response")
            return []

        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"[DEBUG] JSON parse error: {str(e)}")
            return []

        # Check for "no_issues" response
        if isinstance(parsed, dict) and parsed.get("no_issues"):
            verified = parsed.get("verified", [])
            print(f"[DEBUG] Critic reported no issues. Verified: {verified}")
            return []

        # Handle array of concerns
        if isinstance(parsed, list):
            # Check if this looks like a "verified" list (strings, not concern objects)
            if parsed and all(isinstance(item, str) for item in parsed):
                print(f"[DEBUG] Parsed array contains strings (likely 'verified' list), not concerns")
                return []
            concerns_data = parsed
        elif isinstance(parsed, dict):
            # Single concern object (must have severity to be a valid concern)
            if "severity" not in parsed:
                print(f"[DEBUG] JSON object doesn't have 'severity' field, not a valid concern")
                return []
            concerns_data = [parsed]
        else:
            print(f"[DEBUG] Unexpected JSON type: {type(parsed)}")
            return []

        # Convert to CriticConcern objects
        concerns = []
        for idx, concern_data in enumerate(concerns_data):
            try:
                concern_id = f"c_{round_number}_{self.critic_type.value}_{idx + 1}"

                # Map severity string to enum
                severity_str = concern_data.get("severity", "MEDIUM").upper()
                # Handle "HIGH | MEDIUM | LOW" format by taking first word
                if "|" in severity_str:
                    severity_str = severity_str.split("|")[0].strip()
                severity = ConcernSeverity(severity_str)

                concern = CriticConcern(
                    concern_id=concern_id,
                    critic=self.critic_type,
                    severity=severity,
                    description=concern_data.get("description", ""),
                    interrogation=concern_data.get("interrogation", ""),
                    required_proof=concern_data.get("required_proof", ""),
                    what_i_am_testing=concern_data.get("what_i_am_testing", ""),
                    raised_round=round_number,
                    status=ConcernStatus.OPEN,
                )

                print(f"[DEBUG] Parsed concern: {concern_id} severity={severity.value}")
                concerns.append(concern)

            except Exception as e:
                print(f"[DEBUG] Error parsing concern {idx}: {str(e)}")
                continue

        return concerns

    def _extract_json(self, text: str) -> str | None:
        """Extract JSON from text that may contain other content.

        Looks for:
        - JSON arrays: [...]
        - JSON objects: {...}

        Args:
            text: The text to extract JSON from

        Returns:
            The JSON string or None if not found
        """
        print(f"[DEBUG] Extracting JSON from text of length {len(text)}")

        # Try to find JSON array first (most common for concerns)
        array_match = re.search(r'\[[\s\S]*?\](?=\s*$|\s*[^,\]\}])', text)
        if array_match:
            # Validate it's proper JSON
            try:
                candidate = array_match.group(0)
                json.loads(candidate)
                print(f"[DEBUG] Found JSON array of length {len(candidate)}")
                return candidate
            except json.JSONDecodeError:
                pass

        # Try to find JSON array with greedy match
        array_match = re.search(r'\[[\s\S]*\]', text)
        if array_match:
            try:
                candidate = array_match.group(0)
                json.loads(candidate)
                print(f"[DEBUG] Found JSON array (greedy) of length {len(candidate)}")
                return candidate
            except json.JSONDecodeError:
                pass

        # Try to find JSON object (for no_issues or single concern)
        object_match = re.search(r'\{[\s\S]*\}', text)
        if object_match:
            try:
                candidate = object_match.group(0)
                json.loads(candidate)
                print(f"[DEBUG] Found JSON object of length {len(candidate)}")
                return candidate
            except json.JSONDecodeError:
                pass

        # Try the entire text as JSON
        try:
            json.loads(text.strip())
            print(f"[DEBUG] Entire text is valid JSON")
            return text.strip()
        except json.JSONDecodeError:
            pass

        print(f"[DEBUG] No valid JSON found in text")
        return None

    def _validate_critic_analysis(self, concerns: list[CriticConcern], files_read: list[str]) -> bool:
        """Validate that the critic actually analyzed files before responding.

        Detects when critics return "no issues" without reading any files,
        which indicates potentially invalid/lazy analysis.

        Args:
            concerns: List of concerns raised by the critic
            files_read: List of files the critic read during analysis

        Returns:
            True if analysis appears valid, False if suspicious (no files read)
        """
        critic_name = self.critic_type.value

        # If critic found concerns, analysis is considered valid regardless of files read
        # (the critic engaged with the content in some way)
        if len(concerns) > 0:
            print(f"[DEBUG] VALIDATION PASSED: Critic {critic_name} found {len(concerns)} concern(s)")
            return True

        # If no concerns AND no files read - this is suspicious
        if len(files_read) == 0:
            print(f"[WARN] VALIDATION FAILED: Critic {critic_name} reported no issues but read 0 files - analysis may be incomplete!")
            print(f"[WARN] The critic may have skipped file analysis and returned a quick 'no issues' response.")
            print(f"[WARN] This could indicate the MANDATORY read_file instruction was ignored.")
            return False

        # No concerns but files were read - critic verified and found nothing wrong
        print(f"[DEBUG] VALIDATION PASSED: Critic {critic_name} read {len(files_read)} file(s) before reporting no issues")
        return True


# =============================================================================
# CRITIC PIPELINE - Phase 4
# =============================================================================


class CriticPipeline:
    """Orchestrates running all critics in staged order.

    Handles:
    - Running critics in order: SPECIFICATION -> CORRECTNESS -> EDGE_CASE -> ROBUSTNESS -> COMPLETENESS
    - Early exit when Specification critic finds HIGH severity concerns
    - Building context for each critic with previous critics' concerns
    - Resuming pipeline after early exit fixes
    """

    def __init__(self, factory: CriticAgentFactory, config: CriticConfig):
        """Initialize the pipeline.

        Args:
            factory: Factory for creating critic agents
            config: Configuration for the critic system
        """
        self.factory = factory
        self.config = config
        self.current_round_concerns: list[CriticConcern] = []
        print(f"[DEBUG] CriticPipeline initialized with {len(config.critics)} critics")

    async def run_pipeline(self, context_data: dict, round_number: int) -> CriticRoundState:
        """Run all critics in staged order.

        Args:
            context_data: Dictionary containing:
                - original_task: str - The task description
                - historical_summary: str - Rendered HistoricalSummary
                - recent_episode: str - Recent steps in detail
                - checkpoint_message: str - What the agent claims to have done
                - previous_rounds_open_concerns: list[CriticConcern] - Open concerns from previous rounds

        Returns:
            CriticRoundState with all concerns from this round
        """
        print(f"[DEBUG] Starting critic pipeline for round {round_number}")

        # Create round state
        round_state = CriticRoundState(round_number=round_number)
        this_round_concerns: list[CriticConcern] = []
        files_read_by_critic: dict[CriticType, list[str]] = {}
        validation_failed_critics: list[CriticType] = []
        # V3: Track critic prompts and responses for logging
        critic_prompts_and_responses: dict[CriticType, tuple[str, str]] = {}

        for critic_type in self.config.critics:
            print(f"[DEBUG] Running critic: {critic_type.value}")

            # Build context for this critic
            full_context = self._build_critic_context(critic_type, context_data, this_round_concerns)

            # Create and run the critic (with retry if it skips file reading)
            concerns = []
            files_read = []
            critic_prompt = ""
            critic_response = ""
            max_attempts = 2  # Retry once if critic skips file reading

            for attempt in range(1, max_attempts + 1):
                try:
                    agent = self.factory.create_critic_agent(critic_type)
                    deps = self.factory.create_deps(critic_type)
                    runner = SingleCriticRunner(agent, critic_type, deps)
                    concerns, files_read, critic_prompt, critic_response = await runner.run(full_context, round_number)

                    # Check if critic skipped file reading (no concerns AND no files read)
                    if len(concerns) == 0 and len(files_read) == 0 and attempt < max_attempts:
                        print(f"[WARN] Critic {critic_type.value} skipped file reading on attempt {attempt}. Retrying with stronger prompt...")
                        # Prepend a stronger reminder to the context for retry
                        retry_prefix = (
                            "IMPORTANT REMINDER: Your previous attempt was REJECTED because you did not use the read_file tool.\n"
                            "You MUST call read_file at least once before responding. This is NON-NEGOTIABLE.\n"
                            "If you respond without calling read_file, your analysis will be rejected again.\n\n"
                        )
                        full_context = retry_prefix + full_context
                        continue  # Retry

                    break  # Success or final attempt

                except Exception as e:
                    print(f"[DEBUG] Error running {critic_type.value} critic (attempt {attempt}): {str(e)}")
                    concerns = []
                    files_read = []
                    critic_prompt = full_context
                    critic_response = f"ERROR: {str(e)}"
                    break  # Don't retry on exceptions

            # Store files read by this critic
            files_read_by_critic[critic_type] = files_read

            # V3: Store prompt and response for this critic
            critic_prompts_and_responses[critic_type] = (critic_prompt, critic_response)

            # Track validation failures (no concerns AND no files read after all attempts)
            if len(concerns) == 0 and len(files_read) == 0:
                validation_failed_critics.append(critic_type)

            # Add concerns to this round
            this_round_concerns.extend(concerns)
            round_state.critics_completed.append(critic_type)

            print(f"[DEBUG] {critic_type.value} completed. Found {len(concerns)} concerns, read {len(files_read)} files. Total concerns so far: {len(this_round_concerns)}")

        # Pipeline completed - all critics always run (early exit disabled in V4)
        round_state.concerns = this_round_concerns
        round_state.files_read_by_critic = files_read_by_critic
        round_state.validation_failed_critics = validation_failed_critics
        round_state.critic_prompts_and_responses = critic_prompts_and_responses  # V3
        print(f"[DEBUG] Critic pipeline complete. Total concerns: {len(this_round_concerns)}")
        print(f"[DEBUG] Pipeline collected files_read_by_critic: {{{', '.join(f'{k.value}: {len(v)} files' for k, v in files_read_by_critic.items())}}}")
        if validation_failed_critics:
            print(f"[WARN] Pipeline has {len(validation_failed_critics)} critic(s) that skipped file reading: {[c.value for c in validation_failed_critics]}")
        else:
            print(f"[DEBUG] All critics passed validation (either found concerns or read files)")
        return round_state

    def _build_critic_context(
        self,
        critic_type: CriticType,
        context_data: dict,
        this_round_concerns: list[CriticConcern],
        max_context_chars: int = 80000  # ~20000 tokens
    ) -> str:
        """Build the full context string for a critic.

        Args:
            critic_type: The type of critic to build context for
            context_data: The base context data
            this_round_concerns: Concerns from earlier critics in this round
            max_context_chars: Maximum total context size in characters (default 60000 ≈ 15K tokens)

        Returns:
            Full context string with critic-specific prompt
        """
        print(f"[DEBUG] Building context for {critic_type.value}")

        # Format previous critics' concerns from this round
        previous_critics_json = "None"
        if this_round_concerns:
            previous_critics_json = json.dumps([c.to_dict() for c in this_round_concerns], indent=2)

        # Format previous rounds' open concerns
        previous_rounds_json = "None"
        if context_data.get("previous_rounds_open_concerns"):
            open_concerns = [
                c for c in context_data["previous_rounds_open_concerns"]
                if c.status == ConcernStatus.OPEN
            ]
            if open_concerns:
                previous_rounds_json = json.dumps([c.to_dict() for c in open_concerns], indent=2)

        # Get recent_episode and truncate if needed
        recent_episode = context_data.get("recent_episode", "")
        original_recent_episode_len = len(recent_episode)

        # V4: Get rolling summary (replaces old historical_summary with 5K cap)
        historical_summary = context_data.get("historical_summary", "")
        max_historical_chars = MAX_SUMMARY_BUDGET  # V4: Allow full rolling summary budget (25K)
        if len(historical_summary) > max_historical_chars:
            historical_summary = historical_summary[:max_historical_chars] + "\n[... rolling summary truncated ...]"
            print(f"[V4-SUMMARY] Truncated rolling summary from {len(context_data.get('historical_summary', ''))} to {len(historical_summary)} chars")

        # V4: Get latest eval output
        eval_output = context_data.get("eval_output", "")
        if not eval_output:
            eval_output = "(No eval/test runs detected yet — agent has not used run_eval tool)"
        print(f"[V4-EVAL] Eval output for critic: {len(eval_output)} chars")

        # Build base context from template
        base_context = CRITIC_BASE_CONTEXT_TEMPLATE.format(
            original_task=context_data.get("original_task", ""),
            historical_summary=historical_summary,
            eval_output=eval_output,
            recent_episode=recent_episode,
            checkpoint_message=context_data.get("checkpoint_message", ""),
            previous_critics_this_round=previous_critics_json,
            previous_rounds_open_concerns=previous_rounds_json,
        )

        # Get the critic-specific prompt and insert base context
        # Use replace() instead of format() because prompts contain JSON examples with curly braces
        critic_prompt = CRITIC_PROMPTS[critic_type]
        full_context = critic_prompt.replace("{base_critic_context}", base_context)

        original_len = len(full_context)

        # Final size check - if still too large, truncate recent_episode more aggressively
        if len(full_context) > max_context_chars:
            # Calculate how much we need to cut
            excess = len(full_context) - max_context_chars
            # Truncate recent_episode
            truncated_recent = recent_episode[:len(recent_episode) - excess - 100]  # Leave buffer
            truncated_recent += "\n\n[... context truncated to fit size limit ...]"

            # Rebuild with truncated recent_episode
            base_context = CRITIC_BASE_CONTEXT_TEMPLATE.format(
                original_task=context_data.get("original_task", ""),
                historical_summary=historical_summary,
                eval_output=eval_output,
                recent_episode=truncated_recent,
                checkpoint_message=context_data.get("checkpoint_message", ""),
                previous_critics_this_round=previous_critics_json,
                previous_rounds_open_concerns=previous_rounds_json,
            )
            full_context = critic_prompt.replace("{base_critic_context}", base_context)
            print(f"[DEBUG] TRUNCATED context from {original_len} to {len(full_context)} chars (max: {max_context_chars})")

        print(f"[V4-CRITIC] Built context for {critic_type.value}: {len(full_context)} chars")
        print(f"[V4-CRITIC]   rolling_summary: {len(historical_summary)} chars")
        print(f"[V4-CRITIC]   eval_output: {len(eval_output)} chars")
        print(f"[V4-CRITIC]   recent_episode: {original_recent_episode_len} chars")
        return full_context

    async def resume_after_early_exit(
        self,
        context_data: dict,
        round_state: CriticRoundState
    ) -> CriticRoundState:
        """Resume pipeline after a HIGH specification concern was fixed and verified.

        Runs only the critics that didn't run yet.

        Args:
            context_data: The context data (may be updated after fixes)
            round_state: The round state from the early exit

        Returns:
            Updated CriticRoundState with all critics completed
        """
        completed = [c.value for c in round_state.critics_completed]
        print(f"[DEBUG] Resuming pipeline after early exit. Already completed: {completed}")

        remaining_critics = [c for c in self.config.critics if c not in round_state.critics_completed]
        print(f"[DEBUG] Remaining critics to run: {[c.value for c in remaining_critics]}")

        # Use existing concerns as the starting point
        this_round_concerns = list(round_state.concerns)

        for critic_type in remaining_critics:
            print(f"[DEBUG] Running critic: {critic_type.value}")

            # Build context for this critic
            full_context = self._build_critic_context(critic_type, context_data, this_round_concerns)

            # Create and run the critic
            try:
                agent = self.factory.create_critic_agent(critic_type)
                deps = self.factory.create_deps(critic_type)
                runner = SingleCriticRunner(agent, critic_type, deps)
                concerns, _files_read, _prompt, _response = await runner.run(full_context, round_state.round_number)
            except Exception as e:
                print(f"[DEBUG] Error running {critic_type.value} critic: {str(e)}")
                concerns = []

            # Add concerns to this round
            this_round_concerns.extend(concerns)
            round_state.critics_completed.append(critic_type)

            print(f"[DEBUG] {critic_type.value} completed. Found {len(concerns)} concerns. Total: {len(this_round_concerns)}")

        # Update round state
        round_state.concerns = this_round_concerns
        round_state.early_exit = False
        round_state.early_exit_reason = None

        print(f"[DEBUG] Pipeline resumed and completed. Total concerns: {len(round_state.concerns)}")
        return round_state

    def get_ordered_concerns(self, concerns: list[CriticConcern]) -> list[CriticConcern]:
        """Return concerns sorted by severity: HIGH first, then MEDIUM, then LOW.

        Args:
            concerns: List of concerns to sort

        Returns:
            Sorted list of concerns
        """
        print(f"[DEBUG] Ordering {len(concerns)} concerns by severity")

        severity_order = {
            ConcernSeverity.HIGH: 0,
            ConcernSeverity.MEDIUM: 1,
            ConcernSeverity.LOW: 2,
        }

        return sorted(concerns, key=lambda c: severity_order[c.severity])


def _generate_summary_message(summary: dict) -> str:
    """Generate a human-readable summary message.

    Args:
        summary: Summary dict with high_count, medium_count, low_count

    Returns:
        Human-readable message string
    """
    if summary["high_count"] > 0:
        return f"{summary['high_count']} critical issue(s) must be fixed before proceeding"
    elif summary["medium_count"] > 0:
        return f"{summary['medium_count']} issue(s) should be addressed"
    elif summary["low_count"] > 0:
        return f"{summary['low_count']} minor issue(s) noted"
    else:
        return "No issues found"


def format_concerns_for_agent(round_state: CriticRoundState) -> str:
    """Format concerns as a JSON message to send to the main agent.

    Args:
        round_state: The critic round state with concerns

    Returns:
        JSON string formatted for the main agent
    """
    print(f"[DEBUG] Formatting {len(round_state.concerns)} concerns for agent")

    ordered_concerns = round_state.get_ordered_concerns()
    summary = round_state.get_summary()

    output = {
        "round": round_state.round_number,
        "concerns": [c.to_dict() for c in ordered_concerns],
        "summary": {
            "high_count": summary["high_count"],
            "medium_count": summary["medium_count"],
            "low_count": summary["low_count"],
            "total_concerns": summary["total_concerns"],
            "message": _generate_summary_message(summary),
        },
        "early_exit": round_state.early_exit,
    }

    if round_state.early_exit_reason:
        output["early_exit_reason"] = round_state.early_exit_reason

    result = json.dumps(output, indent=2)
    print(f"[DEBUG] Formatted concerns JSON: {len(result)} chars")
    return result


# =============================================================================
# END CRITIC PIPELINE
# =============================================================================


# =============================================================================
# CRITIC VERIFICATION LOOP - Phase 5
# =============================================================================


class CriticVerifier:
    """Verifies whether the main agent actually fixed the concerns.

    After the main agent responds to concerns, the originating critic
    re-verifies each concern to determine if it's truly resolved.

    Handles:
    - Routing verification to the correct critic type
    - Building verification context with concern + agent response
    - Parsing verification results
    - Detecting new concerns introduced by fixes
    """

    def __init__(self, factory: CriticAgentFactory, config: CriticConfig):
        """Initialize the verifier.

        Args:
            factory: Factory for creating critic agents
            config: Configuration for the critic system
        """
        self.factory = factory
        self.config = config
        print(f"[DEBUG] CriticVerifier initialized")

    async def verify_responses(
        self,
        agent_responses: list[AgentConcernResponse],
        original_concerns: list[CriticConcern],
        recent_episode: str
    ) -> list[CriticVerificationResult]:
        """Verify all agent responses to concerns.

        Args:
            agent_responses: List of agent responses to concerns
            original_concerns: List of original concerns (to find the critic type)
            recent_episode: Recent agent activity for context

        Returns:
            List of verification results
        """
        print(f"[DEBUG] Verifying {len(agent_responses)} agent responses")

        # Build a lookup dict for original concerns by ID
        concern_lookup = {c.concern_id: c for c in original_concerns}

        results = []
        for response in agent_responses:
            concern = concern_lookup.get(response.concern_id)
            if concern is None:
                print(f"[DEBUG] Warning: Response references unknown concern_id: {response.concern_id}")
                continue

            result = await self._verify_single_response(response, concern, recent_episode)
            results.append(result)

        print(f"[DEBUG] Verification complete. {len(results)} results")
        return results

    async def _verify_single_response(
        self,
        response: AgentConcernResponse,
        concern: CriticConcern,
        recent_episode: str
    ) -> CriticVerificationResult:
        """Verify a single agent response.

        Args:
            response: The agent's response to the concern
            concern: The original concern being addressed
            recent_episode: Recent agent activity for context

        Returns:
            Verification result
        """
        print(f"[DEBUG] Verifying response for {concern.concern_id} (critic: {concern.critic.value})")

        # Build the verification context
        verification_context = self._build_verification_context(concern, response, recent_episode)

        try:
            # Create the critic agent for verification
            agent = self.factory.create_critic_agent(concern.critic)
            deps = self.factory.create_deps(concern.critic)

            # Run the verification
            async with agent:
                result = await agent.run(verification_context, deps=deps)

            # Get the response text
            # pydantic-ai v1.51+ uses .output, older versions used .data
            if hasattr(result, 'output'):
                response_text = result.output if isinstance(result.output, str) else str(result.output)
            elif hasattr(result, 'data'):
                response_text = result.data if isinstance(result.data, str) else str(result.data)
            else:
                response_text = str(result)
            print(f"[DEBUG] Verification response length: {len(response_text)} chars")

            # Parse the verification result
            verification_result = self._parse_verification_result(response_text, concern.concern_id)
            return verification_result

        except Exception as e:
            print(f"[DEBUG] Error during verification of {concern.concern_id}: {str(e)}")
            # On error, return a result indicating we couldn't verify (treat as still open)
            return CriticVerificationResult(
                concern_id=concern.concern_id,
                verification_result=VerificationResult.STILL_OPEN,
                explanation=f"Verification failed due to error: {str(e)}",
                evidence_checked="None - verification failed",
                new_concerns=[],
            )

    def _build_verification_context(
        self,
        concern: CriticConcern,
        response: AgentConcernResponse,
        recent_episode: str
    ) -> str:
        """Build the context string for verification.

        Args:
            concern: The original concern
            response: The agent's response to the concern
            recent_episode: Recent agent activity

        Returns:
            Full verification context string
        """
        print(f"[DEBUG] Building verification context for {concern.concern_id}")

        # Get the critic type and focus
        critic_type = concern.critic
        critic_focus = CRITIC_FOCUS[critic_type]

        # Build concern JSON
        concern_json = json.dumps(concern.to_dict(), indent=2)

        # Build the verification prompt using CRITIC_VERIFICATION_PROMPT
        # Use replace() instead of format() because the template contains JSON with curly braces
        verification_context = CRITIC_VERIFICATION_PROMPT
        verification_context = verification_context.replace("{critic_type}", critic_type.value.upper())
        verification_context = verification_context.replace("{critic_focus}", critic_focus)
        verification_context = verification_context.replace("{concern_json}", concern_json)
        verification_context = verification_context.replace("{concern_id}", concern.concern_id)
        verification_context = verification_context.replace("{status}", response.status)
        verification_context = verification_context.replace("{direct_answer}", response.direct_answer)
        verification_context = verification_context.replace("{action_taken}", response.action_taken or "N/A")
        verification_context = verification_context.replace("{evidence}", response.evidence or "N/A")
        verification_context = verification_context.replace("{trace}", response.trace or "N/A")
        verification_context = verification_context.replace("{dispute_reason}", response.dispute_reason or "N/A")
        verification_context = verification_context.replace("{updated_solution_state_recent_episode}", recent_episode)

        print(f"[DEBUG] Verification context built: {len(verification_context)} chars")
        return verification_context

    def _parse_verification_result(
        self,
        critic_response: str,
        concern_id: str
    ) -> CriticVerificationResult:
        """Parse the critic's verification response.

        Args:
            critic_response: Raw response from the critic
            concern_id: The concern ID being verified

        Returns:
            Parsed verification result
        """
        truncated = critic_response[:200] + "..." if len(critic_response) > 200 else critic_response
        print(f"[DEBUG] Parsing verification result: {truncated}")

        # Extract JSON from the response
        json_str = self._extract_json(critic_response)
        if json_str is None:
            print(f"[DEBUG] No JSON found in verification response")
            return CriticVerificationResult(
                concern_id=concern_id,
                verification_result=VerificationResult.STILL_OPEN,
                explanation="Could not parse verification response",
                evidence_checked="N/A",
                new_concerns=[],
            )

        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"[DEBUG] JSON parse error: {str(e)}")
            return CriticVerificationResult(
                concern_id=concern_id,
                verification_result=VerificationResult.STILL_OPEN,
                explanation=f"JSON parse error: {str(e)}",
                evidence_checked="N/A",
                new_concerns=[],
            )

        # Extract verification result
        result_str = parsed.get("verification_result", "STILL_OPEN").upper()
        # Handle "VERIFIED_FIXED | VERIFIED_DISPUTED | REJECTED | STILL_OPEN" format
        if "|" in result_str:
            result_str = result_str.split("|")[0].strip()

        try:
            verification_result = VerificationResult(result_str)
        except ValueError:
            print(f"[DEBUG] Unknown verification result: {result_str}, defaulting to STILL_OPEN")
            verification_result = VerificationResult.STILL_OPEN

        # Extract new concerns if any
        new_concerns_data = parsed.get("new_concerns", [])
        new_concerns = []
        if isinstance(new_concerns_data, list):
            for item in new_concerns_data:
                if isinstance(item, str):
                    # Simple string description of new concern
                    new_concerns.append(item)
                elif isinstance(item, dict):
                    # Full concern object - extract description
                    new_concerns.append(item.get("description", str(item)))

        result = CriticVerificationResult(
            concern_id=parsed.get("concern_id", concern_id),
            verification_result=verification_result,
            explanation=parsed.get("explanation", ""),
            evidence_checked=parsed.get("evidence_checked", ""),
            new_concerns=new_concerns,
        )

        print(f"[DEBUG] Parsed verification: {result.verification_result.value}")
        return result

    def _extract_json(self, text: str) -> str | None:
        """Extract JSON from text that may contain other content.

        Args:
            text: The text to extract JSON from

        Returns:
            The JSON string or None if not found
        """
        print(f"[DEBUG] Extracting JSON from verification response (length: {len(text)})")

        # Try to find JSON object (verification responses are always objects)
        object_match = re.search(r'\{[\s\S]*\}', text)
        if object_match:
            try:
                candidate = object_match.group(0)
                json.loads(candidate)
                print(f"[DEBUG] Found JSON object of length {len(candidate)}")
                return candidate
            except json.JSONDecodeError:
                pass

        # Try the entire text as JSON
        try:
            json.loads(text.strip())
            print(f"[DEBUG] Entire text is valid JSON")
            return text.strip()
        except json.JSONDecodeError:
            pass

        print(f"[DEBUG] No valid JSON found in verification response")
        return None


def update_concerns_from_verification(
    concerns: list[CriticConcern],
    verifications: list[CriticVerificationResult]
) -> list[CriticConcern]:
    """Update concern statuses based on verification results.

    Args:
        concerns: List of concerns to update
        verifications: List of verification results

    Returns:
        Updated list of concerns with new statuses
    """
    print(f"[DEBUG] Updating {len(concerns)} concerns from {len(verifications)} verifications")

    # Build lookup for verifications
    verification_lookup = {v.concern_id: v for v in verifications}

    updated_concerns = []
    for concern in concerns:
        verification = verification_lookup.get(concern.concern_id)

        if verification is None:
            # No verification for this concern - keep as-is
            updated_concerns.append(concern)
            continue

        # Map verification result to concern status
        old_status = concern.status
        if verification.verification_result == VerificationResult.VERIFIED_FIXED:
            concern.status = ConcernStatus.VERIFIED
        elif verification.verification_result == VerificationResult.VERIFIED_DISPUTED:
            concern.status = ConcernStatus.VERIFIED_DISPUTED
        elif verification.verification_result == VerificationResult.REJECTED:
            concern.status = ConcernStatus.REJECTED
        elif verification.verification_result == VerificationResult.STILL_OPEN:
            concern.status = ConcernStatus.STILL_OPEN

        # Add to resolution history
        concern.resolution_history.append({
            "verification_result": verification.verification_result.value,
            "explanation": verification.explanation,
            "evidence_checked": verification.evidence_checked,
        })

        print(f"[DEBUG] Concern {concern.concern_id}: {old_status.value} -> {concern.status.value}")
        updated_concerns.append(concern)

    return updated_concerns


def extract_new_concerns_from_verification(
    verifications: list[CriticVerificationResult],
    round_number: int
) -> list[CriticConcern]:
    """Extract new concerns identified during verification.

    Verifications may reveal new issues introduced by the agent's fixes.

    Args:
        verifications: List of verification results
        round_number: Current round number for concern ID generation

    Returns:
        List of new CriticConcern objects
    """
    print(f"[DEBUG] Extracting new concerns from {len(verifications)} verifications")

    new_concerns = []
    concern_counter = 1

    for verification in verifications:
        if not verification.new_concerns:
            continue

        for new_concern_desc in verification.new_concerns:
            # Generate a new concern ID
            # Use "verification" as the critic type since this came from verification
            concern_id = f"c_{round_number}_verification_{concern_counter}"
            concern_counter += 1

            # Create a new concern from the description
            # These are typically simpler concerns raised during verification
            new_concern = CriticConcern(
                concern_id=concern_id,
                critic=CriticType.CORRECTNESS,  # Default to correctness for verification-discovered issues
                severity=ConcernSeverity.MEDIUM,  # Default to medium
                description=new_concern_desc if isinstance(new_concern_desc, str) else str(new_concern_desc),
                interrogation="This issue was discovered while verifying a fix. Please address it.",
                required_proof="Show that the issue has been resolved",
                what_i_am_testing="Issue introduced during fix implementation",
                raised_round=round_number,
                status=ConcernStatus.OPEN,
            )
            new_concerns.append(new_concern)

            print(f"[DEBUG] Created new concern from verification: {concern_id}")

    print(f"[DEBUG] Extracted {len(new_concerns)} new concerns from verifications")
    return new_concerns


# =============================================================================
# END CRITIC VERIFICATION LOOP
# =============================================================================


# =============================================================================
# MAIN ORCHESTRATOR INTEGRATION - Phase 6
# =============================================================================


# Regex pattern to detect critic_needed signal in agent output
# Matches: {"critic_needed": true, "checkpoint": "..."} with optional whitespace
CRITIC_SIGNAL_PATTERN = re.compile(
    r'\{\s*"critic_needed"\s*:\s*true\s*,\s*"checkpoint"\s*:\s*"([^"]+)"\s*\}',
    re.IGNORECASE | re.DOTALL
)

# Alternative pattern for single quotes or varied formatting
CRITIC_SIGNAL_PATTERN_ALT = re.compile(
    r'\{\s*[\'"]critic_needed[\'"]\s*:\s*true\s*,\s*[\'"]checkpoint[\'"]\s*:\s*[\'"]([^\'"]+)[\'"]\s*\}',
    re.IGNORECASE | re.DOTALL
)


class TerminationReason(Enum):
    """Reasons for terminating the critic loop."""
    NO_CONCERNS = "no_concerns"  # No concerns found
    ALL_VERIFIED = "all_verified"  # All concerns verified fixed
    ONLY_LOW_REMAINING = "only_low_remaining"  # Only LOW severity remains
    MAX_ROUNDS_REACHED = "max_rounds_reached"  # Hit round limit
    EVAL_PASSING_SPEC_OK = "eval_passing_spec_ok"  # V5 [H]: Evals pass + specification verified
    EARLY_EXIT_UNRESOLVED = "early_exit_unresolved"  # HIGH spec concern not resolved after retries
    NOT_TERMINATED = "not_terminated"  # Critic loop should continue


@dataclass
class TerminationResult:
    """Result of termination condition check."""
    should_terminate: bool
    reason: TerminationReason
    message: str
    remaining_concerns: list[CriticConcern] = field(default_factory=list)
    accepted_risks: list[CriticConcern] = field(default_factory=list)
    unresolved_risks: list[CriticConcern] = field(default_factory=list)

    def __post_init__(self):
        print(f"[DEBUG] TerminationResult created: should_terminate={self.should_terminate}, reason={self.reason.value}")
        print(f"[DEBUG]   message: {self.message}")
        print(f"[DEBUG]   remaining={len(self.remaining_concerns)}, accepted={len(self.accepted_risks)}, unresolved={len(self.unresolved_risks)}")


@dataclass
class OrchestratorState:
    """State maintained by the orchestrator across critic rounds.

    Tracks round count, concerns across rounds, and historical summary.
    """
    round_number: int = 0
    all_concerns: list[CriticConcern] = field(default_factory=list)
    historical_summary: HistoricalSummary = field(default_factory=HistoricalSummary)
    early_exit_active: bool = False
    early_exit_retry_count: int = 0
    max_early_exit_retries: int = 3
    terminated: bool = False
    termination_result: TerminationResult | None = None
    # V5 [H]: Track whether latest eval passed for success-aware termination
    latest_eval_passed: bool = False

    def __post_init__(self):
        print(f"[DEBUG] OrchestratorState created: round={self.round_number}, terminated={self.terminated}")

    def get_open_concerns(self) -> list[CriticConcern]:
        """Get concerns that are still open (not verified or verified_disputed)."""
        open_statuses = {ConcernStatus.OPEN, ConcernStatus.REJECTED, ConcernStatus.STILL_OPEN}
        return [c for c in self.all_concerns if c.status in open_statuses]

    def get_concerns_by_severity(self, severity: ConcernSeverity) -> list[CriticConcern]:
        """Get open concerns of a specific severity."""
        return [c for c in self.get_open_concerns() if c.severity == severity]


def detect_critic_signal(text: str) -> tuple[bool, str | None]:
    """Detect critic_needed signal in agent output.

    Searches for the pattern: {"critic_needed": true, "checkpoint": "..."}

    Args:
        text: The agent's output text to search

    Returns:
        Tuple of (signal_found, checkpoint_message)
    """
    print(f"[DEBUG] Searching for critic signal in text of length {len(text)}")

    # Try primary pattern first
    match = CRITIC_SIGNAL_PATTERN.search(text)
    if match:
        checkpoint = match.group(1)
        print(f"[DEBUG] Found critic signal with checkpoint: {checkpoint}")
        return True, checkpoint

    # Try alternative pattern
    match_alt = CRITIC_SIGNAL_PATTERN_ALT.search(text)
    if match_alt:
        checkpoint = match_alt.group(1)
        print(f"[DEBUG] Found critic signal (alt pattern) with checkpoint: {checkpoint}")
        return True, checkpoint

    # Check for just critic_needed: true without checkpoint
    if '"critic_needed"' in text.lower() and 'true' in text.lower():
        print(f"[DEBUG] Found critic_needed=true but no checkpoint extracted")
        return True, "(no checkpoint message)"

    print(f"[DEBUG] No critic signal found")
    return False, None


def parse_agent_concern_responses(text: str) -> list[AgentConcernResponse]:
    """Parse agent's responses to critic concerns from output.

    Looks for JSON response format with concern_id and status fields.

    Args:
        text: The agent's output text containing responses

    Returns:
        List of parsed AgentConcernResponse objects
    """
    print(f"[DEBUG] Parsing agent concern responses from text of length {len(text)}")

    responses = []

    # Try to find responses JSON array or object
    # Look for "responses" array first
    responses_match = re.search(r'"responses"\s*:\s*\[([\s\S]*?)\]', text)
    if responses_match:
        try:
            # Reconstruct the JSON
            json_str = '{"responses": [' + responses_match.group(1) + ']}'
            parsed = json.loads(json_str)
            for resp_data in parsed.get("responses", []):
                response = _parse_single_response(resp_data)
                if response:
                    responses.append(response)
            print(f"[DEBUG] Parsed {len(responses)} responses from 'responses' array")
            return responses
        except json.JSONDecodeError as e:
            print(f"[DEBUG] Failed to parse responses array: {e}")

    # Look for individual response objects
    response_pattern = re.compile(
        r'\{\s*"concern_id"\s*:\s*"([^"]+)"[\s\S]*?"status"\s*:\s*"([^"]+)"[\s\S]*?\}',
        re.DOTALL
    )

    for match in response_pattern.finditer(text):
        try:
            # Try to extract the full object
            start = match.start()
            # Find matching closing brace
            brace_count = 0
            end = start
            for i, char in enumerate(text[start:]):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end = start + i + 1
                        break

            json_str = text[start:end]
            resp_data = json.loads(json_str)
            response = _parse_single_response(resp_data)
            if response:
                responses.append(response)
        except (json.JSONDecodeError, IndexError) as e:
            print(f"[DEBUG] Failed to parse individual response: {e}")
            continue

    print(f"[DEBUG] Parsed {len(responses)} agent concern responses")
    return responses


def _parse_single_response(data: dict) -> AgentConcernResponse | None:
    """Parse a single response dictionary into AgentConcernResponse."""
    if not isinstance(data, dict):
        return None

    concern_id = data.get("concern_id")
    status = data.get("status")

    if not concern_id or not status:
        return None

    return AgentConcernResponse(
        concern_id=concern_id,
        status=status.upper(),
        direct_answer=data.get("direct_answer", ""),
        action_taken=data.get("action_taken"),
        evidence=data.get("evidence"),
        trace=data.get("trace"),
        dispute_reason=data.get("dispute_reason"),
    )


# =============================================================================
# V5 CORE FUNCTIONS: Loop Detection [B], Auto-Trigger [A], Escalation [E],
#                    Success Detection [H]
# =============================================================================


def detect_repetition_loop(traj_logger: Any) -> tuple[bool, str]:
    """V5 [B]: Detect if the agent is stuck in a repetitive action cycle.

    Looks at recent tool calls and checks for repeating subsequences.

    Args:
        traj_logger: TrajectoryLogger with recorded steps

    Returns:
        Tuple of (is_looping, description_of_pattern)
    """
    # Collect recent tool call signatures
    signatures = []
    recent_steps = traj_logger.steps[-LOOP_DETECTION_WINDOW:]

    for step in recent_steps:
        if not step.tool_calls:
            continue
        for tc in step.tool_calls:
            sig = tc.function_name
            # For write_file, include the target path (not content) to detect same-file rewrites
            if tc.function_name == "write_file" and isinstance(tc.arguments, dict):
                path = tc.arguments.get("path", "")
                sig += f":{path}"
            elif tc.function_name == "bash" and isinstance(tc.arguments, dict):
                cmd = tc.arguments.get("command", "")
                # Use first 40 chars of command as signature
                sig += f":{cmd[:40]}"
            elif tc.function_name == "run_eval" and isinstance(tc.arguments, dict):
                cmd = tc.arguments.get("command", "")
                sig += f":{cmd[:40]}"
            signatures.append(sig)

    if len(signatures) < LOOP_CYCLE_MIN_LENGTH * 3:
        return False, ""

    # Check for repeating subsequences of length 2-5
    for cycle_len in range(LOOP_CYCLE_MIN_LENGTH, LOOP_CYCLE_MAX_LENGTH + 1):
        if len(signatures) < cycle_len * 3:
            continue
        # Check if the last 3 cycles are the same
        last = signatures[-cycle_len:]
        prev = signatures[-2 * cycle_len:-cycle_len]
        prev2 = signatures[-3 * cycle_len:-2 * cycle_len]

        if last == prev and prev == prev2:
            pattern_desc = " → ".join(last)
            msg = f"Repeating cycle of {cycle_len} actions detected (×3): {pattern_desc}"
            print(f"[V5-LOOP] {msg}")
            return True, msg

    # Also check for 2-repeat (less strict)
    for cycle_len in range(LOOP_CYCLE_MIN_LENGTH, LOOP_CYCLE_MAX_LENGTH + 1):
        if len(signatures) < cycle_len * 2:
            continue
        last = signatures[-cycle_len:]
        prev = signatures[-2 * cycle_len:-cycle_len]
        if last == prev:
            pattern_desc = " → ".join(last)
            msg = f"Repeating cycle of {cycle_len} actions detected (×2): {pattern_desc}"
            print(f"[V5-LOOP] {msg}")
            return True, msg

    return False, ""


def detect_brute_force(traj_logger: Any) -> tuple[bool, str]:
    """V5 [B]: Detect if the agent is running the same command repeatedly with different inputs.

    Checks if >BRUTE_FORCE_THRESHOLD of recent tool calls share the same command prefix.

    Args:
        traj_logger: TrajectoryLogger with recorded steps

    Returns:
        Tuple of (is_brute_forcing, description)
    """
    recent_steps = traj_logger.steps[-BRUTE_FORCE_WINDOW:]
    cmd_prefixes = []

    for step in recent_steps:
        if not step.tool_calls:
            continue
        for tc in step.tool_calls:
            if tc.function_name in ("bash", "run_eval") and isinstance(tc.arguments, dict):
                cmd = tc.arguments.get("command", "")
                # Use first 50 chars as prefix
                cmd_prefixes.append(cmd[:50])

    if len(cmd_prefixes) < 8:
        return False, ""

    from collections import Counter
    counts = Counter(cmd_prefixes)
    most_common_prefix, most_common_count = counts.most_common(1)[0]

    ratio = most_common_count / len(cmd_prefixes)
    if ratio > BRUTE_FORCE_THRESHOLD:
        msg = f"Agent ran '{most_common_prefix}...' {most_common_count}/{len(cmd_prefixes)} times ({ratio:.0%})"
        print(f"[V5-LOOP] Brute-force detected: {msg}")
        return True, msg

    return False, ""


def count_consecutive_eval_failures(traj_logger: Any) -> int:
    """V5 [A]: Count consecutive eval failures from the end of the trajectory.

    Scans backwards through steps looking for run_eval tool calls and
    counts how many consecutive ones have non-zero exit codes.

    Args:
        traj_logger: TrajectoryLogger with recorded steps

    Returns:
        Number of consecutive eval failures from the end
    """
    consecutive_failures = 0

    # Walk backwards through steps
    for step in reversed(traj_logger.steps):
        if not step.tool_calls:
            continue
        for tc in step.tool_calls:
            if tc.function_name != "run_eval":
                continue

            # Check exit code from observation
            exit_code = None
            if step.observation and step.observation.results:
                for obs_result in step.observation.results:
                    if obs_result.source_call_id == tc.tool_call_id and obs_result.content:
                        if "Exit code:" in obs_result.content:
                            try:
                                exit_code = int(obs_result.content.split("Exit code:")[-1].strip().split()[0])
                            except (ValueError, IndexError):
                                pass
                        break

            if exit_code is not None and exit_code != 0:
                consecutive_failures += 1
            else:
                # Either exit_code == 0 (pass) or no exit code found — stop counting
                return consecutive_failures

    return consecutive_failures


def check_eval_passing(traj_logger: Any) -> bool:
    """V5 [H]: Check if the latest eval run passed (exit code 0).

    Args:
        traj_logger: TrajectoryLogger with recorded steps

    Returns:
        True if the latest eval passed, False otherwise
    """
    # Walk backwards to find the latest run_eval
    for step in reversed(traj_logger.steps):
        if not step.tool_calls:
            continue
        for tc in step.tool_calls:
            if tc.function_name != "run_eval":
                continue

            if step.observation and step.observation.results:
                for obs_result in step.observation.results:
                    if obs_result.source_call_id == tc.tool_call_id and obs_result.content:
                        if "Exit code:" in obs_result.content:
                            try:
                                exit_code = int(obs_result.content.split("Exit code:")[-1].strip().split()[0])
                                return exit_code == 0
                            except (ValueError, IndexError):
                                pass
                        break
            return False  # Found eval but couldn't determine exit code

    return False  # No eval found


def check_escalated_concerns(state: OrchestratorState) -> list[CriticConcern]:
    """V5 [E]: Find HIGH concerns that have persisted across multiple rounds.

    A concern is "escalated" if a HIGH severity concern of the same critic_type
    was raised in a previous round and a new HIGH concern from the same critic
    exists in the current/latest round.

    Args:
        state: Current orchestrator state

    Returns:
        List of escalated concerns
    """
    if state.round_number < ESCALATION_ROUND_THRESHOLD:
        return []

    escalated = []
    open_concerns = state.get_open_concerns()
    high_open = [c for c in open_concerns if c.severity == ConcernSeverity.HIGH]

    for concern in high_open:
        # Check if a similar HIGH concern existed in earlier rounds
        similar_in_prev_rounds = [
            c for c in state.all_concerns
            if c.critic_type == concern.critic_type
            and c.severity == ConcernSeverity.HIGH
            and c.concern_id != concern.concern_id
            and c.round_number < concern.round_number
        ]
        if len(similar_in_prev_rounds) >= ESCALATION_ROUND_THRESHOLD - 1:
            escalated.append(concern)
            print(f"[V5-ESCALATE] Concern {concern.concern_id} ({concern.critic_type.value}) "
                  f"has persisted across {len(similar_in_prev_rounds) + 1} rounds — escalating")

    return escalated


def build_strategy_intervention_prompt(
    loop_detected: bool,
    loop_description: str,
    brute_force_detected: bool,
    brute_force_description: str,
) -> str:
    """V5 [B]: Build a strategy intervention message when the agent is stuck.

    This is injected into the agent prompt when loop/brute-force is detected
    to break the agent out of its pattern.

    Args:
        loop_detected: Whether a repetition loop was detected
        loop_description: Description of the detected loop pattern
        brute_force_detected: Whether brute-force was detected
        brute_force_description: Description of the brute-force pattern

    Returns:
        Strategy intervention prompt text
    """
    lines = [
        "=" * 60,
        "STRATEGY INTERVENTION (system-generated — you are stuck)",
        "=" * 60,
        "",
    ]

    if loop_detected:
        lines.append(f"LOOP DETECTED: {loop_description}")
        lines.append("")

    if brute_force_detected:
        lines.append(f"BRUTE-FORCE DETECTED: {brute_force_description}")
        lines.append("")

    lines.extend([
        "STOP. Your current approach is not making progress.",
        "",
        "Before your next action, you MUST:",
        "1. STOP repeating the same pattern",
        "2. Re-read the task requirements and your error output carefully",
        "3. Identify WHY your current approach is failing (not just WHAT is failing)",
        "4. Consider a FUNDAMENTALLY different approach — not a minor variation",
        "5. Signal for critic review: {\"critic_needed\": true, \"checkpoint\": \"strategy pivot after loop detection\"}",
        "",
        "The critic team will evaluate your new strategy before you proceed.",
        "=" * 60,
    ])

    return "\n".join(lines)


def build_escalation_prompt(escalated_concerns: list[CriticConcern]) -> str:
    """V5 [E]: Build an escalation directive when HIGH concerns persist across rounds.

    Forces the agent to abandon its current approach and try something different.

    Args:
        escalated_concerns: List of escalated concerns

    Returns:
        Escalation directive text
    """
    lines = [
        "=" * 60,
        "ESCALATION: PERSISTENT HIGH-SEVERITY CONCERNS",
        "=" * 60,
        "",
        f"The following {len(escalated_concerns)} HIGH concern(s) have persisted across "
        f"multiple critic rounds despite your attempted fixes:",
        "",
    ]

    for i, concern in enumerate(escalated_concerns, 1):
        lines.append(f"  {i}. [{concern.critic_type.value}] {concern.description}")

    lines.extend([
        "",
        "Your current approach appears fundamentally unable to resolve these issues.",
        "You MUST now:",
        "1. ABANDON the current implementation approach for the affected component(s)",
        "2. Briefly describe 2-3 alternative approaches you could try",
        "3. Pick the SIMPLEST one and implement it from scratch",
        "4. Do NOT iterate further on the current broken approach",
        "5. After implementing the new approach, run evaluation to verify",
        "",
        "Then signal for critique: {\"critic_needed\": true, \"checkpoint\": \"new approach after escalation\"}",
        "=" * 60,
    ])

    return "\n".join(lines)


def check_termination_conditions(
    state: OrchestratorState,
    round_state: CriticRoundState,
    config: CriticConfig
) -> TerminationResult:
    """Check if the critic loop should terminate.

    Termination conditions (in priority order):
    1. No concerns found → SUCCESS
    2. All concerns verified fixed, no new HIGH/MEDIUM → RESOLVED
    3. Only LOW severity remaining → ACCEPTABLE
    4. Max rounds reached → FORCE TERMINATE

    Args:
        state: Current orchestrator state
        round_state: State from the current critic round
        config: Critic configuration

    Returns:
        TerminationResult with decision and details
    """
    print(f"[DEBUG] Checking termination conditions for round {state.round_number}")

    # Get current concern state
    open_concerns = state.get_open_concerns()
    high_concerns = [c for c in open_concerns if c.severity == ConcernSeverity.HIGH]
    medium_concerns = [c for c in open_concerns if c.severity == ConcernSeverity.MEDIUM]
    low_concerns = [c for c in open_concerns if c.severity == ConcernSeverity.LOW]

    # Total concerns ever raised (includes verified, disputed, etc.)
    total_concerns_ever = len(state.all_concerns)

    print(f"[DEBUG]   Open concerns: HIGH={len(high_concerns)}, MEDIUM={len(medium_concerns)}, LOW={len(low_concerns)}")
    print(f"[DEBUG]   Total concerns ever: {total_concerns_ever}")

    # Condition A: No concerns found - NEVER had any concerns
    # This means critics ran and found nothing wrong
    if len(round_state.concerns) == 0 and len(open_concerns) == 0 and total_concerns_ever == 0:
        print(f"[DEBUG]   TERMINATE: No concerns found (never had any)")
        return TerminationResult(
            should_terminate=True,
            reason=TerminationReason.NO_CONCERNS,
            message="Solution passes all critic checks - no concerns found",
            remaining_concerns=[],
        )

    # Condition B: All concerns verified fixed (had concerns, now all resolved)
    if len(open_concerns) == 0 and total_concerns_ever > 0:
        print(f"[DEBUG]   TERMINATE: All concerns verified fixed")
        return TerminationResult(
            should_terminate=True,
            reason=TerminationReason.ALL_VERIFIED,
            message="All concerns have been verified as fixed",
            remaining_concerns=[],
        )

    # Condition C: Only LOW severity remaining (if config allows)
    if config.terminate_on_low_only and len(high_concerns) == 0 and len(medium_concerns) == 0:
        print(f"[DEBUG]   TERMINATE: Only LOW severity concerns remaining")
        return TerminationResult(
            should_terminate=True,
            reason=TerminationReason.ONLY_LOW_REMAINING,
            message=f"Only {len(low_concerns)} LOW severity concern(s) remaining - acceptable risk",
            remaining_concerns=[],
            accepted_risks=low_concerns,
        )

    # V5 [H] Condition C2: Eval passing + no HIGH spec concerns = done
    # If evals pass and the specification critic is satisfied, non-spec
    # concerns (robustness, edge case, completeness) should not block completion.
    if state.latest_eval_passed:
        spec_high = [c for c in high_concerns if c.critic_type == CriticType.SPECIFICATION]
        spec_medium = [c for c in medium_concerns if c.critic_type == CriticType.SPECIFICATION]
        correctness_high = [c for c in high_concerns if c.critic_type == CriticType.CORRECTNESS]

        if not spec_high and not spec_medium and not correctness_high:
            non_critical_remaining = [c for c in open_concerns
                                       if c.critic_type not in (CriticType.SPECIFICATION, CriticType.CORRECTNESS)]
            print(f"[V5-SUCCESS] Eval passing + no HIGH spec/correctness concerns → terminating")
            print(f"[V5-SUCCESS]   Remaining non-critical concerns: {len(non_critical_remaining)}")
            return TerminationResult(
                should_terminate=True,
                reason=TerminationReason.EVAL_PASSING_SPEC_OK,
                message=(
                    f"Eval tests pass and specification/correctness verified. "
                    f"{len(non_critical_remaining)} non-critical concern(s) remaining but acceptable."
                ),
                remaining_concerns=[],
                accepted_risks=non_critical_remaining,
            )

    # Condition D: Max rounds reached
    if state.round_number >= config.max_rounds:
        print(f"[DEBUG]   TERMINATE: Max rounds ({config.max_rounds}) reached")
        return TerminationResult(
            should_terminate=True,
            reason=TerminationReason.MAX_ROUNDS_REACHED,
            message=f"Max critic rounds ({config.max_rounds}) reached",
            remaining_concerns=open_concerns,
            unresolved_risks=high_concerns + medium_concerns,
            accepted_risks=low_concerns,
        )

    # Not ready to terminate
    print(f"[DEBUG]   NOT TERMINATED: Continuing with critic loop")
    return TerminationResult(
        should_terminate=False,
        reason=TerminationReason.NOT_TERMINATED,
        message=f"Critic loop continues - {len(open_concerns)} concern(s) remaining",
        remaining_concerns=open_concerns,
    )


def update_historical_summary(
    summary: HistoricalSummary,
    recent_commands: list[str],
    recent_files: dict[str, str],
    recent_decisions: list[str],
    recent_events: list[str],
    last_step_id: int
) -> HistoricalSummary:
    """Update the historical summary after a critic round.

    Args:
        summary: Current historical summary
        recent_commands: New commands executed
        recent_files: New or modified files
        recent_decisions: Key decisions made
        recent_events: Notable events
        last_step_id: Last step ID in this episode

    Returns:
        Updated HistoricalSummary
    """
    print(f"[DEBUG] Updating historical summary")

    # Extend existing lists
    summary.commands_summary.extend(recent_commands)
    summary.key_decisions.extend(recent_decisions)
    summary.notable_events.extend(recent_events)

    # Update file states
    for path, state in recent_files.items():
        summary.files_state[path] = state

    summary.last_episode_end_step_id = last_step_id

    print(f"[DEBUG]   commands={len(summary.commands_summary)}, decisions={len(summary.key_decisions)}")
    print(f"[DEBUG]   files={len(summary.files_state)}, events={len(summary.notable_events)}")

    return summary


def format_termination_result_for_log(result: TerminationResult) -> str:
    """Format termination result for trajectory logging.

    Args:
        result: The termination result

    Returns:
        Formatted string for logging
    """
    lines = [
        "CRITIC LOOP TERMINATED",
        "=" * 40,
        f"Reason: {result.reason.value}",
        f"Message: {result.message}",
    ]

    if result.accepted_risks:
        lines.append(f"\nAccepted Risks ({len(result.accepted_risks)}):")
        for concern in result.accepted_risks:
            lines.append(f"  - {concern.concern_id}: {concern.description[:50]}...")

    if result.unresolved_risks:
        lines.append(f"\nUnresolved Risks ({len(result.unresolved_risks)}):")
        for concern in result.unresolved_risks:
            lines.append(f"  - {concern.concern_id} ({concern.severity.value}): {concern.description[:50]}...")

    return "\n".join(lines)


class CriticOrchestrator:
    """Main orchestrator for the critic agent system.

    Coordinates the flow between main agent and critic pipeline:
    1. Monitors main agent output for critic_needed signal
    2. Invokes critic pipeline when triggered
    3. Formats concerns and injects them into main agent conversation
    4. Parses agent's responses to concerns
    5. Routes responses to CriticVerifier
    6. Manages termination conditions and round tracking
    """

    def __init__(
        self,
        factory: CriticAgentFactory,
        config: CriticConfig,
        traj_logger: Any = None
    ):
        """Initialize the orchestrator.

        Args:
            factory: Factory for creating critic agents
            config: Critic system configuration
            traj_logger: Optional trajectory logger for logging critic steps
        """
        self.factory = factory
        self.config = config
        self.traj_logger = traj_logger
        self.pipeline = CriticPipeline(factory, config)
        self.verifier = CriticVerifier(factory, config)
        self.state = OrchestratorState()

        print(f"[DEBUG] CriticOrchestrator initialized")
        print(f"[DEBUG]   config: enabled={config.enabled}, max_rounds={config.max_rounds}")

    def should_invoke_critics(self, agent_output: str) -> tuple[bool, str | None]:
        """Check if critics should be invoked based on agent output.

        Args:
            agent_output: The main agent's latest output

        Returns:
            Tuple of (should_invoke, checkpoint_message)
        """
        if not self.config.enabled:
            print(f"[DEBUG] Critics disabled by config")
            return False, None

        if self.state.terminated:
            print(f"[DEBUG] Critic loop already terminated")
            return False, None

        return detect_critic_signal(agent_output)

    async def run_critic_round(
        self,
        original_task: str,
        recent_episode: str,
        checkpoint_message: str,
        rolling_summary: str = "",
        eval_output: str = "",
    ) -> CriticRoundState:
        """Run a full critic round.

        Args:
            original_task: The original task description
            recent_episode: Recent agent activity (steps since last checkpoint)
            checkpoint_message: What the agent claims to have completed
            rolling_summary: V4 rolling summary of full trajectory (replaces historical_summary)
            eval_output: V4 latest eval output from run_eval tool

        Returns:
            CriticRoundState with all concerns from this round
        """
        self.state.round_number += 1
        print(f"[DEBUG] Starting critic round {self.state.round_number}")

        # V4: Use rolling summary if provided, fall back to historical_summary
        summary_to_use = rolling_summary if rolling_summary else self.state.historical_summary.render()
        print(f"[V4-CRITIC] Using {'rolling summary' if rolling_summary else 'historical_summary'}: {len(summary_to_use)} chars")
        print(f"[V4-CRITIC] Eval output for critics: {len(eval_output)} chars")

        # Build context data for critics
        context_data = {
            "original_task": original_task,
            "historical_summary": summary_to_use,
            "eval_output": eval_output,
            "recent_episode": recent_episode,
            "checkpoint_message": checkpoint_message,
            "previous_rounds_open_concerns": self.state.get_open_concerns(),
        }

        # Run the critic pipeline (all critics always run, no early exit)
        round_state = await self.pipeline.run_pipeline(context_data, self.state.round_number)

        # Add new concerns to all_concerns
        self.state.all_concerns.extend(round_state.concerns)

        # Log critic steps if traj_logger available
        if self.traj_logger:
            self._log_critic_round(round_state)

        print(f"[DEBUG] Critic round {self.state.round_number} complete: {len(round_state.concerns)} concerns")
        return round_state

    async def verify_agent_responses(
        self,
        agent_output: str,
        recent_episode: str
    ) -> list[CriticVerificationResult]:
        """Verify the agent's responses to concerns.

        Args:
            agent_output: The agent's output containing responses
            recent_episode: Recent agent activity for context

        Returns:
            List of verification results
        """
        print(f"[DEBUG] Verifying agent responses")

        # Parse agent responses
        responses = parse_agent_concern_responses(agent_output)
        if not responses:
            print(f"[DEBUG] No agent responses found in output")
            return []

        print(f"[DEBUG] Found {len(responses)} agent responses")

        # Update concern statuses based on agent's claimed actions
        for response in responses:
            for concern in self.state.all_concerns:
                if concern.concern_id == response.concern_id:
                    if response.status == "FIXED":
                        concern.status = ConcernStatus.FIXED
                    elif response.status == "DISPUTED":
                        concern.status = ConcernStatus.DISPUTED
                    elif response.status == "ACKNOWLEDGED":
                        concern.status = ConcernStatus.STILL_OPEN

        # Run verification
        open_concerns = [c for c in self.state.all_concerns
                         if c.status in {ConcernStatus.FIXED, ConcernStatus.DISPUTED}]
        verifications = await self.verifier.verify_responses(responses, open_concerns, recent_episode)

        # Update concerns based on verification
        self.state.all_concerns = update_concerns_from_verification(
            self.state.all_concerns, verifications
        )

        # Extract new concerns from verification
        new_concerns = extract_new_concerns_from_verification(
            verifications, self.state.round_number
        )
        self.state.all_concerns.extend(new_concerns)

        return verifications

    def check_termination(self, round_state: CriticRoundState) -> TerminationResult:
        """Check if the critic loop should terminate.

        Args:
            round_state: The current round state

        Returns:
            TerminationResult with decision
        """
        result = check_termination_conditions(self.state, round_state, self.config)

        if result.should_terminate:
            self.state.terminated = True
            self.state.termination_result = result
            print(f"[DEBUG] Critic loop terminated: {result.reason.value}")

        return result

    def get_concerns_message_for_agent(self, round_state: CriticRoundState) -> str:
        """Format concerns as a message to inject into agent conversation.

        Args:
            round_state: The current round state

        Returns:
            Formatted message string
        """
        return format_concerns_for_agent(round_state)

    def update_history(
        self,
        recent_commands: list[str] = None,
        recent_files: dict[str, str] = None,
        recent_decisions: list[str] = None,
        recent_events: list[str] = None,
        last_step_id: int = 0
    ) -> None:
        """Update the historical summary.

        Args:
            recent_commands: Commands executed
            recent_files: Files created/modified
            recent_decisions: Key decisions
            recent_events: Notable events
            last_step_id: Last step ID
        """
        self.state.historical_summary = update_historical_summary(
            self.state.historical_summary,
            recent_commands or [],
            recent_files or {},
            recent_decisions or [],
            recent_events or [],
            last_step_id
        )

    def get_state_summary(self) -> dict:
        """Get a summary of the orchestrator state.

        Returns:
            Dictionary with state summary
        """
        open_concerns = self.state.get_open_concerns()
        return {
            "round_number": self.state.round_number,
            "total_concerns": len(self.state.all_concerns),
            "open_concerns": len(open_concerns),
            "high_open": len([c for c in open_concerns if c.severity == ConcernSeverity.HIGH]),
            "medium_open": len([c for c in open_concerns if c.severity == ConcernSeverity.MEDIUM]),
            "low_open": len([c for c in open_concerns if c.severity == ConcernSeverity.LOW]),
            "early_exit_active": self.state.early_exit_active,
            "terminated": self.state.terminated,
        }

    def _log_critic_round(self, round_state: CriticRoundState) -> None:
        """Log critic round to trajectory logger.

        Args:
            round_state: The round state to log
        """
        if not self.traj_logger:
            return

        # Log each critic's contribution
        for critic_type in round_state.critics_completed:
            critic_concerns = [c for c in round_state.concerns if c.critic == critic_type]
            source = f"critic_{critic_type.value}"

            # This is a simplified log - full integration would add proper Step objects
            message = f"Round {self.state.round_number}: {len(critic_concerns)} concern(s)"
            self.traj_logger._log(f"[{source.upper()}] {message}")

    def reset(self) -> None:
        """Reset the orchestrator state for a new task."""
        print(f"[DEBUG] Resetting orchestrator state")
        self.state = OrchestratorState()


# =============================================================================
# END MAIN ORCHESTRATOR INTEGRATION
# =============================================================================


# =============================================================================
# TRAJECTORY LOGGING EXTENSIONS - Phase 7
# =============================================================================


# New step source types for critic-related logging
# The official ATIF Step model only allows "system", "user", "agent"
# We use "agent" as source and store the actual critic source type in extra field
CRITIC_STEP_SOURCES = {
    "critic_specification",
    "critic_correctness",
    "critic_edge_case",
    "critic_robustness",
    "critic_completeness",
    "agent_critic_response",
    "critic_verification",
}


@dataclass
class CriticStepData:
    """Data structure for critic step metadata.

    Used in the critic_data field of critic steps.
    """
    round: int
    critic_type: str  # specification, correctness, edge_case, robustness, completeness
    files_read: list[str] = field(default_factory=list)
    concerns: list[dict] = field(default_factory=list)
    analysis_summary: str = ""
    full_prompt: str = ""        # V3: full prompt sent to critic
    full_response: str = ""      # V3: full response from critic

    def __post_init__(self):
        print(f"[DEBUG] CriticStepData created: round={self.round}, critic_type={self.critic_type}")
        print(f"[DEBUG]   files_read={len(self.files_read)}, concerns={len(self.concerns)}")

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "round": self.round,
            "critic_type": self.critic_type,
            "files_read": self.files_read,
            "concerns": self.concerns,
            "analysis_summary": self.analysis_summary,
            "full_prompt": self.full_prompt,      # V3
            "full_response": self.full_response,   # V3
        }


@dataclass
class AgentCriticResponseData:
    """Data structure for agent's response to critics.

    Used in the critic_response_data field of agent_critic_response steps.
    """
    round: int
    responses: list[dict] = field(default_factory=list)
    ready_for_verification: bool = True

    def __post_init__(self):
        print(f"[DEBUG] AgentCriticResponseData created: round={self.round}, responses={len(self.responses)}")

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "round": self.round,
            "responses": self.responses,
            "ready_for_verification": self.ready_for_verification,
        }


@dataclass
class VerificationStepData:
    """Data structure for verification step metadata.

    Used for critic_verification steps.
    """
    round: int
    verifications: list[dict] = field(default_factory=list)
    termination_triggered: bool = False
    termination_reason: str | None = None

    def __post_init__(self):
        print(f"[DEBUG] VerificationStepData created: round={self.round}, verifications={len(self.verifications)}")

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        result = {
            "round": self.round,
            "verifications": self.verifications,
            "termination_triggered": self.termination_triggered,
        }
        if self.termination_reason:
            result["termination_reason"] = self.termination_reason
        return result


@dataclass
class ExtendedStep:
    """Extended step structure that supports critic step types.

    This wraps the ATIF Step model to add critic-specific fields.
    For ATIF compatibility, critic data is stored in the 'extra' field.
    """
    step_id: int
    timestamp: str
    source: str  # Extended to support critic sources
    message: str
    critic_data: CriticStepData | None = None
    critic_response_data: AgentCriticResponseData | None = None
    verification_data: VerificationStepData | None = None
    tool_calls: list[ToolCall] | None = None
    observation: Observation | None = None
    reasoning_content: str | None = None
    metrics: Metrics | None = None

    def __post_init__(self):
        print(f"[DEBUG] ExtendedStep created: step_id={self.step_id}, source={self.source}")
        if self.critic_data:
            print(f"[DEBUG]   has critic_data for {self.critic_data.critic_type}")
        if self.critic_response_data:
            print(f"[DEBUG]   has critic_response_data")
        if self.verification_data:
            print(f"[DEBUG]   has verification_data")

    def to_atif_step(self) -> Step:
        """Convert to ATIF-compatible Step for trajectory output.

        Maps critic sources to 'agent' with actual source stored in extra.
        """
        # Determine ATIF-compatible source
        if self.source in CRITIC_STEP_SOURCES:
            atif_source = "agent"  # Use 'agent' for ATIF compatibility
        elif self.source in {"user", "agent", "system"}:
            atif_source = self.source
        else:
            atif_source = "agent"

        # Build extra field with critic-specific data
        extra = {"original_source": self.source}

        if self.critic_data:
            extra["critic_data"] = self.critic_data.to_dict()

        if self.critic_response_data:
            extra["critic_response_data"] = self.critic_response_data.to_dict()

        if self.verification_data:
            extra["verification_data"] = self.verification_data.to_dict()

        return Step(
            step_id=self.step_id,
            timestamp=self.timestamp,
            source=atif_source,
            message=self.message,
            tool_calls=self.tool_calls,
            observation=self.observation,
            reasoning_content=self.reasoning_content,
            metrics=self.metrics,
            extra=extra if extra else None,
        )

    def to_dict(self) -> dict:
        """Convert to dictionary with full critic step details."""
        result = {
            "step_id": self.step_id,
            "timestamp": self.timestamp,
            "source": self.source,
            "message": self.message,
        }

        if self.critic_data:
            result["critic_data"] = self.critic_data.to_dict()

        if self.critic_response_data:
            result["critic_response_data"] = self.critic_response_data.to_dict()

        if self.verification_data:
            result["verification_data"] = self.verification_data.to_dict()

        if self.tool_calls:
            result["tool_calls"] = [
                {"tool_call_id": tc.tool_call_id, "function_name": tc.function_name}
                for tc in self.tool_calls
            ]

        return result


# =============================================================================
# END TRAJECTORY LOGGING EXTENSIONS
# =============================================================================


# =============================================================================
# END CRITIC AGENT INFRASTRUCTURE
# =============================================================================


@dataclass
class AgentDeps:
    """Dependencies for the agent tools."""

    environment: Any  # BaseEnvironment
    traj_logger: Any  # TrajectoryLogger - for real-time tool logging
    total_output_chars: int = 0  # V3: cumulative output chars returned to model


@dataclass
class TrajectoryLogger:
    """Logs agent trajectory in both human-readable and ATIF formats."""

    logs_dir: Path
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    steps: list[Step] = field(default_factory=list)
    log_lines: list[str] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost_usd: float = 0.0
    _current_step_id: int = 0

    # Current turn state
    _current_tool_calls: list[ToolCall] = field(default_factory=list)
    _current_tool_results: dict[str, str] = field(default_factory=dict)
    _current_text_parts: list[str] = field(default_factory=list)
    _current_thinking_parts: list[str] = field(default_factory=list)

    def _timestamp(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.log_lines.append(f"[{timestamp}] {message}")

    def log_user_message(self, message: str) -> None:
        """Log the initial user instruction."""
        self._current_step_id += 1
        self.steps.append(
            Step(
                step_id=self._current_step_id,
                timestamp=self._timestamp(),
                source="user",
                message=message,
            )
        )
        truncated = message[:500] + "..." if len(message) > 500 else message
        self._log(f"USER: {truncated}")

    def on_tool_call(self, tool_name: str, args: Any, tool_call_id: str) -> None:
        """Handle a tool call event."""
        if isinstance(args, dict):
            args_dict = args
        elif isinstance(args, str):
            # Try to parse JSON string
            try:
                args_dict = json.loads(args)
            except json.JSONDecodeError:
                args_dict = {"raw": args}
        else:
            args_dict = {"raw": str(args)}
        self._current_tool_calls.append(
            ToolCall(
                tool_call_id=tool_call_id,
                function_name=tool_name,
                arguments=args_dict,
            )
        )

        # Human-readable log
        args_str = json.dumps(args_dict, indent=2)
        if len(args_str) > 500:
            args_str = args_str[:500] + "...(truncated)"
        self._log(f"TOOL CALL [{tool_name}]: {args_str}")

    def on_tool_result(self, tool_call_id: str, content: Any) -> None:
        """Handle a tool result event."""
        content_str = content if isinstance(content, str) else str(content)
        self._current_tool_results[tool_call_id] = content_str

        # Human-readable log
        result_str = content_str[:1000] + "...(truncated)" if len(content_str) > 1000 else content_str
        self._log(f"TOOL RESULT: {result_str}")

    def on_text(self, text: str) -> None:
        """Handle complete text content from a text part."""
        if text:
            self._current_text_parts.append(text)

    def on_thinking(self, content: str) -> None:
        """Handle thinking content."""
        if content:
            self._current_thinking_parts.append(content)

    def flush_agent_turn(self, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        """Flush current turn state as an agent step."""
        # Only create step if there's something to log
        if not self._current_tool_calls and not self._current_text_parts:
            return

        self._current_step_id += 1

        message = "\n".join(self._current_text_parts) if self._current_text_parts else ""
        reasoning = "\n".join(self._current_thinking_parts) if self._current_thinking_parts else None

        # Build observation from tool results
        observation = None
        if self._current_tool_calls:
            results = []
            for tc in self._current_tool_calls:
                if tc.tool_call_id in self._current_tool_results:
                    results.append(
                        ObservationResult(
                            source_call_id=tc.tool_call_id,
                            content=self._current_tool_results[tc.tool_call_id],
                        )
                    )
            if results:
                observation = Observation(results=results)

        # Build metrics
        metrics = None
        if prompt_tokens or completion_tokens:
            metrics = Metrics(
                prompt_tokens=prompt_tokens or None,
                completion_tokens=completion_tokens or None,
            )
            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens

        self.steps.append(
            Step(
                step_id=self._current_step_id,
                timestamp=self._timestamp(),
                source="agent",
                message=message,
                reasoning_content=reasoning,
                tool_calls=self._current_tool_calls.copy() if self._current_tool_calls else None,
                observation=observation,
                metrics=metrics,
            )
        )

        # Human-readable log
        if reasoning:
            reasoning_str = reasoning[:500] + "..." if len(reasoning) > 500 else reasoning
            self._log(f"AGENT THINKING: {reasoning_str}")
        if message:
            msg_str = message[:500] + "..." if len(message) > 500 else message
            self._log(f"AGENT: {msg_str}")

        # Clear current turn state
        self._current_tool_calls = []
        self._current_tool_results = {}
        self._current_text_parts = []
        self._current_thinking_parts = []

    # =========================================================================
    # CRITIC STEP LOGGING METHODS - Phase 7
    # =========================================================================

    def log_critic_step(
        self,
        critic_type: CriticType,
        round_number: int,
        concerns: list[CriticConcern],
        files_read: list[str] = None,
        analysis_summary: str = "",
        full_prompt: str = "",       # V3: full prompt sent to critic
        full_response: str = "",     # V3: full response from critic
    ) -> None:
        """Log a critic analysis step.

        Args:
            critic_type: Type of critic (SPECIFICATION, CORRECTNESS, etc.)
            round_number: Current critic round number
            concerns: List of concerns raised by this critic
            files_read: List of files the critic read during analysis
            analysis_summary: Brief summary of the analysis
            full_prompt: V3 - Full prompt sent to critic
            full_response: V3 - Full response from critic
        """
        print(f"[DEBUG] Logging critic step: {critic_type.value}, round {round_number}")
        print(f"[DEBUG]   concerns: {len(concerns)}, files_read: {len(files_read or [])}")

        self._current_step_id += 1

        # Build source string
        source = f"critic_{critic_type.value}"

        # Build critic data
        critic_data = CriticStepData(
            round=round_number,
            critic_type=critic_type.value,
            files_read=files_read or [],
            concerns=[c.to_dict() for c in concerns],
            analysis_summary=analysis_summary or f"Found {len(concerns)} concern(s)",
            full_prompt=full_prompt,      # V3
            full_response=full_response,  # V3
        )

        # Build message
        if concerns:
            severity_counts = {}
            for c in concerns:
                sev = c.severity.value
                severity_counts[sev] = severity_counts.get(sev, 0) + 1
            severity_str = ", ".join(f"{v} {k}" for k, v in severity_counts.items())
            message = f"Round {round_number}: Found {len(concerns)} concern(s) ({severity_str})"
        else:
            message = f"Round {round_number}: No concerns found"

        # Create extended step
        extended_step = ExtendedStep(
            step_id=self._current_step_id,
            timestamp=self._timestamp(),
            source=source,
            message=message,
            critic_data=critic_data,
        )

        # Convert to ATIF step and add to steps list
        self.steps.append(extended_step.to_atif_step())

        # Human-readable log
        self._log(f"[{source.upper()}] Round {round_number}: {len(concerns)} concern(s)")

        # Log files read by this critic
        actual_files = files_read or []
        if actual_files:
            self._log(f"[{source.upper()}] Files read: {actual_files}")
        else:
            self._log(f"[{source.upper()}] WARNING: No files read by this critic")

        # Log concerns detail
        if concerns:
            for c in concerns:
                self._log(f"  - {c.concern_id} ({c.severity.value}): {c.description[:100]}")
        else:
            self._log(f"[{source.upper()}] {message}")

        print(f"[DEBUG] Logged critic step as step_id={self._current_step_id}")

    def log_all_critics_in_round(
        self,
        round_state: CriticRoundState,
        files_read_by_critic: dict[CriticType, list[str]] = None
    ) -> None:
        """Log all critic steps from a round.

        Args:
            round_state: The complete round state with all concerns
            files_read_by_critic: Optional dict mapping critic type to files read
        """
        print(f"[DEBUG] Logging all critics for round {round_state.round_number}")

        # Use provided files_read_by_critic or fall back to round_state's data or empty dict
        if files_read_by_critic is None:
            files_read_by_critic = getattr(round_state, 'files_read_by_critic', {}) or {}
        print(f"[DEBUG] log_all_critics_in_round received files_read_by_critic with {len(files_read_by_critic)} entries")

        # V3: Get critic prompts and responses from round_state
        critic_prompts_and_responses = getattr(round_state, 'critic_prompts_and_responses', {}) or {}

        for critic_type in round_state.critics_completed:
            # Filter concerns for this critic
            critic_concerns = [
                c for c in round_state.concerns
                if c.critic == critic_type
            ]

            files_read = files_read_by_critic.get(critic_type, [])

            # V3: Get prompt and response for this critic
            prompt_response = critic_prompts_and_responses.get(critic_type, ("", ""))
            full_prompt, full_response = prompt_response

            self.log_critic_step(
                critic_type=critic_type,
                round_number=round_state.round_number,
                concerns=critic_concerns,
                files_read=files_read,
                full_prompt=full_prompt,      # V3
                full_response=full_response,  # V3
            )

        print(f"[DEBUG] Logged {len(round_state.critics_completed)} critic steps for round {round_state.round_number}")

    def log_agent_critic_response(
        self,
        round_number: int,
        responses: list[AgentConcernResponse],
        tool_calls: list[ToolCall] = None
    ) -> None:
        """Log the agent's response to critic concerns.

        Args:
            round_number: Current round number
            responses: List of agent responses to concerns
            tool_calls: Optional tool calls made while responding
        """
        print(f"[DEBUG] Logging agent critic response: round {round_number}, {len(responses)} responses")

        self._current_step_id += 1

        # Build response data
        response_data = AgentCriticResponseData(
            round=round_number,
            responses=[
                {
                    "concern_id": r.concern_id,
                    "status": r.status,
                    "direct_answer": r.direct_answer,
                    "action_taken": r.action_taken,
                    "evidence": r.evidence,
                    "trace": r.trace,
                    "dispute_reason": r.dispute_reason,
                }
                for r in responses
            ],
            ready_for_verification=True,
        )

        # Count status types
        status_counts = {}
        for r in responses:
            status_counts[r.status] = status_counts.get(r.status, 0) + 1
        status_str = ", ".join(f"{v} {k}" for k, v in status_counts.items())

        message = f"Round {round_number}: Responded to {len(responses)} concern(s) ({status_str})"

        # Create extended step
        extended_step = ExtendedStep(
            step_id=self._current_step_id,
            timestamp=self._timestamp(),
            source="agent_critic_response",
            message=message,
            critic_response_data=response_data,
            tool_calls=tool_calls,
        )

        # Convert to ATIF step and add to steps list
        self.steps.append(extended_step.to_atif_step())

        # Human-readable log
        self._log(f"[AGENT_CRITIC_RESPONSE] {message}")
        for r in responses:
            self._log(f"  - {r.concern_id}: {r.status}")

        print(f"[DEBUG] Logged agent critic response as step_id={self._current_step_id}")

    def log_verification_step(
        self,
        round_number: int,
        verifications: list[CriticVerificationResult],
        termination_triggered: bool = False,
        termination_reason: str = None
    ) -> None:
        """Log a critic verification step.

        Args:
            round_number: Current round number
            verifications: List of verification results
            termination_triggered: Whether this triggered termination
            termination_reason: Reason for termination if applicable
        """
        print(f"[DEBUG] Logging verification step: round {round_number}, {len(verifications)} verifications")

        self._current_step_id += 1

        # Build verification data
        verification_data = VerificationStepData(
            round=round_number,
            verifications=[
                {
                    "concern_id": v.concern_id,
                    "result": v.verification_result.value,
                    "explanation": v.explanation,
                    "evidence_checked": v.evidence_checked,
                    "new_concerns_count": len(v.new_concerns),
                }
                for v in verifications
            ],
            termination_triggered=termination_triggered,
            termination_reason=termination_reason,
        )

        # Count results
        result_counts = {}
        for v in verifications:
            res = v.verification_result.value
            result_counts[res] = result_counts.get(res, 0) + 1
        result_str = ", ".join(f"{v} {k}" for k, v in result_counts.items())

        message = f"Round {round_number}: Verified {len(verifications)} response(s) ({result_str})"
        if termination_triggered:
            message += f" - TERMINATED ({termination_reason})"

        # Create extended step
        extended_step = ExtendedStep(
            step_id=self._current_step_id,
            timestamp=self._timestamp(),
            source="critic_verification",
            message=message,
            verification_data=verification_data,
        )

        # Convert to ATIF step and add to steps list
        self.steps.append(extended_step.to_atif_step())

        # Human-readable log
        self._log(f"[CRITIC_VERIFICATION] {message}")
        for v in verifications:
            self._log(f"  - {v.concern_id}: {v.verification_result.value}")

        print(f"[DEBUG] Logged verification step as step_id={self._current_step_id}")

    def log_critic_round_separator(self, round_number: int, is_verification: bool = False) -> None:
        """Log a visual separator for critic rounds in the human-readable log.

        Args:
            round_number: The round number
            is_verification: Whether this is a verification round
        """
        if is_verification:
            separator = f"── Critic Round {round_number} (Verification) ──"
        else:
            separator = f"── Critic Round {round_number} ──"

        self._log("")
        self._log(separator)
        print(f"[DEBUG] Logged round separator: {separator}")

    def get_critic_steps(self) -> list[dict]:
        """Get all critic-related steps with their full data.

        Returns:
            List of step dictionaries with critic data
        """
        critic_steps = []
        for step in self.steps:
            if step.extra and step.extra.get("original_source", "").startswith("critic"):
                critic_steps.append({
                    "step_id": step.step_id,
                    "source": step.extra.get("original_source"),
                    "message": step.message,
                    "critic_data": step.extra.get("critic_data"),
                    "critic_response_data": step.extra.get("critic_response_data"),
                    "verification_data": step.extra.get("verification_data"),
                })
            elif step.extra and step.extra.get("original_source") == "agent_critic_response":
                critic_steps.append({
                    "step_id": step.step_id,
                    "source": "agent_critic_response",
                    "message": step.message,
                    "critic_response_data": step.extra.get("critic_response_data"),
                })

        print(f"[DEBUG] get_critic_steps: found {len(critic_steps)} critic-related steps")
        return critic_steps

    # =========================================================================
    # END CRITIC STEP LOGGING METHODS
    # =========================================================================

    def finalize_and_write(self, agent_name: str, agent_version: str, model_name: str) -> None:
        """Write both trajectory files."""
        # Flush any remaining turn
        self.flush_agent_turn()

        # Ensure logs_dir exists
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # Write human-readable log
        log_path = self.logs_dir / "trajectory.log"
        with open(log_path, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("AGENT TRAJECTORY LOG\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Session ID: {self.session_id}\n")
            f.write(f"Agent: {agent_name} v{agent_version}\n")
            f.write(f"Model: {model_name}\n")
            f.write(f"Total Steps: {len(self.steps)}\n")
            f.write(f"Total Tokens: {self.total_prompt_tokens + self.total_completion_tokens}\n")
            f.write(f"Total Cost: ${self.total_cost_usd:.4f}\n")
            f.write("\n" + "=" * 80 + "\n\n")
            for line in self.log_lines:
                f.write(line + "\n")
            f.write("\n" + "=" * 80 + "\n")
            f.write("END OF TRAJECTORY\n")
            f.write("=" * 80 + "\n")

        # Write ATIF trajectory
        trajectory = Trajectory(
            schema_version="ATIF-v1.5",
            session_id=self.session_id,
            agent=ATIFAgent(
                name=agent_name,
                version=agent_version,
                model_name=model_name,
            ),
            steps=self.steps,
            final_metrics=FinalMetrics(
                total_prompt_tokens=self.total_prompt_tokens or None,
                total_completion_tokens=self.total_completion_tokens or None,
                total_cost_usd=self.total_cost_usd or None,
                total_steps=len(self.steps),
            ),
        )

        trajectory_path = self.logs_dir / "trajectory.json"
        with open(trajectory_path, "w") as f:
            json.dump(trajectory.to_json_dict(), f, indent=2)

        # V3: Write critic_prompts.log with all critic prompts and responses
        critic_prompts_path = self.logs_dir / "critic_prompts.log"
        critic_entries = []
        for step in self.steps:
            if step.extra and step.extra.get("original_source", "").startswith("critic_"):
                critic_data = step.extra.get("critic_data", {})
                if critic_data.get("full_prompt") or critic_data.get("full_response"):
                    critic_entries.append({
                        "step_id": step.step_id,
                        "critic_type": critic_data.get("critic_type", "unknown"),
                        "round": critic_data.get("round", 0),
                        "full_prompt": critic_data.get("full_prompt", ""),
                        "full_response": critic_data.get("full_response", ""),
                        "concerns_count": len(critic_data.get("concerns", [])),
                    })

        if critic_entries:
            with open(critic_prompts_path, "w") as f:
                f.write("=" * 80 + "\n")
                f.write("CRITIC PROMPTS AND RESPONSES LOG (V3)\n")
                f.write("=" * 80 + "\n\n")
                for entry in critic_entries:
                    f.write(f"{'=' * 60}\n")
                    f.write(f"Critic: {entry['critic_type']} | Round: {entry['round']} | Step: {entry['step_id']}\n")
                    f.write(f"Concerns found: {entry['concerns_count']}\n")
                    f.write(f"{'=' * 60}\n\n")
                    f.write("--- PROMPT ---\n")
                    f.write(f"Length: {len(entry['full_prompt'])} chars\n\n")
                    f.write(entry['full_prompt'])
                    f.write("\n\n--- RESPONSE ---\n")
                    f.write(f"Length: {len(entry['full_response'])} chars\n\n")
                    f.write(entry['full_response'])
                    f.write("\n\n")
                f.write("=" * 80 + "\n")
                f.write("END OF CRITIC PROMPTS LOG\n")
                f.write("=" * 80 + "\n")
            print(f"[V3-CRITIC-PROMPT] Wrote {len(critic_entries)} critic prompt/response entries to {critic_prompts_path}")
        else:
            print(f"[V3-CRITIC-PROMPT] No critic prompts to write (no critic steps with prompt data)")


class PydanticAIMCPAgent(BaseAgent):
    """Harbor External Agent using Pydantic AI with custom tools."""

    # Enable ATIF trajectory support
    SUPPORTS_ATIF: bool = True

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        logger: logging.Logger | None = None,
        **kwargs: Any,
    ):
        """Initialize the agent."""
        super().__init__(logs_dir, model_name, logger, **kwargs)
        # Default model if none provided
        if self.model_name is None:
            self.model_name = "anthropic:claude-sonnet-4-20250514"

    @staticmethod
    def name() -> str:
        return "pydantic-ai-mcp"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        """Setup the environment with required packages."""
        # Install common data processing packages
        await environment.exec(
            "pip install pandas pyarrow --quiet",
            timeout_sec=120,
        )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Run the agent with the given instruction."""

        # Initialize trajectory logger
        traj_logger = TrajectoryLogger(logs_dir=self.logs_dir)
        traj_logger.log_user_message(instruction)

        agent = Agent(
            self.model_name,
            system_prompt=SYSTEM_PROMPT,
            deps_type=AgentDeps,
        )

        @agent.tool
        async def bash(ctx: RunContext[AgentDeps], command: str) -> str:
            """Execute a bash command in the environment.

            Args:
                command: The bash command to execute.

            Returns:
                The stdout and stderr output from the command.
            """
            # Log tool call in real-time BEFORE execution
            tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
            ctx.deps.traj_logger.on_tool_call("bash", {"command": command}, tool_call_id)

            result = await ctx.deps.environment.exec(command, timeout_sec=300)
            output = ""
            if result.stdout:
                output += result.stdout
            if result.stderr:
                output += f"\nSTDERR: {result.stderr}"
            if result.return_code != 0:
                output += f"\nExit code: {result.return_code}"
            output = output or "(no output)"

            # Log tool result in real-time AFTER execution
            ctx.deps.traj_logger.on_tool_result(tool_call_id, output)
            ctx.deps.traj_logger.flush_agent_turn()

            return output

        # V4: run_eval tool for the simpler agent (same as WithCritics version)
        @agent.tool
        async def run_eval(ctx: RunContext[AgentDeps], command: str) -> str:
            """Run an evaluation, test, or benchmark command. Use this instead of bash() when running eval scripts, test suites, or benchmarks to check your solution.

            Args:
                command: The evaluation/test command to execute (e.g., 'python eval.py', 'pytest', './test.sh')
            """
            tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
            ctx.deps.traj_logger.on_tool_call("run_eval", {"command": command}, tool_call_id)
            print(f"[V4-EVAL] run_eval called: {command[:200]}")

            result = await ctx.deps.environment.exec(command, timeout_sec=300)
            output = ""
            if result.stdout:
                output += result.stdout
            if result.stderr:
                output += f"\nSTDERR: {result.stderr}"
            if result.return_code != 0:
                output += f"\nExit code: {result.return_code}"
            output = output or "(no output)"

            ctx.deps.traj_logger.on_tool_result(tool_call_id, output)
            ctx.deps.traj_logger.flush_agent_turn()
            print(f"[V4-EVAL] run_eval output length: {len(output)} chars")

            return output

        @agent.tool
        async def read_file(ctx: RunContext[AgentDeps], path: str) -> str:
            """Read the contents of a file.

            Args:
                path: The path to the file to read.

            Returns:
                The contents of the file.
            """
            # Log tool call in real-time BEFORE execution
            tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
            ctx.deps.traj_logger.on_tool_call("read_file", {"path": path}, tool_call_id)

            result = await ctx.deps.environment.exec(f"cat '{path}'", timeout_sec=30)
            if result.return_code != 0:
                output = f"Error reading file: {result.stderr}"
            else:
                output = result.stdout or "(empty file)"

            # Log tool result in real-time AFTER execution
            ctx.deps.traj_logger.on_tool_result(tool_call_id, output)
            ctx.deps.traj_logger.flush_agent_turn()

            return output

        @agent.tool
        async def write_file(
            ctx: RunContext[AgentDeps], path: str, content: str
        ) -> str:
            """Write content to a file.

            Args:
                path: The path to the file to write.
                content: The content to write to the file.

            Returns:
                Success or error message.
            """
            # Log tool call in real-time BEFORE execution
            tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
            ctx.deps.traj_logger.on_tool_call("write_file", {"path": path, "content": content}, tool_call_id)

            # Use a heredoc to write the content
            cmd = f"cat > '{path}' << 'HEREDOC_EOF'\n{content}\nHEREDOC_EOF"
            result = await ctx.deps.environment.exec(cmd, timeout_sec=30)
            if result.return_code != 0:
                output = f"Error writing file: {result.stderr}"
            else:
                output = f"Successfully wrote to {path}"

            # Log tool result in real-time AFTER execution
            ctx.deps.traj_logger.on_tool_result(tool_call_id, output)
            ctx.deps.traj_logger.flush_agent_turn()

            return output

        deps = AgentDeps(environment=environment, traj_logger=traj_logger)

        # Use non-streaming run() to avoid JSON parsing truncation issues
        # that occur with run_stream_events() during message reconstruction
        # Increase request limit from default 50 to 200 for complex tasks
        usage_limits = UsageLimits(request_limit=200)

        # Increase max_tokens to prevent tool call truncation when writing large files
        # Default is often 4096-8192, but write_file can generate very long content
        # Also set a thinking budget to prevent Opus 4.5 from spending too long on
        # extended thinking without taking action (was causing 15min timeouts)
        model_settings = {
            "max_tokens": 16384,
            "anthropic_thinking": {"type": "enabled", "budget_tokens": 10000},
        }

        result = None
        try:
            async with agent:
                result = await agent.run(
                    instruction, deps=deps, usage_limits=usage_limits, model_settings=model_settings
                )

            # Extract text and thinking parts from message history after run completes
            # (Tool calls are already logged in real-time by the tool functions)
            messages = result.all_messages()

            for msg in messages:
                if isinstance(msg, ModelResponse):
                    # Only process text and thinking parts - tool calls already logged
                    for part in msg.parts:
                        if isinstance(part, TextPart):
                            traj_logger.on_text(part.content)
                        elif isinstance(part, ThinkingPart):
                            traj_logger.on_thinking(part.content)

            # Flush any remaining text/thinking and add usage metrics
            usage = result.usage()
            traj_logger.flush_agent_turn(
                prompt_tokens=usage.request_tokens if usage else 0,
                completion_tokens=usage.response_tokens if usage else 0,
            )

            # Populate context with usage info
            if usage:
                context.n_input_tokens = usage.request_tokens
                context.n_output_tokens = usage.response_tokens
        finally:
            # Always write trajectory files, even on timeout or exception
            traj_logger.finalize_and_write(
                agent_name=self.name(),
                agent_version=self.version() or "unknown",
                model_name=self.model_name or "unknown",
            )


# =============================================================================
# CRITIC-INTEGRATED AGENT - Phase 8
# =============================================================================


def extract_recent_episode_from_trajectory(
    traj_logger: TrajectoryLogger,
    last_episode_end_step_id: int = 0,
    max_steps: int = 20,
    max_total_chars: int = 50000,
    max_message_chars: int = 2000,
    max_reasoning_chars: int = 500,
    max_tool_args_chars: int = 500,
    max_result_chars: int = 2000
) -> str:
    """Extract recent episode steps from trajectory for critic context.

    Gets steps since the last checkpoint (or from the beginning if no checkpoint).
    Applies truncation to keep context size manageable for critics.

    Args:
        traj_logger: The trajectory logger with recorded steps
        last_episode_end_step_id: Step ID where the last episode ended (0 = from start)
        max_steps: Maximum number of recent steps to include (default 15)
        max_total_chars: Maximum total characters for the episode (default 40000)
        max_message_chars: Max chars per message (default 500)
        max_reasoning_chars: Max chars per reasoning section (default 300)
        max_tool_args_chars: Max chars per tool args (default 200)
        max_result_chars: Max chars per result (default 300)

    Returns:
        Formatted string of recent steps for critic context
    """
    # Get relevant steps (after last_episode_end_step_id)
    relevant_steps = [s for s in traj_logger.steps if s.step_id > last_episode_end_step_id]
    original_step_count = len(relevant_steps)

    print(f"[DEBUG] Extracting recent episode: {original_step_count} total steps since step {last_episode_end_step_id + 1}")

    # Take only the last max_steps steps
    if len(relevant_steps) > max_steps:
        skipped_count = len(relevant_steps) - max_steps
        relevant_steps = relevant_steps[-max_steps:]
        print(f"[DEBUG] Truncating to last {max_steps} steps (skipping {skipped_count} older steps)")

    lines = []
    lines.append("RECENT EPISODE")
    lines.append("=" * 40)

    if original_step_count > max_steps:
        lines.append(f"\n[Note: Showing last {max_steps} of {original_step_count} steps]")

    step_count = 0
    total_chars = 0

    for step in relevant_steps:
        step_count += 1
        step_lines = []
        step_lines.append(f"\nStep {step.step_id}: [{step.source.upper()}]")

        # Add message (with truncation)
        if step.message:
            msg_preview = step.message[:max_message_chars] + "..." if len(step.message) > max_message_chars else step.message
            step_lines.append(f"  Message: {msg_preview}")

        # Add reasoning content if present (with truncation)
        if step.reasoning_content:
            reasoning_preview = step.reasoning_content[:max_reasoning_chars] + "..." if len(step.reasoning_content) > max_reasoning_chars else step.reasoning_content
            step_lines.append(f"  Thinking: {reasoning_preview}")

        # Add tool calls if present (with truncation)
        if step.tool_calls:
            for tc in step.tool_calls[:3]:  # Limit to first 3 tool calls per step
                args_str = json.dumps(tc.arguments, indent=2) if tc.arguments else "{}"
                if len(args_str) > max_tool_args_chars:
                    args_str = args_str[:max_tool_args_chars] + "..."
                step_lines.append(f"  Tool: {tc.function_name}({args_str})")
            if len(step.tool_calls) > 3:
                step_lines.append(f"  ... and {len(step.tool_calls) - 3} more tool calls")

        # Add observation results if present (with truncation)
        if step.observation:
            for i, result in enumerate(step.observation.results[:2]):  # Limit to first 2 results
                output_preview = result.content[:max_result_chars] + "..." if len(result.content) > max_result_chars else result.content
                step_lines.append(f"  Result: {output_preview}")
            if len(step.observation.results) > 2:
                step_lines.append(f"  ... and {len(step.observation.results) - 2} more results")

        # Check if adding this step would exceed max_total_chars
        step_text = "\n".join(step_lines)
        if total_chars + len(step_text) > max_total_chars:
            lines.append(f"\n[Truncated: {len(relevant_steps) - step_count + 1} more steps not shown due to size limit]")
            print(f"[DEBUG] Hit max_total_chars limit at step {step_count}/{len(relevant_steps)}")
            break

        lines.extend(step_lines)
        total_chars += len(step_text)

    result = "\n".join(lines)
    print(f"[DEBUG] Extracted {step_count} steps for recent episode")
    print(f"[DEBUG] Context size: {len(result)} chars (original would be ~{original_step_count * 800} chars estimated)")
    return result


def extract_agent_text_from_result(result) -> str:
    """Extract text content from agent result for signal detection.

    Args:
        result: The agent run result

    Returns:
        Combined text content from the result
    """
    text_parts = []

    if hasattr(result, 'all_messages'):
        messages = result.all_messages()
        for msg in messages:
            if isinstance(msg, ModelResponse):
                for part in msg.parts:
                    if isinstance(part, TextPart):
                        text_parts.append(part.content)

    # Also check for .output attribute (pydantic-ai v1.51+) or .data (older)
    if hasattr(result, 'output') and isinstance(result.output, str):
        text_parts.append(result.output)
    elif hasattr(result, 'data') and isinstance(result.data, str):
        text_parts.append(result.data)

    return "\n".join(text_parts)


# =============================================================================
# V4: ROLLING SUMMARY SYSTEM
# =============================================================================

ROLLING_SUMMARY_PROMPT = """You are summarizing an AI agent's trajectory for a critic review system.
The summary MUST preserve all factual details so that critics can later judge whether the agent's solution is correct.

{previous_section}

NEW STEPS (steps {start_step}-{end_step}):
{new_steps}

Write an updated summary covering ALL steps 1 through {end_step}.
Your budget is {budget} characters — use as much of it as needed.

RULES:
- PRESERVE all numerical results (timing values, scores, percentages, residuals) VERBATIM — do not round or paraphrase numbers
- PRESERVE all error messages, assertion failures, and exit codes VERBATIM
- PRESERVE all file paths mentioned
- Organize by approach/phase, not step-by-step
- For each approach: what was tried, what the eval/test showed (exact numbers), why it was kept or abandoned
- If the agent ran evaluation/tests, record EVERY result line (e.g., "Median time for 2x2: 0.000018 vs 0.000020 (ref)")
- Mark failed runs clearly with ** FAILED ** or ** ERROR **
- End with a STATUS line: current state of the solution (working/broken, faster/slower/equal, etc.)
- The summary MUST GROW — include ALL detail from previous summary PLUS new information
- DO NOT compress, merge, or average results from different eval runs
"""


def _format_steps_for_summary(
    traj_logger: TrajectoryLogger,
    start_step_id: int,
    end_step_id: int,
    max_result_chars: int = 4000,
) -> str:
    """Format trajectory steps into readable text for the rolling summarizer.

    Args:
        traj_logger: The trajectory logger with recorded steps
        start_step_id: First step ID to include (inclusive)
        end_step_id: Last step ID to include (inclusive)
        max_result_chars: Max chars per observation result

    Returns:
        Formatted string of steps
    """
    lines = []
    for step in traj_logger.steps:
        if step.step_id < start_step_id or step.step_id > end_step_id:
            continue

        lines.append(f"\nStep {step.step_id}: [{step.source.upper()}]")

        if step.message:
            lines.append(f"  Message: {step.message[:3000]}")

        if step.tool_calls:
            for tc in step.tool_calls:
                args_str = json.dumps(tc.arguments, indent=2) if tc.arguments else "{}"
                if len(args_str) > 1000:
                    args_str = args_str[:1000] + "..."
                lines.append(f"  Tool: {tc.function_name}({args_str})")

        if step.observation and step.observation.results:
            for obs_result in step.observation.results:
                if obs_result.content:
                    content = obs_result.content
                    if len(content) > max_result_chars:
                        # Head-heavy truncation for eval outputs
                        head = max_result_chars * 3 // 5
                        tail = max_result_chars * 2 // 5
                        content = (
                            content[:head]
                            + f"\n[...TRUNCATED {len(obs_result.content) - head - tail} chars...]\n"
                            + content[-tail:]
                        )
                    lines.append(f"  Result: {content}")

    return "\n".join(lines)


async def generate_rolling_summary(
    traj_logger: TrajectoryLogger,
    previous_summary: str,
    summary_round: int,
    last_summarized_step_id: int,
) -> tuple[str, int]:
    """Generate a rolling summary of the agent's trajectory.

    Called every SUMMARY_INTERVAL steps. Takes the previous summary + new raw steps
    and produces an updated, GROWING summary using a cheap LLM call.

    Args:
        traj_logger: The trajectory logger with recorded steps
        previous_summary: The previous rolling summary (empty string for first round)
        summary_round: Which summary round this is (1-based)
        last_summarized_step_id: Step ID where the last summary ended

    Returns:
        Tuple of (new_summary, new_last_summarized_step_id)
    """
    # Find new steps since last summary
    new_steps = [s for s in traj_logger.steps if s.step_id > last_summarized_step_id]
    if not new_steps:
        print(f"[V4-SUMMARY] No new steps since step {last_summarized_step_id}, skipping summary")
        return previous_summary, last_summarized_step_id

    start_step_id = new_steps[0].step_id
    end_step_id = new_steps[-1].step_id
    print(f"[V4-SUMMARY] Generating summary round {summary_round}: steps {start_step_id}-{end_step_id} ({len(new_steps)} new steps)")

    # Calculate growing budget
    budget = min(
        SUMMARY_BASE_BUDGET + (summary_round - 1) * SUMMARY_GROWTH_PER_ROUND,
        MAX_SUMMARY_BUDGET,
    )
    print(f"[V4-SUMMARY] Budget for round {summary_round}: {budget} chars")

    # Format new steps
    new_steps_text = _format_steps_for_summary(traj_logger, start_step_id, end_step_id)
    print(f"[V4-SUMMARY] New steps text: {len(new_steps_text)} chars")

    # Build prompt
    if previous_summary:
        previous_section = f"PREVIOUS SUMMARY (steps 1-{last_summarized_step_id}):\n{previous_summary}"
    else:
        previous_section = "PREVIOUS SUMMARY: (none — this is the first summary round)"

    prompt = ROLLING_SUMMARY_PROMPT.format(
        previous_section=previous_section,
        start_step=start_step_id,
        end_step=end_step_id,
        new_steps=new_steps_text,
        budget=budget,
    )

    print(f"[V4-SUMMARY] Calling Anthropic API ({SUMMARY_MODEL}) with {len(prompt)} char prompt")

    # Call Anthropic API
    try:
        client = anthropic.Anthropic()
        response = client.messages.create(
            model=SUMMARY_MODEL,
            max_tokens=budget // 3,  # ~3 chars per token, rough estimate
            messages=[{"role": "user", "content": prompt}],
        )
        new_summary = response.content[0].text
        print(f"[V4-SUMMARY] Summary generated: {len(new_summary)} chars (budget: {budget})")
        print(f"[V4-SUMMARY] Summary content preview: {new_summary[:500]}...")
        return new_summary, end_step_id

    except Exception as e:
        print(f"[V4-SUMMARY] ERROR generating summary: {e}")
        # Fallback: append raw steps to previous summary
        fallback = previous_summary + f"\n\n[Summary generation failed for steps {start_step_id}-{end_step_id}]\n"
        fallback += new_steps_text[:budget]
        print(f"[V4-SUMMARY] Using fallback (raw steps appended): {len(fallback)} chars")
        return fallback, end_step_id


# =============================================================================
# V4: EVAL OUTPUT EXTRACTOR
# =============================================================================

def extract_latest_eval_output(
    traj_logger: TrajectoryLogger,
    max_output_chars: int = MAX_EVAL_OUTPUT_CHARS,
) -> str:
    """Extract the latest run_eval tool output from the trajectory.

    Scans ALL steps for function_name == "run_eval", returns the LAST one's
    full output. The rolling summary handles history of previous eval runs.

    Args:
        traj_logger: The trajectory logger with recorded steps
        max_output_chars: Maximum chars for the eval output

    Returns:
        Formatted string with latest eval output, or empty string if no eval runs found
    """
    eval_runs = []

    for step in traj_logger.steps:
        if not step.tool_calls:
            continue
        for tc in step.tool_calls:
            if tc.function_name != "run_eval":
                continue

            command = tc.arguments.get("command", "")
            output = "(no output captured)"
            exit_code = None

            if step.observation and step.observation.results:
                for obs_result in step.observation.results:
                    if obs_result.source_call_id == tc.tool_call_id and obs_result.content:
                        output = obs_result.content
                        # Extract exit code if present
                        if "Exit code:" in output:
                            try:
                                exit_code = int(output.split("Exit code:")[-1].strip().split()[0])
                            except (ValueError, IndexError):
                                pass
                        break

            eval_runs.append({
                "step_id": step.step_id,
                "command": command,
                "output": output,
                "exit_code": exit_code,
            })

    if not eval_runs:
        print(f"[V4-EVAL] No run_eval commands found in {len(traj_logger.steps)} steps")
        return ""

    print(f"[V4-EVAL] Found {len(eval_runs)} eval runs total")

    # Get the latest eval run
    latest = eval_runs[-1]
    error_marker = " ** ERROR **" if latest["exit_code"] and latest["exit_code"] != 0 else " [OK]"

    lines = []
    lines.append(f"Total eval runs in trajectory: {len(eval_runs)}")
    lines.append(f"Showing LATEST eval run (Run {len(eval_runs)}, Step {latest['step_id']}){error_marker}:")
    lines.append(f"$ {latest['command']}")
    lines.append("")

    # Include full output with truncation if needed
    output = latest["output"]
    if len(output) > max_output_chars:
        head = max_output_chars * 3 // 5
        tail = max_output_chars * 2 // 5
        output = (
            output[:head]
            + f"\n[...TRUNCATED {len(latest['output']) - head - tail} chars...]\n"
            + output[-tail:]
        )
        print(f"[V4-EVAL] Latest eval output truncated: {len(latest['output'])} -> {len(output)} chars")

    lines.append(output)

    result = "\n".join(lines)
    print(f"[V4-EVAL] Eval extractor output: {len(result)} chars")
    print(f"[V4-EVAL] Latest eval preview: {result[:300]}...")
    return result


class PydanticAIMCPAgentWithCritics(BaseAgent):
    """Harbor External Agent with integrated critic system.

    Extends the base agent with adversarial critique capabilities:
    - Monitors agent output for critic_needed signals
    - Invokes staged critic pipeline when signaled
    - Passes concerns back to agent for resolution
    - Tracks concern status and handles verification
    - Terminates critic loop based on termination conditions
    """

    # Enable ATIF trajectory support
    SUPPORTS_ATIF: bool = True

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        logger: logging.Logger | None = None,
        critic_config: CriticConfig | None = None,
        **kwargs: Any,
    ):
        """Initialize the agent with critic configuration.

        Args:
            logs_dir: Directory for trajectory logs
            model_name: Model to use for agent and critics
            logger: Logger instance
            critic_config: Configuration for the critic system (defaults to enabled)
            **kwargs: Additional arguments for base agent
        """
        super().__init__(logs_dir, model_name, logger, **kwargs)
        # Default model if none provided
        if self.model_name is None:
            self.model_name = "anthropic:claude-sonnet-4-20250514"

        # Initialize critic configuration
        self.critic_config = critic_config or CriticConfig()
        print(f"[DEBUG] PydanticAIMCPAgentWithCritics initialized")
        print(f"[DEBUG]   critic_enabled={self.critic_config.enabled}, max_rounds={self.critic_config.max_rounds}")

    @staticmethod
    def name() -> str:
        return "pydantic-ai-mcp-with-critics"

    def version(self) -> str | None:
        return "0.3.0"  # V3: context management + critic prompt logging

    async def setup(self, environment: BaseEnvironment) -> None:
        """Setup the environment with required packages."""
        await environment.exec(
            "pip install pandas pyarrow --quiet",
            timeout_sec=120,
        )

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Run the agent with critic integration.

        The run loop:
        1. Agent works on task using tools
        2. When agent signals critic_needed, invoke critic pipeline
        3. Pass concerns to agent, agent responds
        4. Critics verify responses
        5. Loop until termination condition met
        6. Agent continues or completes task
        """
        print(f"[DEBUG] Starting agent run with critic integration")

        # Initialize trajectory logger
        traj_logger = TrajectoryLogger(logs_dir=self.logs_dir)
        traj_logger.log_user_message(instruction)

        # Initialize critic orchestrator
        factory = CriticAgentFactory(
            model_name=self.model_name,
            environment=environment,
            traj_logger=traj_logger,
        )
        orchestrator = CriticOrchestrator(
            factory=factory,
            config=self.critic_config,
            traj_logger=traj_logger,
        )

        # Create main agent
        agent = Agent(
            self.model_name,
            system_prompt=SYSTEM_PROMPT,
            deps_type=AgentDeps,
        )

        # Set up tools
        @agent.tool
        async def bash(ctx: RunContext[AgentDeps], command: str) -> str:
            """Execute a bash command in the environment."""
            tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
            ctx.deps.traj_logger.on_tool_call("bash", {"command": command}, tool_call_id)

            result = await ctx.deps.environment.exec(command, timeout_sec=300)
            output = ""
            if result.stdout:
                output += result.stdout
            if result.stderr:
                output += f"\nSTDERR: {result.stderr}"
            if result.return_code != 0:
                output += f"\nExit code: {result.return_code}"
            output = output or "(no output)"

            # V3: Log FULL output to trajectory (unchanged)
            ctx.deps.traj_logger.on_tool_result(tool_call_id, output)
            ctx.deps.traj_logger.flush_agent_turn()

            # V3: Truncate before returning to model
            original_len = len(output)
            if len(output) > MAX_BASH_OUTPUT_CHARS:
                output = (
                    output[:TRUNCATION_HEAD]
                    + f"\n\n[...TRUNCATED {original_len - TRUNCATION_HEAD - TRUNCATION_TAIL} chars..."
                    + f" showing first {TRUNCATION_HEAD} and last {TRUNCATION_TAIL} chars...]\n\n"
                    + output[-TRUNCATION_TAIL:]
                )
                print(f"[V3-CONTEXT] Bash output truncated: {original_len} -> {len(output)} chars")

            # V3: Track cumulative context
            ctx.deps.total_output_chars += len(output)
            print(f"[V3-CONTEXT] Cumulative output chars: {ctx.deps.total_output_chars}")

            # V3: Budget warning
            if ctx.deps.total_output_chars > CONTEXT_BUDGET_WARNING:
                output += "\n\n[CONTEXT WARNING: You have used significant context. Wrap up your work soon and signal for critic review.]"
                print(f"[V3-CONTEXT] Budget warning injected at {ctx.deps.total_output_chars} chars")

            return output

        # V4: run_eval tool — wraps bash but records as "run_eval" in trajectory
        @agent.tool
        async def run_eval(ctx: RunContext[AgentDeps], command: str) -> str:
            """Run an evaluation, test, or benchmark command. Use this instead of bash() when running eval scripts, test suites, or benchmarks to check your solution.

            Args:
                command: The evaluation/test command to execute (e.g., 'python eval.py', 'pytest', './test.sh')
            """
            tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
            # V4: Record as "run_eval" so eval extractor can find it
            ctx.deps.traj_logger.on_tool_call("run_eval", {"command": command}, tool_call_id)
            print(f"[V4-EVAL] run_eval called: {command[:200]}")

            result = await ctx.deps.environment.exec(command, timeout_sec=300)
            output = ""
            if result.stdout:
                output += result.stdout
            if result.stderr:
                output += f"\nSTDERR: {result.stderr}"
            if result.return_code != 0:
                output += f"\nExit code: {result.return_code}"
            output = output or "(no output)"

            # V4: Log FULL output to trajectory (same as bash)
            ctx.deps.traj_logger.on_tool_result(tool_call_id, output)
            ctx.deps.traj_logger.flush_agent_turn()
            print(f"[V4-EVAL] run_eval output length: {len(output)} chars")

            # V3: Truncate before returning to model (same limits as bash)
            original_len = len(output)
            if len(output) > MAX_BASH_OUTPUT_CHARS:
                output = (
                    output[:TRUNCATION_HEAD]
                    + f"\n\n[...TRUNCATED {original_len - TRUNCATION_HEAD - TRUNCATION_TAIL} chars..."
                    + f" showing first {TRUNCATION_HEAD} and last {TRUNCATION_TAIL} chars...]\n\n"
                    + output[-TRUNCATION_TAIL:]
                )
                print(f"[V4-EVAL] run_eval output truncated: {original_len} -> {len(output)} chars")

            # V3: Track cumulative context
            ctx.deps.total_output_chars += len(output)

            return output

        @agent.tool
        async def read_file(ctx: RunContext[AgentDeps], path: str) -> str:
            """Read the contents of a file."""
            tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
            ctx.deps.traj_logger.on_tool_call("read_file", {"path": path}, tool_call_id)

            result = await ctx.deps.environment.exec(f"cat '{path}'", timeout_sec=30)
            if result.return_code != 0:
                output = f"Error reading file: {result.stderr}"
            else:
                output = result.stdout or "(empty file)"

            # V3: Log FULL output to trajectory (unchanged)
            ctx.deps.traj_logger.on_tool_result(tool_call_id, output)
            ctx.deps.traj_logger.flush_agent_turn()

            # V3: Truncate before returning to model
            original_len = len(output)
            if len(output) > MAX_READ_FILE_CHARS:
                output = (
                    output[:TRUNCATION_HEAD]
                    + f"\n\n[...TRUNCATED {original_len - TRUNCATION_HEAD - TRUNCATION_TAIL} chars..."
                    + f" showing first {TRUNCATION_HEAD} and last {TRUNCATION_TAIL} chars...]\n\n"
                    + output[-TRUNCATION_TAIL:]
                )
                print(f"[V3-CONTEXT] Read file output truncated: {original_len} -> {len(output)} chars")

            # V3: Track cumulative context
            ctx.deps.total_output_chars += len(output)
            print(f"[V3-CONTEXT] Cumulative output chars: {ctx.deps.total_output_chars}")

            # V3: Budget warning
            if ctx.deps.total_output_chars > CONTEXT_BUDGET_WARNING:
                output += "\n\n[CONTEXT WARNING: You have used significant context. Wrap up your work soon and signal for critic review.]"
                print(f"[V3-CONTEXT] Budget warning injected at {ctx.deps.total_output_chars} chars")

            return output

        @agent.tool
        async def write_file(ctx: RunContext[AgentDeps], path: str, content: str) -> str:
            """Write content to a file."""
            tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
            ctx.deps.traj_logger.on_tool_call("write_file", {"path": path, "content": content}, tool_call_id)

            cmd = f"cat > '{path}' << 'HEREDOC_EOF'\n{content}\nHEREDOC_EOF"
            result = await ctx.deps.environment.exec(cmd, timeout_sec=30)
            if result.return_code != 0:
                output = f"Error writing file: {result.stderr}"
            else:
                output = f"Successfully wrote to {path}"

            ctx.deps.traj_logger.on_tool_result(tool_call_id, output)
            ctx.deps.traj_logger.flush_agent_turn()
            return output

        deps = AgentDeps(environment=environment, traj_logger=traj_logger)
        usage_limits = UsageLimits(request_limit=200)
        print(f"[V3-CONTEXT] Request limit set to 200")
        model_settings = {
            "max_tokens": 16384,
            "anthropic_thinking": {"type": "enabled", "budget_tokens": 10000},
        }

        # API call log file — logs every message sent to the LLM
        api_log_path = str(self.logs_dir / "api_calls.log")
        # Clear previous log
        with open(api_log_path, "w") as f:
            f.write(f"API CALL LOG — started at {datetime.now().isoformat()}\n")
        print(f"[API-LOG] Logging all LLM API calls to {api_log_path}")
        api_call_run_counter = 0  # Increments for each agent.run() round

        # Main execution loop with critic integration
        current_prompt = instruction
        total_request_tokens = 0
        total_response_tokens = 0
        main_loop_iteration = 0
        max_main_iterations = 20  # Safety limit (increased from 10 to allow more critic rounds)

        # V5 [A]: Auto-critic tracking
        v5_last_critic_step_count = 0
        v5_auto_critic_triggered = False

        # V4: Rolling summary state
        v4_rolling_summary = ""
        v4_last_summarized_step_id = 0
        v4_summary_round = 0
        v4_last_summary_step_count = 0
        print(f"[V4-SUMMARY] Rolling summary initialized (interval: every {SUMMARY_INTERVAL} steps)")

        try:
            async with agent:
                while main_loop_iteration < max_main_iterations:
                    main_loop_iteration += 1
                    print(f"[DEBUG] Main loop iteration {main_loop_iteration}")

                    # Run agent
                    result = await agent.run(
                        current_prompt, deps=deps, usage_limits=usage_limits, model_settings=model_settings
                    )

                    # Log API calls
                    api_call_run_counter += 1
                    log_api_calls(
                        result.all_messages(),
                        run_label=f"main_loop_{main_loop_iteration}",
                        log_file_path=api_log_path,
                    )

                    # Extract and log agent output
                    messages = result.all_messages()
                    agent_text = ""
                    for msg in messages:
                        if isinstance(msg, ModelResponse):
                            for part in msg.parts:
                                if isinstance(part, TextPart):
                                    traj_logger.on_text(part.content)
                                    agent_text += part.content + "\n"
                                elif isinstance(part, ThinkingPart):
                                    traj_logger.on_thinking(part.content)

                    # Flush and accumulate usage
                    usage = result.usage()
                    traj_logger.flush_agent_turn(
                        prompt_tokens=usage.request_tokens if usage else 0,
                        completion_tokens=usage.response_tokens if usage else 0,
                    )
                    if usage:
                        total_request_tokens += usage.request_tokens
                        total_response_tokens += usage.response_tokens

                    # V4: Generate rolling summary every SUMMARY_INTERVAL steps
                    current_step_count = len(traj_logger.steps)
                    steps_since_last_summary = current_step_count - v4_last_summary_step_count
                    if steps_since_last_summary >= SUMMARY_INTERVAL:
                        v4_summary_round += 1
                        print(f"[V4-SUMMARY] Triggering summary round {v4_summary_round} ({steps_since_last_summary} new steps, {current_step_count} total)")
                        v4_rolling_summary, v4_last_summarized_step_id = await generate_rolling_summary(
                            traj_logger,
                            v4_rolling_summary,
                            v4_summary_round,
                            v4_last_summarized_step_id,
                        )
                        v4_last_summary_step_count = current_step_count
                        print(f"[V4-SUMMARY] Summary updated: {len(v4_rolling_summary)} chars, covered through step {v4_last_summarized_step_id}")

                    # Check for critic signal if critics are enabled
                    if not self.critic_config.enabled or orchestrator.state.terminated:
                        print(f"[DEBUG] Critics disabled or terminated, ending main loop")
                        break

                    should_invoke, checkpoint = orchestrator.should_invoke_critics(agent_text)

                    # V5 [A]: Auto-trigger check
                    steps_since_last_critic = current_step_count - v5_last_critic_step_count
                    consecutive_eval_failures = count_consecutive_eval_failures(traj_logger)
                    v5_auto_critic_triggered = False

                    if not should_invoke:
                        if steps_since_last_critic >= AUTO_CRITIC_INTERVAL:
                            should_invoke = True
                            v5_auto_critic_triggered = True
                            checkpoint = f"[AUTO-TRIGGER] {steps_since_last_critic} steps since last critic review"
                            print(f"[V5-AUTO] Auto-triggering critics: {steps_since_last_critic} steps >= {AUTO_CRITIC_INTERVAL}")
                        elif consecutive_eval_failures >= AUTO_CRITIC_AFTER_EVAL_FAILURES:
                            should_invoke = True
                            v5_auto_critic_triggered = True
                            checkpoint = f"[AUTO-TRIGGER] {consecutive_eval_failures} consecutive eval failures"
                            print(f"[V5-AUTO] Auto-triggering critics: {consecutive_eval_failures} eval failures >= {AUTO_CRITIC_AFTER_EVAL_FAILURES}")

                    if not should_invoke:
                        print(f"[DEBUG] No critic signal detected, ending main loop")
                        break

                    print(f"[DEBUG] Critic signal detected! Checkpoint: {checkpoint}")

                    # V5 [B]: Loop/brute-force detection
                    loop_detected, loop_desc = detect_repetition_loop(traj_logger)
                    brute_detected, brute_desc = detect_brute_force(traj_logger)
                    if loop_detected:
                        print(f"[V5-LOOP] Repetition loop detected: {loop_desc}")
                    if brute_detected:
                        print(f"[V5-LOOP] Brute-force pattern detected: {brute_desc}")

                    # V5 [H]: Update eval state
                    orchestrator.state.latest_eval_passed = check_eval_passing(traj_logger)
                    print(f"[V5-SUCCESS] Latest eval passed: {orchestrator.state.latest_eval_passed}")

                    # V4: Generate final summary before critic round (catch any unsummarized steps)
                    current_step_count = len(traj_logger.steps)
                    if current_step_count > v4_last_summary_step_count:
                        v4_summary_round += 1
                        print(f"[V4-SUMMARY] Pre-critic summary round {v4_summary_round} ({current_step_count - v4_last_summary_step_count} unsummarized steps)")
                        v4_rolling_summary, v4_last_summarized_step_id = await generate_rolling_summary(
                            traj_logger,
                            v4_rolling_summary,
                            v4_summary_round,
                            v4_last_summarized_step_id,
                        )
                        v4_last_summary_step_count = current_step_count

                    # V4: Extract latest eval output
                    v4_eval_output = extract_latest_eval_output(traj_logger)
                    print(f"[V4-EVAL] Latest eval output for critic: {len(v4_eval_output)} chars")

                    # V5 [C]: Strategy critic in auto-triggered rounds
                    original_critics = self.critic_config.critics
                    if v5_auto_critic_triggered and CriticType.STRATEGY not in self.critic_config.critics:
                        self.critic_config.critics = [CriticType.STRATEGY] + list(self.critic_config.critics)
                        print(f"[V5-STRATEGY] Strategy critic prepended for auto-triggered round")

                    # Run critic round
                    traj_logger.log_critic_round_separator(orchestrator.state.round_number + 1)

                    recent_episode = extract_recent_episode_from_trajectory(
                        traj_logger,
                        orchestrator.state.historical_summary.last_episode_end_step_id,
                    )

                    round_state = await orchestrator.run_critic_round(
                        original_task=instruction,
                        recent_episode=recent_episode,
                        checkpoint_message=checkpoint or "(no checkpoint message)",
                        rolling_summary=v4_rolling_summary,
                        eval_output=v4_eval_output,
                    )

                    # Restore original critics list
                    self.critic_config.critics = original_critics

                    # Update last critic step count [A]
                    v5_last_critic_step_count = len(traj_logger.steps)

                    # Log all critics for this round
                    print(f"[DEBUG] Logging critic round with files_read: {{{', '.join(f'{k.value}: {len(v)} files' for k, v in round_state.files_read_by_critic.items())}}}")
                    traj_logger.log_all_critics_in_round(round_state, round_state.files_read_by_critic)

                    # Check if no concerns found
                    if len(round_state.concerns) == 0:
                        print(f"[DEBUG] No concerns found by critics")
                        termination = orchestrator.check_termination(round_state)
                        if termination.should_terminate:
                            print(f"[DEBUG] Terminating: {termination.reason.value}")
                            break

                    # V5 [H]: Success-aware termination
                    if orchestrator.state.latest_eval_passed:
                        high_concerns = [c for c in round_state.concerns
                                         if hasattr(c, 'severity') and str(c.severity).upper() == "HIGH"]
                        if not high_concerns:
                            print(f"[V5-SUCCESS] Eval passing + no HIGH concerns → terminating successfully")
                            break

                    # V5 [E]: Escalation check
                    escalation_prefix = ""
                    escalated = check_escalated_concerns(orchestrator.state)
                    if escalated:
                        escalation_prefix = build_escalation_prompt(escalated) + "\n\n"
                        print(f"[V5-ESCALATE] Escalation for {len(escalated)} persistent HIGH concern(s)")

                    # V5 [B]: If loop/brute-force detected, inject strategy intervention
                    if loop_detected or brute_detected:
                        intervention_prompt = build_strategy_intervention_prompt(
                            loop_detected, loop_desc, brute_detected, brute_desc
                        )
                        print(f"[V5-LOOP] Injecting strategy intervention prompt ({len(intervention_prompt)} chars)")

                        # Run agent with intervention
                        result = await agent.run(
                            escalation_prefix + intervention_prompt,
                            deps=deps, usage_limits=usage_limits, model_settings=model_settings
                        )

                        # Log API calls
                        api_call_run_counter += 1
                        log_api_calls(
                            result.all_messages(),
                            run_label=f"loop_intervention_{main_loop_iteration}",
                            log_file_path=api_log_path,
                        )

                        # Log response
                        for msg in result.all_messages():
                            if isinstance(msg, ModelResponse):
                                for part in msg.parts:
                                    if isinstance(part, TextPart):
                                        traj_logger.on_text(part.content)
                                    elif isinstance(part, ThinkingPart):
                                        traj_logger.on_thinking(part.content)
                        usage = result.usage()
                        traj_logger.flush_agent_turn(
                            prompt_tokens=usage.request_tokens if usage else 0,
                            completion_tokens=usage.response_tokens if usage else 0,
                        )
                        if usage:
                            total_request_tokens += usage.request_tokens
                            total_response_tokens += usage.response_tokens
                        continue

                    # Format concerns for agent
                    concerns_message = orchestrator.get_concerns_message_for_agent(round_state)

                    # Build follow-up prompt with concerns
                    current_prompt = f"""{escalation_prefix}The critic team has reviewed your work and raised the following concerns:

{concerns_message}

Please address each concern by:
1. Reading the relevant files to understand the issue
2. Making necessary fixes
3. Providing evidence that the fix works

Respond to each concern with a JSON object containing:
- concern_id: The ID of the concern you're addressing
- status: "FIXED", "ACKNOWLEDGED", or "DISPUTED"
- direct_answer: Your direct response to the interrogation question
- action_taken: What you did to fix it (if FIXED)
- evidence: Actual command output proving the fix (if FIXED)
- dispute_reason: Technical reasoning why concern is invalid (if DISPUTED)

After addressing all concerns, you may continue working on the task.
If you want another critic review, include: {{"critic_needed": true, "checkpoint": "description"}}"""

                    # Verification loop within critic round
                    verification_iterations = 0
                    max_verification_iterations = 3

                    while verification_iterations < max_verification_iterations:
                        verification_iterations += 1
                        print(f"[DEBUG] Verification iteration {verification_iterations}")

                        # Run agent to respond to concerns
                        result = await agent.run(
                            current_prompt, deps=deps, usage_limits=usage_limits, model_settings=model_settings
                        )

                        # Log API calls
                        api_call_run_counter += 1
                        log_api_calls(
                            result.all_messages(),
                            run_label=f"concern_response_{main_loop_iteration}_{verification_iterations}",
                            log_file_path=api_log_path,
                        )

                        # Log agent's response
                        response_text = ""
                        for msg in result.all_messages():
                            if isinstance(msg, ModelResponse):
                                for part in msg.parts:
                                    if isinstance(part, TextPart):
                                        traj_logger.on_text(part.content)
                                        response_text += part.content + "\n"
                                    elif isinstance(part, ThinkingPart):
                                        traj_logger.on_thinking(part.content)

                        usage = result.usage()
                        traj_logger.flush_agent_turn(
                            prompt_tokens=usage.request_tokens if usage else 0,
                            completion_tokens=usage.response_tokens if usage else 0,
                        )
                        if usage:
                            total_request_tokens += usage.request_tokens
                            total_response_tokens += usage.response_tokens

                        # Parse agent's responses
                        agent_responses = parse_agent_concern_responses(response_text)

                        if agent_responses:
                            # Log agent's response to concerns
                            traj_logger.log_agent_critic_response(
                                round_number=orchestrator.state.round_number,
                                responses=agent_responses,
                            )

                            # Update recent episode for verification
                            recent_episode = extract_recent_episode_from_trajectory(
                                traj_logger,
                                orchestrator.state.historical_summary.last_episode_end_step_id,
                            )

                            # Verify responses
                            traj_logger.log_critic_round_separator(
                                orchestrator.state.round_number,
                                is_verification=True,
                            )

                            verifications = await orchestrator.verify_agent_responses(
                                response_text,
                                recent_episode,
                            )

                            # V5 [H]: Update eval state before termination check
                            orchestrator.state.latest_eval_passed = check_eval_passing(traj_logger)

                            # Check termination
                            termination = orchestrator.check_termination(round_state)

                            # Log verification step
                            traj_logger.log_verification_step(
                                round_number=orchestrator.state.round_number,
                                verifications=verifications,
                                termination_triggered=termination.should_terminate,
                                termination_reason=termination.reason.value if termination.should_terminate else None,
                            )

                            if termination.should_terminate:
                                print(f"[DEBUG] Terminating after verification: {termination.reason.value}")
                                break

                            # Prepare for another verification round if needed
                            still_open = orchestrator.state.get_open_concerns()
                            if not still_open:
                                break

                            # Build prompt for remaining concerns
                            remaining_concerns_json = json.dumps(
                                [c.to_dict() for c in still_open],
                                indent=2
                            )
                            current_prompt = f"""Some concerns are still open or were rejected:

{remaining_concerns_json}

Please address these remaining concerns with fixes and evidence."""

                        else:
                            # No structured response found, check for critic signal
                            should_invoke, checkpoint = detect_critic_signal(response_text)
                            if should_invoke:
                                print(f"[DEBUG] Agent requests another critic review")
                                break
                            else:
                                # No response and no signal - assume agent is continuing work
                                break

                    # Update historical summary after critic round
                    orchestrator.update_history(
                        recent_commands=[],
                        recent_files={},
                        recent_decisions=[],
                        recent_events=[f"Completed critic round {orchestrator.state.round_number}"],
                        last_step_id=traj_logger._current_step_id,
                    )

                    # Check if we should continue or exit
                    if orchestrator.state.terminated:
                        print(f"[DEBUG] Orchestrator terminated, ending main loop")
                        break

                    # Set prompt for next iteration - agent continues task
                    current_prompt = """Continue working on the task. The critic concerns have been addressed.

If you want another critic review before completing, include:
{"critic_needed": true, "checkpoint": "description of what you've done"}

When you believe the task is complete, provide your final answer."""

            # Set final token counts
            context.n_input_tokens = total_request_tokens
            context.n_output_tokens = total_response_tokens

        finally:
            # Always write trajectory
            traj_logger.finalize_and_write(
                agent_name=self.name(),
                agent_version=self.version() or "unknown",
                model_name=self.model_name or "unknown",
            )

        print(f"[DEBUG] Agent run complete. Total tokens: {total_request_tokens + total_response_tokens}")


# =============================================================================
# END CRITIC-INTEGRATED AGENT
# =============================================================================


# =============================================================================
# TEST BLOCK - Run with: python pydantic_model/Testmodel/harbor_agent.py
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("TESTING CRITIC AGENT DATA STRUCTURES - Phase 1")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Test 1: CriticType enum
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 1: CriticType enum")
    print("-" * 40)
    for critic_type in CriticType:
        print(f"  {critic_type.name} = {critic_type.value}")

    # -------------------------------------------------------------------------
    # Test 2: ConcernSeverity enum
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 2: ConcernSeverity enum")
    print("-" * 40)
    for severity in ConcernSeverity:
        print(f"  {severity.name} = {severity.value}")

    # -------------------------------------------------------------------------
    # Test 3: ConcernStatus enum
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 3: ConcernStatus enum")
    print("-" * 40)
    for status in ConcernStatus:
        print(f"  {status.name} = {status.value}")

    # -------------------------------------------------------------------------
    # Test 4: VerificationResult enum
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 4: VerificationResult enum")
    print("-" * 40)
    for result in VerificationResult:
        print(f"  {result.name} = {result.value}")

    # -------------------------------------------------------------------------
    # Test 5: CriticConcern dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 5: CriticConcern dataclass")
    print("-" * 40)
    concern1 = CriticConcern(
        concern_id="c_1_specification_1",
        critic=CriticType.SPECIFICATION,
        severity=ConcernSeverity.HIGH,
        description="Task requires CSV output but code writes JSON. This is a fundamental mismatch with requirements.",
        interrogation="Did you misread the output format requirement? Show me the actual header line of your output file.",
        required_proof="Run: head -1 output.txt - should show CSV headers",
        what_i_am_testing="Output format matches specification",
        raised_round=1,
    )

    concern2 = CriticConcern(
        concern_id="c_1_correctness_1",
        critic=CriticType.CORRECTNESS,
        severity=ConcernSeverity.MEDIUM,
        description="Loop counter starts at 1 but array is 0-indexed",
        interrogation="Your loop runs from range(1, len(data)). What's in data[0]? Will this skip the first element?",
        required_proof="Test with single-element input and trace the loop",
        what_i_am_testing="Off-by-one error in iteration",
        raised_round=1,
    )

    concern3 = CriticConcern(
        concern_id="c_1_edge_case_1",
        critic=CriticType.EDGE_CASE,
        severity=ConcernSeverity.LOW,
        description="No handling for empty input file",
        interrogation="What happens if the input CSV has only headers and no data rows?",
        required_proof="Create empty CSV with just headers and run solution",
        what_i_am_testing="Empty input handling",
        raised_round=1,
    )

    # Test to_dict()
    print("\n>>> Testing to_dict():")
    concern_dict = concern1.to_dict()
    print(f"Result: {json.dumps(concern_dict, indent=2)}")

    # Test from_dict()
    print("\n>>> Testing from_dict():")
    concern_from_dict = CriticConcern.from_dict(concern_dict)
    print(f"Reconstructed concern_id: {concern_from_dict.concern_id}")
    print(f"Match original: {concern_from_dict.concern_id == concern1.concern_id}")

    # -------------------------------------------------------------------------
    # Test 6: AgentConcernResponse dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 6: AgentConcernResponse dataclass")
    print("-" * 40)

    response_fixed = AgentConcernResponse(
        concern_id="c_1_specification_1",
        status="FIXED",
        direct_answer="You're right - I was writing JSON instead of CSV. The task clearly says CSV output.",
        action_taken="Changed output format from JSON to CSV using pandas to_csv()",
        evidence="$ head -1 output.csv\ncategory,count,total",
    )

    response_disputed = AgentConcernResponse(
        concern_id="c_1_edge_case_1",
        status="DISPUTED",
        direct_answer="Empty file handling is actually correct because pandas handles it gracefully.",
        dispute_reason="pandas.read_csv() returns an empty DataFrame for header-only CSV, and groupby on empty DataFrame returns empty result - exactly correct behavior.",
    )

    # -------------------------------------------------------------------------
    # Test 7: CriticVerificationResult dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 7: CriticVerificationResult dataclass")
    print("-" * 40)

    verification = CriticVerificationResult(
        concern_id="c_1_specification_1",
        verification_result=VerificationResult.VERIFIED_FIXED,
        explanation="Confirmed the fix - output.csv now has proper CSV format with correct headers.",
        evidence_checked="Read output.csv, verified first line is 'category,count,total' as required by task.",
        new_concerns=[],
    )

    verification_with_new = CriticVerificationResult(
        concern_id="c_1_correctness_1",
        verification_result=VerificationResult.REJECTED,
        explanation="Agent claimed fixed but the loop still starts at index 1.",
        evidence_checked="Read solution.py line 15, still shows range(1, len(data))",
        new_concerns=["Fix introduced potential memory leak in line 20"],
    )

    # -------------------------------------------------------------------------
    # Test 8: HistoricalSummary dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 8: HistoricalSummary dataclass")
    print("-" * 40)

    summary = HistoricalSummary(
        approach_description="Used pandas for data processing due to efficiency requirements. Grouped by category column and computed aggregates.",
        key_decisions=[
            "Used pandas for data processing (efficiency)",
            "Assumed input has header row",
            "Output sorted alphabetically as per task",
        ],
        commands_summary=[
            "pip install pandas - installed dependencies",
            "cat input.csv | head - examined input structure",
            "python solution.py - initial run (failed, wrong column)",
            "python solution.py - second run (success)",
        ],
        files_state={
            "solution.py": "created, modified 2x (bug fix)",
            "output.csv": "created, contains 5 rows",
        },
        notable_events=[
            "First attempt failed due to wrong column name 'cat' instead of 'category'",
            "Fixed and re-ran successfully",
        ],
        last_episode_end_step_id=8,
    )

    # Test render()
    print("\n>>> Testing render():")
    rendered = summary.render()
    print(rendered)

    # -------------------------------------------------------------------------
    # Test 9: CriticRoundState dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 9: CriticRoundState dataclass")
    print("-" * 40)

    round_state = CriticRoundState(
        round_number=1,
        concerns=[concern1, concern2, concern3],
        early_exit=False,
        critics_completed=[CriticType.SPECIFICATION, CriticType.CORRECTNESS, CriticType.EDGE_CASE],
    )

    # Test get_summary()
    print("\n>>> Testing get_summary():")
    summary_dict = round_state.get_summary()
    print(f"Summary: {json.dumps(summary_dict, indent=2)}")

    # Test get_ordered_concerns()
    print("\n>>> Testing get_ordered_concerns():")
    ordered = round_state.get_ordered_concerns()
    print("Ordered concerns (by severity):")
    for c in ordered:
        print(f"  {c.concern_id}: {c.severity.value}")

    # Test early exit scenario
    print("\n>>> Testing early exit scenario:")
    early_exit_state = CriticRoundState(
        round_number=1,
        concerns=[concern1],  # Only HIGH severity concern
        early_exit=True,
        early_exit_reason="Specification critic found HIGH severity issue - pipeline stopped early",
        critics_completed=[CriticType.SPECIFICATION],
    )

    # -------------------------------------------------------------------------
    # Test 10: CriticConfig dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 10: CriticConfig dataclass")
    print("-" * 40)

    # Default config
    print("\n>>> Default config:")
    default_config = CriticConfig()

    # Custom config
    print("\n>>> Custom config (only specification and correctness critics):")
    custom_config = CriticConfig(
        enabled=True,
        max_rounds=2,
        critics=[CriticType.SPECIFICATION, CriticType.CORRECTNESS],
        max_context_tokens=15000,
        early_exit_on_high=True,
        terminate_on_low_only=False,
    )

    # Disabled config
    print("\n>>> Disabled config:")
    disabled_config = CriticConfig(enabled=False)

    # =========================================================================
    # PHASE 2: CRITIC PROMPT CONSTANTS
    # =========================================================================
    print("\n" + "=" * 80)
    print("TESTING CRITIC PROMPT CONSTANTS - Phase 2")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Test 11: SYSTEM_PROMPT with critic integration
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 11: SYSTEM_PROMPT (with critic integration)")
    print("-" * 40)
    print(f"[DEBUG] SYSTEM_PROMPT loaded: {len(SYSTEM_PROMPT)} chars")
    print(f"\nFirst 200 chars:\n{SYSTEM_PROMPT[:200]}...")
    # Verify critic integration section exists
    assert "CRITIC INTEGRATION" in SYSTEM_PROMPT, "Missing CRITIC INTEGRATION section!"
    assert "critic_needed" in SYSTEM_PROMPT, "Missing critic_needed signal!"
    assert "INTERROGATION" in SYSTEM_PROMPT, "Missing INTERROGATION section!"
    print("\n[OK] SYSTEM_PROMPT contains critic integration sections")

    # -------------------------------------------------------------------------
    # Test 12: CRITIC_BASE_CONTEXT_TEMPLATE
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 12: CRITIC_BASE_CONTEXT_TEMPLATE")
    print("-" * 40)
    print(f"[DEBUG] CRITIC_BASE_CONTEXT_TEMPLATE loaded: {len(CRITIC_BASE_CONTEXT_TEMPLATE)} chars")
    print(f"\nFirst 200 chars:\n{CRITIC_BASE_CONTEXT_TEMPLATE[:200]}...")
    # Verify placeholders exist
    assert "{original_task}" in CRITIC_BASE_CONTEXT_TEMPLATE, "Missing {original_task} placeholder!"
    assert "{historical_summary}" in CRITIC_BASE_CONTEXT_TEMPLATE, "Missing {historical_summary} placeholder!"
    assert "{recent_episode}" in CRITIC_BASE_CONTEXT_TEMPLATE, "Missing {recent_episode} placeholder!"
    assert "{previous_critics_this_round}" in CRITIC_BASE_CONTEXT_TEMPLATE, "Missing {previous_critics_this_round} placeholder!"
    assert "{previous_rounds_open_concerns}" in CRITIC_BASE_CONTEXT_TEMPLATE, "Missing {previous_rounds_open_concerns} placeholder!"
    print("\n[OK] CRITIC_BASE_CONTEXT_TEMPLATE has all required placeholders")

    # -------------------------------------------------------------------------
    # Test 13: SPECIFICATION_CRITIC_PROMPT
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 13: SPECIFICATION_CRITIC_PROMPT")
    print("-" * 40)
    print(f"[DEBUG] SPECIFICATION_CRITIC_PROMPT loaded: {len(SPECIFICATION_CRITIC_PROMPT)} chars")
    print(f"\nFirst 200 chars:\n{SPECIFICATION_CRITIC_PROMPT[:200]}...")
    assert "{base_critic_context}" in SPECIFICATION_CRITIC_PROMPT, "Missing {base_critic_context} placeholder!"
    assert "SPECIFICATION INTERROGATOR" in SPECIFICATION_CRITIC_PROMPT, "Missing role declaration!"
    assert "OUTPUT FORMAT" in SPECIFICATION_CRITIC_PROMPT, "Missing OUTPUT FORMAT section!"
    assert "SEVERITY GUIDE" in SPECIFICATION_CRITIC_PROMPT, "Missing SEVERITY GUIDE section!"
    print("\n[OK] SPECIFICATION_CRITIC_PROMPT is properly structured")

    # -------------------------------------------------------------------------
    # Test 14: CORRECTNESS_CRITIC_PROMPT
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 14: CORRECTNESS_CRITIC_PROMPT")
    print("-" * 40)
    print(f"[DEBUG] CORRECTNESS_CRITIC_PROMPT loaded: {len(CORRECTNESS_CRITIC_PROMPT)} chars")
    print(f"\nFirst 200 chars:\n{CORRECTNESS_CRITIC_PROMPT[:200]}...")
    assert "{base_critic_context}" in CORRECTNESS_CRITIC_PROMPT, "Missing {base_critic_context} placeholder!"
    assert "CORRECTNESS INTERROGATOR" in CORRECTNESS_CRITIC_PROMPT, "Missing role declaration!"
    assert "trace" in CORRECTNESS_CRITIC_PROMPT.lower(), "Missing trace requirement!"
    print("\n[OK] CORRECTNESS_CRITIC_PROMPT is properly structured")

    # -------------------------------------------------------------------------
    # Test 15: EDGE_CASE_CRITIC_PROMPT
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 15: EDGE_CASE_CRITIC_PROMPT")
    print("-" * 40)
    print(f"[DEBUG] EDGE_CASE_CRITIC_PROMPT loaded: {len(EDGE_CASE_CRITIC_PROMPT)} chars")
    print(f"\nFirst 200 chars:\n{EDGE_CASE_CRITIC_PROMPT[:200]}...")
    assert "{base_critic_context}" in EDGE_CASE_CRITIC_PROMPT, "Missing {base_critic_context} placeholder!"
    assert "EDGE CASE INTERROGATOR" in EDGE_CASE_CRITIC_PROMPT, "Missing role declaration!"
    assert "COMMON EDGE CASES TO CONSIDER" in EDGE_CASE_CRITIC_PROMPT, "Missing edge case list!"
    print("\n[OK] EDGE_CASE_CRITIC_PROMPT is properly structured")

    # -------------------------------------------------------------------------
    # Test 16: ROBUSTNESS_CRITIC_PROMPT
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 16: ROBUSTNESS_CRITIC_PROMPT")
    print("-" * 40)
    print(f"[DEBUG] ROBUSTNESS_CRITIC_PROMPT loaded: {len(ROBUSTNESS_CRITIC_PROMPT)} chars")
    print(f"\nFirst 200 chars:\n{ROBUSTNESS_CRITIC_PROMPT[:200]}...")
    assert "{base_critic_context}" in ROBUSTNESS_CRITIC_PROMPT, "Missing {base_critic_context} placeholder!"
    assert "ROBUSTNESS INTERROGATOR" in ROBUSTNESS_CRITIC_PROMPT, "Missing role declaration!"
    assert "ROBUSTNESS AREAS TO CHECK" in ROBUSTNESS_CRITIC_PROMPT, "Missing areas to check list!"
    print("\n[OK] ROBUSTNESS_CRITIC_PROMPT is properly structured")

    # -------------------------------------------------------------------------
    # Test 17: COMPLETENESS_CRITIC_PROMPT
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 17: COMPLETENESS_CRITIC_PROMPT")
    print("-" * 40)
    print(f"[DEBUG] COMPLETENESS_CRITIC_PROMPT loaded: {len(COMPLETENESS_CRITIC_PROMPT)} chars")
    print(f"\nFirst 200 chars:\n{COMPLETENESS_CRITIC_PROMPT[:200]}...")
    assert "{base_critic_context}" in COMPLETENESS_CRITIC_PROMPT, "Missing {base_critic_context} placeholder!"
    assert "COMPLETENESS INTERROGATOR" in COMPLETENESS_CRITIC_PROMPT, "Missing role declaration!"
    assert "COMPLETENESS AREAS TO CHECK" in COMPLETENESS_CRITIC_PROMPT, "Missing areas to check list!"
    print("\n[OK] COMPLETENESS_CRITIC_PROMPT is properly structured")

    # -------------------------------------------------------------------------
    # Test 18: CRITIC_VERIFICATION_PROMPT
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 18: CRITIC_VERIFICATION_PROMPT")
    print("-" * 40)
    print(f"[DEBUG] CRITIC_VERIFICATION_PROMPT loaded: {len(CRITIC_VERIFICATION_PROMPT)} chars")
    print(f"\nFirst 200 chars:\n{CRITIC_VERIFICATION_PROMPT[:200]}...")
    assert "{concern_json}" in CRITIC_VERIFICATION_PROMPT, "Missing {concern_json} placeholder!"
    assert "{status}" in CRITIC_VERIFICATION_PROMPT, "Missing {status} placeholder!"
    assert "{action_taken}" in CRITIC_VERIFICATION_PROMPT, "Missing {action_taken} placeholder!"
    assert "{evidence}" in CRITIC_VERIFICATION_PROMPT, "Missing {evidence} placeholder!"
    assert "{critic_type}" in CRITIC_VERIFICATION_PROMPT, "Missing {critic_type} placeholder!"
    assert "{critic_focus}" in CRITIC_VERIFICATION_PROMPT, "Missing {critic_focus} placeholder!"
    assert "VERIFICATION RESULTS" in CRITIC_VERIFICATION_PROMPT, "Missing VERIFICATION RESULTS section!"
    print("\n[OK] CRITIC_VERIFICATION_PROMPT has all required placeholders")

    # -------------------------------------------------------------------------
    # Test 19: CRITIC_PROMPTS dictionary
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 19: CRITIC_PROMPTS dictionary")
    print("-" * 40)
    print(f"[DEBUG] CRITIC_PROMPTS has {len(CRITIC_PROMPTS)} entries")
    for critic_type, prompt in CRITIC_PROMPTS.items():
        print(f"  {critic_type.value}: {len(prompt)} chars")
    # Verify all critic types are present
    assert len(CRITIC_PROMPTS) == 6, f"Expected 6 entries, got {len(CRITIC_PROMPTS)}"  # V5: includes STRATEGY
    assert CriticType.SPECIFICATION in CRITIC_PROMPTS, "Missing SPECIFICATION!"
    assert CriticType.CORRECTNESS in CRITIC_PROMPTS, "Missing CORRECTNESS!"
    assert CriticType.EDGE_CASE in CRITIC_PROMPTS, "Missing EDGE_CASE!"
    assert CriticType.ROBUSTNESS in CRITIC_PROMPTS, "Missing ROBUSTNESS!"
    assert CriticType.COMPLETENESS in CRITIC_PROMPTS, "Missing COMPLETENESS!"
    print("\n[OK] CRITIC_PROMPTS dictionary has all 5 entries")

    # -------------------------------------------------------------------------
    # Test 20: CRITIC_FOCUS dictionary
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 20: CRITIC_FOCUS dictionary")
    print("-" * 40)
    print(f"[DEBUG] CRITIC_FOCUS has {len(CRITIC_FOCUS)} entries")
    for critic_type, focus in CRITIC_FOCUS.items():
        print(f"  {critic_type.value}: \"{focus}\"")
    # Verify all critic types are present
    assert len(CRITIC_FOCUS) == 5, f"Expected 5 entries, got {len(CRITIC_FOCUS)}"
    assert CriticType.SPECIFICATION in CRITIC_FOCUS, "Missing SPECIFICATION!"
    assert CriticType.CORRECTNESS in CRITIC_FOCUS, "Missing CORRECTNESS!"
    assert CriticType.EDGE_CASE in CRITIC_FOCUS, "Missing EDGE_CASE!"
    assert CriticType.ROBUSTNESS in CRITIC_FOCUS, "Missing ROBUSTNESS!"
    assert CriticType.COMPLETENESS in CRITIC_FOCUS, "Missing COMPLETENESS!"
    print("\n[OK] CRITIC_FOCUS dictionary has all 5 entries")

    # -------------------------------------------------------------------------
    # Test 21: Prompt template rendering
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 21: Prompt template rendering")
    print("-" * 40)

    # Test rendering the base context template
    sample_context = CRITIC_BASE_CONTEXT_TEMPLATE.format(
        original_task="Parse a CSV file and compute aggregates by category",
        historical_summary="Used pandas for efficiency. Installed dependencies. Created solution.py.",
        recent_episode="Step 1: Read input.csv\nStep 2: Processed data\nStep 3: Wrote output.csv",
        checkpoint_message="Implemented core solution and verified output",
        previous_critics_this_round="[]",
        previous_rounds_open_concerns="[]",
    )
    print(f"[DEBUG] Rendered CRITIC_BASE_CONTEXT_TEMPLATE: {len(sample_context)} chars")
    print(f"\nSample rendered context (first 300 chars):\n{sample_context[:300]}...")
    print("\n[OK] CRITIC_BASE_CONTEXT_TEMPLATE renders correctly")

    # Test rendering the verification prompt
    sample_verification = CRITIC_VERIFICATION_PROMPT.format(
        critic_type="SPECIFICATION",
        critic_focus="whether the solution matches task requirements",
        concern_json='{"concern_id": "c_1_spec_1", "severity": "HIGH"}',
        concern_id="c_1_spec_1",
        status="FIXED",
        direct_answer="Fixed the output format",
        action_taken="Changed to CSV output",
        evidence="$ head -1 output.csv\nid,name,score",
        trace="N/A",
        dispute_reason="N/A",
        updated_solution_state_recent_episode="Step 5: Modified output format",
    )
    print(f"\n[DEBUG] Rendered CRITIC_VERIFICATION_PROMPT: {len(sample_verification)} chars")
    print("\n[OK] CRITIC_VERIFICATION_PROMPT renders correctly")

    # =========================================================================
    # PHASE 3: CRITIC AGENT INFRASTRUCTURE
    # =========================================================================
    print("\n" + "=" * 80)
    print("TESTING CRITIC AGENT INFRASTRUCTURE - Phase 3")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Test 22: Mock Environment for testing
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 22: Mock Environment")
    print("-" * 40)

    # Create a mock environment class for testing
    class MockExecResult:
        def __init__(self, stdout: str = "", stderr: str = "", return_code: int = 0):
            self.stdout = stdout
            self.stderr = stderr
            self.return_code = return_code

    class MockEnvironment:
        """Mock environment for testing critic agents."""

        def __init__(self):
            self.files = {
                "solution.py": "import pandas as pd\n\ndef process(input_file):\n    df = pd.read_csv(input_file)\n    result = df.groupby('category').sum()\n    return result\n",
                "output.csv": "category,count,total\nA,5,100\nB,3,75\nC,8,200\n",
                "input.csv": "category,value\nA,20\nA,30\nB,25\nC,50\n",
            }
            print(f"[DEBUG] MockEnvironment created with {len(self.files)} files")

        async def exec(self, command: str, timeout_sec: int = 30) -> MockExecResult:
            """Mock exec that handles cat commands."""
            print(f"[DEBUG] MockEnvironment.exec: {command}")

            # Handle cat command for reading files
            if command.startswith("cat "):
                # Extract path from cat 'path' command
                path = command.replace("cat ", "").strip().strip("'\"")
                if path in self.files:
                    return MockExecResult(stdout=self.files[path])
                else:
                    return MockExecResult(stderr=f"cat: {path}: No such file or directory", return_code=1)

            return MockExecResult(stdout="(mock output)")

    mock_env = MockEnvironment()
    print("[OK] Mock environment created")

    # -------------------------------------------------------------------------
    # Test 23: CriticDeps dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 23: CriticDeps dataclass")
    print("-" * 40)

    critic_deps = CriticDeps(
        environment=mock_env,
        traj_logger=None,  # Not used in tests
        critic_type=CriticType.SPECIFICATION,
    )
    print("[OK] CriticDeps created successfully")

    # -------------------------------------------------------------------------
    # Test 24: CriticAgentFactory
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 24: CriticAgentFactory")
    print("-" * 40)

    factory = CriticAgentFactory(
        model_name="anthropic:claude-sonnet-4-20250514",
        environment=mock_env,
        traj_logger=None,
    )
    print("[OK] CriticAgentFactory created")

    # Test creating deps (this doesn't require API key)
    print("\n>>> Testing create_deps:")
    for critic_type in CriticType:
        deps = factory.create_deps(critic_type)
        print(f"  [OK] Created deps for {deps.critic_type.value} critic")

    # Note: Actually creating Agent instances requires ANTHROPIC_API_KEY
    # We skip actual agent creation in tests but verify the factory logic
    print("\n>>> Agent creation requires ANTHROPIC_API_KEY (skipped in tests)")
    print("    Factory.create_critic_agent() will work when API key is set")

    # -------------------------------------------------------------------------
    # Test 25: SingleCriticRunner - _parse_concerns method
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 25: SingleCriticRunner._parse_concerns")
    print("-" * 40)

    # Create a mock runner for testing parsing logic
    # We use None for agent since we're only testing _parse_concerns
    class MockAgent:
        """Mock agent for testing SingleCriticRunner without API key."""
        pass

    spec_deps = factory.create_deps(CriticType.SPECIFICATION)
    runner = SingleCriticRunner(MockAgent(), CriticType.SPECIFICATION, spec_deps)

    # Test 25a: Valid concern array
    print("\n>>> Test 25a: Valid concern array:")
    valid_array_response = '''
    Based on my review, I found the following concerns:

    [
      {
        "severity": "HIGH",
        "description": "Output format is JSON but task requires CSV",
        "interrogation": "The task clearly states output must be CSV. Why are you writing JSON?",
        "required_proof": "Run: head -1 output.csv - should show CSV headers",
        "what_i_am_testing": "Output format matches specification"
      },
      {
        "severity": "MEDIUM",
        "description": "Column order doesn't match specification",
        "interrogation": "Task says columns should be name,count,total but you have count,name,total",
        "required_proof": "Show the actual column order in output.csv",
        "what_i_am_testing": "Column ordering requirement"
      }
    ]
    '''
    concerns = runner._parse_concerns(valid_array_response, round_number=1)
    print(f"  Parsed {len(concerns)} concerns")
    assert len(concerns) == 2, f"Expected 2 concerns, got {len(concerns)}"
    assert concerns[0].severity == ConcernSeverity.HIGH
    assert concerns[1].severity == ConcernSeverity.MEDIUM
    assert concerns[0].concern_id == "c_1_specification_1"
    assert concerns[1].concern_id == "c_1_specification_2"
    print("  [OK] Valid concern array parsed correctly")

    # Test 25b: No issues response
    print("\n>>> Test 25b: No issues response:")
    no_issues_response = '''
    After thorough review, I found no specification issues.

    {
      "no_issues": true,
      "verified": [
        "Output format is CSV as required",
        "All columns present: name, count, total",
        "Column order matches specification"
      ]
    }
    '''
    concerns = runner._parse_concerns(no_issues_response, round_number=1)
    print(f"  Parsed {len(concerns)} concerns")
    assert len(concerns) == 0, f"Expected 0 concerns, got {len(concerns)}"
    print("  [OK] No issues response handled correctly")

    # Test 25c: Single concern object
    print("\n>>> Test 25c: Single concern object:")
    single_concern_response = '''
    {
      "severity": "LOW",
      "description": "Minor formatting issue in output",
      "interrogation": "Why are there trailing spaces in some cells?",
      "required_proof": "Show raw output with cat -A",
      "what_i_am_testing": "Clean output formatting"
    }
    '''
    concerns = runner._parse_concerns(single_concern_response, round_number=2)
    print(f"  Parsed {len(concerns)} concerns")
    assert len(concerns) == 1, f"Expected 1 concern, got {len(concerns)}"
    assert concerns[0].severity == ConcernSeverity.LOW
    assert concerns[0].concern_id == "c_2_specification_1"
    print("  [OK] Single concern object parsed correctly")

    # Test 25d: Malformed JSON
    print("\n>>> Test 25d: Malformed JSON:")
    malformed_response = '''
    I found some issues but my JSON is broken:

    [
      {
        "severity": "HIGH",
        "description": "This JSON is incomplete...
    '''
    concerns = runner._parse_concerns(malformed_response, round_number=1)
    print(f"  Parsed {len(concerns)} concerns")
    assert len(concerns) == 0, f"Expected 0 concerns for malformed JSON, got {len(concerns)}"
    print("  [OK] Malformed JSON handled gracefully")

    # Test 25e: No JSON in response
    print("\n>>> Test 25e: No JSON in response:")
    no_json_response = '''
    I reviewed the code and everything looks fine.
    The solution appears to meet all requirements.
    '''
    concerns = runner._parse_concerns(no_json_response, round_number=1)
    print(f"  Parsed {len(concerns)} concerns")
    assert len(concerns) == 0, f"Expected 0 concerns for no JSON, got {len(concerns)}"
    print("  [OK] Response without JSON handled gracefully")

    # -------------------------------------------------------------------------
    # Test 26: SingleCriticRunner._extract_json method
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 26: SingleCriticRunner._extract_json")
    print("-" * 40)

    # Test extracting JSON array
    print("\n>>> Test 26a: Extract JSON array:")
    text_with_array = "Some text before [1, 2, 3] and after"
    extracted = runner._extract_json(text_with_array)
    assert extracted is not None
    assert json.loads(extracted) == [1, 2, 3]
    print(f"  Extracted: {extracted}")
    print("  [OK] JSON array extracted correctly")

    # Test extracting JSON object
    print("\n>>> Test 26b: Extract JSON object:")
    text_with_object = 'Some text {"key": "value"} more text'
    extracted = runner._extract_json(text_with_object)
    assert extracted is not None
    assert json.loads(extracted) == {"key": "value"}
    print(f"  Extracted: {extracted}")
    print("  [OK] JSON object extracted correctly")

    # Test pure JSON
    print("\n>>> Test 26c: Pure JSON string:")
    pure_json = '{"no_issues": true}'
    extracted = runner._extract_json(pure_json)
    assert extracted is not None
    assert json.loads(extracted) == {"no_issues": True}
    print(f"  Extracted: {extracted}")
    print("  [OK] Pure JSON string extracted correctly")

    # -------------------------------------------------------------------------
    # Test 27: Different critic types create different runners
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 27: Create runners for all critic types (with mock agent)")
    print("-" * 40)

    runners = {}
    for critic_type in CriticType:
        deps = factory.create_deps(critic_type)
        # Use MockAgent since actual Agent requires API key
        runner = SingleCriticRunner(MockAgent(), critic_type, deps)
        runners[critic_type] = runner
        print(f"  [OK] Created runner for {critic_type.value}")

    print(f"\n  Total runners created: {len(runners)}")
    assert len(runners) == 5, f"Expected 5 runners, got {len(runners)}"
    print("  [OK] All 5 critic runners created successfully")

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("ALL TESTS COMPLETED SUCCESSFULLY")
    print("=" * 80)

    print("\n--- Phase 1: Data Structures ---")
    print("  - CriticType (enum): 5 values")
    print("  - ConcernSeverity (enum): 3 values")
    print("  - ConcernStatus (enum): 7 values")
    print("  - VerificationResult (enum): 4 values")
    print("  - CriticConcern (dataclass): with to_dict() and from_dict()")
    print("  - AgentConcernResponse (dataclass)")
    print("  - CriticVerificationResult (dataclass)")
    print("  - HistoricalSummary (dataclass): with render()")
    print("  - CriticRoundState (dataclass): with get_summary() and get_ordered_concerns()")
    print("  - CriticConfig (dataclass)")

    print("\n--- Phase 2: Critic Prompt Constants ---")
    print(f"  - SYSTEM_PROMPT: {len(SYSTEM_PROMPT)} chars (with critic integration)")
    print(f"  - CRITIC_BASE_CONTEXT_TEMPLATE: {len(CRITIC_BASE_CONTEXT_TEMPLATE)} chars")
    print(f"  - SPECIFICATION_CRITIC_PROMPT: {len(SPECIFICATION_CRITIC_PROMPT)} chars")
    print(f"  - CORRECTNESS_CRITIC_PROMPT: {len(CORRECTNESS_CRITIC_PROMPT)} chars")
    print(f"  - EDGE_CASE_CRITIC_PROMPT: {len(EDGE_CASE_CRITIC_PROMPT)} chars")
    print(f"  - ROBUSTNESS_CRITIC_PROMPT: {len(ROBUSTNESS_CRITIC_PROMPT)} chars")
    print(f"  - COMPLETENESS_CRITIC_PROMPT: {len(COMPLETENESS_CRITIC_PROMPT)} chars")
    print(f"  - CRITIC_VERIFICATION_PROMPT: {len(CRITIC_VERIFICATION_PROMPT)} chars")
    print(f"  - CRITIC_PROMPTS: dict mapping CriticType -> prompt (5 entries)")
    print(f"  - CRITIC_FOCUS: dict mapping CriticType -> focus description (5 entries)")

    total_prompt_chars = (
        len(SYSTEM_PROMPT) +
        len(CRITIC_BASE_CONTEXT_TEMPLATE) +
        len(SPECIFICATION_CRITIC_PROMPT) +
        len(CORRECTNESS_CRITIC_PROMPT) +
        len(EDGE_CASE_CRITIC_PROMPT) +
        len(ROBUSTNESS_CRITIC_PROMPT) +
        len(COMPLETENESS_CRITIC_PROMPT) +
        len(CRITIC_VERIFICATION_PROMPT)
    )
    print(f"\n  Total prompt characters: {total_prompt_chars:,}")

    print("\n--- Phase 3: Critic Agent Infrastructure ---")
    print("  - CriticDeps (dataclass): environment, traj_logger, critic_type")
    print("  - CriticAgentFactory (class):")
    print("      - create_critic_agent(critic_type) -> Agent")
    print("      - create_deps(critic_type) -> CriticDeps")
    print("      - _setup_read_file_tool(agent, critic_type)")
    print("  - SingleCriticRunner (class):")
    print("      - run(context, round_number) -> list[CriticConcern]")
    print("      - _parse_concerns(response, round_number) -> list[CriticConcern]")
    print("      - _extract_json(text) -> str | None")

    # =========================================================================
    # PHASE 4: CRITIC PIPELINE
    # =========================================================================
    print("\n" + "=" * 80)
    print("TESTING CRITIC PIPELINE - Phase 4")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Test 28: CriticPipeline initialization
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 28: CriticPipeline initialization")
    print("-" * 40)

    pipeline_config = CriticConfig(
        enabled=True,
        max_rounds=3,
        critics=[
            CriticType.SPECIFICATION,
            CriticType.CORRECTNESS,
            CriticType.EDGE_CASE,
            CriticType.ROBUSTNESS,
            CriticType.COMPLETENESS,
        ],
        early_exit_on_high=True,
    )

    pipeline = CriticPipeline(factory=factory, config=pipeline_config)
    print("[OK] CriticPipeline created successfully")

    # -------------------------------------------------------------------------
    # Test 29: CriticPipeline._build_critic_context
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 29: CriticPipeline._build_critic_context")
    print("-" * 40)

    sample_context_data = {
        "original_task": "Parse the input CSV file and compute the sum of values grouped by category. Output to output.csv.",
        "historical_summary": "Used pandas for data processing. Installed dependencies. Read input file.",
        "recent_episode": "Step 1: Read input.csv (success)\nStep 2: Created solution.py\nStep 3: Ran solution.py (success)",
        "checkpoint_message": "Implemented core solution and verified output exists",
        "previous_rounds_open_concerns": [],
    }

    # Test building context for specification critic (first, no previous concerns)
    print("\n>>> Building context for SPECIFICATION critic (no previous concerns):")
    spec_context = pipeline._build_critic_context(
        CriticType.SPECIFICATION,
        sample_context_data,
        this_round_concerns=[],
    )
    assert "SPECIFICATION INTERROGATOR" in spec_context
    assert "Parse the input CSV file" in spec_context
    print(f"  Context length: {len(spec_context)} chars")
    print(f"  [OK] SPECIFICATION context built correctly")

    # Test building context for correctness critic (with previous concerns)
    print("\n>>> Building context for CORRECTNESS critic (with previous concerns):")
    mock_prev_concerns = [
        CriticConcern(
            concern_id="c_1_specification_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.MEDIUM,
            description="Output file name should be results.csv not output.csv",
            interrogation="The task says results.csv - show me your output file name",
            required_proof="Run: ls -la results.csv",
            what_i_am_testing="Output file naming",
            raised_round=1,
        )
    ]

    corr_context = pipeline._build_critic_context(
        CriticType.CORRECTNESS,
        sample_context_data,
        this_round_concerns=mock_prev_concerns,
    )
    assert "CORRECTNESS INTERROGATOR" in corr_context
    assert "c_1_specification_1" in corr_context  # Previous concern should be included
    print(f"  Context length: {len(corr_context)} chars")
    print(f"  Contains previous concern: {'c_1_specification_1' in corr_context}")
    print(f"  [OK] CORRECTNESS context built correctly with previous concerns")

    # -------------------------------------------------------------------------
    # Test 30: CriticPipeline.get_ordered_concerns
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 30: CriticPipeline.get_ordered_concerns")
    print("-" * 40)

    mixed_concerns = [
        CriticConcern(
            concern_id="c_1_edge_1",
            critic=CriticType.EDGE_CASE,
            severity=ConcernSeverity.LOW,
            description="Empty file not handled",
            interrogation="What happens with empty input?",
            required_proof="Test with empty file",
            what_i_am_testing="Empty input handling",
            raised_round=1,
        ),
        CriticConcern(
            concern_id="c_1_spec_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.HIGH,
            description="Wrong output format",
            interrogation="Why is output JSON not CSV?",
            required_proof="Show output format",
            what_i_am_testing="Output format",
            raised_round=1,
        ),
        CriticConcern(
            concern_id="c_1_corr_1",
            critic=CriticType.CORRECTNESS,
            severity=ConcernSeverity.MEDIUM,
            description="Off by one error",
            interrogation="Loop starts at 1?",
            required_proof="Trace the loop",
            what_i_am_testing="Loop bounds",
            raised_round=1,
        ),
    ]

    ordered = pipeline.get_ordered_concerns(mixed_concerns)
    print(f"  Input order:  {[c.concern_id for c in mixed_concerns]}")
    print(f"  Output order: {[c.concern_id for c in ordered]}")
    assert ordered[0].severity == ConcernSeverity.HIGH, "HIGH should be first"
    assert ordered[1].severity == ConcernSeverity.MEDIUM, "MEDIUM should be second"
    assert ordered[2].severity == ConcernSeverity.LOW, "LOW should be third"
    print("  [OK] Concerns correctly ordered by severity (HIGH -> MEDIUM -> LOW)")

    # -------------------------------------------------------------------------
    # Test 31: _generate_summary_message
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 31: _generate_summary_message")
    print("-" * 40)

    # Test with HIGH concerns
    msg = _generate_summary_message({"high_count": 2, "medium_count": 1, "low_count": 0})
    print(f"  HIGH present: '{msg}'")
    assert "critical" in msg.lower()

    # Test with only MEDIUM concerns
    msg = _generate_summary_message({"high_count": 0, "medium_count": 3, "low_count": 1})
    print(f"  MEDIUM only: '{msg}'")
    assert "should be addressed" in msg

    # Test with only LOW concerns
    msg = _generate_summary_message({"high_count": 0, "medium_count": 0, "low_count": 2})
    print(f"  LOW only: '{msg}'")
    assert "minor" in msg.lower()

    # Test with no concerns
    msg = _generate_summary_message({"high_count": 0, "medium_count": 0, "low_count": 0})
    print(f"  No issues: '{msg}'")
    assert "no issues" in msg.lower()

    print("  [OK] All summary messages generated correctly")

    # -------------------------------------------------------------------------
    # Test 32: format_concerns_for_agent
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 32: format_concerns_for_agent")
    print("-" * 40)

    # Create a round state with mixed concerns
    test_round_state = CriticRoundState(
        round_number=1,
        concerns=mixed_concerns,
        early_exit=False,
        critics_completed=[CriticType.SPECIFICATION, CriticType.CORRECTNESS, CriticType.EDGE_CASE],
    )

    formatted_json = format_concerns_for_agent(test_round_state)
    parsed = json.loads(formatted_json)

    print(f"  Formatted JSON length: {len(formatted_json)} chars")
    print(f"  Round number: {parsed['round']}")
    print(f"  Concerns count: {len(parsed['concerns'])}")
    print(f"  Summary: {parsed['summary']}")

    assert parsed["round"] == 1
    assert len(parsed["concerns"]) == 3
    assert parsed["summary"]["high_count"] == 1
    assert parsed["summary"]["medium_count"] == 1
    assert parsed["summary"]["low_count"] == 1
    # Verify concerns are ordered (HIGH first)
    assert parsed["concerns"][0]["severity"] == "HIGH"
    print("  [OK] Concerns formatted correctly for agent")

    # -------------------------------------------------------------------------
    # Test 33: format_concerns_for_agent with early exit
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 33: format_concerns_for_agent with early exit")
    print("-" * 40)

    early_exit_concerns = [
        CriticConcern(
            concern_id="c_1_spec_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.HIGH,
            description="Fundamentally wrong approach",
            interrogation="You're solving the wrong problem",
            required_proof="Read the task again",
            what_i_am_testing="Problem understanding",
            raised_round=1,
        ),
    ]

    early_exit_round = CriticRoundState(
        round_number=1,
        concerns=early_exit_concerns,
        early_exit=True,
        early_exit_reason="Specification critic found 1 HIGH severity concern(s)",
        critics_completed=[CriticType.SPECIFICATION],
    )

    early_exit_json = format_concerns_for_agent(early_exit_round)
    early_parsed = json.loads(early_exit_json)

    print(f"  Early exit: {early_parsed['early_exit']}")
    print(f"  Early exit reason: {early_parsed.get('early_exit_reason')}")
    print(f"  Summary message: {early_parsed['summary']['message']}")

    assert early_parsed["early_exit"] == True
    assert "Specification critic" in early_parsed["early_exit_reason"]
    assert "critical" in early_parsed["summary"]["message"].lower()
    print("  [OK] Early exit formatted correctly")

    # -------------------------------------------------------------------------
    # Test 34: CriticPipeline with previous round concerns
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 34: Context building with previous round concerns")
    print("-" * 40)

    # Simulate previous round with an open concern
    prev_round_concern = CriticConcern(
        concern_id="c_0_spec_1",
        critic=CriticType.SPECIFICATION,
        severity=ConcernSeverity.MEDIUM,
        description="Previous round issue",
        interrogation="Was this fixed?",
        required_proof="Show the fix",
        what_i_am_testing="Previous issue resolution",
        raised_round=0,
        status=ConcernStatus.OPEN,
    )

    context_with_prev = {
        "original_task": "Test task",
        "historical_summary": "Test summary",
        "recent_episode": "Test episode",
        "checkpoint_message": "Test checkpoint",
        "previous_rounds_open_concerns": [prev_round_concern],
    }

    context_str = pipeline._build_critic_context(
        CriticType.SPECIFICATION,
        context_with_prev,
        this_round_concerns=[],
    )

    assert "c_0_spec_1" in context_str, "Previous round concern should be in context"
    assert "Previous round issue" in context_str
    print(f"  Context includes previous round concern: True")
    print("  [OK] Previous round concerns correctly included in context")

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("ALL TESTS COMPLETED SUCCESSFULLY")
    print("=" * 80)

    print("\n--- Phase 1: Data Structures ---")
    print("  - CriticType (enum): 5 values")
    print("  - ConcernSeverity (enum): 3 values")
    print("  - ConcernStatus (enum): 7 values")
    print("  - VerificationResult (enum): 4 values")
    print("  - CriticConcern (dataclass): with to_dict() and from_dict()")
    print("  - AgentConcernResponse (dataclass)")
    print("  - CriticVerificationResult (dataclass)")
    print("  - HistoricalSummary (dataclass): with render()")
    print("  - CriticRoundState (dataclass): with get_summary() and get_ordered_concerns()")
    print("  - CriticConfig (dataclass)")

    print("\n--- Phase 2: Critic Prompt Constants ---")
    print(f"  - SYSTEM_PROMPT: {len(SYSTEM_PROMPT)} chars (with critic integration)")
    print(f"  - CRITIC_BASE_CONTEXT_TEMPLATE: {len(CRITIC_BASE_CONTEXT_TEMPLATE)} chars")
    print(f"  - 5 critic prompts (SPECIFICATION, CORRECTNESS, EDGE_CASE, ROBUSTNESS, COMPLETENESS)")
    print(f"  - CRITIC_VERIFICATION_PROMPT: {len(CRITIC_VERIFICATION_PROMPT)} chars")
    print(f"  - CRITIC_PROMPTS dict + CRITIC_FOCUS dict")
    print(f"  - Total prompt characters: {total_prompt_chars:,}")

    print("\n--- Phase 3: Critic Agent Infrastructure ---")
    print("  - CriticDeps (dataclass)")
    print("  - CriticAgentFactory (class): create_critic_agent, create_deps")
    print("  - SingleCriticRunner (class): run, _parse_concerns, _extract_json")

    print("\n--- Phase 4: Critic Pipeline ---")
    print("  - CriticPipeline (class):")
    print("      - run_pipeline(context_data, round_number) -> CriticRoundState")
    print("      - _build_critic_context(critic_type, context_data, this_round_concerns) -> str")
    print("      - resume_after_early_exit(context_data, round_state) -> CriticRoundState")
    print("      - get_ordered_concerns(concerns) -> list[CriticConcern]")
    print("  - format_concerns_for_agent(round_state) -> str (JSON)")
    print("  - _generate_summary_message(summary) -> str")

    # =========================================================================
    # PHASE 5: CRITIC VERIFICATION LOOP
    # =========================================================================
    print("\n" + "=" * 80)
    print("TESTING CRITIC VERIFICATION LOOP - Phase 5")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Test 35: CriticVerifier initialization
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 35: CriticVerifier initialization")
    print("-" * 40)

    verifier = CriticVerifier(factory=factory, config=pipeline_config)
    print("[OK] CriticVerifier created successfully")

    # -------------------------------------------------------------------------
    # Test 36: CriticVerifier._build_verification_context
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 36: CriticVerifier._build_verification_context")
    print("-" * 40)

    # Create a test concern
    test_concern = CriticConcern(
        concern_id="c_1_specification_1",
        critic=CriticType.SPECIFICATION,
        severity=ConcernSeverity.HIGH,
        description="Output format is JSON but task requires CSV",
        interrogation="The task clearly says CSV. Why JSON?",
        required_proof="Run: head -1 output.csv - show CSV headers",
        what_i_am_testing="Output format matches specification",
        raised_round=1,
    )

    # Create a test response
    test_response = AgentConcernResponse(
        concern_id="c_1_specification_1",
        status="FIXED",
        direct_answer="You're right, I changed the output to CSV format",
        action_taken="Modified output code to use pandas to_csv()",
        evidence="$ head -1 output.csv\ncategory,count,total",
    )

    recent_episode = "Step 5: Modified output format\nStep 6: Verified output.csv exists"

    verification_context = verifier._build_verification_context(
        test_concern, test_response, recent_episode
    )

    print(f"  Verification context length: {len(verification_context)} chars")
    assert "SPECIFICATION" in verification_context
    assert "c_1_specification_1" in verification_context
    assert "FIXED" in verification_context
    assert "pandas to_csv" in verification_context
    print("  [OK] Verification context built correctly")

    # -------------------------------------------------------------------------
    # Test 37: CriticVerifier._parse_verification_result - VERIFIED_FIXED
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 37: CriticVerifier._parse_verification_result - VERIFIED_FIXED")
    print("-" * 40)

    verified_fixed_response = '''
    After reviewing the agent's fix, I confirm it's correct.

    {
      "concern_id": "c_1_specification_1",
      "verification_result": "VERIFIED_FIXED",
      "explanation": "The agent correctly changed the output from JSON to CSV format. The header line now shows 'category,count,total' as required by the specification.",
      "evidence_checked": "Read output.csv - first line is 'category,count,total', subsequent lines are properly comma-separated values",
      "new_concerns": []
    }
    '''

    result = verifier._parse_verification_result(verified_fixed_response, "c_1_specification_1")
    print(f"  Verification result: {result.verification_result.value}")
    print(f"  Explanation: {result.explanation[:60]}...")
    assert result.verification_result == VerificationResult.VERIFIED_FIXED
    assert result.concern_id == "c_1_specification_1"
    assert len(result.new_concerns) == 0
    print("  [OK] VERIFIED_FIXED parsed correctly")

    # -------------------------------------------------------------------------
    # Test 38: CriticVerifier._parse_verification_result - REJECTED
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 38: CriticVerifier._parse_verification_result - REJECTED")
    print("-" * 40)

    rejected_response = '''
    The agent claims to have fixed the issue, but verification failed.

    {
      "concern_id": "c_1_correctness_1",
      "verification_result": "REJECTED",
      "explanation": "The agent claimed to fix the loop but I verified the code at line 15 still shows 'for i in range(1, len(data))'. The first element is still being skipped.",
      "evidence_checked": "Read solution.py line 15 - still shows range(1, len(data))",
      "new_concerns": []
    }
    '''

    result = verifier._parse_verification_result(rejected_response, "c_1_correctness_1")
    print(f"  Verification result: {result.verification_result.value}")
    print(f"  Explanation: {result.explanation[:60]}...")
    assert result.verification_result == VerificationResult.REJECTED
    print("  [OK] REJECTED parsed correctly")

    # -------------------------------------------------------------------------
    # Test 39: CriticVerifier._parse_verification_result - VERIFIED_DISPUTED
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 39: CriticVerifier._parse_verification_result - VERIFIED_DISPUTED")
    print("-" * 40)

    disputed_response = '''
    The agent's dispute is valid. I withdraw the concern.

    {
      "concern_id": "c_1_edge_case_1",
      "verification_result": "VERIFIED_DISPUTED",
      "explanation": "The agent correctly pointed out that pandas.read_csv handles empty files gracefully, returning an empty DataFrame. The subsequent groupby also handles this correctly.",
      "evidence_checked": "Tested with empty CSV file, code runs without error and produces correct empty output",
      "new_concerns": []
    }
    '''

    result = verifier._parse_verification_result(disputed_response, "c_1_edge_case_1")
    print(f"  Verification result: {result.verification_result.value}")
    assert result.verification_result == VerificationResult.VERIFIED_DISPUTED
    print("  [OK] VERIFIED_DISPUTED parsed correctly")

    # -------------------------------------------------------------------------
    # Test 40: CriticVerifier._parse_verification_result - STILL_OPEN
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 40: CriticVerifier._parse_verification_result - STILL_OPEN")
    print("-" * 40)

    still_open_response = '''
    {
      "concern_id": "c_1_robustness_1",
      "verification_result": "STILL_OPEN",
      "explanation": "The agent acknowledged the issue but chose to proceed without fixing it. The missing error handling remains a concern.",
      "evidence_checked": "Read solution.py - no try-catch around file operations",
      "new_concerns": []
    }
    '''

    result = verifier._parse_verification_result(still_open_response, "c_1_robustness_1")
    print(f"  Verification result: {result.verification_result.value}")
    assert result.verification_result == VerificationResult.STILL_OPEN
    print("  [OK] STILL_OPEN parsed correctly")

    # -------------------------------------------------------------------------
    # Test 41: CriticVerifier._parse_verification_result with new concerns
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 41: CriticVerifier._parse_verification_result with new concerns")
    print("-" * 40)

    response_with_new_concerns = '''
    {
      "concern_id": "c_1_correctness_1",
      "verification_result": "VERIFIED_FIXED",
      "explanation": "The loop fix is correct, but the fix introduced a new issue.",
      "evidence_checked": "Verified loop now starts at index 0",
      "new_concerns": [
        "The fix introduced a potential memory leak - allocating inside loop without cleanup",
        "Variable 'temp' is never used after assignment"
      ]
    }
    '''

    result = verifier._parse_verification_result(response_with_new_concerns, "c_1_correctness_1")
    print(f"  Verification result: {result.verification_result.value}")
    print(f"  New concerns count: {len(result.new_concerns)}")
    for nc in result.new_concerns:
        print(f"    - {nc[:50]}...")
    assert result.verification_result == VerificationResult.VERIFIED_FIXED
    assert len(result.new_concerns) == 2
    assert "memory leak" in result.new_concerns[0]
    print("  [OK] New concerns extracted correctly")

    # -------------------------------------------------------------------------
    # Test 42: CriticVerifier._extract_json
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 42: CriticVerifier._extract_json")
    print("-" * 40)

    # Test with text before and after JSON
    text_with_json = '''
    Here is my verification:

    {
      "concern_id": "test",
      "verification_result": "VERIFIED_FIXED",
      "explanation": "All good",
      "evidence_checked": "Checked everything",
      "new_concerns": []
    }

    That concludes my review.
    '''

    extracted = verifier._extract_json(text_with_json)
    assert extracted is not None
    parsed = json.loads(extracted)
    assert parsed["verification_result"] == "VERIFIED_FIXED"
    print("  [OK] JSON extracted correctly from mixed text")

    # Test with malformed JSON
    malformed = "Some text { broken json"
    extracted = verifier._extract_json(malformed)
    assert extracted is None
    print("  [OK] Malformed JSON handled gracefully")

    # -------------------------------------------------------------------------
    # Test 43: update_concerns_from_verification
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 43: update_concerns_from_verification")
    print("-" * 40)

    # Create test concerns
    concerns_to_update = [
        CriticConcern(
            concern_id="c_1_spec_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.HIGH,
            description="Wrong format",
            interrogation="Why JSON?",
            required_proof="Show CSV",
            what_i_am_testing="Format",
            raised_round=1,
            status=ConcernStatus.FIXED,
        ),
        CriticConcern(
            concern_id="c_1_corr_1",
            critic=CriticType.CORRECTNESS,
            severity=ConcernSeverity.MEDIUM,
            description="Loop bug",
            interrogation="Off by one?",
            required_proof="Trace loop",
            what_i_am_testing="Loop bounds",
            raised_round=1,
            status=ConcernStatus.FIXED,
        ),
        CriticConcern(
            concern_id="c_1_edge_1",
            critic=CriticType.EDGE_CASE,
            severity=ConcernSeverity.LOW,
            description="Empty input",
            interrogation="Empty file?",
            required_proof="Test empty",
            what_i_am_testing="Empty handling",
            raised_round=1,
            status=ConcernStatus.DISPUTED,
        ),
    ]

    # Create verification results
    verification_results = [
        CriticVerificationResult(
            concern_id="c_1_spec_1",
            verification_result=VerificationResult.VERIFIED_FIXED,
            explanation="Fix confirmed",
            evidence_checked="Checked output",
            new_concerns=[],
        ),
        CriticVerificationResult(
            concern_id="c_1_corr_1",
            verification_result=VerificationResult.REJECTED,
            explanation="Fix not actually applied",
            evidence_checked="Checked code",
            new_concerns=[],
        ),
        CriticVerificationResult(
            concern_id="c_1_edge_1",
            verification_result=VerificationResult.VERIFIED_DISPUTED,
            explanation="Dispute valid",
            evidence_checked="Tested edge case",
            new_concerns=[],
        ),
    ]

    updated = update_concerns_from_verification(concerns_to_update, verification_results)

    print(f"  Updated {len(updated)} concerns:")
    for c in updated:
        print(f"    {c.concern_id}: {c.status.value}")

    assert updated[0].status == ConcernStatus.VERIFIED
    assert updated[1].status == ConcernStatus.REJECTED
    assert updated[2].status == ConcernStatus.VERIFIED_DISPUTED

    # Check resolution history was added
    assert len(updated[0].resolution_history) == 1
    assert updated[0].resolution_history[0]["verification_result"] == "VERIFIED_FIXED"
    print("  [OK] Concerns updated correctly from verification results")

    # -------------------------------------------------------------------------
    # Test 44: extract_new_concerns_from_verification
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 44: extract_new_concerns_from_verification")
    print("-" * 40)

    # Create verification results with new concerns
    verifications_with_new = [
        CriticVerificationResult(
            concern_id="c_1_spec_1",
            verification_result=VerificationResult.VERIFIED_FIXED,
            explanation="Fixed but introduced new issues",
            evidence_checked="Checked",
            new_concerns=[
                "Memory leak introduced by fix",
                "Hardcoded path should be configurable",
            ],
        ),
        CriticVerificationResult(
            concern_id="c_1_corr_1",
            verification_result=VerificationResult.VERIFIED_FIXED,
            explanation="All good",
            evidence_checked="Checked",
            new_concerns=[],
        ),
        CriticVerificationResult(
            concern_id="c_1_edge_1",
            verification_result=VerificationResult.VERIFIED_FIXED,
            explanation="Fixed with one new issue",
            evidence_checked="Checked",
            new_concerns=["Type coercion may lose precision"],
        ),
    ]

    new_concerns = extract_new_concerns_from_verification(verifications_with_new, round_number=2)

    print(f"  Extracted {len(new_concerns)} new concerns:")
    for nc in new_concerns:
        print(f"    {nc.concern_id}: {nc.description[:40]}...")

    assert len(new_concerns) == 3
    assert "verification" in new_concerns[0].concern_id
    assert new_concerns[0].raised_round == 2
    assert new_concerns[0].status == ConcernStatus.OPEN
    assert "memory leak" in new_concerns[0].description.lower()
    print("  [OK] New concerns extracted correctly")

    # -------------------------------------------------------------------------
    # Test 45: Full verification workflow (synchronous parts only)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 45: Full verification workflow (synchronous parts)")
    print("-" * 40)

    # Simulate a complete verification workflow
    # Step 1: Original concerns raised
    original_concerns = [
        CriticConcern(
            concern_id="c_1_spec_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.HIGH,
            description="Wrong output format",
            interrogation="Why JSON not CSV?",
            required_proof="Show header",
            what_i_am_testing="Output format",
            raised_round=1,
            status=ConcernStatus.OPEN,
        ),
    ]
    print(f"  Step 1: {len(original_concerns)} original concern(s)")

    # Step 2: Agent responds
    agent_responses = [
        AgentConcernResponse(
            concern_id="c_1_spec_1",
            status="FIXED",
            direct_answer="Changed to CSV",
            action_taken="Used to_csv()",
            evidence="$ head output.csv\nid,name,score",
        ),
    ]
    print(f"  Step 2: Agent responded with {len(agent_responses)} response(s)")

    # Step 3: Update concern status to FIXED (before verification)
    for concern in original_concerns:
        for response in agent_responses:
            if concern.concern_id == response.concern_id:
                if response.status == "FIXED":
                    concern.status = ConcernStatus.FIXED
                elif response.status == "DISPUTED":
                    concern.status = ConcernStatus.DISPUTED
    print(f"  Step 3: Concerns updated to FIXED/DISPUTED status")

    # Step 4: Verification results (simulated)
    verification_results = [
        CriticVerificationResult(
            concern_id="c_1_spec_1",
            verification_result=VerificationResult.VERIFIED_FIXED,
            explanation="Confirmed CSV format",
            evidence_checked="Read output.csv",
            new_concerns=[],
        ),
    ]
    print(f"  Step 4: {len(verification_results)} verification result(s)")

    # Step 5: Update concerns from verification
    final_concerns = update_concerns_from_verification(original_concerns, verification_results)
    print(f"  Step 5: Final concern status: {final_concerns[0].status.value}")

    assert final_concerns[0].status == ConcernStatus.VERIFIED
    print("  [OK] Full verification workflow completed successfully")

    # =========================================================================
    # PHASE 6: MAIN ORCHESTRATOR INTEGRATION
    # =========================================================================
    print("\n" + "=" * 80)
    print("TESTING MAIN ORCHESTRATOR INTEGRATION - Phase 6")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Test 46: detect_critic_signal - valid signal
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 46: detect_critic_signal - valid signals")
    print("-" * 40)

    # Test standard format
    agent_output_1 = '''
    I've implemented the solution and tested it.

    {"critic_needed": true, "checkpoint": "Implemented core CSV parser"}

    Let me know if there are any issues.
    '''
    found, checkpoint = detect_critic_signal(agent_output_1)
    print(f"  Standard format: found={found}, checkpoint={checkpoint}")
    assert found == True
    assert checkpoint == "Implemented core CSV parser"
    print("  [OK] Standard signal detected")

    # Test with extra whitespace
    agent_output_2 = '''
    Done with the implementation.
    {   "critic_needed" :   true  ,   "checkpoint" :  "Fixed the loop bug"   }
    '''
    found, checkpoint = detect_critic_signal(agent_output_2)
    print(f"  Extra whitespace: found={found}, checkpoint={checkpoint}")
    assert found == True
    assert checkpoint == "Fixed the loop bug"
    print("  [OK] Signal with whitespace detected")

    # Test no signal
    agent_output_3 = '''
    I'm still working on the solution.
    Reading the input file to understand the format.
    '''
    found, checkpoint = detect_critic_signal(agent_output_3)
    print(f"  No signal: found={found}, checkpoint={checkpoint}")
    assert found == False
    assert checkpoint is None
    print("  [OK] No false positive when no signal present")

    # Test partial signal (critic_needed without checkpoint)
    agent_output_4 = '''
    I'm ready for review.
    "critic_needed": true
    '''
    found, checkpoint = detect_critic_signal(agent_output_4)
    print(f"  Partial signal: found={found}, checkpoint={checkpoint}")
    # Should still detect critic_needed even without full JSON
    assert found == True
    print("  [OK] Partial signal detected")

    # -------------------------------------------------------------------------
    # Test 47: parse_agent_concern_responses
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 47: parse_agent_concern_responses")
    print("-" * 40)

    # Test with responses array format
    agent_response_text = '''
    I've addressed all the concerns:

    {
      "responses": [
        {
          "concern_id": "c_1_spec_1",
          "status": "FIXED",
          "direct_answer": "Changed output to CSV format",
          "action_taken": "Modified to_csv() call",
          "evidence": "$ head output.csv\\ncategory,count"
        },
        {
          "concern_id": "c_1_corr_1",
          "status": "DISPUTED",
          "direct_answer": "The loop is correct",
          "dispute_reason": "pandas handles index correctly"
        }
      ],
      "ready_for_verification": true
    }
    '''
    responses = parse_agent_concern_responses(agent_response_text)
    print(f"  Parsed {len(responses)} responses")
    assert len(responses) == 2
    assert responses[0].concern_id == "c_1_spec_1"
    assert responses[0].status == "FIXED"
    assert responses[1].concern_id == "c_1_corr_1"
    assert responses[1].status == "DISPUTED"
    print("  [OK] Responses array parsed correctly")

    # Test with individual response objects
    individual_response_text = '''
    Here is my response to the first concern:
    {
      "concern_id": "c_1_edge_1",
      "status": "ACKNOWLEDGED",
      "direct_answer": "I understand the issue but proceeding anyway"
    }
    '''
    responses = parse_agent_concern_responses(individual_response_text)
    print(f"  Individual object: {len(responses)} responses")
    assert len(responses) == 1
    assert responses[0].status == "ACKNOWLEDGED"
    print("  [OK] Individual response object parsed")

    # Test with no valid responses
    no_response_text = "I've made some changes but no JSON here"
    responses = parse_agent_concern_responses(no_response_text)
    print(f"  No JSON: {len(responses)} responses")
    assert len(responses) == 0
    print("  [OK] No false positives when no JSON")

    # -------------------------------------------------------------------------
    # Test 48: TerminationReason enum
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 48: TerminationReason enum")
    print("-" * 40)

    for reason in TerminationReason:
        print(f"  {reason.name} = {reason.value}")

    assert len(list(TerminationReason)) == 6
    print("  [OK] All 6 termination reasons defined")

    # -------------------------------------------------------------------------
    # Test 49: OrchestratorState
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 49: OrchestratorState")
    print("-" * 40)

    orch_state = OrchestratorState()
    print(f"  Initial round: {orch_state.round_number}")
    print(f"  Initial terminated: {orch_state.terminated}")

    # Add some concerns
    test_concerns = [
        CriticConcern(
            concern_id="c_1_spec_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.HIGH,
            description="High severity issue",
            interrogation="Fix this",
            required_proof="Show proof",
            what_i_am_testing="Testing",
            raised_round=1,
            status=ConcernStatus.OPEN,
        ),
        CriticConcern(
            concern_id="c_1_corr_1",
            critic=CriticType.CORRECTNESS,
            severity=ConcernSeverity.MEDIUM,
            description="Medium issue",
            interrogation="Check this",
            required_proof="Trace it",
            what_i_am_testing="Logic",
            raised_round=1,
            status=ConcernStatus.VERIFIED,
        ),
        CriticConcern(
            concern_id="c_1_edge_1",
            critic=CriticType.EDGE_CASE,
            severity=ConcernSeverity.LOW,
            description="Low issue",
            interrogation="Edge case",
            required_proof="Test it",
            what_i_am_testing="Boundaries",
            raised_round=1,
            status=ConcernStatus.OPEN,
        ),
    ]
    orch_state.all_concerns = test_concerns

    open_concerns = orch_state.get_open_concerns()
    print(f"  Open concerns: {len(open_concerns)}")
    assert len(open_concerns) == 2  # HIGH and LOW (MEDIUM is VERIFIED)

    high_concerns = orch_state.get_concerns_by_severity(ConcernSeverity.HIGH)
    print(f"  HIGH severity open: {len(high_concerns)}")
    assert len(high_concerns) == 1
    print("  [OK] OrchestratorState manages concerns correctly")

    # -------------------------------------------------------------------------
    # Test 50: check_termination_conditions - No concerns
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 50: check_termination_conditions - No concerns")
    print("-" * 40)

    empty_state = OrchestratorState()
    empty_round = CriticRoundState(round_number=1, concerns=[])

    result = check_termination_conditions(empty_state, empty_round, pipeline_config)
    print(f"  Should terminate: {result.should_terminate}")
    print(f"  Reason: {result.reason.value}")
    assert result.should_terminate == True
    assert result.reason == TerminationReason.NO_CONCERNS
    print("  [OK] Terminates when no concerns found")

    # -------------------------------------------------------------------------
    # Test 51: check_termination_conditions - All verified
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 51: check_termination_conditions - All verified")
    print("-" * 40)

    verified_state = OrchestratorState()
    verified_state.all_concerns = [
        CriticConcern(
            concern_id="c_1_spec_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.HIGH,
            description="Was high",
            interrogation="?",
            required_proof="!",
            what_i_am_testing="X",
            raised_round=1,
            status=ConcernStatus.VERIFIED,
        ),
    ]

    verified_round = CriticRoundState(round_number=2, concerns=[])
    result = check_termination_conditions(verified_state, verified_round, pipeline_config)
    print(f"  Should terminate: {result.should_terminate}")
    print(f"  Reason: {result.reason.value}")
    assert result.should_terminate == True
    assert result.reason == TerminationReason.ALL_VERIFIED
    print("  [OK] Terminates when all verified")

    # -------------------------------------------------------------------------
    # Test 52: check_termination_conditions - Only LOW remaining
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 52: check_termination_conditions - Only LOW remaining")
    print("-" * 40)

    low_only_state = OrchestratorState()
    low_only_state.all_concerns = [
        CriticConcern(
            concern_id="c_1_edge_1",
            critic=CriticType.EDGE_CASE,
            severity=ConcernSeverity.LOW,
            description="Minor issue",
            interrogation="?",
            required_proof="!",
            what_i_am_testing="X",
            raised_round=1,
            status=ConcernStatus.OPEN,
        ),
        CriticConcern(
            concern_id="c_1_edge_2",
            critic=CriticType.EDGE_CASE,
            severity=ConcernSeverity.LOW,
            description="Another minor",
            interrogation="?",
            required_proof="!",
            what_i_am_testing="Y",
            raised_round=1,
            status=ConcernStatus.STILL_OPEN,
        ),
    ]

    low_round = CriticRoundState(round_number=2, concerns=[])
    result = check_termination_conditions(low_only_state, low_round, pipeline_config)
    print(f"  Should terminate: {result.should_terminate}")
    print(f"  Reason: {result.reason.value}")
    print(f"  Accepted risks: {len(result.accepted_risks)}")
    assert result.should_terminate == True
    assert result.reason == TerminationReason.ONLY_LOW_REMAINING
    assert len(result.accepted_risks) == 2
    print("  [OK] Terminates with LOW only, marks as accepted risks")

    # -------------------------------------------------------------------------
    # Test 53: check_termination_conditions - Max rounds reached
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 53: check_termination_conditions - Max rounds reached")
    print("-" * 40)

    max_round_state = OrchestratorState()
    max_round_state.round_number = 3  # At max
    max_round_state.all_concerns = [
        CriticConcern(
            concern_id="c_3_spec_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.HIGH,
            description="Still open high",
            interrogation="?",
            required_proof="!",
            what_i_am_testing="X",
            raised_round=3,
            status=ConcernStatus.REJECTED,  # Not resolved
        ),
    ]

    max_round = CriticRoundState(round_number=3, concerns=[])
    result = check_termination_conditions(max_round_state, max_round, pipeline_config)
    print(f"  Should terminate: {result.should_terminate}")
    print(f"  Reason: {result.reason.value}")
    print(f"  Unresolved risks: {len(result.unresolved_risks)}")
    assert result.should_terminate == True
    assert result.reason == TerminationReason.MAX_ROUNDS_REACHED
    assert len(result.unresolved_risks) == 1
    print("  [OK] Force terminates at max rounds with unresolved risks logged")

    # -------------------------------------------------------------------------
    # Test 54: check_termination_conditions - Should continue
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 54: check_termination_conditions - Should continue")
    print("-" * 40)

    continue_state = OrchestratorState()
    continue_state.round_number = 1
    continue_state.all_concerns = [
        CriticConcern(
            concern_id="c_1_spec_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.HIGH,
            description="Open high",
            interrogation="?",
            required_proof="!",
            what_i_am_testing="X",
            raised_round=1,
            status=ConcernStatus.OPEN,
        ),
    ]

    continue_round = CriticRoundState(round_number=1, concerns=[])
    result = check_termination_conditions(continue_state, continue_round, pipeline_config)
    print(f"  Should terminate: {result.should_terminate}")
    print(f"  Reason: {result.reason.value}")
    assert result.should_terminate == False
    assert result.reason == TerminationReason.NOT_TERMINATED
    print("  [OK] Does not terminate with open HIGH concerns")

    # -------------------------------------------------------------------------
    # Test 55: update_historical_summary
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 55: update_historical_summary")
    print("-" * 40)

    hist_summary = HistoricalSummary(
        approach_description="Initial approach",
        key_decisions=["Decided to use pandas"],
        commands_summary=["pip install pandas"],
        files_state={"solution.py": "created"},
        notable_events=["Started task"],
        last_episode_end_step_id=5,
    )

    updated_summary = update_historical_summary(
        hist_summary,
        recent_commands=["python solution.py", "cat output.csv"],
        recent_files={"output.csv": "created", "solution.py": "modified"},
        recent_decisions=["Added error handling"],
        recent_events=["Fixed bug in loop"],
        last_step_id=10,
    )

    print(f"  Commands: {len(updated_summary.commands_summary)}")
    print(f"  Decisions: {len(updated_summary.key_decisions)}")
    print(f"  Files: {len(updated_summary.files_state)}")
    print(f"  Last step: {updated_summary.last_episode_end_step_id}")

    assert len(updated_summary.commands_summary) == 3
    assert len(updated_summary.key_decisions) == 2
    assert len(updated_summary.files_state) == 2  # output.csv added, solution.py updated
    assert updated_summary.last_episode_end_step_id == 10
    print("  [OK] Historical summary updated correctly")

    # -------------------------------------------------------------------------
    # Test 56: CriticOrchestrator initialization
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 56: CriticOrchestrator initialization")
    print("-" * 40)

    orchestrator = CriticOrchestrator(
        factory=factory,
        config=pipeline_config,
        traj_logger=None,
    )

    print(f"  Round: {orchestrator.state.round_number}")
    print(f"  Terminated: {orchestrator.state.terminated}")
    print(f"  Config enabled: {orchestrator.config.enabled}")

    assert orchestrator.state.round_number == 0
    assert orchestrator.state.terminated == False
    assert orchestrator.pipeline is not None
    assert orchestrator.verifier is not None
    print("  [OK] CriticOrchestrator initialized correctly")

    # -------------------------------------------------------------------------
    # Test 57: CriticOrchestrator.should_invoke_critics
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 57: CriticOrchestrator.should_invoke_critics")
    print("-" * 40)

    # Should invoke when signal present
    should_invoke, checkpoint = orchestrator.should_invoke_critics(
        '{"critic_needed": true, "checkpoint": "Ready for review"}'
    )
    print(f"  With signal: invoke={should_invoke}, checkpoint={checkpoint}")
    assert should_invoke == True
    assert checkpoint == "Ready for review"

    # Should not invoke when no signal
    should_invoke, checkpoint = orchestrator.should_invoke_critics(
        "Still working on the solution..."
    )
    print(f"  Without signal: invoke={should_invoke}")
    assert should_invoke == False

    # Should not invoke when terminated
    orchestrator.state.terminated = True
    should_invoke, checkpoint = orchestrator.should_invoke_critics(
        '{"critic_needed": true, "checkpoint": "Ready"}'
    )
    print(f"  When terminated: invoke={should_invoke}")
    assert should_invoke == False

    # Reset for further tests
    orchestrator.state.terminated = False
    print("  [OK] should_invoke_critics works correctly")

    # -------------------------------------------------------------------------
    # Test 58: CriticOrchestrator.get_state_summary
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 58: CriticOrchestrator.get_state_summary")
    print("-" * 40)

    orchestrator.state.round_number = 2
    orchestrator.state.all_concerns = test_concerns  # From Test 49

    summary = orchestrator.get_state_summary()
    print(f"  Summary: {summary}")

    assert summary["round_number"] == 2
    assert summary["total_concerns"] == 3
    assert summary["open_concerns"] == 2
    assert summary["high_open"] == 1
    assert summary["low_open"] == 1
    print("  [OK] State summary generated correctly")

    # -------------------------------------------------------------------------
    # Test 59: CriticOrchestrator.update_history
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 59: CriticOrchestrator.update_history")
    print("-" * 40)

    orchestrator.update_history(
        recent_commands=["git add .", "git commit"],
        recent_files={"README.md": "created"},
        recent_decisions=["Added documentation"],
        recent_events=["Completed initial implementation"],
        last_step_id=15,
    )

    hist = orchestrator.state.historical_summary
    print(f"  Commands: {len(hist.commands_summary)}")
    print(f"  Files: {len(hist.files_state)}")
    print(f"  Last step: {hist.last_episode_end_step_id}")

    assert len(hist.commands_summary) == 2
    assert "README.md" in hist.files_state
    assert hist.last_episode_end_step_id == 15
    print("  [OK] History updated through orchestrator")

    # -------------------------------------------------------------------------
    # Test 60: CriticOrchestrator.reset
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 60: CriticOrchestrator.reset")
    print("-" * 40)

    # Add some state
    orchestrator.state.round_number = 5
    orchestrator.state.terminated = True

    # Reset
    orchestrator.reset()

    print(f"  After reset - round: {orchestrator.state.round_number}")
    print(f"  After reset - terminated: {orchestrator.state.terminated}")
    print(f"  After reset - concerns: {len(orchestrator.state.all_concerns)}")

    assert orchestrator.state.round_number == 0
    assert orchestrator.state.terminated == False
    assert len(orchestrator.state.all_concerns) == 0
    print("  [OK] Orchestrator reset works correctly")

    # -------------------------------------------------------------------------
    # Test 61: format_termination_result_for_log
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 61: format_termination_result_for_log")
    print("-" * 40)

    term_result = TerminationResult(
        should_terminate=True,
        reason=TerminationReason.MAX_ROUNDS_REACHED,
        message="Max rounds (3) reached",
        remaining_concerns=[],
        accepted_risks=[
            CriticConcern(
                concern_id="c_3_low_1",
                critic=CriticType.EDGE_CASE,
                severity=ConcernSeverity.LOW,
                description="Minor edge case not handled",
                interrogation="?",
                required_proof="!",
                what_i_am_testing="X",
                raised_round=3,
                status=ConcernStatus.OPEN,
            ),
        ],
        unresolved_risks=[
            CriticConcern(
                concern_id="c_3_high_1",
                critic=CriticType.SPECIFICATION,
                severity=ConcernSeverity.HIGH,
                description="Critical specification mismatch",
                interrogation="?",
                required_proof="!",
                what_i_am_testing="Y",
                raised_round=3,
                status=ConcernStatus.REJECTED,
            ),
        ],
    )

    log_output = format_termination_result_for_log(term_result)
    print(f"  Log output length: {len(log_output)} chars")
    print(f"\n  Sample:\n{log_output[:300]}...")

    assert "CRITIC LOOP TERMINATED" in log_output
    assert "max_rounds_reached" in log_output
    assert "Accepted Risks" in log_output
    assert "Unresolved Risks" in log_output
    print("  [OK] Termination result formatted for logging")

    # -------------------------------------------------------------------------
    # Test 62: Full orchestration flow (synchronous parts)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 62: Full orchestration flow (synchronous parts)")
    print("-" * 40)

    # Create fresh orchestrator
    test_orchestrator = CriticOrchestrator(
        factory=factory,
        config=pipeline_config,
        traj_logger=None,
    )

    # Step 1: Agent produces output with critic signal
    agent_output = '''
    I've implemented the CSV parser using pandas.
    The code reads input.csv, processes it, and writes to output.csv.

    {"critic_needed": true, "checkpoint": "Implemented core parser"}

    Ready for review.
    '''

    should_invoke, checkpoint = test_orchestrator.should_invoke_critics(agent_output)
    print(f"  Step 1: Signal detected={should_invoke}, checkpoint={checkpoint}")
    assert should_invoke == True

    # Step 2: Simulate critic round (without async)
    # In real use, this would be: round_state = await orchestrator.run_critic_round(...)
    # For test, we manually create a round state
    simulated_round = CriticRoundState(
        round_number=1,
        concerns=[
            CriticConcern(
                concern_id="c_1_spec_1",
                critic=CriticType.SPECIFICATION,
                severity=ConcernSeverity.MEDIUM,
                description="Output missing header row",
                interrogation="The task says include headers. Where are they?",
                required_proof="Show head -1 output.csv",
                what_i_am_testing="Header requirement",
                raised_round=1,
                status=ConcernStatus.OPEN,
            ),
        ],
        early_exit=False,
        critics_completed=list(CriticType),
    )

    # Manually update state as run_critic_round would
    test_orchestrator.state.round_number = 1
    test_orchestrator.state.all_concerns.extend(simulated_round.concerns)

    # Step 3: Format concerns for agent
    concerns_msg = test_orchestrator.get_concerns_message_for_agent(simulated_round)
    print(f"  Step 2: Concerns message length={len(concerns_msg)} chars")
    assert "c_1_spec_1" in concerns_msg
    assert "MEDIUM" in concerns_msg

    # Step 4: Agent responds
    agent_response = '''
    {
      "responses": [
        {
          "concern_id": "c_1_spec_1",
          "status": "FIXED",
          "direct_answer": "Added header row to output",
          "action_taken": "Added header=True to to_csv()",
          "evidence": "$ head -1 output.csv\\ncategory,count"
        }
      ]
    }
    '''

    responses = parse_agent_concern_responses(agent_response)
    print(f"  Step 3: Parsed {len(responses)} response(s)")
    assert len(responses) == 1
    assert responses[0].status == "FIXED"

    # Step 5: Update concern status (as verify would)
    for concern in test_orchestrator.state.all_concerns:
        if concern.concern_id == "c_1_spec_1":
            concern.status = ConcernStatus.VERIFIED

    # Step 6: Check termination
    term_result = test_orchestrator.check_termination(simulated_round)
    print(f"  Step 4: Terminate={term_result.should_terminate}, reason={term_result.reason.value}")
    assert term_result.should_terminate == True
    assert term_result.reason == TerminationReason.ALL_VERIFIED

    print("  [OK] Full orchestration flow completed successfully")

    # =========================================================================
    # PHASE 7: TRAJECTORY LOGGING EXTENSIONS
    # =========================================================================
    print("\n" + "=" * 80)
    print("TESTING TRAJECTORY LOGGING EXTENSIONS - Phase 7")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Test 63: CriticStepData dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 63: CriticStepData dataclass")
    print("-" * 40)

    critic_step_data = CriticStepData(
        round=1,
        critic_type="specification",
        files_read=["solution.py", "output.csv"],
        concerns=[
            {"concern_id": "c_1_spec_1", "severity": "HIGH", "description": "Wrong format"},
        ],
        analysis_summary="Found 1 specification issue",
    )

    data_dict = critic_step_data.to_dict()
    print(f"  to_dict() keys: {list(data_dict.keys())}")
    assert data_dict["round"] == 1
    assert data_dict["critic_type"] == "specification"
    assert len(data_dict["concerns"]) == 1
    print("  [OK] CriticStepData works correctly")

    # -------------------------------------------------------------------------
    # Test 64: AgentCriticResponseData dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 64: AgentCriticResponseData dataclass")
    print("-" * 40)

    response_data = AgentCriticResponseData(
        round=1,
        responses=[
            {"concern_id": "c_1_spec_1", "status": "FIXED", "action_taken": "Fixed it"},
            {"concern_id": "c_1_corr_1", "status": "DISPUTED", "dispute_reason": "Valid code"},
        ],
        ready_for_verification=True,
    )

    data_dict = response_data.to_dict()
    print(f"  responses count: {len(data_dict['responses'])}")
    assert data_dict["round"] == 1
    assert len(data_dict["responses"]) == 2
    assert data_dict["ready_for_verification"] == True
    print("  [OK] AgentCriticResponseData works correctly")

    # -------------------------------------------------------------------------
    # Test 65: VerificationStepData dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 65: VerificationStepData dataclass")
    print("-" * 40)

    verification_step_data = VerificationStepData(
        round=2,
        verifications=[
            {"concern_id": "c_1_spec_1", "result": "VERIFIED_FIXED"},
            {"concern_id": "c_1_corr_1", "result": "VERIFIED_DISPUTED"},
        ],
        termination_triggered=True,
        termination_reason="all_verified",
    )

    data_dict = verification_step_data.to_dict()
    print(f"  verifications count: {len(data_dict['verifications'])}")
    print(f"  termination_triggered: {data_dict['termination_triggered']}")
    assert data_dict["round"] == 2
    assert len(data_dict["verifications"]) == 2
    assert data_dict["termination_triggered"] == True
    assert data_dict["termination_reason"] == "all_verified"
    print("  [OK] VerificationStepData works correctly")

    # -------------------------------------------------------------------------
    # Test 66: ExtendedStep dataclass
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 66: ExtendedStep dataclass")
    print("-" * 40)

    extended_step = ExtendedStep(
        step_id=5,
        timestamp="2024-01-15T10:30:00Z",
        source="critic_specification",
        message="Round 1: Found 1 concern(s)",
        critic_data=critic_step_data,
    )

    # Test to_atif_step conversion
    atif_step = extended_step.to_atif_step()
    print(f"  ATIF step source: {atif_step.source}")
    print(f"  ATIF step extra['original_source']: {atif_step.extra.get('original_source')}")
    assert atif_step.source == "agent"  # ATIF compatibility
    assert atif_step.extra["original_source"] == "critic_specification"
    assert "critic_data" in atif_step.extra
    print("  [OK] ExtendedStep converts to ATIF Step correctly")

    # Test to_dict
    step_dict = extended_step.to_dict()
    assert step_dict["source"] == "critic_specification"
    assert "critic_data" in step_dict
    print("  [OK] ExtendedStep.to_dict() works correctly")

    # -------------------------------------------------------------------------
    # Test 67: TrajectoryLogger.log_critic_step
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 67: TrajectoryLogger.log_critic_step")
    print("-" * 40)

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = TrajectoryLogger(logs_dir=Path(tmpdir))

        # Create test concerns
        test_concern_1 = CriticConcern(
            concern_id="c_1_spec_1",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.HIGH,
            description="Output format mismatch",
            interrogation="Why JSON not CSV?",
            required_proof="Show output header",
            what_i_am_testing="Output format",
            raised_round=1,
        )

        test_concern_2 = CriticConcern(
            concern_id="c_1_spec_2",
            critic=CriticType.SPECIFICATION,
            severity=ConcernSeverity.MEDIUM,
            description="Missing column",
            interrogation="Where is the id column?",
            required_proof="Show all columns",
            what_i_am_testing="Column presence",
            raised_round=1,
        )

        # Log a critic step
        test_logger.log_critic_step(
            critic_type=CriticType.SPECIFICATION,
            round_number=1,
            concerns=[test_concern_1, test_concern_2],
            files_read=["solution.py", "output.csv"],
            analysis_summary="Found 2 specification issues",
        )

        print(f"  Steps logged: {len(test_logger.steps)}")
        assert len(test_logger.steps) == 1

        step = test_logger.steps[0]
        print(f"  Step source: {step.source}")
        print(f"  Step extra['original_source']: {step.extra.get('original_source')}")
        assert step.extra["original_source"] == "critic_specification"
        assert "critic_data" in step.extra
        assert step.extra["critic_data"]["round"] == 1
        assert len(step.extra["critic_data"]["concerns"]) == 2
        print("  [OK] log_critic_step works correctly")

    # -------------------------------------------------------------------------
    # Test 68: TrajectoryLogger.log_agent_critic_response
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 68: TrajectoryLogger.log_agent_critic_response")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = TrajectoryLogger(logs_dir=Path(tmpdir))

        # Create test responses
        test_responses = [
            AgentConcernResponse(
                concern_id="c_1_spec_1",
                status="FIXED",
                direct_answer="Changed to CSV",
                action_taken="Modified output code",
                evidence="$ head output.csv\nid,name,score",
            ),
            AgentConcernResponse(
                concern_id="c_1_corr_1",
                status="DISPUTED",
                direct_answer="Logic is correct",
                dispute_reason="Pandas handles this correctly",
            ),
        ]

        test_logger.log_agent_critic_response(
            round_number=1,
            responses=test_responses,
        )

        print(f"  Steps logged: {len(test_logger.steps)}")
        assert len(test_logger.steps) == 1

        step = test_logger.steps[0]
        assert step.extra["original_source"] == "agent_critic_response"
        assert "critic_response_data" in step.extra
        assert len(step.extra["critic_response_data"]["responses"]) == 2
        print("  [OK] log_agent_critic_response works correctly")

    # -------------------------------------------------------------------------
    # Test 69: TrajectoryLogger.log_verification_step
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 69: TrajectoryLogger.log_verification_step")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = TrajectoryLogger(logs_dir=Path(tmpdir))

        # Create test verification results
        test_verifications = [
            CriticVerificationResult(
                concern_id="c_1_spec_1",
                verification_result=VerificationResult.VERIFIED_FIXED,
                explanation="Fix confirmed",
                evidence_checked="Read output.csv",
                new_concerns=[],
            ),
            CriticVerificationResult(
                concern_id="c_1_corr_1",
                verification_result=VerificationResult.VERIFIED_DISPUTED,
                explanation="Dispute accepted",
                evidence_checked="Tested with edge case",
                new_concerns=[],
            ),
        ]

        test_logger.log_verification_step(
            round_number=2,
            verifications=test_verifications,
            termination_triggered=True,
            termination_reason="all_verified",
        )

        print(f"  Steps logged: {len(test_logger.steps)}")
        assert len(test_logger.steps) == 1

        step = test_logger.steps[0]
        assert step.extra["original_source"] == "critic_verification"
        assert "verification_data" in step.extra
        assert step.extra["verification_data"]["termination_triggered"] == True
        assert step.extra["verification_data"]["termination_reason"] == "all_verified"
        print("  [OK] log_verification_step works correctly")

    # -------------------------------------------------------------------------
    # Test 70: TrajectoryLogger.log_all_critics_in_round
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 70: TrajectoryLogger.log_all_critics_in_round")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = TrajectoryLogger(logs_dir=Path(tmpdir))

        # Create a round state with concerns from multiple critics
        multi_critic_concerns = [
            CriticConcern(
                concern_id="c_1_spec_1",
                critic=CriticType.SPECIFICATION,
                severity=ConcernSeverity.MEDIUM,
                description="Spec issue",
                interrogation="?",
                required_proof="!",
                what_i_am_testing="X",
                raised_round=1,
            ),
            CriticConcern(
                concern_id="c_1_corr_1",
                critic=CriticType.CORRECTNESS,
                severity=ConcernSeverity.HIGH,
                description="Logic issue",
                interrogation="?",
                required_proof="!",
                what_i_am_testing="Y",
                raised_round=1,
            ),
            CriticConcern(
                concern_id="c_1_edge_1",
                critic=CriticType.EDGE_CASE,
                severity=ConcernSeverity.LOW,
                description="Edge case",
                interrogation="?",
                required_proof="!",
                what_i_am_testing="Z",
                raised_round=1,
            ),
        ]

        multi_round_state = CriticRoundState(
            round_number=1,
            concerns=multi_critic_concerns,
            critics_completed=[
                CriticType.SPECIFICATION,
                CriticType.CORRECTNESS,
                CriticType.EDGE_CASE,
                CriticType.ROBUSTNESS,
                CriticType.COMPLETENESS,
            ],
        )

        test_logger.log_all_critics_in_round(
            round_state=multi_round_state,
            files_read_by_critic={
                CriticType.SPECIFICATION: ["task.md", "output.csv"],
                CriticType.CORRECTNESS: ["solution.py"],
            },
        )

        print(f"  Steps logged: {len(test_logger.steps)}")
        assert len(test_logger.steps) == 5  # One for each critic

        # Verify sources
        sources = [s.extra.get("original_source") for s in test_logger.steps]
        print(f"  Sources: {sources}")
        assert "critic_specification" in sources
        assert "critic_correctness" in sources
        assert "critic_edge_case" in sources
        assert "critic_robustness" in sources
        assert "critic_completeness" in sources
        print("  [OK] log_all_critics_in_round logs all 5 critics")

    # -------------------------------------------------------------------------
    # Test 71: TrajectoryLogger.get_critic_steps
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 71: TrajectoryLogger.get_critic_steps")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = TrajectoryLogger(logs_dir=Path(tmpdir))

        # Log user message (not a critic step)
        test_logger.log_user_message("Parse the CSV file")

        # Log a critic step
        test_logger.log_critic_step(
            critic_type=CriticType.SPECIFICATION,
            round_number=1,
            concerns=[],
        )

        # Log agent response
        test_logger.log_agent_critic_response(
            round_number=1,
            responses=[],
        )

        # Log verification
        test_logger.log_verification_step(
            round_number=1,
            verifications=[],
        )

        # Get critic steps
        critic_steps = test_logger.get_critic_steps()

        print(f"  Total steps: {len(test_logger.steps)}")
        print(f"  Critic steps: {len(critic_steps)}")

        assert len(test_logger.steps) == 4  # user + 3 critic-related
        assert len(critic_steps) == 3  # Only critic-related
        print("  [OK] get_critic_steps filters correctly")

    # -------------------------------------------------------------------------
    # Test 72: Full trajectory with critic steps and output
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 72: Full trajectory with critic steps")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = TrajectoryLogger(logs_dir=Path(tmpdir))

        # Step 1: User message
        test_logger.log_user_message("Parse the input CSV and create output.csv")

        # Step 2: Simulate agent doing work (would normally be via flush_agent_turn)
        test_logger._current_step_id += 1
        test_logger.steps.append(
            Step(
                step_id=test_logger._current_step_id,
                timestamp=test_logger._timestamp(),
                source="agent",
                message="I'll parse the CSV using pandas",
            )
        )
        test_logger._log("[AGENT] I'll parse the CSV using pandas")

        # Step 3: Critic round separator
        test_logger.log_critic_round_separator(round_number=1)

        # Step 4-8: All critics
        critic_round = CriticRoundState(
            round_number=1,
            concerns=[
                CriticConcern(
                    concern_id="c_1_corr_1",
                    critic=CriticType.CORRECTNESS,
                    severity=ConcernSeverity.MEDIUM,
                    description="Loop may have off-by-one",
                    interrogation="Trace the loop",
                    required_proof="Show trace",
                    what_i_am_testing="Loop bounds",
                    raised_round=1,
                ),
            ],
            critics_completed=list(CriticType),
        )
        test_logger.log_all_critics_in_round(critic_round)

        # Step 9: Agent response
        test_logger.log_agent_critic_response(
            round_number=1,
            responses=[
                AgentConcernResponse(
                    concern_id="c_1_corr_1",
                    status="FIXED",
                    direct_answer="Fixed the loop",
                    action_taken="Changed range",
                ),
            ],
        )

        # Step 10: Verification round separator
        test_logger.log_critic_round_separator(round_number=2, is_verification=True)

        # Step 11: Verification
        test_logger.log_verification_step(
            round_number=2,
            verifications=[
                CriticVerificationResult(
                    concern_id="c_1_corr_1",
                    verification_result=VerificationResult.VERIFIED_FIXED,
                    explanation="Fix confirmed",
                    evidence_checked="Traced loop",
                ),
            ],
            termination_triggered=True,
            termination_reason="all_verified",
        )

        # Write trajectory
        test_logger.finalize_and_write(
            agent_name="test-agent",
            agent_version="1.0.0",
            model_name="test-model",
        )

        # Verify files were created
        log_path = Path(tmpdir) / "trajectory.log"
        json_path = Path(tmpdir) / "trajectory.json"

        assert log_path.exists(), "trajectory.log not created"
        assert json_path.exists(), "trajectory.json not created"

        # Read and verify log content
        with open(log_path, "r") as f:
            log_content = f.read()

        print(f"  Log file size: {len(log_content)} chars")
        assert "CRITIC_SPECIFICATION" in log_content
        assert "CRITIC_CORRECTNESS" in log_content
        assert "AGENT_CRITIC_RESPONSE" in log_content
        assert "CRITIC_VERIFICATION" in log_content
        assert "Critic Round 1" in log_content
        assert "Critic Round 2 (Verification)" in log_content
        print("  [OK] Human-readable log contains all critic step types")

        # Read and verify JSON content
        with open(json_path, "r") as f:
            trajectory_json = json.load(f)

        print(f"  Total steps in JSON: {len(trajectory_json['steps'])}")

        # Count steps by original_source
        source_counts = {}
        for step in trajectory_json["steps"]:
            if step.get("extra") and step["extra"].get("original_source"):
                src = step["extra"]["original_source"]
            else:
                src = step["source"]
            source_counts[src] = source_counts.get(src, 0) + 1

        print(f"  Steps by source: {source_counts}")

        # Verify critic data in JSON
        critic_steps_in_json = [
            s for s in trajectory_json["steps"]
            if s.get("extra") and s["extra"].get("original_source", "").startswith("critic")
        ]
        print(f"  Critic steps in JSON: {len(critic_steps_in_json)}")
        assert len(critic_steps_in_json) >= 5  # 5 critics + verification
        print("  [OK] JSON trajectory contains critic step data")

    # =========================================================================
    # PHASE 8: CRITIC-INTEGRATED AGENT
    # =========================================================================
    print("\n" + "=" * 80)
    print("TESTING CRITIC-INTEGRATED AGENT - Phase 8")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Test 73: extract_recent_episode_from_trajectory
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 73: extract_recent_episode_from_trajectory")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = TrajectoryLogger(logs_dir=Path(tmpdir))

        # Log some steps
        test_logger.log_user_message("Parse CSV file")
        test_logger._current_step_id += 1
        test_logger.steps.append(
            Step(
                step_id=test_logger._current_step_id,
                timestamp=test_logger._timestamp(),
                source="agent",
                message="Reading the file now",
                reasoning_content="I should read the input first",
            )
        )

        # Extract recent episode from beginning
        episode = extract_recent_episode_from_trajectory(test_logger, 0)
        print(f"  Episode length: {len(episode)} chars")
        assert "RECENT EPISODE" in episode
        assert "Step 1:" in episode
        assert "Step 2:" in episode
        print("  [OK] Recent episode extracted from beginning")

        # Extract recent episode from after step 1
        episode_partial = extract_recent_episode_from_trajectory(test_logger, 1)
        print(f"  Partial episode length: {len(episode_partial)} chars")
        assert "Step 2:" in episode_partial
        assert "Step 1:" not in episode_partial
        print("  [OK] Recent episode extracted from after checkpoint")

    # -------------------------------------------------------------------------
    # Test 74: extract_agent_text_from_result (mock test)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 74: extract_agent_text_from_result")
    print("-" * 40)

    # Create a mock result object
    class MockResult:
        def __init__(self, text):
            self.data = text
            self._messages = []

        def all_messages(self):
            return self._messages

    mock_result = MockResult("Test agent output")
    text = extract_agent_text_from_result(mock_result)
    print(f"  Extracted text: '{text}'")
    assert "Test agent output" in text
    print("  [OK] Agent text extracted from result")

    # -------------------------------------------------------------------------
    # Test 75: PydanticAIMCPAgentWithCritics initialization
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 75: PydanticAIMCPAgentWithCritics initialization")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create agent with default config
        agent_with_critics = PydanticAIMCPAgentWithCritics(
            logs_dir=Path(tmpdir),
            model_name="anthropic:claude-sonnet-4-20250514",
        )

        print(f"  Agent name: {agent_with_critics.name()}")
        print(f"  Agent version: {agent_with_critics.version()}")
        print(f"  Critic enabled: {agent_with_critics.critic_config.enabled}")
        print(f"  Max rounds: {agent_with_critics.critic_config.max_rounds}")

        assert agent_with_critics.name() == "pydantic-ai-mcp-with-critics"
        assert agent_with_critics.version() == "0.2.0"
        assert agent_with_critics.critic_config.enabled == True
        assert agent_with_critics.critic_config.max_rounds == 3
        print("  [OK] Agent with critics initialized with defaults")

        # Create agent with custom config
        custom_config = CriticConfig(
            enabled=True,
            max_rounds=5,
            critics=[CriticType.SPECIFICATION, CriticType.CORRECTNESS],
            early_exit_on_high=False,
        )

        agent_custom = PydanticAIMCPAgentWithCritics(
            logs_dir=Path(tmpdir),
            critic_config=custom_config,
        )

        print(f"\n  Custom config - max rounds: {agent_custom.critic_config.max_rounds}")
        print(f"  Custom config - critics: {[c.value for c in agent_custom.critic_config.critics]}")

        assert agent_custom.critic_config.max_rounds == 5
        assert len(agent_custom.critic_config.critics) == 2
        print("  [OK] Agent with critics initialized with custom config")

    # -------------------------------------------------------------------------
    # Test 76: PydanticAIMCPAgentWithCritics with disabled critics
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 76: PydanticAIMCPAgentWithCritics with disabled critics")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        disabled_config = CriticConfig(enabled=False)

        agent_disabled = PydanticAIMCPAgentWithCritics(
            logs_dir=Path(tmpdir),
            critic_config=disabled_config,
        )

        print(f"  Critics enabled: {agent_disabled.critic_config.enabled}")
        assert agent_disabled.critic_config.enabled == False
        print("  [OK] Agent with critics can be initialized with critics disabled")

    # -------------------------------------------------------------------------
    # Test 77: Verify agent class has correct interface
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 77: PydanticAIMCPAgentWithCritics interface")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        agent = PydanticAIMCPAgentWithCritics(logs_dir=Path(tmpdir))

        # Check that required methods exist
        assert hasattr(agent, 'name')
        assert hasattr(agent, 'version')
        assert hasattr(agent, 'setup')
        assert hasattr(agent, 'run')
        print("  Has name() method: True")
        print("  Has version() method: True")
        print("  Has setup() method: True")
        print("  Has run() method: True")

        # Check class attribute
        assert agent.SUPPORTS_ATIF == True
        print("  SUPPORTS_ATIF: True")

        # Check critic_config attribute
        assert hasattr(agent, 'critic_config')
        assert isinstance(agent.critic_config, CriticConfig)
        print("  Has critic_config attribute: True")
        print("  [OK] Agent has correct interface for Harbor framework")

    # -------------------------------------------------------------------------
    # Test 78: Both agent classes can coexist
    # -------------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("TEST 78: Both agent classes coexist")
    print("-" * 40)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Original agent without critics
        agent_basic = PydanticAIMCPAgent(logs_dir=Path(tmpdir))

        # New agent with critics
        agent_critics = PydanticAIMCPAgentWithCritics(logs_dir=Path(tmpdir))

        print(f"  Basic agent name: {agent_basic.name()}")
        print(f"  Critics agent name: {agent_critics.name()}")

        assert agent_basic.name() != agent_critics.name()
        assert agent_basic.name() == "pydantic-ai-mcp"
        assert agent_critics.name() == "pydantic-ai-mcp-with-critics"
        print("  [OK] Both agent types can be instantiated with different names")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("ALL TESTS COMPLETED SUCCESSFULLY")
    print("=" * 80)

    print("\n--- Phase 1: Data Structures ---")
    print("  - CriticType (enum): 5 values")
    print("  - ConcernSeverity (enum): 3 values")
    print("  - ConcernStatus (enum): 7 values")
    print("  - VerificationResult (enum): 4 values")
    print("  - CriticConcern (dataclass): with to_dict() and from_dict()")
    print("  - AgentConcernResponse (dataclass)")
    print("  - CriticVerificationResult (dataclass)")
    print("  - HistoricalSummary (dataclass): with render()")
    print("  - CriticRoundState (dataclass): with get_summary() and get_ordered_concerns()")
    print("  - CriticConfig (dataclass)")

    print("\n--- Phase 2: Critic Prompt Constants ---")
    print(f"  - SYSTEM_PROMPT: {len(SYSTEM_PROMPT)} chars (with critic integration)")
    print(f"  - CRITIC_BASE_CONTEXT_TEMPLATE: {len(CRITIC_BASE_CONTEXT_TEMPLATE)} chars")
    print(f"  - 5 critic prompts (SPECIFICATION, CORRECTNESS, EDGE_CASE, ROBUSTNESS, COMPLETENESS)")
    print(f"  - CRITIC_VERIFICATION_PROMPT: {len(CRITIC_VERIFICATION_PROMPT)} chars")
    print(f"  - CRITIC_PROMPTS dict + CRITIC_FOCUS dict")
    print(f"  - Total prompt characters: {total_prompt_chars:,}")

    print("\n--- Phase 3: Critic Agent Infrastructure ---")
    print("  - CriticDeps (dataclass)")
    print("  - CriticAgentFactory (class): create_critic_agent, create_deps")
    print("  - SingleCriticRunner (class): run, _parse_concerns, _extract_json")

    print("\n--- Phase 4: Critic Pipeline ---")
    print("  - CriticPipeline (class):")
    print("      - run_pipeline(context_data, round_number) -> CriticRoundState")
    print("      - _build_critic_context(critic_type, context_data, this_round_concerns) -> str")
    print("      - resume_after_early_exit(context_data, round_state) -> CriticRoundState")
    print("      - get_ordered_concerns(concerns) -> list[CriticConcern]")
    print("  - format_concerns_for_agent(round_state) -> str (JSON)")
    print("  - _generate_summary_message(summary) -> str")

    print("\n--- Phase 5: Critic Verification Loop ---")
    print("  - CriticVerifier (class):")
    print("      - verify_responses(agent_responses, original_concerns, recent_episode) -> list[CriticVerificationResult]")
    print("      - _verify_single_response(response, concern, recent_episode) -> CriticVerificationResult")
    print("      - _build_verification_context(concern, response, recent_episode) -> str")
    print("      - _parse_verification_result(critic_response, concern_id) -> CriticVerificationResult")
    print("      - _extract_json(text) -> str | None")
    print("  - update_concerns_from_verification(concerns, verifications) -> list[CriticConcern]")
    print("  - extract_new_concerns_from_verification(verifications, round_number) -> list[CriticConcern]")

    print("\n--- Phase 6: Main Orchestrator Integration ---")
    print("  - Constants:")
    print("      - CRITIC_SIGNAL_PATTERN (regex)")
    print("      - CRITIC_SIGNAL_PATTERN_ALT (regex)")
    print("  - TerminationReason (enum): 6 values")
    print("  - TerminationResult (dataclass)")
    print("  - OrchestratorState (dataclass):")
    print("      - get_open_concerns() -> list[CriticConcern]")
    print("      - get_concerns_by_severity(severity) -> list[CriticConcern]")
    print("  - Helper functions:")
    print("      - detect_critic_signal(text) -> tuple[bool, str | None]")
    print("      - parse_agent_concern_responses(text) -> list[AgentConcernResponse]")
    print("      - check_termination_conditions(state, round_state, config) -> TerminationResult")
    print("      - update_historical_summary(...) -> HistoricalSummary")
    print("      - format_termination_result_for_log(result) -> str")
    print("  - CriticOrchestrator (class):")
    print("      - should_invoke_critics(agent_output) -> tuple[bool, str | None]")
    print("      - run_critic_round(original_task, recent_episode, checkpoint_message) -> CriticRoundState")
    print("      - verify_agent_responses(agent_output, recent_episode) -> list[CriticVerificationResult]")
    print("      - check_termination(round_state) -> TerminationResult")
    print("      - get_concerns_message_for_agent(round_state) -> str")
    print("      - update_history(...) -> None")
    print("      - get_state_summary() -> dict")
    print("      - reset() -> None")

    print("\n--- Phase 7: Trajectory Logging Extensions ---")
    print("  - CRITIC_STEP_SOURCES (set): 7 critic-related source types")
    print("  - CriticStepData (dataclass): round, critic_type, files_read, concerns, analysis_summary")
    print("  - AgentCriticResponseData (dataclass): round, responses, ready_for_verification")
    print("  - VerificationStepData (dataclass): round, verifications, termination_triggered, termination_reason")
    print("  - ExtendedStep (dataclass):")
    print("      - to_atif_step() -> Step (ATIF-compatible conversion)")
    print("      - to_dict() -> dict")
    print("  - TrajectoryLogger extensions:")
    print("      - log_critic_step(critic_type, round_number, concerns, files_read, analysis_summary)")
    print("      - log_all_critics_in_round(round_state, files_read_by_critic)")
    print("      - log_agent_critic_response(round_number, responses, tool_calls)")
    print("      - log_verification_step(round_number, verifications, termination_triggered, termination_reason)")
    print("      - log_critic_round_separator(round_number, is_verification)")
    print("      - get_critic_steps() -> list[dict]")

    print("\n--- Phase 8: Critic-Integrated Agent ---")
    print("  - Helper functions:")
    print("      - extract_recent_episode_from_trajectory(traj_logger, last_episode_end_step_id) -> str")
    print("      - extract_agent_text_from_result(result) -> str")
    print("  - PydanticAIMCPAgentWithCritics (class):")
    print("      - Extends BaseAgent with full critic integration")
    print("      - __init__(logs_dir, model_name, logger, critic_config, **kwargs)")
    print("      - name() -> str: 'pydantic-ai-mcp-with-critics'")
    print("      - version() -> str: '0.2.0'")
    print("      - setup(environment) -> None")
    print("      - run(instruction, environment, context) -> None:")
    print("          - Main execution loop with critic integration")
    print("          - Monitors for critic_needed signals")
    print("          - Invokes CriticOrchestrator when signaled")
    print("          - Handles concern-response-verification cycle")
    print("          - Checks termination conditions")
    print("          - Logs all critic interactions to trajectory")

    print("\nPhase 1 + Phase 2 + Phase 3 + Phase 4 + Phase 5 + Phase 6 + Phase 7 + Phase 8 complete!")


# =============================================================================
# V4 CHANGELOG
# =============================================================================
#
# Version 0.4.0 — Rolling Summary + Eval Extractor + run_eval Tool
#
# Problem: V3 critics only saw last 20 steps with heavy truncation. Eval outputs
# from early steps were invisible. The eigenvalue task had 12 eval runs across
# 42 steps, but critics only saw the last ~7 runs, missing earlier failures
# (5x SLOWER at step 12, assertion error at step 18).
#
# Changes:
#
# 1. NEW: run_eval() tool (lines ~3760, ~4420)
#    - Wraps bash execution but records as "run_eval" in trajectory
#    - Agent system prompt instructs: use run_eval for eval/test/benchmark
#    - Detection is trivial: function_name == "run_eval"
#    - Added to both PydanticAIMCPAgent and PydanticAIMCPAgentWithCritics
#
# 2. NEW: Rolling summary system (lines ~4090-4180)
#    - generate_rolling_summary() calls Anthropic API (Haiku) every 5 steps
#    - Growing budget: 2000 + (round-1)*1500 chars, capped at 25000
#    - Prompt preserves ALL numbers, errors, file paths verbatim
#    - Replaces empty historical_summary in critic context
#    - Fallback: appends raw steps if API call fails
#
# 3. NEW: Eval extractor (lines ~4190-4270)
#    - extract_latest_eval_output() scans ALL steps for run_eval calls
#    - Returns LAST eval run's full output (raw, unmodified)
#    - Rolling summary handles history of previous eval runs
#
# 4. UPDATED: CRITIC_BASE_CONTEXT_TEMPLATE (line ~579)
#    - Added {eval_output} section between rolling summary and recent episode
#    - Added guidance for critics on progression/regression/inconsistency
#    - Added verification rule 6 about checking eval history
#
# 5. UPDATED: _build_critic_context() (line ~1684)
#    - Threads eval_output through template
#    - Rolling summary budget increased from 5K to 25K (MAX_SUMMARY_BUDGET)
#
# 6. UPDATED: run_critic_round() (line ~2694)
#    - New params: rolling_summary, eval_output
#    - Uses rolling summary instead of historical_summary when provided
#
# 7. UPDATED: Main loop (line ~4530+)
#    - Rolling summary state tracking
#    - Summary generation every SUMMARY_INTERVAL (5) steps
#    - Pre-critic summary for unsummarized steps
#    - Eval extraction before critic invocation
#
# 8. LOGGING: 32 print statements with [V4-SUMMARY], [V4-EVAL], [V4-CRITIC] prefixes
#    - Eval output and summary automatically included in critic_prompts.log
#      (since they're part of the context template)
#
# Constants added:
#   SUMMARY_INTERVAL = 5
#   SUMMARY_BASE_BUDGET = 2000
#   SUMMARY_GROWTH_PER_ROUND = 1500
#   MAX_SUMMARY_BUDGET = 25000
#   MAX_EVAL_OUTPUT_CHARS = 8000
#   SUMMARY_MODEL = "claude-haiku-4-5-20251001"
# =============================================================================


# =============================================================================
# V5 CHANGELOG — harbor_agent_v5.py
# =============================================================================
#
# VERSION: 0.5.0
# BASE: harbor_agent_v4.py (V0.4.0)
#
# IMPROVEMENT A: Auto-trigger critics every N steps
# -------------------------------------------------
# Problem: Agent-initiated critic signals meant critics NEVER fired when
#          the agent was stuck in tunnel-vision loops (break-filter-js,
#          write-compressor both had 0 critic rounds).
# Fix: Added AUTO_CRITIC_INTERVAL (15 steps) and AUTO_CRITIC_AFTER_EVAL_FAILURES (3).
#      Main loop now checks these conditions AFTER checking for agent signal.
#      If met, forces a critic round even without agent cooperation.
# Files: Constants (line ~83), main loop (line ~5050+)
#
# IMPROVEMENT B: Loop/repetition detector + brute-force detector
# --------------------------------------------------------------
# Problem: Agent repeated the same tool call patterns (write→test→read→write)
#          dozens of times without realizing it was stuck.
# Fix: detect_repetition_loop() checks for repeating subsequences in recent
#      tool call signatures. detect_brute_force() checks if >50% of recent
#      commands share the same prefix. When detected, a STRATEGY INTERVENTION
#      prompt is injected to break the agent out of its pattern.
# Files: Functions (line ~2630+), main loop integration (line ~5070+)
#
# IMPROVEMENT C: Strategy critic (new CriticType.STRATEGY)
# --------------------------------------------------------
# Problem: Existing 5 critics evaluate the SOLUTION but none evaluate the
#          APPROACH. Agent could waste 75 requests on a doomed strategy.
# Fix: New STRATEGY_CRITIC_PROMPT evaluates approach viability. Only runs in
#      auto-triggered rounds (prepended to critic pipeline). Flags patterns
#      like "5+ variations of same technique", "brute-force instead of reasoning".
# Files: CriticType enum, STRATEGY_CRITIC_PROMPT (line ~680+), CRITIC_PROMPTS dict,
#        main loop auto-prepend (line ~5150+)
#
# IMPROVEMENT E: Escalating concern → pivot directive
# ---------------------------------------------------
# Problem: HIGH concerns that persisted across rounds meant the agent kept
#          trying incremental fixes to a fundamentally broken approach (gpt2-codegolf).
# Fix: check_escalated_concerns() detects HIGH concerns from the same critic_type
#      that appear in 2+ rounds. build_escalation_prompt() forces the agent to
#      abandon the current approach and try something different.
# Files: Functions (line ~2780+), main loop integration (line ~5190+)
#
# IMPROVEMENT G: Task-scoped robustness critic
# ---------------------------------------------
# Problem: Robustness critic flagged hypothetical concerns (symlinks, /proc,
#          signal handling) that pushed the agent to over-test and timeout
#          (reshard-c4-data tested on /proc after all evals passed).
# Fix: Rewrote ROBUSTNESS_CRITIC_PROMPT with explicit SCOPE RULE:
#      - DO NOT raise: /proc, /dev, symlinks, signal handling, scaling concerns
#      - DO raise: actual test input failures, missing deps, path mismatches
# Files: ROBUSTNESS_CRITIC_PROMPT (line ~994+)
#
#
# IMPROVEMENT H: Success-aware termination
# -----------------------------------------
# Problem: Agent with passing evals continued iterating on non-critical
#          concerns (robustness, edge cases) and timed out (reshard-c4-data).
# Fix: New TerminationReason.EVAL_PASSING_SPEC_OK. If latest eval passed AND
#      no HIGH spec/correctness concerns remain, terminate even if robustness/
#      edge_case/completeness concerns are open.
#      OrchestratorState.latest_eval_passed tracks eval status.
#      check_eval_passing() extracts pass/fail from latest run_eval.
# Files: TerminationReason enum, OrchestratorState, check_termination_conditions(),
#        main loop (line ~5132+)
#
#
# CONSTANTS ADDED:
#   AUTO_CRITIC_INTERVAL = 15
#   AUTO_CRITIC_AFTER_EVAL_FAILURES = 3
#   LOOP_DETECTION_WINDOW = 12
#   LOOP_CYCLE_MIN_LENGTH = 2
#   LOOP_CYCLE_MAX_LENGTH = 5
#   BRUTE_FORCE_WINDOW = 20
#   BRUTE_FORCE_THRESHOLD = 0.5
#   ESCALATION_ROUND_THRESHOLD = 2
#
# FUNCTIONS ADDED:
#   detect_repetition_loop(traj_logger) -> (bool, str)
#   detect_brute_force(traj_logger) -> (bool, str)
#   count_consecutive_eval_failures(traj_logger) -> int
#   check_eval_passing(traj_logger) -> bool
#   check_escalated_concerns(state) -> list[CriticConcern]
#   build_strategy_intervention_prompt(...) -> str
#   build_escalation_prompt(escalated_concerns) -> str
#
# LOGGING: V5 prints use prefixes:
#   [V5-AUTO]      - Auto-trigger decisions
#   [V5-LOOP]      - Loop/brute-force detection
#   [V5-STRATEGY]  - Strategy critic prepend
#   [V5-ESCALATE]  - Escalation directive injection
#   [V5-SUCCESS]   - Success-aware termination
#
# IMPROVEMENT L: Lighter critic prompts
# --------------------------------------
# Problem: Critics used adversarial "INTERROGATOR" framing with hardcoded
#          checklists (boundary values, resource exhaustion, etc.). This pushed
#          critics to always find 1-3 concerns even when the solution was correct,
#          leading to unnecessary work and solved problems breaking.
# Fix: All 6 critic prompts rewritten:
#   - "INTERROGATOR" → "Reviewer" (less adversarial tone)
#   - "1-3 interrogation questions" → "0-3 concerns" (allows zero)
#   - Added "Finding no issues after careful review is a valid conclusion"
#   - EDGE_CASE: Removed hardcoded checklist, replaced with task-adaptive
#     reasoning ("think about THIS task's inputs, not a generic list")
#   - Kept MANDATORY read_file steps (prevents lazy critics)
#   - Kept trajectory-checking rules (catches real failures)
# Files: All *_CRITIC_PROMPT constants (lines ~685-1100)
#
# IMPROVEMENT LOG: API call logger
# ---------------------------------
# Logs exact messages array sent to LLM at every API call within agent.run().
# Functions: _serialize_request_part(), _serialize_response_part(), log_api_calls()
# Output: api_calls.log in trial logs directory
# =============================================================================
