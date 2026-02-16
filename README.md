# Critic Agent Evaluation: V5 Critic Agent vs Base Model

Evaluation of a critic-augmented AI coding agent against a plain base agent on [Terminal-Bench v2.0](https://github.com/laude-institute/harbor) (25 tasks).

## Results Summary

| Metric | Base Model (best of 2) | V5 Critic Agent |
|--------|----------------------|-----------------|
| **Pass Rate** | 8/25 (32%) | 8/25 (32%) |
| Passed | 8 | 8 |
| Failed (reward=0) | 12 | 8 |
| Exception (crashed) | 5 | 9 |

**Net effect:** Zero improvement in pass rate despite ~8,500 lines of added complexity.

- **V5 improves on 3 tasks:** merge-diff-arc-agi-task, password-recovery, adaptive-rejection-sampler
- **V5 regresses on 6 tasks:** 2 due to a `critic_type` attribute bug, 4 due to timeouts/crashes
- **19 tasks** have the same outcome

Fixing the single `critic_type` bug (7 lines) would give V5 a **40% pass rate (10/25)**.

## Repository Structure

```
.
├── base_model/                    # Base agent (501 lines, no critics)
│   ├── __init__.py                # MCP entry point
│   └── harbor_agent.py            # Core agent with bash/read/write tools
│
├── critic_model/                  # Critic agent evolution (V1 → V5)
│   ├── __init__.py                # MCP entry point for critic agent
│   ├── harbor_agent.py            # V1 - Original with critic pipeline
│   ├── harbor_agent_v2.py         # V2 - Bug fixes, tiered truncation, retry logic
│   ├── harbor_agent_v3.py         # V3 - Context management, bash/file output truncation
│   ├── harbor_agent_v4.py         # V4 - Rolling summaries, eval extraction
│   └── harbor_agent_v5.py         # V5 - Auto-critic, loop detection, strategy, escalation
│
├── analysis/                      # Comparison analysis
│   ├── v5_vs_base_comparison.xlsx # Task-by-task comparison with root cause analysis
│   ├── v5_analysis_conclusions.pdf # 3-page report with findings and recommendations
│   └── generate_analysis.py       # Script to regenerate the above files
│
└── trajectories/                  # Full run trajectories
    ├── sonnet_eval/               # Base model runs (25 tasks × 2 attempts = 50 trials)
    └── v5_criticbase_show/        # V5 critic agent runs (25 tasks × 1 attempt)
```

## Agent Architecture

### Base Model (`base_model/`)
- **501 lines** in a single file
- Plain Pydantic AI agent with 3 tools: `bash`, `read_file`, `write_file`
- Model: Claude Sonnet 4 (`anthropic:claude-sonnet-4-20250514`)
- Extended thinking enabled (10K token budget)
- Request limit: 200 API calls
- ATIF v1.5 trajectory logging

### Critic Agent V5 (`critic_model/harbor_agent_v5.py`)
- **8,511 lines** in a single file (17x larger than base)
- Everything in the base model, plus:
  - **6-critic pipeline:** Specification, Correctness, Completeness, Edge Case, Robustness, Strategy
  - **Auto-trigger:** Critics fire every 15 steps or after 3 consecutive eval failures
  - **Loop detection:** Detects repeating tool call subsequences and brute-force patterns
  - **Escalation system:** HIGH concerns persisting across 2+ rounds force approach pivots
  - **Rolling summaries:** LLM-generated summaries every 5 steps (Haiku model)
  - **Context management:** Bash output truncated to 12K chars, file reads to 16K chars
  - **Success-aware termination:** Stops when evals pass and no HIGH spec/correctness concerns

### Version Evolution

| Version | Key Changes | Lines |
|---------|-------------|-------|
| V1 | Original critic pipeline (spec, robustness, interrogator) | ~7,100 |
| V2 | Bug fixes: tiered truncation, shared file contents, retry logic | ~7,350 |
| V3 | Context management: output truncation, cumulative budget tracking | ~7,260 |
| V4 | Rolling summaries, eval extraction, run_eval tool | ~7,780 |
| V5 | Auto-critic, loop detection, strategy critic, escalation, success-stop | ~8,510 |

## Key Findings

### What Works
1. **Context management (V3):** Prevents token overflow — proved by `password-recovery` (base crashes at 229K tokens, V5 stays within budget)
2. **Critic feedback (V4/V5):** Helps on iterative tasks — proved by `merge-diff-arc-agi-task` (base produces empty output, V5 iterates to correct solution)
3. **Quality improvement even in failures:** V5 achieves 89.4% similarity on `path-tracing-reverse` vs base's 67.3%

### What Doesn't Work
1. **The `critic_type` bug:** A simple attribute name typo (`critic_type` vs `critic`) crashes 4 tasks (16%)
2. **Critic overhead:** Running 6 critics per round + rolling summaries consumes time, causing 5 timeout regressions
3. **Loop/escalation detection:** Rarely triggers correctly, adds dead weight
4. **Single-file monolith:** 8,500 lines makes bugs hard to find and maintain

### Recommendations
1. Fix the `critic_type` bug (7 lines) for immediate +8% improvement
2. Restart with a modular, multi-file architecture (~1,500-2,000 lines)
3. Keep: context truncation, rolling summaries, ATIF logging
4. Simplify: use 1-2 focused critics instead of 6
5. Remove: loop detection, brute-force detection, escalation (rarely trigger correctly)
6. Add: proper unit tests

## Benchmark

- **Dataset:** [Terminal-Bench v2.0](https://github.com/laude-institute/harbor) (25 tasks)
- **Tasks:** Software engineering challenges ranging from Coq proofs to path tracers to CoreWars bots
- **Framework:** [Harbor](https://github.com/laude-institute/harbor) evaluation framework
- **Environment:** Docker (local for V5, Daytona cloud for base)

## Trajectory Format

All trajectories use **ATIF v1.5** (Agent Trajectory Interchange Format):

```json
{
  "schema_version": "ATIF-v1.5",
  "session_id": "uuid",
  "agent": { "name": "...", "version": "...", "model_name": "..." },
  "steps": [
    {
      "step_id": 1,
      "timestamp": "ISO8601",
      "source": "user|agent",
      "message": "...",
      "tool_calls": [{ "function_name": "bash|read_file|write_file", "arguments": {} }],
      "observation": { "results": [{ "content": "..." }] }
    }
  ]
}
```

Each trial directory also contains:
- `result.json` — Trial metadata, timing, token usage, exception info
- `verifier/reward.txt` — Binary pass/fail (`1` or `0`)
- `verifier/ctrf.json` — Pytest results in CTRF format
- `agent/trajectory.log` — Human-readable execution log

> **Note:** One trajectory file (`path-tracing__8bVyMoL/agent/trajectory.json`) was 51MB and has been gzip-compressed to `trajectory.json.gz` to stay within GitHub's file size limits.

## Analysis Files

- **`v5_vs_base_comparison.xlsx`** — Excel workbook with 3 sheets:
  - Sheet 1: Task-by-task comparison with color-coded results and root cause analysis
  - Sheet 2: Summary statistics
  - Sheet 3: Failure categories breakdown
- **`v5_analysis_conclusions.pdf`** — 3-page report with executive summary, root cause analysis, and recommendations
- **`generate_analysis.py`** — Python script to regenerate the Excel and PDF (requires `openpyxl` and `fpdf2`)

## License

This repository contains evaluation artifacts and analysis. The agent code is built on top of the [Harbor](https://github.com/laude-institute/harbor) framework.
