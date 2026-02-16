"""Harbor External Agent implementation for terminal-bench."""

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.usage import UsageLimits
from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ThinkingPart,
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


SYSTEM_PROMPT = """You are an expert software engineer and data engineer completing tasks in a terminal environment.

You have access to the following tools:
- bash: Execute bash commands in the environment
- read_file: Read the contents of a file
- write_file: Write content to a file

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
and what the state was when it failed."""


@dataclass
class AgentDeps:
    """Dependencies for the agent tools."""

    environment: Any  # BaseEnvironment
    traj_logger: Any  # TrajectoryLogger - for real-time tool logging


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
