"""Pydantic AI agent with MCP tools for terminal-bench."""

import asyncio
import os
import sys

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPServerStdio


SYSTEM_PROMPT = """You are an expert software engineer and data engineer. You have access to powerful tools through MCP (Model Context Protocol) that allow you to:
- Execute bash commands
- Read and write files
- Edit files
- Search and navigate the filesystem

When given a task:
1. First understand the problem by reading relevant files
2. Plan your approach
3. Execute the solution step by step
4. Verify your work

Be thorough and careful. Always check your work after making changes."""


async def run_agent(instruction: str) -> str:
    """Run the Pydantic AI agent with MCP tools."""

    # Create MCP server using claude mcp serve
    mcp_server = MCPServerStdio(
        "claude",
        args=["mcp", "serve"],
        timeout=30,
    )

    # Create agent with Anthropic model
    agent = Agent(
        "anthropic:claude-sonnet-4-20250514",
        system_prompt=SYSTEM_PROMPT,
        toolsets=[mcp_server],
    )

    async with mcp_server:
        result = await agent.run(instruction)
        return result.output


def main():
    """Main entry point for the agent."""
    if len(sys.argv) < 2:
        print("Usage: pydantic-ai-agent <instruction>")
        print("  or provide instruction via stdin")
        sys.exit(1)

    instruction = " ".join(sys.argv[1:])

    result = asyncio.run(run_agent(instruction))
    print(result)


if __name__ == "__main__":
    main()
