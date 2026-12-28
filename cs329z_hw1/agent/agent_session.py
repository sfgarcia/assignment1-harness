from typing import Any, Callable, Optional
from dataclasses import dataclass

from cs329z_hw1.types import AgentConfig, LMCallable, ToolSpec
from cs329z_hw1.agent.registry import ToolRegistry
from cs329z_hw1.agent.tool_protocol import render_tools, parse_response
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.llm import OutputTruncated


@dataclass
class AgentResult:
    text: str
    status: str
    transcript: list[dict]

class AgentSession:
    def __init__(self, lm: LMCallable, tools: Optional[list[ToolSpec]], config: AgentConfig):
        self.lm = lm
        self.tools = tools
        self.config = config
        self.tools_registry = ToolRegistry(tools)

    def send(self, user_message: str) -> AgentResult:
        # Aquí ocurre el ciclo del agente.
        turns = 0
        tokens = 0
        malformed = 0
        prompt = render_tools(self.tools_registry.schemas())
        status = "done"
        transcript = []
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_message},
        ]

        while True:
            transcript.extend(messages)
            try:
                response = self.lm(messages)
            except OutputTruncated:
                malformed += 1
                continue

            parsed_response = parse_response(response)
            tokens += count_message_tokens(messages) + count_tokens(response)
            turns += 1

            if tokens >= self.config.token_budget:
                status = "token_budget"
                break
            if turns >= self.config.max_turns:
                status = "max_turns"
                break

            if parsed_response.error:
                messages.append([
                    {"role": "asssistant", "content": parsed_response.text},
                    {"role": "user", "content": parsed_response.error},
                ])
                malformed += 1
                continue

            if tool_call := parsed_response.tool_call:
                tool_result = self.tools_registry.execute(tool_call.name, tool_call.args)
                messages.append([
                    {"role": "asssistant", "content": parsed_response.text},
                    {"role": "user", "content": tool_result.content},
                ])
                if tool_result.status in {"unknown_tool", "invalid_args"}:
                    malformed += 1
                    continue

            malformed = 0

        return AgentResult(parsed_response.text, status, transcript)