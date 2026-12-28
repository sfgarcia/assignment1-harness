from typing import Any, Callable, Optional
from dataclasses import dataclass

from cs329z_hw1.types import AgentConfig, LMCallable, ToolSpec, AgentResult
from cs329z_hw1.agent.registry import ToolRegistry
from cs329z_hw1.agent.tool_protocol import render_tools, parse_response
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.llm import OutputTruncated


class AgentSession:
    def __init__(self, lm: LMCallable, tools: Optional[list[ToolSpec]], config: AgentConfig):
        self.lm = lm
        self.tools = tools
        self.config = config
        self.tools_registry = ToolRegistry(tools)
        self.transcript = []
        self.messages = []
        self.mode = ""

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def send(self, user_message: str) -> AgentResult:
        # Aquí ocurre el ciclo del agente.
        turns = 0
        tokens = 0
        malformed = 0
        prompt = render_tools(self.tools_registry.schemas())
        status = "done"
        final_response = "Error"
        self.messages.extend([
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_message},
        ])
        self.transcript.extend([
            {"type": "system", "content": prompt},
            {"type": "user", "content": user_message},
        ])

        while True:
            if malformed >= 3:
                final_response = "Agent answer was malformed three times in a row"
                status = "malformed"
                break
            if tokens >= self.config.token_budget:
                final_response = "Agent exceeded the token budget"
                status = "token_budget"
                break
            if turns >= self.config.max_turns:
                final_response = "Agent reached the maximum number of turns"
                status = "max_turns"
                break

            turns += 1
            try:
                response = self.lm(self.messages)
            except OutputTruncated as e:
                malformed += 1
                error_message = str(e)

                self.transcript.append({
                    "type": "error",
                    "content": error_message,
                })
                self.messages.append({
                    "role": "user",
                    "content": error_message,
                })
                continue

            parsed_response = parse_response(response)
            tokens += count_message_tokens(self.messages) + count_tokens(response)

            if parsed_response.error:
                self.messages.extend([
                    {"role": "assistant", "content": parsed_response.text},
                    {"role": "user", "content": parsed_response.error},
                ])
                self.transcript.extend([
                    {"type": "assistant", "content": response},
                    {"type": "error", "content": parsed_response.error},
                ])
                malformed += 1
                continue

            if tool_call := parsed_response.tool_call:
                self.transcript.append({"type": "assistant", "content": response})
                self.transcript.append({
                    "type": "tool_call",
                    "name": tool_call.name,
                    "args": tool_call.args,
                })
                tool_result = self.tools_registry.execute(tool_call.name, tool_call.args)
                self.transcript.append({
                    "type": "tool_result",
                    "name": tool_call.name,
                    "status": tool_result.status,
                    "content": tool_result.content,
                })
                self.messages.extend([
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": tool_result.content},
                ])
                final_response = parsed_response.text
                if tool_result.status in {"unknown_tool", "invalid_args"}:
                    malformed += 1
                    continue
            else:
                self.transcript.append({"type": "assistant", "content": response})
                self.messages.append({"role": "assistant", "content": response})
                final_response = response
                break

            malformed = 0

        print(final_response)
        return AgentResult(final_response, status, self.transcript.copy())