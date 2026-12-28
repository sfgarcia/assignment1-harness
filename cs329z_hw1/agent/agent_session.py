from copy import deepcopy

from cs329z_hw1.agent.registry import ToolRegistry
from cs329z_hw1.agent.tool_protocol import parse_response, render_tools
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import (
    AgentConfig,
    AgentResult,
    LMCallable,
    Message,
    StopReason,
    ToolCall,
    ToolResult,
    ToolSpec,
)

def _pending_tool(**_args):
    raise NotImplementedError("Esta herramienta se implementará más adelante.")


def _default_tools() -> list[ToolSpec]:
    return [
        cardinal_spec(name, f"Herramienta Cardinal: {name}.", _pending_tool)
        for name in CARDINAL_TOOLS
    ]


class AgentSession:
    def __init__(self, lm: LMCallable, tools: list[ToolSpec] | None, config: AgentConfig):
        session_tools = _default_tools() if tools is None else tools
        if config.user:
            session_tools.append(cardinal_spec("ask_user", "Pregunta al usuario.", _pending_tool))
        if config.memory_dir:
            session_tools.append(cardinal_spec("remember", "Guarda un dato en la memoria.", _pending_tool))
            session_tools.append(cardinal_spec("recall", "Busca datos en la memoria.", _pending_tool))
        self.tools_registry = ToolRegistry(session_tools)
        self.messages = [
            {"role": "system", "content": render_tools(self.tools_registry.schemas())}
        ]
        self.lm = lm
        self.tools = tools
        self.config = config
        self.transcript: list[dict] = []

    def set_mode(self, mode: str) -> None:
        self.config.mode = mode

    def send(self, user_message: str) -> AgentResult:
        self._record_message("user", user_message)
        tokens = 0
        malformed_streak = 0

        for _ in range(self.config.max_turns):
            if tokens >= self.config.token_budget:
                return self._result("token_budget", "Agent reached the token budget.")

            tokens += count_message_tokens(self.messages)
            try:
                response = self.lm(self.messages)
            except OutputTruncated as error:
                tokens += count_tokens(error.text)
                self._record_message("user", str(error), event_type="error")
                malformed = True
            else:
                tokens += count_tokens(response)
                self._record_message("assistant", response)
                parsed = parse_response(response)
                if parsed.error is not None:
                    self._record_message("user", parsed.error, event_type="error")
                    malformed = True
                elif parsed.tool_call is not None:
                    result = self._execute_tool(parsed.tool_call)
                    malformed = result.status in {"unknown_tool", "invalid_args"}
                else:
                    return self._result("done", parsed.text)

            malformed_streak = malformed_streak + 1 if malformed else 0
            if malformed_streak == 3:
                return self._result("malformed", "Agent reply was malformed three times in a row.")

        return self._result("max_turns", "Agent reached the maximum number of turns.")

    def _record_message(self, role: str, content: str, *, event_type: str | None = None) -> None:
        self.messages.append({"role": role, "content": content})
        self.transcript.append({"type": event_type or role, "content": content})

    def _execute_tool(self, call: ToolCall) -> ToolResult:
        self.transcript.append({
            "type": "tool_call",
            "name": call.name,
            "args": deepcopy(call.args),
        })
        result = self.tools_registry.execute(call.name, call.args)
        self.transcript.append({
            "type": "tool_result",
            "name": call.name,
            "status": result.status,
            "content": result.content,
        })
        self.messages.append({"role": "user", "content": result.content})
        return result

    def _result(self, status: StopReason, text: str) -> AgentResult:
        return AgentResult(
            text=text if text.strip() else "The agent returned an empty response.",
            status=status,
            transcript=deepcopy(self.transcript),
        )
