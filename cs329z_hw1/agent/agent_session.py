from copy import deepcopy
from functools import cache, partial

from cs329z_hw1 import data, documents
from cs329z_hw1.agent.compaction import ContextCompactor
from cs329z_hw1.agent.registry import ToolRegistry
from cs329z_hw1.agent.terminal_tool import run_terminal, truncate_output
from cs329z_hw1.agent.tool_protocol import parse_response, render_tools
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import CHARS_PER_TOKEN, MESSAGE_OVERHEAD, count_message_tokens, count_tokens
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


def _pending_tool(**_args) -> None:
    raise NotImplementedError("Esta herramienta se implementará más adelante.")


def _cardinal_tools(config: AgentConfig) -> list[ToolSpec]:
    @cache
    def doc_index() -> documents.DocumentIndex:
        return documents.build_doc_index(data.load_docs())

    def search_docs(query: str, k: int = 5):
        return documents.search_docs(doc_index(), query, k)

    def read_doc(doc_id: str, start_line: int = 1):
        return documents.read_doc(doc_index(), doc_id, start_line)

    implemented = {
        "search_docs": (
            "Search company documents using a few distinctive keywords from the question. "
            "Answer with the requested fact if an excerpt supplies it. Otherwise use read_doc "
            "with a returned document ID or refine the search keywords.",
            search_docs,
        ),
        "read_doc": (
            "Read consecutive lines of a company document by ID. Lines start at 1; "
            "use end_line + 1 to continue if more lines remain.",
            read_doc,
        ),
        "run_terminal": (
            "Run a command in the workspace sandbox. Returns its exit code, stdout, and stderr. "
            "Use narrow commands because long output is shortened.",
            partial(run_terminal, config=config),
        ),
    }
    tools = []
    for name in CARDINAL_TOOLS:
        description, fn = implemented.get(name, (f"Herramienta Cardinal: {name}.", _pending_tool))
        tools.append(cardinal_spec(name, description, fn))
    return tools


def _resolve_tools(tools: list[ToolSpec] | None, config: AgentConfig) -> list[ToolSpec]:
    if tools is None:
        return _cardinal_tools(config)

    session_tools = list(tools)
    registered_names = {tool.name for tool in session_tools}
    extras = {}
    if config.user is not None:
        extras["ask_user"] = "Pregunta al usuario."
    if config.memory_dir is not None:
        extras["remember"] = "Guarda un dato en la memoria."
        extras["recall"] = "Busca datos en la memoria."

    session_tools.extend(
        cardinal_spec(name, description, _pending_tool)
        for name, description in extras.items()
        if name not in registered_names
    )
    return session_tools


class AgentSession:
    def __init__(self, lm: LMCallable, tools: list[ToolSpec] | None, config: AgentConfig):
        self.tools = _resolve_tools(tools, config)
        self.tools_registry = ToolRegistry(self.tools)
        self.messages = [
            {"role": "system", "content": render_tools(self.tools_registry.schemas())}
        ]
        self.lm = lm
        self.config = config
        self._compactor = ContextCompactor()
        self.transcript: list[dict] = []

    def set_mode(self, mode: str) -> None:
        self.config.mode = mode

    def send(self, user_message: str) -> AgentResult:
        current_user = self._record_message("user", user_message)
        tokens = 0
        malformed_streak = 0

        for _ in range(self.config.max_turns):
            if tokens >= self.config.token_budget:
                return self._result("token_budget", "Agent reached the token budget.")

            aux_lm = self.config.aux_lm if self.config.aux_lm is not None else self.lm
            messages = self._compactor.prepare(
                self.messages, current_user, self.config.context_budget, aux_lm,
            )
            context_tokens = count_message_tokens(messages)
            if context_tokens > self.config.context_budget:
                return self._result("token_budget", "Agent reached the model context limit.")
            tokens += context_tokens
            try:
                response = self.lm(messages)
            except OutputTruncated as error:
                tokens += count_tokens(error.text)
                self._record_message(
                    "user", self._bound_feedback(str(error), current_user), event_type="error",
                )
                malformed = True
            else:
                tokens += count_tokens(response)
                self._record_message("assistant", response)
                parsed = parse_response(response)
                if parsed.error is not None:
                    self._record_message(
                        "user", self._bound_feedback(parsed.error, current_user), event_type="error",
                    )
                    malformed = True
                elif parsed.tool_call is not None:
                    result = self._execute_tool(parsed.tool_call, current_user)
                    malformed = result.status in {"unknown_tool", "invalid_args"}
                elif not parsed.text:
                    self._record_message(
                        "user",
                        "The reply was empty. Write a visible answer to the original question "
                        "or a complete <tool_call> if you need more information.",
                        event_type="error",
                    )
                    malformed = True
                else:
                    return self._result("done", parsed.text)

            malformed_streak = malformed_streak + 1 if malformed else 0
            if malformed_streak == 3:
                return self._result("malformed", "Agent reply was malformed three times in a row.")

        return self._result("max_turns", "Agent reached the maximum number of turns.")

    def _record_message(self, role: str, content: str, *, event_type: str | None = None) -> Message:
        message = {"role": role, "content": content}
        self.messages.append(message)
        if event_type == "error":
            self._compactor.mark_feedback(message)
        self.transcript.append({"type": event_type or role, "content": content})
        return message

    def _bound_feedback(self, content: str, current_user: Message) -> str:
        budget = self.config.context_budget
        required = [self.messages[0], current_user]
        available = budget - count_message_tokens(required) - MESSAGE_OVERHEAD
        # Leave room for conversation history even when a single result is very large.
        limit = max(0, min(available, budget // 2))
        return truncate_output(content, limit * CHARS_PER_TOKEN)

    def _execute_tool(self, call: ToolCall, current_user: Message) -> ToolResult:
        self.transcript.append({
            "type": "tool_call",
            "name": call.name,
            "args": deepcopy(call.args),
        })
        result = self.tools_registry.execute(call.name, call.args)
        result = ToolResult(result.status, self._bound_feedback(result.content, current_user))
        self.transcript.append({
            "type": "tool_result",
            "name": call.name,
            "status": result.status,
            "content": result.content,
        })
        observation = {"role": "user", "content": result.content}
        self.messages.append(observation)
        self._compactor.mark_feedback(observation)
        return result

    def _result(self, status: StopReason, text: str) -> AgentResult:
        return AgentResult(
            text=text if text.strip() else "The agent returned an empty response.",
            status=status,
            transcript=deepcopy(self.transcript),
        )
