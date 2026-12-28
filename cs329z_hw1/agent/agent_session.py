from typing import Any, Callable, Optional

from cs329z_hw1.types import AgentConfig, LMCallable, ToolSpec


class AgentSession:
    def __init__(self, lm: LMCallable, tools: Optional[list[ToolSpec]], config: AgentConfig):
        self.lm = lm
        self.tools = tools
        self.config = config

    def send(self, user_message: str):
        # Aquí ocurre el ciclo del agente.
        ...