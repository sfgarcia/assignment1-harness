"""Registry for validating and executing agent tools."""

from collections.abc import Callable

import jsonschema

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]):
        self.tools = tools
        self.tools_dict = {tool.name: tool for tool in tools}

    def schemas(self) -> list[dict]:
        return [
            {"name": tool.name, "description": tool.description, "parameters": tool.parameters}
            for tool in self.tools
        ]

    def validate(self, name: str, args: dict) -> ToolResult | None:
        if name not in self.tools_dict:
            return ToolResult("unknown_tool", "Unknown tool")
        validator = jsonschema.Draft202012Validator(self.tools_dict[name].parameters)
        try:
            validator.validate(args)
        except jsonschema.ValidationError as e:
            return ToolResult("invalid_args", f"Invalid tool arguments, error: {e}")
        return None

    def execute(
        self, name: str, args: dict, *,
        before_run: Callable[[ToolSpec], ToolResult | None] | None = None,
    ) -> ToolResult:
        if tool_result := self.validate(name, args):
            return tool_result
        tool = self.tools_dict[name]
        if before_run is not None and (decision := before_run(tool)) is not None:
            return decision
        try:
            result = tool.fn(**args)
        except Exception as e:
            return ToolResult("tool_error", str(e))
        return ToolResult("ok", str(result))
