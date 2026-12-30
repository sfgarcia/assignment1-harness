"""Formatting and parsing the agent's text-based tool calls."""

import json
import re

from cs329z_hw1.types import ParsedResponse, ToolCall


_DSML_MARKER = r"(?:｜DSML｜|\|DSML\|)"
_DSML_CALL = re.compile(
    rf"<{_DSML_MARKER}\s*calls>\s*"
    rf'<{_DSML_MARKER}\s*invoke name="(?P<name>search_docs|read_doc|search_emails|read_email)">'
    rf"(?P<parameters>.*?)</{_DSML_MARKER}\s*invoke>\s*</{_DSML_MARKER}\s*calls>",
    re.DOTALL,
)
_DSML_PARAMETER = re.compile(
    rf'\s*<{_DSML_MARKER}\s*parameter name="([a-z_]+)" string="(true|false)">'
    rf"(.*?)</{_DSML_MARKER}\s*parameter>",
    re.DOTALL,
)


def _parse_dsml_read_call(text: str) -> ToolCall | None:
    match = _DSML_CALL.fullmatch(text)
    if match is None:
        return None

    parameters = match["parameters"]
    args = {}
    position = 0
    while parameters[position:].strip():
        parameter = _DSML_PARAMETER.match(parameters, position)
        if parameter is None:
            return None
        name, is_string, value = parameter.groups()
        if name in args:
            return None
        try:
            args[name] = value if is_string == "true" else json.loads(value)
        except (ValueError, RecursionError):
            return None
        position = parameter.end()

    if "args" in args:
        if len(args) != 1 or not isinstance(args["args"], dict):
            return None
        args = args["args"]
    return ToolCall(match["name"], args)


def render_tools(schemas: list[dict]) -> str:
    return f"""
        These are the tools you have available to use:

        {json.dumps(schemas, ensure_ascii=False)}

        To call a tool, write optional text followed by exactly one call in
        this format (use a JSON object for args, not a quoted string):
        <tool_call>{{"name": "tool_name", "args": {{"parameter": "value"}}}}</tool_call>
        Write the call literally in the visible reply using those tags. Use
        at most one call per response. Once you have enough evidence, answer
        the user's question directly in visible plain text.
    """


def parse_response(text: str) -> ParsedResponse:
    opening, closing = "<tool_call>", "</tool_call>"
    stripped = text.strip()
    if stripped.startswith(("<｜DSML｜", "<|DSML|")):
        call = _parse_dsml_read_call(stripped)
        if call is not None:
            return ParsedResponse("", call)
        return ParsedResponse(
            stripped,
            error="Use <tool_call> with a JSON object containing name and args, followed by </tool_call>.",
        )

    start = text.find(opening)
    if start == -1:
        if "<｜DSML｜" in text or "<|DSML|" in text:
            return ParsedResponse(
                text.strip(),
                error="Use <tool_call> with a JSON object containing name and args, followed by </tool_call>.",
            )
        return ParsedResponse(text.strip())

    content_start = start + len(opening)
    content = text[content_start:].lstrip()
    try:
        parsed, end = json.JSONDecoder().raw_decode(content)
    except (json.JSONDecodeError, RecursionError):
        return ParsedResponse(text.strip(), error="Invalid or incomplete tool call")

    remainder = content[end:].lstrip()
    if not remainder.startswith(closing):
        return ParsedResponse(text.strip(), error="Missing tool call closing marker")
    after = remainder[len(closing):]
    if opening in after:
        return ParsedResponse(text.strip(), error="Multiple tool calls")
    if not isinstance(parsed, dict) or not isinstance(parsed.get("name"), str) or not parsed["name"] or not isinstance(parsed.get("args"), dict):
        return ParsedResponse(text.strip(), error="Tool call requires a name and argument object")

    remaining_text = (text[:start] + after).strip()
    return ParsedResponse(remaining_text, ToolCall(parsed["name"], parsed["args"]))


def format_tool_call(text: str, call: ToolCall) -> str:
    payload = json.dumps({"name": call.name, "args": call.args}, ensure_ascii=False)
    return f"{text.strip()}\n<tool_call>{payload}</tool_call>".strip()
