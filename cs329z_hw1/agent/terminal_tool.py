"""Run a Cardinal terminal command through the course sandbox."""

from cs329z_hw1 import sandbox
from cs329z_hw1.tokens import CHARS_PER_TOKEN
from cs329z_hw1.types import AgentConfig

_STREAM_MAX_CHARS = 500 * CHARS_PER_TOKEN
_TRUNCATION_MARKER = "\n[Output truncated]"


def truncate_output(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_TRUNCATION_MARKER):
        return text[:max_chars]
    return text[:max_chars - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER


def run_terminal(cmd: str, *, config: AgentConfig) -> str:
    result = sandbox.run_terminal(
        cmd, workspace=config.workspace, timeout=config.terminal_timeout,
    )
    status_line = f"Exit code: {result.exit_code}"
    if result.rejected:
        status_line += f" (rejected: {result.reason})"
    elif result.timed_out:
        status_line += f" (timed out: {result.reason})"

    output = (
        f"{status_line}\n"
        f"stdout:\n{truncate_output(result.stdout, _STREAM_MAX_CHARS)}\n"
        f"stderr:\n{truncate_output(result.stderr, _STREAM_MAX_CHARS)}"
    )
    if result.rejected or result.timed_out or result.exit_code != 0:
        raise RuntimeError(output)
    return output
