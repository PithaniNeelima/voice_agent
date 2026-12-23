"""Simple voice commands that the agent handles itself, without asking the LLM.

Only EXACT short phrases count (after cleaning), so "how do I exit vim?"
is sent to the LLM and does not quit the agent.
"""

from stt.metrics import normalize_text

EXIT = "exit"
CLEAR = "clear"
CANCEL = "cancel"

_COMMANDS = {
    EXIT: {"goodbye", "good bye", "bye", "bye bye", "exit", "quit", "stop listening",
           "shut down", "go to sleep"},
    CLEAR: {"forget everything", "new conversation", "clear memory", "clear your memory",
            "start over", "reset"},
    CANCEL: {"stop", "cancel", "never mind", "nevermind", "nothing"},
}
_FILLER_START = ("please ", "okay ", "ok ", "hey ")
_FILLER_END = (" please", " now", " thanks", " thank you")


def detect_command(text: str) -> str | None:
    """Return EXIT, CLEAR, CANCEL or None."""
    t = normalize_text(text)
    for filler in _FILLER_START:
        if t.startswith(filler):
            t = t[len(filler):]
    for filler in _FILLER_END:
        if t.endswith(filler):
            t = t[:-len(filler)]
    for command, phrases in _COMMANDS.items():
        if t in phrases:
            return command
    return None
