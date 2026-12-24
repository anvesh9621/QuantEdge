from pathlib import Path

PROMPT_VERSION = "v4.0-phase4-orchestrated"
_PROMPT_PATH = Path(__file__).with_name("system_prompt_v4.txt")


def load_system_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()
