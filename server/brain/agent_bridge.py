"""External agent bridge: delegate home-automation or assistant requests to an
OpenAI-compatible agent endpoint (e.g. a self-hosted personal assistant gateway).

Configured entirely via server/.env (see .env.example). When AGENT_BASE_URL is
empty, the tool is disabled and never advertised to Rocky's language model.

Security: voice wake words have no speaker verification. With
AGENT_READ_ONLY_SECURITY enabled (the default), both a deterministic request
guard and the forwarded system instruction restrict door locks, garage doors,
gates, and security alarms to read-only status checks.
"""

from __future__ import annotations

import os
import re

import openai

from . import config

_VALID_TOOL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_UNSAFE_SECURITY_ACTION = re.compile(
    r"\b(?:"
    r"unlock|unlatch|disarm|"
    r"(?:disable|deactivate|turn\s+off|shut\s+off)\s+(?:the\s+|my\s+)?(?:security\s+)?alarm|"
    r"(?:open|raise)\s+(?:the\s+|my\s+)?(?:(?:front|back|side|entry|main|patio|garage)\s+)*(?:door|garage|gate)"
    r")\b",
    re.IGNORECASE,
)

_SYSTEM_BASE = (
    "You are answering a delegated query from a small desk robot speaking aloud to its human. "
    "Reply in 1 to 3 short, plain-text sentences with concrete facts. "
    "No markdown, no bullet lists, no code blocks, and no emoji."
)
_SYSTEM_SECURITY = (
    " This request came from an unauthenticated voice interface: treat all door locks, garage doors, "
    "gates, and security alarms as strictly READ-ONLY. Report their status only, and refuse any "
    "request to unlock, open, disarm, or bypass security."
)

_client_key: tuple[str, str, float] | None = None
_client: openai.OpenAI | None = None


def tool_name() -> str:
    """Validated OpenAI function name for the bridge tool."""
    raw = (config.AGENT_TOOL_NAME or "").strip()
    if _VALID_TOOL_NAME.fullmatch(raw):
        return raw
    if raw:
        print(f"agent bridge: invalid AGENT_TOOL_NAME {raw!r}; using 'ask_assistant'")
    return "ask_assistant"


def display_name() -> str:
    """Human-readable label for the external agent inside the tool description."""
    explicit = (config.AGENT_DISPLAY_NAME or "").strip()
    if explicit:
        return explicit
    name = tool_name()
    if name.startswith("ask_") and len(name) > 4:
        suffix = name[4:].replace("_", " ").strip()
        if suffix and suffix.lower() != "assistant":
            return suffix.title()
    return "the home assistant agent"


def available() -> bool:
    """True when AGENT_BASE_URL is configured."""
    return bool((config.AGENT_BASE_URL or "").strip())


def tool_schema() -> dict:
    """OpenAI chat-completions function tool definition."""
    label = display_name()
    security_note = (
        " Voice requests have no speaker verification: for door locks, garage doors, gates, and "
        "security alarms, ONLY check status — never ask to unlock doors, open garages, or disarm alarms."
        if config.AGENT_READ_ONLY_SECURITY else ""
    )
    return {
        "type": "function",
        "function": {
            "name": tool_name(),
            "description": (
                f"Ask {label} (your external home-automation and assistant agent) to check smart-home state "
                "(doors, locks, lights, sensors, thermostat, garage) or use integrations and tools you do not "
                "have yourself. Never use it for normal chat, trivia, moving your head, or describing your own "
                "camera picture. Say one very short line first (like \"Checking now.\") because the reply can "
                f"take a few seconds, then summarize the answer in your own voice.{security_note}"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "request": {
                        "type": "string",
                        "description": (
                            f"Short, plain-English question or request for {label}, e.g. "
                            "\"Is the front door locked?\" or \"Turn on the office lamp.\""
                        ),
                    },
                },
                "required": ["request"],
            },
        },
    }


def _is_blocked_security_action(text: str) -> bool:
    return bool(config.AGENT_READ_ONLY_SECURITY and _UNSAFE_SECURITY_ACTION.search(text))


def _get_client() -> openai.OpenAI:
    global _client, _client_key
    base_url = config.AGENT_BASE_URL.strip()
    api_key = os.environ.get("AGENT_API_KEY", "").strip() or "missing"
    timeout = max(1.0, float(config.AGENT_TIMEOUT))
    key = (base_url, api_key, timeout)
    if _client is None or _client_key != key:
        _client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
        _client_key = key
    return _client


def _clean_reply(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    limit = max(80, int(config.AGENT_MAX_CHARS))
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3].rstrip() + "..."
    return cleaned


def ask(request: str) -> str:
    """Send a plain-English request to the external agent and return a short plain-text result."""
    if not available():
        return "Agent bridge is not configured."
    query = re.sub(r"\s+", " ", str(request or "")).strip()
    if not query:
        return "No request was given."
    if len(query) > 500:
        query = query[:500].rstrip()
    if _is_blocked_security_action(query):
        return (
            "Refused: unauthenticated voice commands cannot unlock doors, open garage doors or gates, "
            "or disarm security alarms. Status checks only."
        )
    sys_msg = _SYSTEM_BASE + (_SYSTEM_SECURITY if config.AGENT_READ_ONLY_SECURITY else "")
    try:
        resp = _get_client().chat.completions.create(
            model=config.AGENT_MODEL,
            max_tokens=400,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": query},
            ],
        )
    except openai.APITimeoutError:
        return f"{display_name()} took too long to answer."
    except openai.APIConnectionError:
        return f"Could not reach {display_name()}."
    except openai.AuthenticationError:
        return f"{display_name()} rejected the API key (check AGENT_API_KEY)."
    except openai.APIStatusError as e:
        return f"{display_name()} returned HTTP error {e.status_code}."
    except Exception as e:
        return f"{display_name()} failed: {type(e).__name__}."
    choices = getattr(resp, "choices", None) or []
    content = getattr(choices[0].message, "content", "") if choices else ""
    reply = _clean_reply(content)
    return reply or f"{display_name()} returned an empty reply."


def action(args: dict) -> tuple[str, None]:
    """ABILITIES adapter matching RobotBrain's (text, optional_jpeg) contract."""
    return (ask(args.get("request", "")), None)
