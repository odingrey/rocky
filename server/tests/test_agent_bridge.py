"""Tests for brain/agent_bridge.py (optional external OpenAI-compatible agent tool)."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import openai

from brain import agent_bridge, config


def _fake_response(content: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class AgentBridgeTests(unittest.TestCase):
    def setUp(self):
        defaults = {
            "AGENT_BASE_URL": "http://assistant.example.com:8642/v1",
            "AGENT_MODEL": "hermes-agent",
            "AGENT_TOOL_NAME": "ask_helper",
            "AGENT_DISPLAY_NAME": "",
            "AGENT_TIMEOUT": 15.0,
            "AGENT_READ_ONLY_SECURITY": True,
            "AGENT_MAX_CHARS": 800,
        }
        for name, value in defaults.items():
            p = mock.patch.object(config, name, value)
            p.start()
            self.addCleanup(p.stop)
        agent_bridge._client = None
        agent_bridge._client_key = None

    def test_disabled_when_base_url_empty(self):
        with mock.patch.object(config, "AGENT_BASE_URL", ""):
            self.assertFalse(agent_bridge.available())
            self.assertIn("not configured", agent_bridge.ask("Is the front door locked?"))

    def test_tool_name_validation_and_display_name(self):
        self.assertEqual(agent_bridge.tool_name(), "ask_helper")
        self.assertEqual(agent_bridge.display_name(), "Helper")
        schema = agent_bridge.tool_schema()
        self.assertEqual(schema["function"]["name"], "ask_helper")
        self.assertIn("Helper", schema["function"]["description"])

        with mock.patch.object(config, "AGENT_TOOL_NAME", "bad name!"):
            self.assertEqual(agent_bridge.tool_name(), "ask_assistant")
            self.assertEqual(agent_bridge.display_name(), "the home assistant agent")

    def test_allows_read_only_security_status_queries(self):
        safe_queries = [
            "Is the front door unlocked?",
            "Check if the back door is locked.",
            "Is the garage door open right now?",
            "Check whether the security alarm is armed or disarmed.",
            "Lock the front door.",
            "Turn on the office lamp.",
        ]
        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = _fake_response("Front door is locked.")
        with mock.patch.object(agent_bridge, "_get_client", return_value=fake_client):
            for q in safe_queries:
                out = agent_bridge.ask(q)
                self.assertEqual(out, "Front door is locked.", msg=f"unexpectedly blocked: {q}")
        self.assertEqual(fake_client.chat.completions.create.call_count, len(safe_queries))

    def test_blocks_unsafe_security_mutations_before_network(self):
        blocked_queries = [
            "Unlock the front door",
            "Please unlatch the back door",
            "Disarm the security alarm",
            "Turn off the alarm",
            "Open the garage door",
            "Open the front door",
            "Raise the garage",
            "Open the gate",
        ]
        fake_client = mock.Mock()
        with mock.patch.object(agent_bridge, "_get_client", return_value=fake_client):
            for q in blocked_queries:
                out = agent_bridge.ask(q)
                self.assertTrue(out.startswith("Refused:"), msg=f"should have blocked: {q}")
        fake_client.chat.completions.create.assert_not_called()

    def test_read_only_security_can_be_disabled(self):
        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = _fake_response("Done.")
        with mock.patch.object(config, "AGENT_READ_ONLY_SECURITY", False), \
             mock.patch.object(agent_bridge, "_get_client", return_value=fake_client):
            self.assertEqual(agent_bridge.ask("Unlock the front door"), "Done.")

    def test_truncates_and_normalizes_whitespace(self):
        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = _fake_response("word   \n  " * 40)
        with mock.patch.object(config, "AGENT_MAX_CHARS", 100), \
             mock.patch.object(agent_bridge, "_get_client", return_value=fake_client):
            out = agent_bridge.ask("Status report")
        self.assertLessEqual(len(out), 100)
        self.assertTrue(out.endswith("..."))
        self.assertNotIn("\n", out)

    def test_handles_api_errors_cleanly(self):
        req = mock.Mock()
        resp_401 = mock.Mock(status_code=401)
        resp_502 = mock.Mock(status_code=502)
        cases = [
            (openai.APITimeoutError(request=req), "too long"),
            (openai.APIConnectionError(request=req), "Could not reach"),
            (openai.AuthenticationError("bad key", response=resp_401, body=None), "AGENT_API_KEY"),
            (openai.InternalServerError("down", response=resp_502, body=None), "502"),
        ]
        for err, needle in cases:
            fake_client = mock.Mock()
            fake_client.chat.completions.create.side_effect = err
            with mock.patch.object(agent_bridge, "_get_client", return_value=fake_client):
                out = agent_bridge.ask("Check temperature")
            self.assertIn(needle, out)

    def test_action_adapter_returns_tuple(self):
        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = _fake_response("72 degrees inside.")
        with mock.patch.object(agent_bridge, "_get_client", return_value=fake_client):
            text, img = agent_bridge.action({"request": "What is the thermostat set to?"})
        self.assertEqual(text, "72 degrees inside.")
        self.assertIsNone(img)

    def test_system_prompt_includes_security_guard_when_enabled(self):
        fake_client = mock.Mock()
        fake_client.chat.completions.create.return_value = _fake_response("All locked.")
        with mock.patch.dict(os.environ, {"AGENT_API_KEY": "test-placeholder"}), \
             mock.patch.object(agent_bridge, "_get_client", return_value=fake_client):
            agent_bridge.ask("Are all doors locked?")
        msgs = fake_client.chat.completions.create.call_args.kwargs["messages"]
        self.assertIn("READ-ONLY", msgs[0]["content"])
        self.assertEqual(msgs[1]["content"], "Are all doors locked?")


if __name__ == "__main__":
    unittest.main()
