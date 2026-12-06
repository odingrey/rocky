"""The launcher's start / stop / restart (launcher.py): two restarts at once must not start two brains. No real
brain: the process is faked."""

import threading
import time
import unittest
from unittest import mock

import launcher


class FakeProc:
    started = []

    def __init__(self, *args, **kwargs):
        self.code = None
        self.ended = threading.Event()
        self.stdin = mock.Mock()
        self.stdout = iter(())
        FakeProc.started.append(self)
        time.sleep(0.05)   # starting takes a moment: the window two restarts used to slip through together

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        if timeout is None:            # the launcher's reader thread: until it's stopped
            self.ended.wait()
        elif self.code is None:        # stop() after "quit": it quits
            self.end(0)
        return self.code

    def end(self, code):
        self.code = code
        self.ended.set()

    def terminate(self):
        self.end(-15)

    kill = terminate


class RestartTests(unittest.TestCase):
    def setUp(self):
        FakeProc.started = []
        for target, name, value in ((launcher.subprocess, "Popen", FakeProc),
                                    (launcher.Brain, "external", lambda self: False)):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_two_restarts_at_once_leave_one_brain_running(self):
        b = launcher.Brain()
        b.start()
        threads = [threading.Thread(target=b.restart) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        running = [p for p in FakeProc.started if p.poll() is None]
        self.assertEqual(len(running), 1)
        self.assertIs(running[0], b.proc)   # the one it can stop is the one running
        self.assertEqual(len(FakeProc.started), 3)   # the first, then one per restart, one after the other

    def test_two_starts_at_once_start_one(self):
        b = launcher.Brain()
        results = []
        threads = [threading.Thread(target=lambda: results.append(b.start())) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(results), ["already running", "started"])
        self.assertEqual(len(FakeProc.started), 1)


class AllowedHostsTests(unittest.TestCase):
    def _call_get(self, host_header: str, allowed: tuple[str, ...]) -> int:
        import http.client
        from http.server import ThreadingHTTPServer

        with mock.patch.object(launcher, "LOCAL_HOSTS", allowed):
            srv = ThreadingHTTPServer(("127.0.0.1", 0), launcher.Handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.handle_request, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.putrequest("GET", "/launcher/state", skip_host=True)
                conn.putheader("Host", host_header)
                conn.endheaders()
                resp = conn.getresponse()
                resp.read()
                conn.close()
                return resp.status
            finally:
                t.join(timeout=2)
                srv.server_close()

    def test_allowed_hosts_parser(self):
        hosts = launcher._allowed_hosts("203.0.113.10, Robot.Example.COM:8766 , ")
        self.assertIn("localhost", hosts)
        self.assertIn("127.0.0.1", hosts)
        self.assertIn("::1", hosts)
        self.assertIn("203.0.113.10", hosts)
        self.assertIn("robot.example.com", hosts)

    def test_allowed_host_returns_200_and_unlisted_returns_403(self):
        allowed = launcher._allowed_hosts("203.0.113.10,robot.example.com")
        self.assertEqual(self._call_get("203.0.113.10:8766", allowed), 200)
        self.assertEqual(self._call_get("robot.example.com:8766", allowed), 200)
        self.assertEqual(self._call_get("evil.example.com:8766", allowed), 403)


if __name__ == "__main__":
    unittest.main()
