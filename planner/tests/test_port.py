"""The chat page's port (the RTX 4090 PC, 2026-12-05: WSL's relay held 127.0.0.1:8080 for a Docker container,
GPUEnsemble bound 8080 too, and the chat page got the container's 404 Not Found)."""

import argparse
import socket
import unittest
from http.server import BaseHTTPRequestHandler

from gpuensemble_planner import cli, gate


class ExclusiveServerTest(unittest.TestCase):
    def test_a_port_another_program_listens_on_is_refused(self):
        other = socket.socket()
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        try:
            with self.assertRaises(OSError):
                gate.ExclusiveHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
            self.assertTrue(gate.port_taken("127.0.0.1", port))
        finally:
            other.close()

    def test_a_free_port(self):
        s = gate.ExclusiveHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        port = s.server_address[1]
        s.server_close()
        self.assertFalse(gate.port_taken("127.0.0.1", port))


class ChoosePortTest(unittest.TestCase):
    def test_next_free(self):
        busy = {8080, 8091}
        taken = lambda host, p: p in busy  # noqa: E731
        self.assertEqual(gate.free_port_from("127.0.0.1", 8080, taken=taken), 8081)
        # the conductor's members use port + 10 to + 19: 8091 is taken, so 8082 (its members 8092-8101)
        self.assertEqual(gate.free_port_from("127.0.0.1", 8080, also=range(10, 20), taken=taken), 8082)
        self.assertIsNone(gate.free_port_from("127.0.0.1", 8080, tries=1, taken=taken))

    def test_up_moves_off_a_taken_default_port_and_says_so(self):
        said = []
        args = argparse.Namespace(host="127.0.0.1", port=None)
        orig = gate.free_port_from
        try:
            gate.free_port_from = lambda host, port, also=(): 8081
            self.assertTrue(cli._choose_port(args, said.append))
        finally:
            gate.free_port_from = orig
        self.assertEqual(args.port, 8081)
        self.assertIn("port 8080 is used by another program", said[0])
        # a port the user chose is kept as it is
        args = argparse.Namespace(host="127.0.0.1", port=9000)
        self.assertTrue(cli._choose_port(args, said.append))
        self.assertEqual(args.port, 9000)


if __name__ == "__main__":
    unittest.main()
