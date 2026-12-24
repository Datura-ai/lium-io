import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "external_prober_handler", Path(__file__).parents[1] / "external_prober" / "handler.py"
)
handler = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(handler)


def test_redirects_are_not_followed():
    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.send_response(302)
                self.send_header("Location", "/private")
                self.end_headers()
                self.wfile.write(b"moved")
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"private")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert handler._fetch("127.0.0.1", server.server_port, 3) == "moved"
    finally:
        server.shutdown()
