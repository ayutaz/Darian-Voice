import webbrowser
from argparse import ArgumentParser
from errno import EADDRINUSE
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def serve(data, port=58573):
    class App(BaseHTTPRequestHandler):
        def do_GET(self):
            if (
                self.path.split("?")[0] != "/"
                or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"
            ):
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

    try:
        return ThreadingHTTPServer(("127.0.0.1", port), App)
    except OSError as exc:
        if exc.errno != EADDRINUSE:
            raise
        return ThreadingHTTPServer(("127.0.0.1", 0), App)


def export(data, dest):
    launcher = ZipInfo("Voice Playground/Start.command")
    launcher.create_system = 3
    launcher.external_attr = 0o100755 << 16
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr(
            launcher, "#!/usr/bin/env python3\n" + Path(__file__).read_text(encoding="utf-8")
        )
        bundle.writestr("Voice Playground/Playground.html", data)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "html", type=Path, nargs="?", default=Path(__file__).with_name("Playground.html")
    )
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    data = args.html.read_bytes()
    if args.zip:
        export(data, args.zip)
    else:
        with serve(data) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(url, flush=True)
            webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
