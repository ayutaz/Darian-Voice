from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pytest

from darian.local import export, serve


def test_private_playground(tmp_path):
    data = b"<title>Voice</title>"
    path = tmp_path / "mac.zip"
    export(data, path)
    with ZipFile(path) as bundle:
        app = bundle.read("Voice Playground/Playground.html")
        assert app == data
        assert bundle.getinfo("Voice Playground/Start.command").external_attr >> 16 & 0o111
    with serve(app, 0) as first, serve(app, first.server_port) as second:
        assert first.server_port != second.server_port
        url = f"http://127.0.0.1:{second.server_port}/"
        thread = Thread(target=second.serve_forever, args=(0.01,))
        thread.start()
        try:
            with urlopen(url, timeout=5) as page:
                assert page.read() == data
            for target in (url + "Start.command", Request(url, headers={"Host": "example.org"})):
                with pytest.raises(HTTPError, match="404"):
                    urlopen(target, timeout=5)
        finally:
            second.shutdown()
            thread.join()
