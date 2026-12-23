import base64
import os
from urllib.parse import urlparse

import pytest

from deepeval.test_case import Audio, MLLMImage
from deepeval.test_case.llm_test_case import _path_from_file_url


@pytest.mark.parametrize(
    "media_class,filename",
    [(MLLMImage, "my pic.png"), (Audio, "call one.wav")],
)
def test_file_url_loads_the_local_file(tmp_path, media_class, filename):
    # On Windows, as_uri() gives "file:///C:/...", with a slash before the
    # drive letter that is not part of the path.
    path = tmp_path / filename
    path.write_bytes(b"some bytes")

    media = media_class(url=path.as_uri())

    assert media.local is True
    assert media.filename == filename
    assert base64.b64decode(media.dataBase64) == b"some bytes"


@pytest.mark.parametrize(
    "os_name,url,expected",
    [
        ("nt", "file:///C:/my%20pic.png", "C:/my pic.png"),
        ("nt", "file://server/share/pic.png", "//server/share/pic.png"),
        ("posix", "file:///C:/my%20pic.png", "/C:/my pic.png"),
        ("posix", "file:///home/me/my%20pic.png", "/home/me/my pic.png"),
    ],
)
def test_path_from_file_url(monkeypatch, os_name, url, expected):
    monkeypatch.setattr(os, "name", os_name)
    path = _path_from_file_url(urlparse(url))
    monkeypatch.undo()

    assert path == expected
