import base64

import pytest

from deepeval.test_case import Audio, MLLMImage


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
