import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from deepeval.models.embedding_models.azure_embedding_model import (
    AzureOpenAIEmbeddingModel,
)
from deepeval.models.embedding_models.local_embedding_model import (
    LocalEmbeddingModel,
)
from deepeval.models.embedding_models.openai_embedding_model import (
    OpenAIEmbeddingModel,
)


@pytest.fixture
def embedding_server(request):
    received_inputs = []
    response_order = request.param

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            received_inputs.append(payload["input"])
            body = json.dumps(
                {
                    "object": "list",
                    "model": payload["model"],
                    "data": [
                        {
                            "object": "embedding",
                            "index": index,
                            "embedding": [float(index), float(index + 10)],
                        }
                        for index in response_order
                    ],
                    "usage": {"prompt_tokens": 3, "total_tokens": 3},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", received_inputs
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("provider", ["openai", "azure", "local"])
@pytest.mark.parametrize(
    "embedding_server", [(2, 0, 1), (0, 1, 2)], indirect=True
)
def test_batch_vectors_match_input_positions(
    embedding_server, provider, async_mode
):
    url, received_inputs = embedding_server
    kwargs = {
        "api_key": "test-only",
        "generation_kwargs": {"encoding_format": "float"},
    }
    if provider == "openai":
        model = OpenAIEmbeddingModel(base_url=url, **kwargs)
    elif provider == "azure":
        model = AzureOpenAIEmbeddingModel(
            base_url=url,
            deployment_name="embedding-deployment",
            api_version="2024-02-01",
            **kwargs,
        )
    else:
        model = LocalEmbeddingModel(
            model="test-embedding", base_url=url, **kwargs
        )

    texts = ["first document", "second document", "third document"]
    try:
        if async_mode:
            vectors = asyncio.run(model.a_embed_texts(texts))
        else:
            vectors = model.embed_texts(texts)
    finally:
        model.model.close()

    assert vectors == [[0.0, 10.0], [1.0, 11.0], [2.0, 12.0]]
    assert received_inputs == [texts]
