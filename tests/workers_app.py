"""A small ASGI application for the launcher's tests (tests/unit/test_serve.py), served with
`python -m app.serve --app tests.workers_app:app --no-factory`: which worker answered, a request counter, and /metrics.

It answers in two writes (the headers, then the body), like uvicorn does for the gateway: that is what a delayed acknowledgement can hold up."""
import json
import os

from app import metrics


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    path = scope["path"]
    if path == "/metrics":
        body, content_type = metrics.render(), b"text/plain; version=0.0.4"
    else:
        if path == "/count":
            metrics.HTTP_REQUESTS.labels("/count", "200").inc()
        body = json.dumps({"pid": os.getpid(), "metrics_dir": os.environ.get("PROMETHEUS_MULTIPROC_DIR"),
                           "workers": os.environ.get("WEB_CONCURRENCY")}).encode()
        content_type = b"application/json"
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-type", content_type), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
