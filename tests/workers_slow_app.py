"""An application that is slow to import, for the launcher's start-up test (tests/unit/test_serve.py).

Importing it holds the interpreter lock for SLOW_START_S seconds, in a C call that does not release it (what a long extension-module load,
or a page fault inside one on a machine that is short of memory, does). The thread that answers uvicorn's ping cannot run meanwhile."""
import ctypes
import os

seconds = int(os.environ.get("SLOW_START_S", "0"))
if seconds:
    if os.name == "nt":
        ctypes.PyDLL("kernel32").Sleep(seconds * 1000)           # PyDLL keeps the interpreter lock while the foreign function runs
    else:
        ctypes.PyDLL(None).sleep(seconds)


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
    await send({"type": "http.response.body", "body": b"{}"})
