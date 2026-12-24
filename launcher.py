"""Entry point for the packaged desktop build: starts the server and opens the browser."""
import threading
import webbrowser

import uvicorn

from backend.main import app

if __name__ == "__main__":
    threading.Timer(2.0, webbrowser.open, ["http://127.0.0.1:8000"]).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
