"""Docker-Healthcheck.  api: GET /health antwortet.  worker: Heartbeat-Datei jünger als 5 Minuten."""
import os
import sys
import time
import urllib.request

role = sys.argv[1] if len(sys.argv) > 1 else "api"
if role == "worker":
    path = os.environ.get("PREIS_HEARTBEAT_FILE", "/tmp/alive")
    try:
        sys.exit(0 if time.time() - os.path.getmtime(path) < 300 else 1)
    except OSError:
        sys.exit(1)
port = os.environ.get("PREIS_API_PORT", "8000")
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
