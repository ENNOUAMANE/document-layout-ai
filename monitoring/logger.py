import os
import threading
from datetime import datetime
from pathlib import Path

from monitoring.schema import RequestLog

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "logs" / "predictions"
LOG_DIR = Path(os.getenv("LOG_DIR", DEFAULT_DIR))

_lock = threading.Lock()


def write_log(record: RequestLog) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file = LOG_DIR / f"{datetime.now():%Y-%m-%d}.jsonl"
        line = record.model_dump_json()
        with _lock:
            with open(file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:
        print(f"[monitoring] failed to write log: {e}")