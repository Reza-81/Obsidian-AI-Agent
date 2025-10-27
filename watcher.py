from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from pathlib import Path
import time

from indexing import build_or_load_index
from settings import load_config

CFG = load_config()

# Build once at start
INDEX = build_or_load_index(CFG)

class Handler(FileSystemEventHandler):
    def on_modified(self, event):
        if event.is_directory:
            return
        if not event.src_path.endswith(".md"):
            return
        print("Modified:", event.src_path, "→ refreshing index")
        # Simplest approach: rebuild entire index.
        # For large vaults, replace with incremental updates.
        build_or_load_index(CFG)

if __name__ == "__main__":
    obs = Observer()
    obs.schedule(Handler(), path=str(CFG.vault), recursive=True)
    obs.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        obs.stop()
    obs.join()
