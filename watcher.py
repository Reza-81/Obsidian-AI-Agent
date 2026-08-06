"""File watcher that refreshes the vector index when the vault changes."""

import time

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from indexing import build_or_load_index
from settings import load_config

CFG = load_config()


class Handler(FileSystemEventHandler):
    """Rebuild the index whenever a markdown file is modified."""

    def __init__(self, index):
        super().__init__()
        self.index = index

    def on_modified(self, event):
        if event.is_directory:
            return
        if not str(event.src_path).endswith(".md"):
            return
        print("Modified:", event.src_path, "→ refreshing index")
        # Simplest approach: rebuild the entire index.
        # For large vaults, replace with incremental updates.
        self.index = build_or_load_index(CFG)


def main() -> int:
    """Watch the vault and rebuild the index on markdown changes."""
    index = build_or_load_index(CFG)

    obs = Observer()
    obs.schedule(Handler(index), path=str(CFG.vault), recursive=True)
    obs.start()
    print(f"Watching {CFG.vault} for changes... (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        obs.stop()
    obs.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())