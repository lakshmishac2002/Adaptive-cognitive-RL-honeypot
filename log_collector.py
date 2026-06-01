"""Real-time log file watcher and parser."""
import json
import time
import os
import threading
from typing import Optional

from session_manager import SessionManager


class LogFileWatcher:
    """Watches a single log file for new lines (tail -f equivalent)."""

    def __init__(self, filepath: str, callback, source: str = 'ssh'):
        """
        Args:
            filepath: Path to log file to watch
            callback: function(event_dict, source_str) called for each new line
            source: 'ssh' or 'http' — passed to callback
        """
        self.filepath = filepath
        self.callback = callback
        self.source = source
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._position = 0

    def start(self):
        """Start watching the log file in a background thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._watch_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop watching."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _watch_loop(self):
        """Main watch loop: seek to end, then tail for new lines."""
        # Wait for file to exist
        while not os.path.exists(self.filepath) and not self._stop_event.is_set():
            time.sleep(1.0)

        if self._stop_event.is_set():
            return

        # Seek to end of file (only process new events)
        try:
            self._position = os.path.getsize(self.filepath)
        except OSError:
            self._position = 0

        print(f"[LogWatcher] Watching {self.filepath} (source={self.source})")

        while not self._stop_event.is_set():
            try:
                current_size = os.path.getsize(self.filepath)

                if current_size < self._position:
                    # File was rotated, start from beginning
                    self._position = 0

                if current_size > self._position:
                    with open(self.filepath, 'rb') as f:
                        f.seek(self._position)
                        raw = f.read()
                        self._position = f.tell()
                    # Decode and process lines
                    text = raw.decode('utf-8', errors='replace')
                    for line in text.splitlines():
                        line = line.strip()
                        if line:
                            self._process_line(line)

                time.sleep(0.5)  # Poll every 500ms

            except OSError as e:
                print(f"[LogWatcher] Error reading {self.filepath}: {e}")
                time.sleep(2.0)

    def _process_line(self, line: str):
        """Parse a single JSON log line and invoke callback."""
        try:
            event = json.loads(line)
            if 'timestamp_epoch' not in event:
                event['timestamp_epoch'] = time.time()
            self.callback(event, self.source)
        except json.JSONDecodeError:
            pass  # Skip non-JSON lines (e.g., plain text logs)


class LogCollector:
    """Manages multiple log watchers and feeds events to SessionManager."""

    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager
        self.watchers: list = []
        self._event_count = 0

    def add_cowrie_log(self, filepath: str):
        """Add a Cowrie JSON log file to watch."""
        watcher = LogFileWatcher(filepath, self._on_event, source='ssh')
        self.watchers.append(watcher)

    def add_http_log(self, filepath: str):
        """Add an HTTP honeypot JSON log file to watch."""
        watcher = LogFileWatcher(filepath, self._on_event, source='http')
        self.watchers.append(watcher)

    def start(self):
        """Start all watchers."""
        for w in self.watchers:
            w.start()
        print(f"[LogCollector] Started {len(self.watchers)} log watcher(s)")

    def stop(self):
        """Stop all watchers."""
        for w in self.watchers:
            w.stop()
        print(f"[LogCollector] Stopped. Total events processed: {self._event_count}")

    def _on_event(self, event: dict, source: str):
        """Callback when a new event is parsed from any log."""
        self._event_count += 1
        self.session_manager.process_event(event, source=source)

    def get_event_count(self) -> int:
        return self._event_count


if __name__ == '__main__':
    import tempfile

    print("=== LogCollector Test ===")

    # Create a temp session manager
    mgr = SessionManager(timeout=30.0, min_events=1)

    # Create a temp log file
    tmpdir = tempfile.mkdtemp()
    log_path = os.path.join(tmpdir, 'test.json')

    # Create empty file
    with open(log_path, 'w') as f:
        pass

    collector = LogCollector(mgr)
    collector.add_cowrie_log(log_path)
    collector.start()

    # Wait for watcher to initialize
    time.sleep(1.5)

    # Write some events to the log file
    test_events = [
        {'eventid': 'cowrie.login.failed', 'src_ip': '10.0.0.1',
         'username': 'root', 'password': 'admin'},
        {'eventid': 'cowrie.login.failed', 'src_ip': '10.0.0.1',
         'username': 'root', 'password': '123456'},
        {'eventid': 'cowrie.command.input', 'src_ip': '10.0.0.1',
         'input': 'uname -a'},
    ]

    print(f"  Writing {len(test_events)} events to {log_path}")
    with open(log_path, 'a') as f:
        for event in test_events:
            f.write(json.dumps(event) + '\n')

    # Wait for events to be processed
    time.sleep(2.0)

    stats = mgr.get_stats()
    print(f"  Events processed: {collector.get_event_count()}")
    print(f"  Active sessions: {stats['active_sessions']}")
    print(f"  Active IPs: {stats['active_ips']}")

    collector.stop()

    # Cleanup
    os.remove(log_path)
    os.rmdir(tmpdir)

    assert collector.get_event_count() == 3, f"Expected 3 events, got {collector.get_event_count()}"
    assert stats['active_sessions'] == 1, f"Expected 1 session, got {stats['active_sessions']}"

    print("\n[OK] LogCollector test passed")
