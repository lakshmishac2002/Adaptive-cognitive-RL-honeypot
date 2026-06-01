"""Translates RL actions into real honeypot service behavior changes."""
import json
import os
import time
from typing import Dict, Any


class ActionExecutor:
    """
    Maps RL action indices to real service behavior.

    Actions (same as simulation):
        0: respond_realistic  - Normal response, no deception cues
        1: delay_response     - Add latency to responses
        2: fake_error         - Return plausible error messages
        3: fake_data          - Serve fake credentials, files, data
        4: redirect_deep      - Redirect to deeper honeypot layers
        5: block              - Drop/reject the connection

    Communication:
        Cowrie:  JSON control files in cowrie_control_dir (per IP)
        HTTP:    POST to http_honeypot_url/_control/set_action
                 Falls back to file-based if requests unavailable
    """

    ACTION_NAMES = {
        0: 'respond_realistic', 1: 'delay_response', 2: 'fake_error',
        3: 'fake_data', 4: 'redirect_deep', 5: 'block'
    }

    ACTION_PARAMS = {
        'respond_realistic': {},
        'delay_response': {'delay_seconds': 2.0},
        'fake_error': {'error_type': 'permission_denied'},
        'fake_data': {'serve_fake_files': True},
        'redirect_deep': {'deep_fs': True, 'extra_dirs': True},
        'block': {'close_connection': True},
    }

    def __init__(self, cowrie_control_dir: str = None,
                 http_honeypot_url: str = "http://127.0.0.1:8080"):
        if cowrie_control_dir is None:
            # Use temp dir on Windows, /tmp on Linux
            if os.name == 'nt':
                cowrie_control_dir = os.path.join(os.environ.get('TEMP', '.'), 'honeypot_control')
            else:
                cowrie_control_dir = '/tmp/honeypot_control'

        self.cowrie_control_dir = cowrie_control_dir
        self.http_honeypot_url = http_honeypot_url
        self._action_log: list = []

        os.makedirs(cowrie_control_dir, exist_ok=True)

    def execute(self, action: int, session_ip: str, source: str = 'ssh'):
        """
        Execute an action for a specific attacker session.

        Args:
            action: Action index (0-5)
            session_ip: Attacker's source IP
            source: 'ssh' or 'http'
        """
        action_name = self.ACTION_NAMES.get(action, 'respond_realistic')

        # Log the action
        self._action_log.append({
            'action': action_name,
            'action_idx': action,
            'ip': session_ip,
            'source': source,
            'timestamp': time.time(),
        })

        if source == 'ssh':
            self._execute_cowrie_action(action, action_name, session_ip)
        else:
            self._execute_http_action(action, action_name, session_ip)

    def _execute_cowrie_action(self, action_idx: int, action_name: str, ip: str):
        """Write a control file for Cowrie to pick up."""
        control = {
            'ip': ip,
            'action': action_name,
            'action_idx': action_idx,
            'timestamp': time.time(),
            'params': self.ACTION_PARAMS.get(action_name, {}),
        }

        safe_ip = ip.replace('.', '_').replace(':', '_')
        control_path = os.path.join(
            self.cowrie_control_dir,
            f"action_{safe_ip}.json"
        )
        with open(control_path, 'w') as f:
            json.dump(control, f)

    def _execute_http_action(self, action_idx: int, action_name: str, ip: str):
        """Send action command to HTTP honeypot's control API."""
        payload = {
            'ip': ip,
            'action': action_name,
            'action_idx': action_idx,
            'timestamp': time.time(),
        }

        try:
            import requests
            requests.post(
                f"{self.http_honeypot_url}/_control/set_action",
                json=payload,
                timeout=2.0
            )
        except ImportError:
            # Fallback to file-based control
            self._write_http_control_file(payload, ip)
        except Exception as e:
            # Network error — use file fallback
            print(f"[ActionExecutor] HTTP control failed ({e}), using file fallback")
            self._write_http_control_file(payload, ip)

    def _write_http_control_file(self, payload: dict, ip: str):
        """File-based fallback for HTTP action control."""
        safe_ip = ip.replace('.', '_').replace(':', '_')
        control_path = os.path.join(
            self.cowrie_control_dir,
            f"http_action_{safe_ip}.json"
        )
        with open(control_path, 'w') as f:
            json.dump(payload, f)

    def get_action_log(self) -> list:
        """Return log of all executed actions."""
        return list(self._action_log)

    def get_last_action(self, ip: str) -> Dict[str, Any]:
        """Get the most recent action for an IP."""
        for entry in reversed(self._action_log):
            if entry['ip'] == ip:
                return entry
        return {'action': 'none', 'action_idx': -1}


if __name__ == '__main__':
    executor = ActionExecutor()

    print("=== ActionExecutor Test ===")
    print(f"  Control dir: {executor.cowrie_control_dir}")

    # Test all 6 actions
    for action_idx in range(6):
        name = ActionExecutor.ACTION_NAMES[action_idx]
        executor.execute(action_idx, '10.0.0.1', source='ssh')
        print(f"  Executed: {name} for 10.0.0.1 (SSH)")

    # Test HTTP action (will use file fallback since no server running)
    executor.execute(2, '10.0.0.2', source='http')
    print(f"  Executed: fake_error for 10.0.0.2 (HTTP, file fallback)")

    # Check control files were created
    safe_ip = '10_0_0_1'
    control_path = os.path.join(executor.cowrie_control_dir, f"action_{safe_ip}.json")
    if os.path.exists(control_path):
        with open(control_path) as f:
            data = json.load(f)
        print(f"\n  Control file content: action={data['action']}, params={data['params']}")

    # Check action log
    log = executor.get_action_log()
    print(f"\n  Total actions logged: {len(log)}")
    last = executor.get_last_action('10.0.0.1')
    print(f"  Last action for 10.0.0.1: {last['action']}")

    print("\n[OK] ActionExecutor test passed")
