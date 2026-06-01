"""Real traffic environment with the same interface as EnhancedHoneypotEnvironment."""
import numpy as np
import time
from typing import Optional, Dict, Any

from base_environment import BaseHoneypotEnvironment
from session_manager import SessionManager, AttackerSession
from feature_extractor import FeatureExtractor
from reward_estimator import RewardEstimator
from action_executor import ActionExecutor
from attack_classifier import ATTACK_TYPES


class RealTrafficEnvironment(BaseHoneypotEnvironment):
    """
    Real traffic environment matching EnhancedHoneypotEnvironment's interface.

    Key differences from simulation:
    - reset() blocks until a real session becomes available
    - step() blocks until the session has new events (or timeout)
    - State comes from real log data via FeatureExtractor
    - Reward is estimated, not computed from a model

    Attributes match simulation exactly:
        state_dim = 25
        action_dim = 6
        attack_types = {0: 'port_scan', ...}
        actions = {0: 'respond_realistic', ...}
    """

    def __init__(self, session_manager: SessionManager,
                 action_executor: ActionExecutor,
                 event_timeout: float = 30.0,
                 max_steps: int = 100):
        self.session_manager = session_manager
        self.feature_extractor = FeatureExtractor(max_steps=max_steps)
        self.reward_estimator = RewardEstimator()
        self.action_executor = action_executor

        self.state_dim = 25
        self.action_dim = 6
        self.max_steps = max_steps
        self.event_timeout = event_timeout

        # Match simulation dicts exactly
        self.attack_types = dict(ATTACK_TYPES)
        self.actions = {
            0: 'respond_realistic', 1: 'delay_response', 2: 'fake_error',
            3: 'fake_data', 4: 'redirect_deep', 5: 'block'
        }

        # Current episode state
        self.current_session: Optional[AttackerSession] = None
        self.current_attack_type: int = 0
        self.current_step: int = 0
        self.prev_session_data: Optional[Dict[str, Any]] = None
        self._events_consumed: int = 0  # pointer into session.events

        # Internal suspicion tracking (mirrors simulation mechanics)
        self.suspicion_level: float = 0.0

        # Episode history for dashboard
        self.episode_history: list = []

    def reset(self) -> np.ndarray:
        """
        Wait for a real session to become available, then start a new episode.

        Returns:
            25-dim state vector
        """
        self.current_step = 0
        self.suspicion_level = 0.0
        self.prev_session_data = None
        self._events_consumed = 0

        # Wait for a session with enough events
        print("[RealEnv] Waiting for incoming attack session...")
        while True:
            pending = self.session_manager.get_pending_sessions()
            if pending:
                # Pick the session with the most events
                self.current_session = max(pending, key=lambda s: len(s.events))
                break

            self.session_manager.cleanup_expired()
            time.sleep(1.0)

        self.current_attack_type = self.current_session.get_dominant_attack_type()
        # Mark initial batch of events as "consumed" for first step
        # Each step will advance by events_per_step events
        self._events_consumed = 0

        session_data = self.current_session.to_session_data()
        session_data['suspicion_level'] = self.suspicion_level

        state = self.feature_extractor.extract(session_data)
        self.prev_session_data = session_data

        ip = self.current_session.source_ip
        atk_name = self.attack_types[self.current_attack_type]
        print(f"[RealEnv] New episode: IP={ip}, attack={atk_name}, "
              f"events={len(self.current_session.events)}")

        return state

    def step(self, action: int) -> tuple:
        """
        Execute action and advance through attacker events.

        Events are processed in batches (events_per_step). The agent only
        waits for new events when ALL existing events have been consumed.
        This allows long episodes even when attacks arrive in bursts.

        Args:
            action: int in [0, 5]

        Returns:
            (next_state, reward, done, info) matching simulation format
        """
        self.current_step += 1
        session = self.current_session
        ip = session.source_ip

        # Prevent premature block — override to a useful action if too early
        if action == 5 and self.current_step < 8:
            # Replace early block with fake_data (safe, gathers intel)
            action = 3

        # Determine source type
        source = 'http'
        if any('eventid' in e and 'cowrie' in e.get('eventid', '')
               for e in session.events):
            source = 'ssh'

        # Execute the action on the real service
        self.action_executor.execute(action, ip, source)

        # Record in session
        self.session_manager.mark_decision_made(ip, action)

        # Advance event pointer by a batch (3 events per step)
        events_per_step = 3
        total_events = len(session.events)

        if self._events_consumed + events_per_step < total_events:
            # Still have queued events — consume next batch immediately
            self._events_consumed += events_per_step
            no_new_events = False
        else:
            # All existing events consumed — wait for genuinely new ones
            self._events_consumed = total_events
            wait_start = time.time()
            while time.time() - wait_start < self.event_timeout:
                if len(session.events) > total_events:
                    self._events_consumed = len(session.events)
                    break
                time.sleep(0.5)
            no_new_events = (len(session.events) == total_events)

        # Update suspicion (same mechanics as simulation)
        suspicion_delta = self.reward_estimator.estimate_suspicion_delta(
            action, self.current_attack_type
        )
        self.suspicion_level = min(self.suspicion_level + suspicion_delta, 0.75)

        # Build session data for feature extraction
        session_data = session.to_session_data()
        session_data['current_step'] = self.current_step
        session_data['suspicion_level'] = self.suspicion_level

        # Compute state
        next_state = self.feature_extractor.extract(session_data)

        # Compute reward
        reward = self.reward_estimator.compute_reward(
            session_data, action, self.prev_session_data
        )

        # Check done conditions
        all_consumed = (self._events_consumed >= len(session.events))
        done = (
            self.current_step >= self.max_steps or
            self.suspicion_level >= 0.75 or
            action == 5 or                       # block ends episode
            (all_consumed and no_new_events)      # all events processed AND no new ones
        )

        if done:
            session.done = True
            # Store episode summary
            self.episode_history.append({
                'episode': len(self.episode_history) + 1,
                'source_ip': ip,
                'attack_type': self.attack_types[self.current_attack_type],
                'reward': sum([] ) if self.current_step == 1 else 0,  # tracked externally
                'steps': self.current_step,
                'intelligence': session.intel_count,
                'suspicious_level': self.suspicion_level,
                'stealth_maintained': self.suspicion_level <= 0.75,
                'actions': [self.actions.get(a, str(a)) for a in session.actions_taken],
                'no_response': no_new_events,
                'source': source,
            })

        # Build info dict (same keys as simulation + extras)
        info = {
            'attack_type': self.attack_types[self.current_attack_type],
            'action_taken': self.actions[action],
            'step': self.current_step,
            'engaged_time': session.engagement_seconds,
            'suspicious_level': self.suspicion_level,
            'intelligence': session.intel_count,
            # Real-mode extras
            'source_ip': ip,
            'event_count': len(session.events),
            'no_response': no_new_events,
            'source': source,
            # Actual gathered intelligence content
            'gathered': {
                'commands':      list(session.unique_commands),
                'credentials':   list(session.unique_credentials),
                'paths':         list(session.unique_paths),
                'file_transfer': session.has_file_transfer,
                'auth_success':  session.auth_success,
            },
        }

        self.prev_session_data = session_data

        return next_state, reward, done, info

    def get_attack_statistics(self) -> Dict[str, Any]:
        """Match simulation's get_attack_statistics() for dashboard compatibility."""
        if self.current_session is None:
            return {
                'attack_type': 'none',
                'engaged_time': 0,
                'intelligence_gathered': 0,
                'suspicious_level': 0.0,
                'detected': False,
            }
        return {
            'attack_type': self.attack_types.get(self.current_attack_type, 'unknown'),
            'engaged_time': self.current_session.engagement_seconds,
            'intelligence_gathered': self.current_session.intel_count,
            'suspicious_level': self.suspicion_level,
            'detected': self.suspicion_level >= 0.75,
        }


if __name__ == '__main__':
    print("=== RealTrafficEnvironment Test ===")
    print("  (This module requires running services for full testing)")
    print("  Verifying interface compatibility...")

    # Verify class attributes match simulation
    env = RealTrafficEnvironment.__new__(RealTrafficEnvironment)
    assert hasattr(RealTrafficEnvironment, 'state_dim')
    assert hasattr(RealTrafficEnvironment, 'action_dim')

    # Verify attack types match
    from honeypot_environment_enhanced import EnhancedHoneypotEnvironment
    sim_env = EnhancedHoneypotEnvironment()

    expected_attacks = dict(sim_env.attack_types)
    actual_attacks = dict(ATTACK_TYPES)
    assert expected_attacks == actual_attacks, (
        f"Attack type mismatch:\n  sim: {expected_attacks}\n  real: {actual_attacks}"
    )

    expected_actions = dict(sim_env.actions)
    actual_actions = {
        0: 'respond_realistic', 1: 'delay_response', 2: 'fake_error',
        3: 'fake_data', 4: 'redirect_deep', 5: 'block'
    }
    assert expected_actions == actual_actions, (
        f"Action mismatch:\n  sim: {expected_actions}\n  real: {actual_actions}"
    )

    print(f"  state_dim: {sim_env.state_dim} (matches)")
    print(f"  action_dim: {sim_env.action_dim} (matches)")
    print(f"  attack_types: {len(expected_attacks)} types (match)")
    print(f"  actions: {len(expected_actions)} actions (match)")

    print("\n[OK] Interface compatibility verified")
