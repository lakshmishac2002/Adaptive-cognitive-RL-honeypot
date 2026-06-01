"""Extracts 25-dim state vector from real session data."""
import numpy as np
from datetime import datetime
from typing import Dict, Any


class RunningNormalizer:
    """Online min/max normalization to keep values in [0, 1]."""

    def __init__(self, dim: int, warmup: int = 10):
        self.dim = dim
        self.warmup = warmup
        self.mins = np.full(dim, float('inf'))
        self.maxs = np.full(dim, float('-inf'))
        self.count = 0

    def update_and_normalize(self, raw: np.ndarray) -> np.ndarray:
        
        self.count += 1
        self.mins = np.minimum(self.mins, raw)
        self.maxs = np.maximum(self.maxs, raw)

        if self.count < self.warmup:
            return np.clip(raw, 0.0, 1.0)

        ranges = self.maxs - self.mins
        ranges[ranges < 1e-8] = 1.0
        normalized = (raw - self.mins) / ranges
        return np.clip(normalized, 0.0, 1.0)


class FeatureExtractor:
    """
    Converts real session data into a 25-dim state vector.

    Index mapping matches EnhancedHoneypotEnvironment._get_state():
        [0]     attack_type / 8.0
        [1]     event frequency (events/sec normalized)
        [2]     payload size (avg bytes normalized)
        [3]     timing regularity (inter-arrival std)
        [4]     stealth score (from attack signature)
        [5]     detection difficulty (from attack signature)
        [6]     current_step / max_steps
        [7]     engagement_time / 100
        [8]     suspicion_level
        [9]     intelligence_gathered / 50
        [10-14] attack pattern features (from real data)
        [15-19] environmental features (time, bursts, etc.)
        [20-24] additional features (entropy, indicators)
    """

    # Same values as EnhancedHoneypotEnvironment._initialize_attack_signatures()
    ATTACK_STEALTH = {
        0: 0.7, 1: 0.3, 2: 0.6, 3: 0.7, 4: 0.1,
        5: 0.8, 6: 0.6, 7: 0.7, 8: 0.9
    }
    ATTACK_DETECTION_DIFFICULTY = {
        0: 0.3, 1: 0.2, 2: 0.4, 3: 0.5, 4: 0.1,
        5: 0.6, 6: 0.4, 7: 0.5, 8: 0.9
    }

    def __init__(self, max_steps: int = 100):
        self.max_steps = max_steps
        self.normalizer = RunningNormalizer(dim=5)

    def extract(self, session_data: Dict[str, Any]) -> np.ndarray:
        """
        Build 25-dim state from session data.

        Args:
            session_data: dict with keys from AttackerSession.to_session_data()

        Returns:
            np.ndarray of shape (25,) with values in [0, 1]
        """
        state = np.zeros(25)

        atk_idx = session_data.get('attack_type_idx', 0)

        # [0] Attack type normalized
        state[0] = atk_idx / 8.0

        # [1] Frequency
        eps = session_data.get('events_per_second', 0.0)
        state[1] = min(eps / 20.0, 1.0)

        # [2] Payload size
        avg_bytes = session_data.get('avg_payload_bytes', 0.0)
        state[2] = min(avg_bytes / 5000.0, 1.0)

        # [3] Timing regularity (low std = regular = high value)
        timing_std = session_data.get('timing_std', 1.0)
        state[3] = 1.0 - min(timing_std / 10.0, 1.0)

        # [4] Stealth from lookup
        state[4] = self.ATTACK_STEALTH.get(atk_idx, 0.5)

        # [5] Detection difficulty from lookup
        state[5] = self.ATTACK_DETECTION_DIFFICULTY.get(atk_idx, 0.5)

        # [6] Step progress
        step = session_data.get('current_step', 0)
        state[6] = min(step / self.max_steps, 1.0)

        # [7] Engagement (session duration)
        engagement = session_data.get('engagement_seconds', 0.0)
        state[7] = min(engagement / 100.0, 1.0)

        # [8] Suspicion level
        state[8] = session_data.get('suspicion_level', 0.0)

        # [9] Intelligence gathered
        intel = session_data.get('intel_count', 0)
        state[9] = min(intel / 50.0, 1.0)

        # [10-14] Attack pattern features from real data
        raw_patterns = np.array([
            min(session_data.get('unique_commands', 0) / 20.0, 1.0),
            min(session_data.get('unique_credentials', 0) / 10.0, 1.0),
            min(session_data.get('unique_paths', 0) / 30.0, 1.0),
            1.0 if session_data.get('has_file_transfer', False) else 0.0,
            1.0 if session_data.get('auth_success', False) else 0.0,
        ])
        state[10:15] = self.normalizer.update_and_normalize(raw_patterns)

        # [15-19] Environmental features
        now = datetime.now()
        state[15] = now.hour / 24.0
        state[16] = session_data.get('event_burst_ratio', 0.5)
        state[17] = min(session_data.get('event_count', 0) / 50.0, 1.0)
        state[18] = min(session_data.get('time_since_last_event', 0) / 60.0, 1.0)
        state[19] = session_data.get('source_port_entropy', 0.5)

        # [20-24] Additional features
        state[20] = min(session_data.get('payload_entropy', 0.0) / 8.0, 1.0)
        state[21] = 1.0 if atk_idx in (5, 8) else 0.5  # high-value target flag
        state[22] = min(step / 50.0, 1.0) if step > 0 else 0.0  # early/late
        state[23] = min(engagement / 200.0, 1.0)  # extended engagement
        state[24] = max(0, 1.0 - session_data.get('suspicion_level', 0) * 2)  # deception headroom

        return state


if __name__ == '__main__':
    extractor = FeatureExtractor()

    sample_session = {
        'attack_type_idx': 2,  # sql_injection
        'event_count': 15,
        'events_per_second': 2.5,
        'avg_payload_bytes': 350.0,
        'timing_std': 0.8,
        'current_step': 5,
        'engagement_seconds': 30.0,
        'suspicion_level': 0.15,
        'intel_count': 8,
        'unique_commands': 3,
        'unique_credentials': 0,
        'unique_paths': 12,
        'has_file_transfer': False,
        'auth_success': False,
        'event_burst_ratio': 0.6,
        'time_since_last_event': 2.0,
        'source_port_entropy': 0.4,
        'payload_entropy': 3.5,
    }

    state = extractor.extract(sample_session)
    print(f"State shape: {state.shape}")
    print(f"State range: [{state.min():.3f}, {state.max():.3f}]")
    print(f"State vector:")
    labels = [
        'attack_type', 'frequency', 'payload_size', 'timing', 'stealth',
        'detection_diff', 'step_progress', 'engagement', 'suspicion', 'intelligence',
        'unique_cmds', 'unique_creds', 'unique_paths', 'file_transfer', 'auth_success',
        'time_of_day', 'burst_ratio', 'event_density', 'recency', 'port_entropy',
        'payload_entropy', 'high_value', 'early_late', 'extended_eng', 'deception_room'
    ]
    for i, (label, val) in enumerate(zip(labels, state)):
        print(f"  [{i:2d}] {label:18s} = {val:.4f}")

    assert state.shape == (25,), f"Expected (25,), got {state.shape}"
    assert state.min() >= 0.0, f"Min value {state.min()} < 0"
    assert state.max() <= 1.0, f"Max value {state.max()} > 1"
    print("\n[OK] Feature extraction test passed")
