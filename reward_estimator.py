"""Reward estimation from real traffic behavioral signals."""
from typing import Dict, Any, Optional


class RewardEstimator:
    """
    Estimates reward from real session data.

    Mirrors EnhancedHoneypotEnvironment._calculate_reward() so that the
    agent's learned value function transfers from simulation.
    """

    # Same optimal action mappings as simulation env (lines 230-240)
    OPTIMAL_ACTIONS = {
        'port_scan': [0, 1],          # respond_realistic, delay_response
        'ssh_bruteforce': [3, 1],     # fake_data, delay_response
        'sql_injection': [2, 3],      # fake_error, fake_data
        'xss': [0, 2],               # respond_realistic, fake_error
        'ddos': [5, 1],              # block, delay_response
        'malware': [3, 4],           # fake_data, redirect_deep
        'directory_traversal': [2, 4],  # fake_error, redirect_deep
        'command_injection': [3, 2],    # fake_data, fake_error
        'zero_day': [0, 4],          # respond_realistic, redirect_deep
    }

    ATTACK_IDX_TO_NAME = {
        0: 'port_scan', 1: 'ssh_bruteforce', 2: 'sql_injection',
        3: 'xss', 4: 'ddos', 5: 'malware',
        6: 'directory_traversal', 7: 'command_injection', 8: 'zero_day'
    }

    ACTION_NAMES = {
        0: 'respond_realistic', 1: 'delay_response', 2: 'fake_error',
        3: 'fake_data', 4: 'redirect_deep', 5: 'block'
    }

    # Same suspicion values as simulation env (lines 324-331)
    SUSPICION_MAP = {
        0: 0.0024,   # respond_realistic
        1: 0.0048,   # delay_response
        2: 0.0072,   # fake_error
        3: 0.0048,   # fake_data
        4: 0.009,    # redirect_deep
        5: 0.10,     # block
    }

    def compute_reward(self, session_data: Dict[str, Any], action: int,
                       prev_session_data: Optional[Dict[str, Any]] = None) -> float:
        """
        Compute reward for a real traffic step.

        Mirrors EnhancedHoneypotEnvironment._calculate_reward().

        Args:
            session_data: Current session state dict
            action: Action index (0-5)
            prev_session_data: Previous step's session data

        Returns:
            Estimated reward (float)
        """
        reward = 0.0

        attack_idx = session_data.get('attack_type_idx', 0)
        attack_name = self.ATTACK_IDX_TO_NAME.get(attack_idx, 'port_scan')
        step = session_data.get('current_step', 0)
        intel = session_data.get('intel_count', 0)
        suspicion = session_data.get('suspicion_level', 0.0)

        # 1. Optimal action bonus (same as simulation)
        optimal = self.OPTIMAL_ACTIONS.get(attack_name, [0])
        if action in optimal:
            reward += 20
        else:
            reward += 8

        # 2. Intelligence delta bonus
        if prev_session_data:
            intel_delta = intel - prev_session_data.get('intel_count', 0)
            reward += intel_delta * 3.0
        else:
            reward += intel * 0.8

        # 3. Engagement bonus (attacker still interacting)
        continued_engagement = False
        if prev_session_data:
            time_delta = (session_data.get('engagement_seconds', 0) -
                          prev_session_data.get('engagement_seconds', 0))
            if time_delta > 0:
                continued_engagement = True
                reward += min(time_delta * 2.0, 20.0)

        # 4. Milestone bonuses (same as simulation)
        if step == 10:
            reward += 50
        elif step == 20:
            reward += 100
        elif step == 30:
            reward += 150
        elif step == 40:
            reward += 200

        # 5. Continuous engagement bonus
        reward += 3

        # 6. Stealth maintenance bonus (same as simulation)
        if suspicion < 0.5:
            reward += 15
        elif suspicion < 0.65:
            reward += 8

        # 7. High suspicion penalty (same as simulation)
        if suspicion > 0.65:
            reward -= 20

        # 8. Block penalty (same as simulation)
        if action == 5:  # block
            if step < 10:
                reward -= 500
            elif step < 20:
                reward -= 300
            elif step < 30:
                reward -= 150
            elif step >= 40:
                reward += 50

        # 9. Real-traffic bonus: attacker continued after our action
        if continued_engagement and action != 5:
            reward += 10

        # 10. Intelligence quality bonuses
        if session_data.get('has_file_transfer', False):
            reward += 20  # captured malware sample
        if session_data.get('auth_success', False) and step < 5:
            reward += 15  # captured working credentials early

        return reward

    def estimate_suspicion_delta(self, action: int, attack_type_idx: int) -> float:
        """
        Estimate how much an action increases suspicion.
        Uses the exact same values as EnhancedHoneypotEnvironment._update_attacker_state.

        Returns:
            Suspicion increment (float)
        """
        base = self.SUSPICION_MAP.get(action, 0.006)

        # Extra suspicion for certain attack types (same as simulation)
        attack_name = self.ATTACK_IDX_TO_NAME.get(attack_type_idx, '')
        if attack_name in ('zero_day', 'malware'):
            base += 0.0018

        return base


if __name__ == '__main__':
    estimator = RewardEstimator()

    # Test reward computation
    session_data = {
        'attack_type_idx': 2,  # sql_injection
        'current_step': 10,
        'intel_count': 8,
        'engagement_seconds': 30.0,
        'suspicion_level': 0.15,
        'has_file_transfer': False,
        'auth_success': False,
    }

    prev_data = {
        'intel_count': 5,
        'engagement_seconds': 25.0,
    }

    # Optimal action for SQL injection: fake_error (2)
    reward_optimal = estimator.compute_reward(session_data, action=2, prev_session_data=prev_data)
    # Non-optimal action: block (5) at step 10
    reward_block = estimator.compute_reward(session_data, action=5, prev_session_data=prev_data)
    # Non-optimal: respond_realistic (0)
    reward_subopt = estimator.compute_reward(session_data, action=0, prev_session_data=prev_data)

    print("=== Reward Computation Test ===")
    print(f"  SQL injection at step 10:")
    print(f"    fake_error (optimal): {reward_optimal:.1f}")
    print(f"    respond_realistic:    {reward_subopt:.1f}")
    print(f"    block (penalized):    {reward_block:.1f}")

    assert reward_optimal > reward_subopt, "Optimal should beat suboptimal"
    assert reward_optimal > reward_block, "Optimal should beat early block"
    assert reward_block < 0, "Early block should be negative"

    # Test suspicion delta
    print("\n=== Suspicion Delta Test ===")
    for action_idx in range(6):
        delta = estimator.estimate_suspicion_delta(action_idx, attack_type_idx=2)
        name = RewardEstimator.ACTION_NAMES[action_idx]
        print(f"  {name}: +{delta:.4f}")

    # Test zero_day gets extra suspicion
    delta_normal = estimator.estimate_suspicion_delta(0, attack_type_idx=0)
    delta_zeroday = estimator.estimate_suspicion_delta(0, attack_type_idx=8)
    print(f"\n  respond_realistic on port_scan: +{delta_normal:.4f}")
    print(f"  respond_realistic on zero_day:  +{delta_zeroday:.4f}")
    assert delta_zeroday > delta_normal, "Zero-day should have extra suspicion"

    print("\n[OK] Reward estimator test passed")
