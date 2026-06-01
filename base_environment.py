"""Abstract base interface for honeypot environments."""
from abc import ABC, abstractmethod
import numpy as np


class BaseHoneypotEnvironment(ABC):
    """
    Contract that both simulated and real environments fulfill.

    The existing EnhancedHoneypotEnvironment is not modified to inherit from this.
    The new RealTrafficEnvironment inherits from this.
    This class documents the shared interface.

    Properties:
        state_dim: int = 25
        action_dim: int = 6
        attack_types: dict  (int -> str, 9 attack types)
        actions: dict       (int -> str, 6 actions)
        current_attack_type: int
    """

    state_dim: int = 25
    action_dim: int = 6

    ATTACK_TYPES = {
        0: 'port_scan',
        1: 'ssh_bruteforce',
        2: 'sql_injection',
        3: 'xss',
        4: 'ddos',
        5: 'malware',
        6: 'directory_traversal',
        7: 'command_injection',
        8: 'zero_day'
    }

    ACTIONS = {
        0: 'respond_realistic',
        1: 'delay_response',
        2: 'fake_error',
        3: 'fake_data',
        4: 'redirect_deep',
        5: 'block'
    }

    @abstractmethod
    def reset(self) -> np.ndarray:
        """
        Reset environment for a new episode.

        Returns:
            state: np.ndarray of shape (25,) with values in [0, 1]
        """
        ...

    @abstractmethod
    def step(self, action: int) -> tuple:
        """
        Execute one action.

        Args:
            action: int in [0, 5]

        Returns:
            next_state: np.ndarray of shape (25,)
            reward: float
            done: bool
            info: dict with keys:
                - 'attack_type': str
                - 'action_taken': str
                - 'step': int
                - 'engaged_time': int or float
                - 'suspicious_level': float
                - 'intelligence': int or float
        """
        ...
