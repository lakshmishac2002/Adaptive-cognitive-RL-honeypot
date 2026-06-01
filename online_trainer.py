"""Online training script for fine-tuning on real traffic."""
import json
import os
from datetime import datetime
from typing import Optional

from custom_rl_agent import FixedHoneypotRLAgent
from honeypot_environment_enhanced import EnhancedHoneypotEnvironment


class OnlineTrainer:
    """
    Fine-tunes a pre-trained agent using mixed replay:
    - Real experiences from live traffic
    - Simulated experiences to prevent catastrophic forgetting

    Usage:
        trainer = OnlineTrainer('models/best_agent.pth')
        agent = trainer.get_agent()

        # In the main RL loop:
        trainer.record_real_experience(state, action, reward, next_state, done)
        trainer.train_step()

        # Periodically (e.g., every 10 real episodes):
        trainer.run_sim_episodes(n=5)
        trainer.checkpoint()
    """

    def __init__(self, model_path: str, sim_ratio: float = 0.3,
                 online_lr: float = 0.0001):
        """
        Args:
            model_path: Path to pre-trained model checkpoint
            sim_ratio: Fraction of sim experiences to maintain (guides periodic generation)
            online_lr: Learning rate for fine-tuning (lower than initial training)
        """
        self.sim_ratio = sim_ratio
        self.model_path = model_path

        # Simulation environment for generating mixed replay data
        self.sim_env = EnhancedHoneypotEnvironment()

        # Agent (shared between real and sim)
        self.agent = FixedHoneypotRLAgent(
            state_dim=25,
            action_dim=6,
            learning_rate=online_lr,
            epsilon_end=0.10,
            epsilon_decay=0.998,
        )
        self.agent.load(model_path)
        self.agent.epsilon = 0.15  # Start with some exploration

        # Counters
        self.real_experience_count = 0
        self.sim_experience_count = 0
        self.training_steps = 0

        # Episode tracking
        self.real_episode_rewards: list = []
        self.sim_episode_rewards: list = []

        print(f"[OnlineTrainer] Loaded model from {model_path}")
        print(f"[OnlineTrainer] Sim ratio: {sim_ratio}, LR: {online_lr}, "
              f"Epsilon: {self.agent.epsilon:.3f}")

    def record_real_experience(self, state, action, reward, next_state, done):
        """Store a real traffic transition in the shared replay buffer."""
        self.agent.store_transition(state, action, reward, next_state, done)
        self.real_experience_count += 1

    def train_step(self, batch_size: int = 64) -> Optional[float]:
        """
        Run one training step on the shared replay buffer.
        Buffer contains a mix of real and sim experiences.

        Returns:
            Training loss or None if buffer too small
        """
        loss = self.agent.train_step(batch_size)
        if loss is not None:
            self.training_steps += 1
        return loss

    def run_sim_episodes(self, n: int = 5):
        """
        Run n simulated episodes and store transitions in replay buffer.
        Prevents catastrophic forgetting of simulation-learned behaviors.
        """
        for i in range(n):
            state = self.sim_env.reset()
            done = False
            ep_reward = 0

            while not done:
                action = self.agent.select_action(state, training=True)
                next_state, reward, done, info = self.sim_env.step(action)
                self.agent.store_transition(state, action, reward, next_state, done)
                self.sim_experience_count += 1
                ep_reward += reward
                state = next_state

            self.sim_episode_rewards.append(ep_reward)

        print(f"[OnlineTrainer] Ran {n} sim episodes "
              f"(avg reward: {sum(self.sim_episode_rewards[-n:]) / n:.0f})")

    def record_real_episode_reward(self, reward: float):
        """Track a completed real episode's total reward."""
        self.real_episode_rewards.append(reward)

    def checkpoint(self, path: str = None):
        """Save current model state and training statistics."""
        if path is None:
            os.makedirs('models', exist_ok=True)
            path = f"models/online_agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"

        self.agent.save(path)

        stats = {
            'model_path': path,
            'base_model': self.model_path,
            'real_experiences': self.real_experience_count,
            'sim_experiences': self.sim_experience_count,
            'training_steps': self.training_steps,
            'real_episodes': len(self.real_episode_rewards),
            'sim_episodes': len(self.sim_episode_rewards),
            'avg_real_reward': (sum(self.real_episode_rewards[-20:]) /
                                max(len(self.real_episode_rewards[-20:]), 1)),
            'avg_sim_reward': (sum(self.sim_episode_rewards[-20:]) /
                               max(len(self.sim_episode_rewards[-20:]), 1)),
            'epsilon': self.agent.epsilon,
            'timestamp': datetime.now().isoformat(),
        }

        stats_path = path.replace('.pth', '_stats.json')
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"[OnlineTrainer] Checkpoint: {path}")
        print(f"  Real: {self.real_experience_count} exp, "
              f"{len(self.real_episode_rewards)} episodes")
        print(f"  Sim:  {self.sim_experience_count} exp, "
              f"{len(self.sim_episode_rewards)} episodes")
        print(f"  Training steps: {self.training_steps}")

    def get_agent(self) -> FixedHoneypotRLAgent:
        """Return the agent for use in the main RL loop."""
        return self.agent

    def get_stats(self) -> dict:
        """Get current training statistics."""
        return {
            'real_experiences': self.real_experience_count,
            'sim_experiences': self.sim_experience_count,
            'training_steps': self.training_steps,
            'real_episodes': len(self.real_episode_rewards),
            'sim_episodes': len(self.sim_episode_rewards),
            'epsilon': self.agent.epsilon,
        }


if __name__ == '__main__':
    import os

    model_path = 'models/best_agent.pth'
    if not os.path.exists(model_path):
        model_path = 'models/final_agent.pth'

    if not os.path.exists(model_path):
        print("[SKIP] No trained model found. Train first with train_agent_enhanced.py")
    else:
        print("=== OnlineTrainer Test ===")
        trainer = OnlineTrainer(model_path)
        agent = trainer.get_agent()

        # Run a few sim episodes to verify
        trainer.run_sim_episodes(n=3)

        stats = trainer.get_stats()
        print(f"\n  Stats: {stats}")

        # Simulate recording real experiences
        import numpy as np
        for _ in range(10):
            state = np.random.rand(25).astype(np.float32)
            action = agent.select_action(state, training=True)
            next_state = np.random.rand(25).astype(np.float32)
            trainer.record_real_experience(state, action, 15.0, next_state, False)

        # Train a few steps
        for _ in range(5):
            loss = trainer.train_step()
            if loss is not None:
                print(f"  Training loss: {loss:.4f}")

        trainer.record_real_episode_reward(1250.0)

        stats = trainer.get_stats()
        print(f"\n  Updated stats: {stats}")

        print("\n[OK] OnlineTrainer test passed")
