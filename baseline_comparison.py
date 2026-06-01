#!/usr/bin/env python3
"""
Baseline Comparison Script for RL Honeypot Agent
Compares the trained Dueling DQN agent against:
  1. Random Agent (selects actions uniformly at random)
  2. Static Agent (always picks a fixed action, best of 6 tested)
  3. Round-Robin Agent (cycles through actions sequentially)

Generates a comparison table and visualization for the paper.
"""
import torch
import numpy as np
import json
from collections import defaultdict
from datetime import datetime
import matplotlib.pyplot as plt

from honeypot_environment_enhanced import EnhancedHoneypotEnvironment
from custom_rl_agent import FixedHoneypotRLAgent


# ── Baseline Agent Definitions ──────────────────────────────────────────────

class RandomAgent:
    """Selects actions uniformly at random."""
    def __init__(self, action_dim):
        self.action_dim = action_dim
        self.name = "Random Agent"

    def select_action(self, state, **kwargs):
        return np.random.randint(0, self.action_dim)


class StaticAgent:
    """Always selects a single fixed action."""
    def __init__(self, action_dim, fixed_action=0):
        self.action_dim = action_dim
        self.fixed_action = fixed_action
        self.name = f"Static (a={fixed_action})"

    def select_action(self, state, **kwargs):
        return self.fixed_action


class RoundRobinAgent:
    """Cycles through actions 0, 1, 2, ..., 5, 0, 1, ..."""
    def __init__(self, action_dim):
        self.action_dim = action_dim
        self.step_count = 0
        self.name = "Round-Robin Agent"

    def select_action(self, state, **kwargs):
        action = self.step_count % self.action_dim
        self.step_count += 1
        return action

    def reset(self):
        self.step_count = 0


# ── Evaluation Logic ────────────────────────────────────────────────────────

def evaluate_agent(agent, env, num_episodes=100, seed=42):
    """Run an agent through num_episodes and collect metrics."""
    np.random.seed(seed)

    results = {
        'rewards': [],
        'episode_lengths': [],
        'engagement_times': [],
        'intelligence': [],
        'suspicion_levels': [],
        'detected_count': 0,
        'success_count': 0,
        'action_counts': defaultdict(int),
    }

    for ep in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        # Reset round-robin counter per episode
        if hasattr(agent, 'reset'):
            agent.reset()

        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, done, info = env.step(action)
            results['action_counts'][action] += 1
            episode_reward += reward
            episode_length += 1
            state = next_state

        # Collect end-of-episode info
        engagement = info.get('engaged_time', episode_length)
        intelligence = info.get('intelligence', 0)
        suspicion = info.get('suspicious_level', 0)
        detected = suspicion > 0.8

        results['rewards'].append(episode_reward)
        results['episode_lengths'].append(episode_length)
        results['engagement_times'].append(engagement)
        results['intelligence'].append(intelligence)
        results['suspicion_levels'].append(suspicion)
        if detected:
            results['detected_count'] += 1

        # Success: engagement >= 45, intel >= 55, stealth <= 0.75, reward > 2500
        criteria_met = sum([
            engagement >= 45,
            intelligence >= 55,
            suspicion <= 0.75,
            episode_reward > 2500,
        ])
        if criteria_met >= 3:
            results['success_count'] += 1

    return results


def find_best_static_action(env, num_episodes=100, seed=42):
    """Test all 6 fixed actions and return the best one."""
    best_action = 0
    best_reward = -float('inf')

    for action_id in range(env.action_dim):
        agent = StaticAgent(env.action_dim, fixed_action=action_id)
        r = evaluate_agent(agent, env, num_episodes=num_episodes, seed=seed)
        mean_r = np.mean(r['rewards'])
        if mean_r > best_reward:
            best_reward = mean_r
            best_action = action_id

    return best_action


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description='Baseline comparison for RL Honeypot')
    parser.add_argument('--model', type=str, default='models/best_agent.pth',
                        help='Path to trained RL agent checkpoint')
    parser.add_argument('--episodes', type=int, default=100,
                        help='Number of evaluation episodes per agent')
    args = parser.parse_args()

    num_episodes = args.episodes
    env = EnhancedHoneypotEnvironment()

    # ── 1. Load trained RL agent ────────────────────────────────────────
    print("=" * 80)
    print("BASELINE COMPARISON: RL Agent vs Static vs Random vs Round-Robin")
    print("=" * 80)
    print()

    rl_agent = FixedHoneypotRLAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim
    )
    try:
        checkpoint = torch.load(args.model, map_location=rl_agent.device, weights_only=True)
    except Exception:
        checkpoint = torch.load(args.model, map_location=rl_agent.device, weights_only=False)

    rl_agent.policy_net.load_state_dict(checkpoint['policy_net'])
    rl_agent.epsilon = 0.0
    rl_agent.name = "Dueling DQN (Ours)"
    print(f"[OK] RL agent loaded from {args.model}")

    # ── 2. Find best static action ──────────────────────────────────────
    print("[..] Finding best static action (testing all 6)...")
    best_action = find_best_static_action(env, num_episodes=num_episodes, seed=42)
    print(f"[OK] Best static action: {best_action}")

    # ── 3. Create all agents ────────────────────────────────────────────
    agents = [
        rl_agent,
        StaticAgent(env.action_dim, fixed_action=best_action),
        RandomAgent(env.action_dim),
        RoundRobinAgent(env.action_dim),
    ]

    # ── 4. Evaluate each agent ──────────────────────────────────────────
    all_results = {}
    for agent in agents:
        name = agent.name
        print(f"\n[..] Evaluating: {name} ({num_episodes} episodes)...")
        r = evaluate_agent(agent, env, num_episodes=num_episodes, seed=42)
        all_results[name] = r
        print(f"[OK] {name}: mean reward = {np.mean(r['rewards']):.1f}, "
              f"success = {r['success_count']}/{num_episodes}")

    # ── 5. Print comparison table ───────────────────────────────────────
    print("\n" + "=" * 80)
    print("COMPARISON TABLE")
    print("=" * 80)

    header = f"{'Metric':<30}"
    for name in all_results:
        header += f" {name:>18}"
    print(header)
    print("-" * 80)

    metrics = [
        ("Mean Reward",        lambda r: f"{np.mean(r['rewards']):>18.1f}"),
        ("Std Reward",         lambda r: f"{np.std(r['rewards']):>18.1f}"),
        ("Success Rate (%)",   lambda r: f"{r['success_count']/num_episodes*100:>17.1f}%"),
        ("Stealth Rate (%)",   lambda r: f"{(1-r['detected_count']/num_episodes)*100:>17.1f}%"),
        ("Mean Engagement",    lambda r: f"{np.mean(r['engagement_times']):>17.1f}s"),
        ("Mean Intelligence",  lambda r: f"{np.mean(r['intelligence']):>18.1f}"),
        ("Mean Suspicion",     lambda r: f"{np.mean(r['suspicion_levels']):>18.3f}"),
        ("Mean Ep Length",     lambda r: f"{np.mean(r['episode_lengths']):>17.1f}s"),
    ]

    for metric_name, fmt_fn in metrics:
        row = f"{metric_name:<30}"
        for name in all_results:
            row += fmt_fn(all_results[name])
        print(row)

    print("=" * 80)

    # ── 6. Calculate improvement over baselines ─────────────────────────
    rl_mean = np.mean(all_results["Dueling DQN (Ours)"]['rewards'])
    print("\nImprovement of RL Agent over baselines:")
    for name, r in all_results.items():
        if name == "Dueling DQN (Ours)":
            continue
        baseline_mean = np.mean(r['rewards'])
        if baseline_mean != 0:
            improvement = ((rl_mean - baseline_mean) / abs(baseline_mean)) * 100
        else:
            improvement = float('inf')
        print(f"  vs {name}: {improvement:+.1f}%")

    # ── 7. Create visualization ─────────────────────────────────────────
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Baseline Comparison: RL Agent vs Baselines', fontsize=14, fontweight='bold')

        names = list(all_results.keys())
        colors = ['#2196F3', '#FF9800', '#F44336', '#9C27B0']

        # (a) Mean Reward comparison
        ax = axes[0, 0]
        means = [np.mean(all_results[n]['rewards']) for n in names]
        stds = [np.std(all_results[n]['rewards']) for n in names]
        bars = ax.bar(range(len(names)), means, yerr=stds, capsize=5,
                      color=colors, edgecolor='black', alpha=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
        ax.set_ylabel('Mean Reward')
        ax.set_title('(a) Mean Reward')
        ax.grid(True, alpha=0.3, axis='y')

        # (b) Success Rate comparison
        ax = axes[0, 1]
        success_rates = [all_results[n]['success_count'] / num_episodes * 100 for n in names]
        ax.bar(range(len(names)), success_rates, color=colors, edgecolor='black', alpha=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
        ax.set_ylabel('Success Rate (%)')
        ax.set_title('(b) Success Rate')
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3, axis='y')

        # (c) Engagement comparison
        ax = axes[1, 0]
        engagements = [np.mean(all_results[n]['engagement_times']) for n in names]
        ax.bar(range(len(names)), engagements, color=colors, edgecolor='black', alpha=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
        ax.set_ylabel('Mean Engagement (steps)')
        ax.set_title('(c) Mean Engagement Duration')
        ax.grid(True, alpha=0.3, axis='y')

        # (d) Stealth comparison
        ax = axes[1, 1]
        stealth = [(1 - all_results[n]['detected_count'] / num_episodes) * 100 for n in names]
        ax.bar(range(len(names)), stealth, color=colors, edgecolor='black', alpha=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
        ax.set_ylabel('Stealth Rate (%)')
        ax.set_title('(d) Stealth Maintenance')
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"results/baseline_comparison_{timestamp}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"\n[OK] Comparison plot saved: {filename}")
        plt.close()

    except Exception as e:
        print(f"[WARNING] Could not create visualization: {e}")

    # ── 8. Save results to JSON ─────────────────────────────────────────
    save_data = {
        'timestamp': datetime.now().isoformat(),
        'num_episodes': num_episodes,
        'model_path': args.model,
        'agents': {}
    }
    for name, r in all_results.items():
        save_data['agents'][name] = {
            'mean_reward': float(np.mean(r['rewards'])),
            'std_reward': float(np.std(r['rewards'])),
            'success_rate': float(r['success_count'] / num_episodes * 100),
            'stealth_rate': float((1 - r['detected_count'] / num_episodes) * 100),
            'mean_engagement': float(np.mean(r['engagement_times'])),
            'mean_intelligence': float(np.mean(r['intelligence'])),
            'mean_suspicion': float(np.mean(r['suspicion_levels'])),
            'mean_episode_length': float(np.mean(r['episode_lengths'])),
        }

    json_file = f"results/baseline_comparison_{timestamp}.json"
    with open(json_file, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"[OK] Results saved: {json_file}")

    print("\n[OK] Baseline comparison complete!")
    print("\nUSAGE: Add these numbers to Table VIII in your paper.")


if __name__ == '__main__':
    main()
