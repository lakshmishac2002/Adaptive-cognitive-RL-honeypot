"""
Main entry point for the RL Honeypot System.
Supports both simulated and real traffic modes.

Usage:
    Simulated mode (existing behavior):
        python main_runner.py --mode simulated --model models/best_agent.pth

    Real traffic mode:
        python main_runner.py --mode real --model models/best_agent.pth

    Real mode (inference only, no learning):
        python main_runner.py --mode real --model models/best_agent.pth --inference-only
"""
import argparse
import sys
import os
import threading
import time
from datetime import datetime

# Add project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_simulated(args):
    """Run in simulated mode — delegates to existing flask_dashboard_server.py."""
    from flask_dashboard_server import app, load_model
    import flask_dashboard_server as server

    if load_model(args.model):
        print("[OK] Model loaded for simulated mode")
    else:
        print("[WARNING] Failed to load model, starting without agent")

    if args.auto_start:
        server.monitoring_active = True
        thread = threading.Thread(target=server.monitoring_loop, daemon=True)
        thread.start()
        print("[OK] Auto-started monitoring loop")

    print(f"[OK] Dashboard at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


def run_real(args):
    """Run in real traffic mode — full pipeline with real logs."""
    from config import HoneypotConfig
    from session_manager import SessionManager
    from log_collector import LogCollector
    from action_executor import ActionExecutor
    from real_environment import RealTrafficEnvironment
    from online_trainer import OnlineTrainer
    from real_dashboard_server import create_real_dashboard

    # Load configuration
    config = HoneypotConfig.from_env()
    config.mode = 'real'
    config.training.model_path = args.model

    print(f"[Config] Cowrie log: {config.cowrie.log_path}")
    print(f"[Config] HTTP log:   {config.http_honeypot.log_path}")
    print(f"[Config] Session timeout: {config.session.timeout_seconds}s")

    # ─── Initialize components ───

    session_mgr = SessionManager(
        timeout=config.session.timeout_seconds,
        max_duration=config.session.max_session_duration,
        min_events=config.session.min_events_for_episode,
    )

    action_exec = ActionExecutor(
        http_honeypot_url=f"http://127.0.0.1:{config.http_honeypot.port}"
    )

    real_env = RealTrafficEnvironment(
        session_manager=session_mgr,
        action_executor=action_exec,
        event_timeout=args.event_timeout,
        max_steps=100,
    )

    # ─── Initialize agent ───

    if args.inference_only:
        # Pure inference — no learning
        from custom_rl_agent import FixedHoneypotRLAgent
        agent = FixedHoneypotRLAgent(state_dim=25, action_dim=6)
        agent.load(args.model)
        agent.epsilon = 0.0
        trainer = None
        print("[Agent] Inference-only mode (no learning)")
    else:
        # Online learning mode
        trainer = OnlineTrainer(
            model_path=args.model,
            online_lr=config.training.online_lr,
        )
        agent = trainer.get_agent()

        # Run initial sim episodes to warm up replay buffer
        print("[Agent] Running 10 sim episodes to warm up replay buffer...")
        trainer.run_sim_episodes(n=10)
        print("[Agent] Online learning mode")

    # ─── Start log collector ───

    collector = LogCollector(session_mgr)

    # Add log sources
    if os.path.exists(config.cowrie.log_path) or not os.name == 'nt':
        collector.add_cowrie_log(config.cowrie.log_path)
        print(f"[LogCollector] Watching Cowrie: {config.cowrie.log_path}")
    else:
        print(f"[LogCollector] Cowrie log not found: {config.cowrie.log_path}")
        print(f"[LogCollector] Will watch when file is created")
        collector.add_cowrie_log(config.cowrie.log_path)

    # Always watch HTTP log
    log_dir = os.path.dirname(config.http_honeypot.log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    collector.add_http_log(config.http_honeypot.log_path)
    print(f"[LogCollector] Watching HTTP: {config.http_honeypot.log_path}")

    collector.start()

    # ─── Start session cleanup thread ───

    def cleanup_loop():
        while True:
            session_mgr.cleanup_expired()
            time.sleep(30)

    cleanup_thread = threading.Thread(target=cleanup_loop, daemon=True)
    cleanup_thread.start()

    # ─── Start dashboard ───

    dashboard_app = create_real_dashboard(
        agent=agent, env=real_env, session_manager=session_mgr
    )

    dash_thread = threading.Thread(
        target=lambda: dashboard_app.run(
            host=args.host, port=args.port, debug=False, threaded=True
        ),
        daemon=True
    )
    dash_thread.start()
    print(f"[Dashboard] Running at http://{args.host}:{args.port}")

    # ─── Main RL loop ───

    print("\n" + "=" * 70)
    print("  RL HONEYPOT - REAL TRAFFIC MODE")
    print("  Waiting for attack traffic...")
    print("  Press Ctrl+C to stop")
    print("=" * 70 + "\n")

    episode_count = 0
    total_reward = 0.0

    try:
        while True:
            # reset() blocks until a real session arrives
            state = real_env.reset()
            done = False
            episode_reward = 0.0
            episode_actions = []

            while not done:
                action = agent.select_action(state, training=not args.inference_only)
                next_state, reward, done, info = real_env.step(action)

                if trainer and not args.inference_only:
                    trainer.record_real_experience(state, action, reward, next_state, done)
                    trainer.train_step()

                episode_reward += reward
                episode_actions.append(info['action_taken'])
                state = next_state

            episode_count += 1
            total_reward += episode_reward

            # Log episode
            gathered = info.get('gathered', {})
            print(f"\n[Episode {episode_count}]")
            print(f"  IP:      {info.get('source_ip', '?')}")
            print(f"  Attack:  {info['attack_type']}")
            print(f"  Steps:   {info['step']}")
            print(f"  Reward:  {episode_reward:.0f}")
            print(f"  Intel:   {info['intelligence']} items gathered")
            print(f"  Stealth: {info['suspicious_level']:.3f}")
            print(f"  Actions: {episode_actions}")
            if gathered.get('credentials'):
                print(f"  Credentials tried: {gathered['credentials']}")
            if gathered.get('commands'):
                print(f"  Commands run:      {gathered['commands']}")
            if gathered.get('paths'):
                print(f"  Paths probed:      {gathered['paths']}")
            if gathered.get('file_transfer'):
                print(f"  File transfer detected!")
            if gathered.get('auth_success'):
                print(f"  Auth SUCCESS - attacker logged in!")

            # Update dashboard
            episode_data = {
                'episode': episode_count,
                'source_ip': info.get('source_ip', 'unknown'),
                'attack_type': info['attack_type'],
                'reward': episode_reward,
                'steps': info['step'],
                'intelligence': info['intelligence'],
                'suspicious_level': info['suspicious_level'],
                'stealth_maintained': info['suspicious_level'] <= 0.75,
                'actions': episode_actions,
                'timestamp': datetime.now().isoformat(),
                'no_response': info.get('no_response', False),
                'gathered': info.get('gathered', {}),
            }
            dashboard_app.update_episode(episode_data)

            if trainer:
                trainer.record_real_episode_reward(episode_reward)

            # Periodic actions
            if not args.inference_only and trainer:
                # Run sim episodes to prevent forgetting
                if episode_count % 10 == 0:
                    print("\n[Trainer] Running 5 sim episodes for replay diversity...")
                    trainer.run_sim_episodes(n=5)

                # Checkpoint
                if episode_count % config.training.checkpoint_interval == 0:
                    trainer.checkpoint()

            # Summary stats
            if episode_count % 5 == 0:
                avg = total_reward / episode_count
                print(f"\n--- Running average reward: {avg:.0f} "
                      f"({episode_count} episodes) ---")

    except KeyboardInterrupt:
        print("\n\n[Shutdown] Stopping...")
        collector.stop()

        if trainer and not args.inference_only:
            print("[Shutdown] Saving final model...")
            trainer.checkpoint("models/real_agent_final.pth")

        print(f"[Shutdown] Completed {episode_count} episodes, "
              f"avg reward: {total_reward / max(episode_count, 1):.0f}")
        print("[Shutdown] Done.")


def main():
    parser = argparse.ArgumentParser(
        description='RL-Based Adaptive Honeypot System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Simulated mode:
    python main_runner.py --mode simulated --model models/best_agent.pth --auto-start

  Real traffic mode:
    python main_runner.py --mode real --model models/best_agent.pth

  Real mode (no learning):
    python main_runner.py --mode real --model models/best_agent.pth --inference-only
        """)

    parser.add_argument('--mode', choices=['simulated', 'real'], default='simulated',
                        help='Operating mode (default: simulated)')
    parser.add_argument('--model', type=str, default='models/best_agent.pth',
                        help='Path to trained model checkpoint')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                        help='Dashboard host (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000,
                        help='Dashboard port (default: 5000)')
    parser.add_argument('--auto-start', action='store_true',
                        help='Auto-start monitoring (simulated mode)')
    parser.add_argument('--inference-only', action='store_true',
                        help='Disable online training (real mode)')
    parser.add_argument('--event-timeout', type=float, default=30.0,
                        help='Seconds to wait for attacker response (default: 30)')

    args = parser.parse_args()

    print("=" * 70)
    print(f"  RL-Based Adaptive Honeypot System")
    print(f"  Mode:  {args.mode.upper()}")
    print(f"  Model: {args.model}")
    print(f"  Time:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    if not os.path.exists(args.model):
        print(f"\n[ERROR] Model not found: {args.model}")
        print("  Train first: python train_agent_enhanced.py")
        sys.exit(1)

    if args.mode == 'simulated':
        run_simulated(args)
    else:
        run_real(args)


if __name__ == '__main__':
    main()
