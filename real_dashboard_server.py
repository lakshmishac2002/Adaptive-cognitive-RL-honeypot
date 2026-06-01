"""Dashboard server extended for real traffic mode."""
from flask import Flask, jsonify, send_from_directory, request, session, redirect, url_for
from flask_cors import CORS
from functools import wraps
import threading
import time
import numpy as np
from datetime import datetime
from typing import Optional

from session_manager import SessionManager
from attack_classifier import ATTACK_TYPES


def create_real_dashboard(agent, env, session_manager: SessionManager):
    """
    Create Flask app for real-mode dashboard.

    Supports the SAME API endpoints as flask_dashboard_server.py,
    so the existing dashboard_enhanced.html works without changes.
    Adds extra endpoints for real-mode specific data.

    Args:
        agent: FixedHoneypotRLAgent instance
        env: RealTrafficEnvironment instance
        session_manager: SessionManager instance

    Returns:
        Flask app
    """
    app = Flask(__name__)
    app.secret_key = 'honeypot-real-mode-key-change-in-production'
    CORS(app)

    # Dashboard state — same structure as flask_dashboard_server.py
    dashboard_data = {
        'success_rate': 0.0,
        'avg_engagement': 0.0,
        'diversity': 0.0,
        'stealth_rate': 0.0,
        'avg_reward': 0.0,
        'intelligence': 0.0,
        'episode_count': 0,
        'recent_episodes': [],
        'attack_distribution': {},
        'live_feed': [],
        'system_status': 'active',
        'model_info': {},
        'session_start_time': datetime.now().isoformat(),
        'mode': 'real',
    }
    data_lock = threading.Lock()

    # Auth credentials (same as existing server for compatibility)
    VALID_USERS = {
        'admin': 'honeypot123',
        'user': 'demo123',
        'analyst': 'security456',
    }

    def login_required(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if 'logged_in' not in session:
                return redirect(url_for('login_page'))
            return f(*args, **kwargs)
        return decorated

    # ─── Pages ───

    @app.route('/')
    @login_required
    def index():
        return send_from_directory('.', 'dashboard_enhanced.html')

    @app.route('/dashboard')
    @login_required
    def dashboard():
        return send_from_directory('.', 'dashboard_enhanced.html')

    @app.route('/login')
    def login_page():
        return send_from_directory('.', 'login.html')

    # ─── Auth endpoints (same as existing server) ───

    @app.route('/api/login', methods=['POST'])
    def login():
        data = request.get_json()
        username = data.get('username', '')
        password = data.get('password', '')
        if username in VALID_USERS and VALID_USERS[username] == password:
            session['logged_in'] = True
            session['username'] = username
            return jsonify({'success': True, 'username': username})
        return jsonify({'success': False, 'message': 'Invalid credentials'}), 401

    @app.route('/api/logout', methods=['POST'])
    def logout():
        session.clear()
        return jsonify({'success': True})

    @app.route('/api/check-auth')
    def check_auth():
        if 'logged_in' in session:
            return jsonify({'authenticated': True, 'username': session.get('username')})
        return jsonify({'authenticated': False}), 401

    # ─── Metrics endpoints (same URLs as existing server) ───

    @app.route('/api/status')
    @login_required
    def get_status():
        return jsonify({
            'status': dashboard_data['system_status'],
            'monitoring_active': True,
            'model_loaded': agent is not None,
            'mode': 'real',
            'active_sessions': len(session_manager.active_sessions),
            'completed_sessions': len(session_manager.completed_sessions),
            'timestamp': datetime.now().isoformat(),
        })

    @app.route('/api/metrics')
    @login_required
    def get_metrics():
        with data_lock:
            return jsonify({
                'success_rate': dashboard_data['success_rate'],
                'avg_engagement': float(dashboard_data['avg_engagement']),
                'diversity': dashboard_data['diversity'],
                'stealth_rate': float(dashboard_data['stealth_rate']),
                'avg_reward': float(dashboard_data['avg_reward']),
                'intelligence': float(dashboard_data['intelligence']),
                'episode_count': dashboard_data['episode_count'],
            })

    @app.route('/api/episodes')
    @login_required
    def get_episodes():
        with data_lock:
            return jsonify({
                'episodes': dashboard_data['recent_episodes'][-50:],
                'count': len(dashboard_data['recent_episodes']),
            })

    @app.route('/api/attacks')
    @login_required
    def get_attacks():
        with data_lock:
            dist = dashboard_data['attack_distribution']
            return jsonify({
                'distribution': dist,
                'total': sum(dist.values()) if dist else 0,
            })

    @app.route('/api/feed')
    @login_required
    def get_feed():
        with data_lock:
            return jsonify({
                'feed': dashboard_data['live_feed'][:20],
                'count': len(dashboard_data['live_feed']),
            })

    @app.route('/api/model')
    @login_required
    def get_model():
        info = {
            'mode': 'real',
            'epsilon': getattr(agent, 'epsilon', 0),
            'training_step': getattr(agent, 'training_step', 0),
        }
        return jsonify(info)

    @app.route('/api/start', methods=['POST'])
    @login_required
    def start_monitoring():
        return jsonify({
            'status': 'already_running',
            'message': 'Real mode monitoring is always active',
        })

    @app.route('/api/stop', methods=['POST'])
    @login_required
    def stop_monitoring():
        return jsonify({
            'status': 'info',
            'message': 'Use Ctrl+C to stop real mode',
        })

    @app.route('/api/reset', methods=['POST'])
    @login_required
    def reset_metrics():
        with data_lock:
            dashboard_data['recent_episodes'] = []
            dashboard_data['attack_distribution'] = {}
            dashboard_data['live_feed'] = []
            dashboard_data['episode_count'] = 0
            dashboard_data['success_rate'] = 0.0
            dashboard_data['avg_engagement'] = 0.0
            dashboard_data['avg_reward'] = 0.0
            dashboard_data['intelligence'] = 0.0
            dashboard_data['stealth_rate'] = 0.0
            dashboard_data['diversity'] = 0.0
        return jsonify({'status': 'ok', 'message': 'Metrics reset'})

    # ─── Real-mode specific endpoints ───

    @app.route('/api/real/sessions')
    @login_required
    def get_active_sessions():
        """Get all active attacker sessions."""
        sessions = []
        with session_manager.lock:
            for ip, s in session_manager.active_sessions.items():
                sessions.append({
                    'source_ip': ip,
                    'attack_type': ATTACK_TYPES.get(s.get_dominant_attack_type(), 'unknown'),
                    'event_count': len(s.events),
                    'state': s.state,
                    'engagement_seconds': round(s.engagement_seconds, 1),
                    'intel_count': s.intel_count,
                    'step_count': s.step_count,
                    'last_action': env.actions.get(s.last_action, 'none') if s.last_action is not None else 'none',
                    'created_at': datetime.fromtimestamp(s.created_at).isoformat(),
                    'auth_success': s.auth_success,
                    'has_file_transfer': s.has_file_transfer,
                })
        return jsonify({'sessions': sessions, 'count': len(sessions)})

    @app.route('/api/real/session/<ip>')
    @login_required
    def get_session_detail(ip):
        """Get detailed info for a specific session."""
        s = session_manager.get_session(ip)
        if not s:
            return jsonify({'error': 'Session not found'}), 404

        return jsonify({
            'source_ip': ip,
            'attack_type': ATTACK_TYPES.get(s.get_dominant_attack_type(), 'unknown'),
            'events': len(s.events),
            'state': s.state,
            'unique_commands': list(s.unique_commands)[-20:],
            'unique_credentials': list(s.unique_credentials)[-20:],
            'unique_paths': list(s.unique_paths)[-20:],
            'has_file_transfer': s.has_file_transfer,
            'auth_success': s.auth_success,
            'actions_taken': [env.actions.get(a, str(a)) for a in s.actions_taken[-50:]],
            'suspicion_level': round(s.suspicion_level, 4),
            'intel_count': s.intel_count,
            'engagement_seconds': round(s.engagement_seconds, 1),
        })

    @app.route('/api/real/stats')
    @login_required
    def get_real_stats():
        """Overall real-mode statistics."""
        stats = session_manager.get_stats()
        stats['mode'] = 'real'
        stats['episode_count'] = dashboard_data['episode_count']
        return jsonify(stats)

    # ─── Intelligence report generation ───

    @app.route('/api/generate-report', methods=['POST'])
    @login_required
    def generate_report():
        """Generate intelligence report from real traffic data."""
        with data_lock:
            episodes = dashboard_data['recent_episodes']
            if not episodes:
                return jsonify({
                    'status': 'error',
                    'message': 'No episodes available to generate report'
                })

        try:
            import os, json
            os.makedirs('intelligence_reports', exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

            # Gather session data
            sessions_data = []
            with session_manager.lock:
                for ip, s in session_manager.active_sessions.items():
                    sessions_data.append({
                        'source_ip': ip,
                        'attack_type': ATTACK_TYPES.get(
                            s.get_dominant_attack_type(), 'unknown'),
                        'event_count': len(s.events),
                        'unique_commands': list(s.unique_commands),
                        'unique_credentials': list(s.unique_credentials),
                        'unique_paths': list(s.unique_paths),
                        'has_file_transfer': s.has_file_transfer,
                        'auth_success': s.auth_success,
                        'intel_count': s.intel_count,
                        'engagement_seconds': round(s.engagement_seconds, 1),
                        'actions_taken': [env.actions.get(a, str(a))
                                          for a in s.actions_taken],
                    })
                for s in session_manager.completed_sessions[-50:]:
                    sessions_data.append({
                        'source_ip': s.source_ip,
                        'attack_type': ATTACK_TYPES.get(
                            s.get_dominant_attack_type(), 'unknown'),
                        'event_count': len(s.events),
                        'unique_commands': list(s.unique_commands),
                        'unique_credentials': list(s.unique_credentials),
                        'unique_paths': list(s.unique_paths),
                        'intel_count': s.intel_count,
                        'engagement_seconds': round(s.engagement_seconds, 1),
                    })

            report = {
                'generated_at': datetime.now().isoformat(),
                'mode': 'real_traffic',
                'summary': {
                    'total_episodes': len(episodes),
                    'total_sessions': len(sessions_data),
                    'avg_reward': float(np.mean(
                        [e.get('reward', 0) for e in episodes])),
                    'avg_steps': float(np.mean(
                        [e.get('steps', 0) for e in episodes])),
                    'avg_intelligence': float(np.mean(
                        [e.get('intelligence', 0) for e in episodes])),
                    'stealth_rate': float(sum(
                        1 for e in episodes
                        if e.get('stealth_maintained', False)
                    ) / max(len(episodes), 1) * 100),
                    'attack_distribution': dict(
                        dashboard_data['attack_distribution']),
                },
                'episodes': episodes[-50:],
                'sessions': sessions_data,
            }

            # Save JSON report
            json_path = f'intelligence_reports/honeypot_intelligence_{timestamp}.json'
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, default=str)

            # Save text report
            txt_path = f'intelligence_reports/honeypot_intelligence_{timestamp}.txt'
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("  HONEYPOT INTELLIGENCE REPORT (REAL TRAFFIC)\n")
                f.write(f"  Generated: {report['generated_at']}\n")
                f.write("=" * 60 + "\n\n")

                s = report['summary']
                f.write(f"Total Episodes:    {s['total_episodes']}\n")
                f.write(f"Total Sessions:    {s['total_sessions']}\n")
                f.write(f"Avg Reward:        {s['avg_reward']:.1f}\n")
                f.write(f"Avg Steps:         {s['avg_steps']:.1f}\n")
                f.write(f"Avg Intelligence:  {s['avg_intelligence']:.1f}\n")
                f.write(f"Stealth Rate:      {s['stealth_rate']:.1f}%\n\n")

                f.write("Attack Distribution:\n")
                for atk, count in s['attack_distribution'].items():
                    f.write(f"  {atk}: {count}\n")

                f.write(f"\nAttacker Sessions ({len(sessions_data)}):\n")
                for sd in sessions_data:
                    f.write(f"\n  IP: {sd['source_ip']}\n")
                    f.write(f"    Attack: {sd['attack_type']}\n")
                    f.write(f"    Events: {sd['event_count']}\n")
                    f.write(f"    Intel:  {sd['intel_count']}\n")
                    if sd.get('unique_credentials'):
                        f.write(f"    Captured Creds: "
                                f"{sd['unique_credentials'][:10]}\n")
                    if sd.get('unique_paths'):
                        f.write(f"    Paths Probed: "
                                f"{sd['unique_paths'][:10]}\n")

            return jsonify({
                'status': 'success',
                'message': 'Intelligence report generated',
                'reports': {
                    'json': json_path,
                    'txt': txt_path,
                },
            })

        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': f'Failed to generate report: {str(e)}'
            }), 500

    # ─── Episode update function (called by main_runner) ───

    def update_episode(episode_data: dict):
        """Update dashboard data after a real episode completes."""
        with data_lock:
            dashboard_data['recent_episodes'].append(episode_data)
            if len(dashboard_data['recent_episodes']) > 100:
                dashboard_data['recent_episodes'] = dashboard_data['recent_episodes'][-100:]

            atk = episode_data.get('attack_type', 'unknown')
            dashboard_data['attack_distribution'][atk] = \
                dashboard_data['attack_distribution'].get(atk, 0) + 1

            feed_item = {
                'type': 'real_episode',
                'title': f"Real: {atk} from {episode_data.get('source_ip', '?')}",
                'details': (f"Reward: {episode_data.get('reward', 0):.0f} | "
                            f"Steps: {episode_data.get('steps', 0)} | "
                            f"Intel: {episode_data.get('intelligence', 0)}"),
                'timestamp': datetime.now().strftime('%H:%M:%S'),
            }
            dashboard_data['live_feed'].insert(0, feed_item)
            if len(dashboard_data['live_feed']) > 50:
                dashboard_data['live_feed'] = dashboard_data['live_feed'][:50]

            # Recalculate rolling metrics
            recent = dashboard_data['recent_episodes'][-20:]
            if recent:
                dashboard_data['avg_engagement'] = np.mean(
                    [e.get('steps', 0) for e in recent])
                dashboard_data['avg_reward'] = np.mean(
                    [e.get('reward', 0) for e in recent])
                dashboard_data['intelligence'] = np.mean(
                    [e.get('intelligence', 0) for e in recent])
                stealth_ok = sum(
                    1 for e in recent if e.get('stealth_maintained', False))
                dashboard_data['stealth_rate'] = (stealth_ok / len(recent)) * 100

                # Success rate: reward > 800 AND stealth maintained
                success = sum(
                    1 for e in recent
                    if e.get('reward', 0) > 800 and e.get('stealth_maintained', False))
                dashboard_data['success_rate'] = (success / len(recent)) * 100

                # Action diversity
                all_actions = []
                for e in recent:
                    all_actions.extend(e.get('actions', []))
                if all_actions:
                    unique = len(set(all_actions))
                    dashboard_data['diversity'] = (unique / 6) * 100

            dashboard_data['episode_count'] += 1

    # Attach update function to app for external access
    app.update_episode = update_episode

    return app
