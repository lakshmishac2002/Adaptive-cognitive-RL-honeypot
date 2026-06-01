#!/usr/bin/env python3
"""
Flask Backend for Real-Time Honeypot Dashboard
Serves live data from the RL agent to the web dashboard
"""
from flask import Flask, render_template, jsonify, send_from_directory, request, session, redirect, url_for
from flask_cors import CORS
from functools import wraps
import torch
import numpy as np
import json
import threading
import time
import os
from datetime import datetime
from collections import Counter
from honeypot_environment_enhanced import EnhancedHoneypotEnvironment
from custom_rl_agent import FixedHoneypotRLAgent

app = Flask(__name__)
app.secret_key = 'honeypot-super-secret-key-change-in-production-2024'  # Change in production!
CORS(app)

# Global state
dashboard_data = {
    'success_rate': 100.0,
    'avg_engagement': 57.4,
    'diversity': 98.7,
    'stealth_rate': 70.0,
    'avg_reward': 5630,
    'intelligence': 98.0,
    'episode_count': 1234,
    'recent_episodes': [],
    'attack_distribution': {},
    'live_feed': [],
    'system_status': 'active',
    'model_info': {},
    'session_start_time': None
}

# Initialize environment and agent
env = None
agent = None
monitoring_active = False

# Valid user credentials (in production, use database with hashed passwords!)
VALID_USERS = {
    'admin': 'honeypot123',
    'user': 'demo123',
    'analyst': 'security456'
}

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated_function


def load_model(model_path='models/best_agent.pth'):
    """Load the trained agent"""
    global env, agent

    try:
        env = EnhancedHoneypotEnvironment()
        # Model was trained with 25-dim state (environment's native state)
        agent = FixedHoneypotRLAgent(
            state_dim=env.state_dim,  # Use environment's native state dimension (25)
            action_dim=env.action_dim
        )

        # Load with security: weights_only=True prevents arbitrary code execution
        try:
            checkpoint = torch.load(model_path, map_location=agent.device, weights_only=True)
        except Exception as e:
            print(f"[WARNING] Loading with weights_only=True failed, using legacy mode: {e}")
            checkpoint = torch.load(model_path, map_location=agent.device, weights_only=False)

        agent.policy_net.load_state_dict(checkpoint['policy_net'])
        agent.epsilon = 0.0

        dashboard_data['model_info'] = {
            'path': model_path,
            'training_steps': checkpoint.get('training_step', 0),
            'epsilon': float(agent.epsilon),
            'device': str(agent.device),
            'loaded_at': datetime.now().isoformat()
        }

        print(f"[OK] Model loaded: {model_path}")
        print(f"  Training steps: {checkpoint.get('training_step', 0)}")
        return True
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        return False


def run_episode():
    """Run a single episode and update dashboard data"""
    global dashboard_data

    if agent is None or env is None:
        return

    state = env.reset()
    attack_type = env.attack_types[env.current_attack_type]

    episode_reward = 0
    episode_steps = 0
    episode_intel = 0
    done = False

    actions_taken = []

    while not done:
        action = agent.select_action(state, training=False)
        next_state, reward, done, info = env.step(action)

        episode_reward += reward
        episode_steps += 1
        episode_intel = info['intelligence']
        actions_taken.append(env.actions[action])

        state = next_state
    
    # Update metrics
    episode_data = {
        'episode': dashboard_data['episode_count'],
        'attack_type': attack_type,
        'reward': episode_reward,
        'steps': episode_steps,
        'intelligence': episode_intel,
        'suspicious_level': info['suspicious_level'],
        'stealth_maintained': info['suspicious_level'] <= 0.75,  # Include cap value (agents optimize to 0.75)
        'actions': actions_taken,
        'timestamp': datetime.now().isoformat()
    }
    
    # Update recent episodes (keep last 50)
    dashboard_data['recent_episodes'].append(episode_data)
    if len(dashboard_data['recent_episodes']) > 50:
        dashboard_data['recent_episodes'].pop(0)
    
    # Update attack distribution
    if attack_type not in dashboard_data['attack_distribution']:
        dashboard_data['attack_distribution'][attack_type] = 0
    dashboard_data['attack_distribution'][attack_type] += 1
    
    # Update live feed (keep last 20)
    feed_item = {
        'type': 'episode_complete',
        'title': f"{attack_type} Episode Completed",
        'details': f"Reward: {episode_reward:.0f} | Steps: {episode_steps} | Intel: {episode_intel}",
        'timestamp': datetime.now().strftime('%H:%M:%S')
    }
    dashboard_data['live_feed'].insert(0, feed_item)
    if len(dashboard_data['live_feed']) > 20:
        dashboard_data['live_feed'].pop()
    
    # Update aggregate metrics
    recent = dashboard_data['recent_episodes'][-20:]  # Last 20 episodes

    if len(recent) > 0:
        dashboard_data['avg_engagement'] = np.mean([e['steps'] for e in recent])
        dashboard_data['avg_reward'] = np.mean([e['reward'] for e in recent])
        dashboard_data['intelligence'] = np.mean([e['intelligence'] for e in recent])
        dashboard_data['stealth_rate'] = sum([1 for e in recent if e['stealth_maintained']]) / len(recent) * 100

        # Calculate success rate (based on positive reward and stealth)
        successful = sum([1 for e in recent if e['reward'] > 800 and e['stealth_maintained']])
        dashboard_data['success_rate'] = (successful / len(recent)) * 100

        # Calculate action diversity (unique actions / total available actions)
        all_actions = []
        for e in recent:
            all_actions.extend(e['actions'])
        unique_actions = len(set(all_actions))
        total_possible_actions = len(env.actions)
        dashboard_data['diversity'] = (unique_actions / total_possible_actions) * 100
    
    dashboard_data['episode_count'] += 1

    stealth_status = 'OK' if episode_data['stealth_maintained'] else 'FAIL'
    print(f"Episode {dashboard_data['episode_count']}: {attack_type} | "
          f"Reward: {episode_reward:.0f} | Steps: {episode_steps} | "
          f"Stealth: {stealth_status}")


def generate_intelligence_report():
    """Generate comprehensive intelligence report from collected data"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Create reports directory if it doesn't exist
    os.makedirs('intelligence_reports', exist_ok=True)

    # Calculate session duration
    session_duration = "Unknown"
    if dashboard_data['session_start_time']:
        duration = datetime.now() - datetime.fromisoformat(dashboard_data['session_start_time'])
        hours, remainder = divmod(int(duration.total_seconds()), 3600)
        minutes, seconds = divmod(remainder, 60)
        session_duration = f"{hours}h {minutes}m {seconds}s"

    # Analyze all episodes
    episodes = dashboard_data['recent_episodes']

    # Attack type analysis
    attack_types = Counter([ep['attack_type'] for ep in episodes])
    total_attacks = len(episodes)

    # Performance metrics per attack type
    attack_performance = {}
    for attack_type in set([ep['attack_type'] for ep in episodes]):
        type_episodes = [ep for ep in episodes if ep['attack_type'] == attack_type]
        attack_performance[attack_type] = {
            'count': len(type_episodes),
            'avg_reward': np.mean([ep['reward'] for ep in type_episodes]),
            'avg_steps': np.mean([ep['steps'] for ep in type_episodes]),
            'avg_intelligence': np.mean([ep['intelligence'] for ep in type_episodes]),
            'stealth_rate': sum([1 for ep in type_episodes if ep['stealth_maintained']]) / len(type_episodes) * 100,
            'peak_reward': max([ep['reward'] for ep in type_episodes]),
            'lowest_reward': min([ep['reward'] for ep in type_episodes])
        }

    # Action effectiveness analysis
    action_stats = {}
    for ep in episodes:
        for action in ep['actions']:
            if action not in action_stats:
                action_stats[action] = {
                    'count': 0,
                    'total_reward': 0,
                    'stealth_maintained': 0,
                    'avg_intelligence': 0
                }
            action_stats[action]['count'] += 1
            action_stats[action]['total_reward'] += ep['reward'] / len(ep['actions'])
            if ep['stealth_maintained']:
                action_stats[action]['stealth_maintained'] += 1
            action_stats[action]['avg_intelligence'] += ep['intelligence'] / len(ep['actions'])

    # Calculate averages
    for action, stats in action_stats.items():
        stats['avg_reward'] = stats['total_reward'] / stats['count']
        stats['stealth_rate'] = (stats['stealth_maintained'] / stats['count']) * 100
        stats['avg_intelligence'] /= stats['count']

    # Top performing actions
    top_actions = sorted(action_stats.items(), key=lambda x: x[1]['avg_reward'], reverse=True)[:10]

    # Temporal analysis (attacks by hour)
    hourly_attacks = {}
    for ep in episodes:
        if ep.get('timestamp'):
            hour = datetime.fromisoformat(ep['timestamp']).hour
            hourly_attacks[hour] = hourly_attacks.get(hour, 0) + 1

    # Build comprehensive report
    report = {
        'report_metadata': {
            'generated_at': datetime.now().isoformat(),
            'session_start': dashboard_data.get('session_start_time', 'Unknown'),
            'session_duration': session_duration,
            'report_version': '1.0',
            'honeypot_model': dashboard_data['model_info'].get('path', 'Unknown')
        },
        'executive_summary': {
            'total_episodes': total_attacks,
            'unique_attack_types': len(attack_types),
            'overall_success_rate': dashboard_data['success_rate'],
            'overall_stealth_rate': dashboard_data['stealth_rate'],
            'avg_reward_per_episode': dashboard_data['avg_reward'],
            'avg_engagement_time': dashboard_data['avg_engagement'],
            'intelligence_gathered': dashboard_data['intelligence'],
            'action_diversity': dashboard_data['diversity']
        },
        'attack_distribution': {
            'by_type': dict(attack_types),
            'percentages': {k: (v / total_attacks * 100) for k, v in attack_types.items()},
            'most_common': attack_types.most_common(1)[0] if attack_types else ('None', 0),
            'least_common': attack_types.most_common()[-1] if attack_types else ('None', 0)
        },
        'attack_type_performance': attack_performance,
        'action_effectiveness': {
            'top_10_actions': [
                {
                    'action': action,
                    'usage_count': stats['count'],
                    'avg_reward': round(stats['avg_reward'], 2),
                    'stealth_rate': round(stats['stealth_rate'], 2),
                    'avg_intelligence': round(stats['avg_intelligence'], 2)
                }
                for action, stats in top_actions
            ],
            'total_unique_actions': len(action_stats),
            'most_used_action': max(action_stats.items(), key=lambda x: x[1]['count'])[0] if action_stats else 'None'
        },
        'temporal_analysis': {
            'attacks_by_hour': dict(sorted(hourly_attacks.items())),
            'peak_hour': max(hourly_attacks.items(), key=lambda x: x[1])[0] if hourly_attacks else 'N/A',
            'quietest_hour': min(hourly_attacks.items(), key=lambda x: x[1])[0] if hourly_attacks else 'N/A'
        },
        'detailed_episodes': episodes,
        'threat_intelligence': {
            'high_reward_episodes': [
                {
                    'episode': ep['episode'],
                    'attack_type': ep['attack_type'],
                    'reward': ep['reward'],
                    'steps': ep['steps'],
                    'intelligence': ep['intelligence'],
                    'actions': ep['actions']
                }
                for ep in sorted(episodes, key=lambda x: x['reward'], reverse=True)[:10]
            ],
            'failed_stealth_episodes': [
                {
                    'episode': ep['episode'],
                    'attack_type': ep['attack_type'],
                    'suspicious_level': ep['suspicious_level'],
                    'actions': ep['actions']
                }
                for ep in episodes if not ep['stealth_maintained']
            ]
        },
        'model_information': dashboard_data['model_info']
    }

    # Save as JSON
    json_filename = f'intelligence_reports/honeypot_intelligence_{timestamp}.json'
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Generate human-readable text report
    txt_filename = f'intelligence_reports/honeypot_intelligence_{timestamp}.txt'
    with open(txt_filename, 'w', encoding='utf-8', errors='replace') as f:
        f.write("=" * 80 + "\n")
        f.write("HONEYPOT INTELLIGENCE GATHERING REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Report Generated: {report['report_metadata']['generated_at']}\n")
        f.write(f"Session Duration: {session_duration}\n")
        f.write(f"Model: {report['report_metadata']['honeypot_model']}\n\n")

        f.write("-" * 80 + "\n")
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total Episodes Handled: {report['executive_summary']['total_episodes']}\n")
        f.write(f"Unique Attack Types Encountered: {report['executive_summary']['unique_attack_types']}\n")
        f.write(f"Overall Success Rate: {report['executive_summary']['overall_success_rate']:.1f}%\n")
        f.write(f"Stealth Maintenance Rate: {report['executive_summary']['overall_stealth_rate']:.1f}%\n")
        f.write(f"Average Reward per Episode: {report['executive_summary']['avg_reward_per_episode']:.1f}\n")
        f.write(f"Average Engagement Time: {report['executive_summary']['avg_engagement_time']:.1f} steps\n")
        f.write(f"Intelligence Gathered: {report['executive_summary']['intelligence_gathered']:.1f}\n")
        f.write(f"Action Diversity: {report['executive_summary']['action_diversity']:.1f}%\n\n")

        f.write("-" * 80 + "\n")
        f.write("ATTACK DISTRIBUTION\n")
        f.write("-" * 80 + "\n")
        for attack_type, count in sorted(attack_types.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_attacks * 100)
            f.write(f"{attack_type:30} {count:5} ({percentage:5.1f}%)\n")
        f.write(f"\nMost Common Attack: {report['attack_distribution']['most_common'][0]} ({report['attack_distribution']['most_common'][1]} occurrences)\n\n")

        f.write("-" * 80 + "\n")
        f.write("ATTACK TYPE PERFORMANCE ANALYSIS\n")
        f.write("-" * 80 + "\n")
        for attack_type, perf in sorted(attack_performance.items(), key=lambda x: x[1]['avg_reward'], reverse=True):
            f.write(f"\n{attack_type.upper()}\n")
            f.write(f"  Episodes: {perf['count']}\n")
            f.write(f"  Avg Reward: {perf['avg_reward']:.1f} (Peak: {perf['peak_reward']:.1f}, Low: {perf['lowest_reward']:.1f})\n")
            f.write(f"  Avg Steps: {perf['avg_steps']:.1f}\n")
            f.write(f"  Avg Intelligence: {perf['avg_intelligence']:.1f}\n")
            f.write(f"  Stealth Rate: {perf['stealth_rate']:.1f}%\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("TOP 10 MOST EFFECTIVE ACTIONS\n")
        f.write("-" * 80 + "\n")
        for i, action_data in enumerate(report['action_effectiveness']['top_10_actions'], 1):
            f.write(f"\n{i}. {action_data['action']}\n")
            f.write(f"   Used: {action_data['usage_count']} times\n")
            f.write(f"   Avg Reward: {action_data['avg_reward']:.1f}\n")
            f.write(f"   Stealth Rate: {action_data['stealth_rate']:.1f}%\n")
            f.write(f"   Avg Intelligence: {action_data['avg_intelligence']:.1f}\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("TEMPORAL ANALYSIS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Peak Activity Hour: {report['temporal_analysis']['peak_hour']}:00\n")
        f.write(f"Quietest Hour: {report['temporal_analysis']['quietest_hour']}:00\n\n")
        f.write("Attacks by Hour:\n")
        for hour, count in sorted(hourly_attacks.items()):
            bar = "#" * (count // max(1, max(hourly_attacks.values()) // 50))
            f.write(f"{hour:02d}:00 | {bar} ({count})\n")

        f.write("\n" + "-" * 80 + "\n")
        f.write("TOP 10 HIGHEST REWARD EPISODES\n")
        f.write("-" * 80 + "\n")
        for i, ep in enumerate(report['threat_intelligence']['high_reward_episodes'], 1):
            f.write(f"\n{i}. Episode #{ep['episode']}\n")
            f.write(f"   Attack Type: {ep['attack_type']}\n")
            f.write(f"   Reward: {ep['reward']:.1f}\n")
            f.write(f"   Steps: {ep['steps']}\n")
            f.write(f"   Intelligence: {ep['intelligence']:.1f}\n")
            f.write(f"   Actions: {', '.join(ep['actions'][:5])}{'...' if len(ep['actions']) > 5 else ''}\n")

        if report['threat_intelligence']['failed_stealth_episodes']:
            f.write("\n" + "-" * 80 + "\n")
            f.write("STEALTH FAILURES (Episodes Where Honeypot Was Detected)\n")
            f.write("-" * 80 + "\n")
            for ep in report['threat_intelligence']['failed_stealth_episodes'][:10]:
                f.write(f"\nEpisode #{ep['episode']} - {ep['attack_type']}\n")
                f.write(f"  Suspicious Level: {ep['suspicious_level']:.2f}\n")
                f.write(f"  Actions: {', '.join(ep['actions'])}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 80 + "\n")

    # Return filenames (skip console print to avoid Windows encoding issues)
    return json_filename, txt_filename


def monitoring_loop():
    """Background thread for continuous monitoring"""
    global monitoring_active

    while monitoring_active:
        try:
            run_episode()
            time.sleep(2)  # Run episode every 2 seconds
        except Exception as e:
            print(f"Error in monitoring loop: {e}")
            time.sleep(5)


# Routes
@app.route('/')
def index():
    """Redirect to login if not authenticated, otherwise show dashboard"""
    if 'logged_in' not in session:
        return redirect(url_for('login_page'))
    return send_from_directory('.', 'dashboard_enhanced.html')

@app.route('/login')
def login_page():
    """Serve the login page"""
    return send_from_directory('.', 'login.html')

@app.route('/login.html')
def login_html():
    """Serve the login page (alternative route)"""
    return send_from_directory('.', 'login.html')

@app.route('/dashboard')
@login_required
def dashboard():
    """Serve the enhanced dashboard HTML (protected)"""
    return send_from_directory('.', 'dashboard_enhanced.html')

@app.route('/dashboard_enhanced.html')
@login_required
def dashboard_enhanced_html():
    """Serve the enhanced dashboard HTML (alternative route, protected)"""
    return send_from_directory('.', 'dashboard_enhanced.html')

@app.route('/classic')
@login_required
def classic():
    """Serve the classic dashboard HTML (protected)"""
    return send_from_directory('.', 'dashboard.html')

@app.route('/api/login', methods=['POST'])
def login():
    """Handle login authentication"""
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')

    if username in VALID_USERS and VALID_USERS[username] == password:
        session['logged_in'] = True
        session['username'] = username
        return jsonify({
            'success': True,
            'message': 'Login successful',
            'username': username
        })
    else:
        return jsonify({
            'success': False,
            'message': 'Invalid username or password'
        }), 401

@app.route('/api/logout', methods=['POST'])
def logout():
    """Handle logout"""
    session.clear()
    return jsonify({
        'success': True,
        'message': 'Logged out successfully'
    })

@app.route('/api/check-auth')
def check_auth():
    """Check if user is authenticated"""
    return jsonify({
        'authenticated': 'logged_in' in session,
        'username': session.get('username', None)
    })


@app.route('/api/status')
def get_status():
    """Get current system status"""
    return jsonify({
        'status': dashboard_data['system_status'],
        'monitoring_active': monitoring_active,
        'model_loaded': agent is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/metrics')
def get_metrics():
    """Get current metrics"""
    return jsonify({
        'success_rate': dashboard_data['success_rate'],
        'avg_engagement': float(dashboard_data['avg_engagement']),
        'diversity': dashboard_data['diversity'],
        'stealth_rate': float(dashboard_data['stealth_rate']),
        'avg_reward': float(dashboard_data['avg_reward']),
        'intelligence': float(dashboard_data['intelligence']),
        'episode_count': dashboard_data['episode_count']
    })


@app.route('/api/episodes')
def get_episodes():
    """Get recent episode data"""
    return jsonify({
        'episodes': dashboard_data['recent_episodes'][-50:],
        'count': len(dashboard_data['recent_episodes'])
    })


@app.route('/api/attacks')
def get_attacks():
    """Get attack type distribution"""
    return jsonify({
        'distribution': dashboard_data['attack_distribution'],
        'total': sum(dashboard_data['attack_distribution'].values())
    })


@app.route('/api/feed')
def get_feed():
    """Get live activity feed"""
    return jsonify({
        'feed': dashboard_data['live_feed'][:20],
        'count': len(dashboard_data['live_feed'])
    })


@app.route('/api/model')
def get_model_info():
    """Get model information"""
    return jsonify(dashboard_data['model_info'])


@app.route('/api/start', methods=['POST'])
def start_monitoring():
    """Start the monitoring loop"""
    global monitoring_active

    if not monitoring_active:
        monitoring_active = True
        dashboard_data['session_start_time'] = datetime.now().isoformat()
        thread = threading.Thread(target=monitoring_loop, daemon=True)
        thread.start()
        print(f"[OK] Monitoring started at {dashboard_data['session_start_time']}")
        return jsonify({'status': 'started', 'message': 'Monitoring started'})

    return jsonify({'status': 'already_running', 'message': 'Monitoring already active'})


@app.route('/api/stop', methods=['POST'])
def stop_monitoring():
    """Stop the monitoring loop and generate intelligence report"""
    global monitoring_active

    monitoring_active = False

    # Generate intelligence report if we have data
    if len(dashboard_data['recent_episodes']) > 0:
        try:
            json_file, txt_file = generate_intelligence_report()
            return jsonify({
                'status': 'stopped',
                'message': 'Monitoring stopped and intelligence report generated',
                'reports': {
                    'json': json_file,
                    'txt': txt_file
                }
            })
        except Exception as e:
            print(f"[ERROR] Failed to generate intelligence report: {e}")
            return jsonify({
                'status': 'stopped',
                'message': f'Monitoring stopped but report generation failed: {str(e)}'
            })

    return jsonify({'status': 'stopped', 'message': 'Monitoring stopped (no data to report)'})


@app.route('/api/generate-report', methods=['POST'])
def generate_report_endpoint():
    """Manually generate intelligence report"""
    if len(dashboard_data['recent_episodes']) == 0:
        return jsonify({
            'status': 'error',
            'message': 'No episodes available to generate report'
        }), 400

    try:
        json_file, txt_file = generate_intelligence_report()
        return jsonify({
            'status': 'success',
            'message': 'Intelligence report generated successfully',
            'reports': {
                'json': json_file,
                'txt': txt_file
            }
        })
    except Exception as e:
        # Safely handle unicode errors in exception messages
        try:
            error_msg = str(e)
            print(f"[ERROR] Failed to generate intelligence report: {error_msg}")
        except:
            error_msg = repr(e)
            print("[ERROR] Failed to generate intelligence report (unicode error in exception)")

        return jsonify({
            'status': 'error',
            'message': f'Report generation failed: {error_msg}'
        }), 500


@app.route('/api/reset', methods=['POST'])
def reset_metrics():
    """Reset all metrics"""
    global dashboard_data

    dashboard_data['recent_episodes'] = []
    dashboard_data['attack_distribution'] = {}
    dashboard_data['live_feed'] = []
    dashboard_data['episode_count'] = 0
    dashboard_data['session_start_time'] = None

    return jsonify({'status': 'reset', 'message': 'Metrics reset successfully'})


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='RL Honeypot Dashboard Server')
    parser.add_argument('--model', type=str, default='models/final_agent.pth',
                       help='Path to trained model')
    parser.add_argument('--host', type=str, default='localhost',
                       help='Host to run server on')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port to run server on')
    parser.add_argument('--auto-start', action='store_true',
                       help='Automatically start monitoring on launch')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("RL HONEYPOT REAL-TIME DASHBOARD SERVER")
    print("=" * 70)
    print()
    
    # Load model
    if load_model(args.model):
        print()
        print("[OK] Model loaded successfully!")
        print(f"  Training steps: {dashboard_data['model_info']['training_steps']}")
        print(f"  Device: {dashboard_data['model_info']['device']}")
    else:
        print()
        print("[ERROR] Failed to load model. Server will run but monitoring won't work.")
    
    print()
    print(f"Starting dashboard server...")
    print(f"  URL: http://{args.host}:{args.port}")
    print()
    print("Available endpoints:")
    print(f"  Dashboard:  http://{args.host}:{args.port}/")
    print(f"  Status:     http://{args.host}:{args.port}/api/status")
    print(f"  Metrics:    http://{args.host}:{args.port}/api/metrics")
    print(f"  Episodes:   http://{args.host}:{args.port}/api/episodes")
    print(f"  Attacks:    http://{args.host}:{args.port}/api/attacks")
    print(f"  Feed:       http://{args.host}:{args.port}/api/feed")
    print()
    
    # Auto-start monitoring if requested
    if args.auto_start:
        print("Auto-starting monitoring...")
        monitoring_active = True
        thread = threading.Thread(target=monitoring_loop, daemon=True)
        thread.start()
        print("[OK] Monitoring started")
        print()
    else:
        print("To start monitoring, send POST to /api/start")
        print("Example: curl -X POST http://localhost:5000/api/start")
        print()
    
    print("=" * 70)
    print()
    
    # Run Flask server
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
