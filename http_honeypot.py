"""HTTP honeypot service with RL-controlled dynamic responses."""
import json
import time
import os
import threading
from datetime import datetime
from flask import Flask, request, jsonify, make_response


def create_http_honeypot(log_path: str = "logs/http_honeypot.json",
                          host: str = "0.0.0.0", port: int = 8080):
    """
    Create the HTTP honeypot Flask app.

    Pages:
        /           Corporate intranet homepage
        /login      Employee login form
        /admin      Admin panel (fake)
        /search     Search with injectable parameter
        /<any>      Catch-all for scanners

    Internal:
        /_control/set_action   Set per-IP RL action (called by ActionExecutor)

    Returns:
        (app, host, port) tuple
    """
    app = Flask(__name__)

    # Per-IP action state (set by ActionExecutor via /_control/set_action)
    ip_actions: dict = {}
    ip_actions_lock = threading.Lock()

    # Ensure log directory exists
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    def log_request(extra: dict = None):
        """Log every request to JSON-lines file."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'timestamp_epoch': time.time(),
            'remote_ip': request.remote_addr,
            'src_ip': request.remote_addr,
            'method': request.method,
            'path': request.path,
            'query_string': request.query_string.decode('utf-8', errors='replace'),
            'headers': dict(request.headers),
            'body': request.get_data(as_text=True)[:4096],
            'user_agent': request.headers.get('User-Agent', ''),
        }
        if extra:
            entry.update(extra)

        try:
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry) + '\n')
        except OSError as e:
            print(f"[HTTP Honeypot] Log write error: {e}")

    def get_action_for_ip(ip: str) -> dict:
        """Get the current RL-commanded action for this IP."""
        with ip_actions_lock:
            return ip_actions.get(ip, {'action': 'respond_realistic', 'action_idx': 0})

    def apply_action_modifiers(response, ip: str):
        """Modify response based on RL action."""
        action_info = get_action_for_ip(ip)
        action = action_info.get('action', 'respond_realistic')

        if action == 'delay_response':
            time.sleep(2.0)
        elif action == 'block':
            return make_response('', 403)

        return response

    # ─── Control endpoint (internal, called by ActionExecutor) ───

    @app.route('/_control/set_action', methods=['POST'])
    def set_action():
        data = request.get_json()
        ip = data.get('ip', '')
        with ip_actions_lock:
            ip_actions[ip] = data
        return jsonify({'status': 'ok'})

    @app.route('/_control/status')
    def control_status():
        with ip_actions_lock:
            return jsonify({
                'active_actions': len(ip_actions),
                'ips': list(ip_actions.keys()),
            })

    # ─── Honeypot pages ───

    @app.route('/')
    def index():
        log_request()
        action = get_action_for_ip(request.remote_addr)

        if action.get('action') == 'fake_error':
            resp = make_response("Internal Server Error", 500)
            return apply_action_modifiers(resp, request.remote_addr)

        html = """<!DOCTYPE html>
<html><head><title>ACME Corp - Intranet Portal</title></head>
<body>
<h1>Welcome to ACME Corp Intranet</h1>
<p>Internal use only. Unauthorized access is prohibited.</p>
<nav>
    <ul>
        <li><a href="/login">Employee Login</a></li>
        <li><a href="/admin">Admin Panel</a></li>
        <li><a href="/search">Document Search</a></li>
        <li><a href="/api/v1/status">API Status</a></li>
    </ul>
</nav>
<footer>
    <p>ACME Corp &copy; 2024 | Powered by Apache/2.4.41 (Ubuntu)</p>
    <!-- TODO: Remove debug info before production -->
    <!-- Server: Ubuntu 20.04 | PHP 7.4 | MySQL 8.0 -->
</footer>
</body></html>"""
        resp = make_response(html)
        resp.headers['Server'] = 'Apache/2.4.41 (Ubuntu)'
        resp.headers['X-Powered-By'] = 'PHP/7.4.3'
        return apply_action_modifiers(resp, request.remote_addr)

    @app.route('/login', methods=['GET', 'POST'])
    def login():
        log_request()
        action = get_action_for_ip(request.remote_addr)

        if request.method == 'POST':
            username = request.form.get('username', request.get_json(silent=True) or {}).get('username', '') if request.is_json else request.form.get('username', '')
            log_request({'login_attempt': True, 'username': username})

            if action.get('action') == 'fake_data':
                html = """<!DOCTYPE html>
<html><body>
<h1>Welcome back, admin</h1>
<p>Last login: 2024-01-15 03:22:11 from 10.0.0.1</p>
<ul>
    <li><a href="/admin/dashboard">Dashboard</a></li>
    <li><a href="/admin/users">User Management</a></li>
    <li><a href="/admin/config">Configuration</a></li>
</ul>
</body></html>"""
                resp = make_response(html)
            elif action.get('action') == 'fake_error':
                resp = make_response("Database connection failed: SQLSTATE[HY000] [2002]", 503)
            else:
                resp = make_response("""<!DOCTYPE html>
<html><body><p>Invalid credentials. <a href="/login">Try again</a></p></body></html>""", 401)

            return apply_action_modifiers(resp, request.remote_addr)

        html = """<!DOCTYPE html>
<html><head><title>Employee Login - ACME Corp</title></head>
<body>
<h2>Employee Login</h2>
<form method="POST" action="/login">
    <label>Username:</label><br>
    <input type="text" name="username"><br><br>
    <label>Password:</label><br>
    <input type="password" name="password"><br><br>
    <input type="submit" value="Login">
</form>
<p><small>Forgot password? Contact IT: admin@acme-corp.local</small></p>
</body></html>"""
        resp = make_response(html)
        resp.headers['Server'] = 'Apache/2.4.41 (Ubuntu)'
        return apply_action_modifiers(resp, request.remote_addr)

    @app.route('/admin', defaults={'path': ''})
    @app.route('/admin/<path:path>')
    def admin(path):
        log_request()
        action = get_action_for_ip(request.remote_addr)

        if action.get('action') == 'redirect_deep':
            html = """<!DOCTYPE html>
<html><body>
<h1>Admin Panel</h1>
<ul>
    <li><a href="/admin/users">User Management (47 users)</a></li>
    <li><a href="/admin/config">System Configuration</a></li>
    <li><a href="/admin/logs">Audit Logs</a></li>
    <li><a href="/admin/database">Database Browser</a></li>
    <li><a href="/admin/backup">Backup Management</a></li>
    <li><a href="/admin/api-keys">API Key Management</a></li>
    <li><a href="/admin/cron">Scheduled Tasks</a></li>
</ul>
</body></html>"""
        elif action.get('action') == 'fake_data':
            html = """<!DOCTYPE html>
<html><body>
<h1>Admin Panel - System Overview</h1>
<pre>
Active Users: admin, john.doe, jane.smith, db_backup, svc_account
Last Login: 2024-01-15 03:22:11 from 10.0.0.1
Server: production-web-01.acme-corp.local
DB Host: 10.0.1.50:3306
DB User: app_readonly
Redis: 10.0.1.51:6379
AWS Region: us-east-1
S3 Bucket: acme-backups-prod
</pre>
</body></html>"""
        elif action.get('action') == 'fake_error':
            return apply_action_modifiers(
                make_response("Access Denied: Insufficient privileges", 403),
                request.remote_addr)
        else:
            html = '<html><body><h2>403 Forbidden</h2><p>Authentication required.</p></body></html>'

        resp = make_response(html)
        resp.headers['Server'] = 'Apache/2.4.41 (Ubuntu)'
        return apply_action_modifiers(resp, request.remote_addr)

    @app.route('/search')
    def search():
        log_request()
        action = get_action_for_ip(request.remote_addr)
        q = request.args.get('q', '')

        if action.get('action') == 'fake_data' and q:
            html = f"""<!DOCTYPE html>
<html><body>
<h2>Search Results for: {q}</h2>
<p>Found 3 results in document archive</p>
<ul>
    <li><a href="/docs/config.php">config.php</a> - /var/www/html/config.php (4.2KB)</li>
    <li><a href="/docs/database.sql">database.sql</a> - /backup/database_2024.sql (128MB)</li>
    <li><a href="/docs/users.csv">users.csv</a> - /data/exports/users.csv (2.1MB)</li>
</ul>
</body></html>"""
        elif action.get('action') == 'fake_error':
            # Intentionally looks like a real SQL error
            resp = make_response(
                f"Warning: mysql_query(): You have an error in your SQL syntax near '{q[:30]}' at line 1",
                500)
            return apply_action_modifiers(resp, request.remote_addr)
        else:
            html = """<!DOCTYPE html>
<html><body>
<h2>Document Search</h2>
<form action="/search">
    <input name="q" placeholder="Search documents...">
    <input type="submit" value="Search">
</form>
</body></html>"""

        resp = make_response(html)
        resp.headers['Server'] = 'Apache/2.4.41 (Ubuntu)'
        return apply_action_modifiers(resp, request.remote_addr)

    @app.route('/api/v1/status')
    def api_status():
        log_request()
        action = get_action_for_ip(request.remote_addr)

        if action.get('action') == 'fake_data':
            return jsonify({
                'status': 'operational',
                'version': '2.3.1',
                'database': 'connected',
                'cache': 'redis://10.0.1.51:6379',
                'uptime': '47d 12h 33m',
                'endpoints': ['/api/v1/users', '/api/v1/orders', '/api/v1/config'],
            })
        elif action.get('action') == 'fake_error':
            return jsonify({'error': 'Service temporarily unavailable'}), 503

        return jsonify({'status': 'ok', 'auth': 'required'})

    @app.route('/robots.txt')
    def robots():
        log_request()
        # Intentionally "disallow" interesting paths to attract scanners
        return make_response(
            "User-agent: *\n"
            "Disallow: /admin/\n"
            "Disallow: /backup/\n"
            "Disallow: /config/\n"
            "Disallow: /api/v1/\n"
            "Disallow: /phpmyadmin/\n",
            200, {'Content-Type': 'text/plain'})

    @app.route('/.env')
    def env_file():
        """Fake .env file — a common target for scanners."""
        log_request()
        action = get_action_for_ip(request.remote_addr)

        if action.get('action') == 'fake_data':
            return make_response(
                "APP_NAME=AcmeCorp\n"
                "APP_ENV=production\n"
                "DB_HOST=10.0.1.50\n"
                "DB_PORT=3306\n"
                "DB_DATABASE=acme_production\n"
                "DB_USERNAME=app_user\n"
                "DB_PASSWORD=Pr0d_DB_2024!@#\n"
                "REDIS_HOST=10.0.1.51\n"
                "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\n"
                "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/fake\n",
                200, {'Content-Type': 'text/plain'})

        return make_response("Not Found", 404)

    # Catch-all for any other path
    @app.route('/<path:path>', methods=['GET', 'POST', 'PUT', 'DELETE'])
    def catch_all(path):
        log_request()
        action = get_action_for_ip(request.remote_addr)

        if action.get('action') == 'fake_error':
            return apply_action_modifiers(
                make_response("Not Found", 404), request.remote_addr)
        elif action.get('action') == 'redirect_deep':
            html = f"""<html><body>
<h2>Directory listing for /{path}</h2>
<ul>
    <li><a href="/{path}/config">config/</a></li>
    <li><a href="/{path}/data">data/</a></li>
    <li><a href="/{path}/backup">backup/</a></li>
    <li><a href="/{path}/logs">logs/</a></li>
</ul>
</body></html>"""
            return apply_action_modifiers(
                make_response(html), request.remote_addr)
        elif action.get('action') == 'fake_data':
            return apply_action_modifiers(
                make_response(f"<html><body><pre>Index of /{path}\nSize: 4096\n"
                              f"Modified: 2024-01-10 08:15:22</pre></body></html>"),
                request.remote_addr)

        return apply_action_modifiers(
            make_response("Not Found", 404), request.remote_addr)

    return app, host, port


if __name__ == '__main__':
    app, host, port = create_http_honeypot()
    print(f"[HTTP Honeypot] Starting on {host}:{port}")
    print(f"[HTTP Honeypot] Pages: /, /login, /admin, /search, /api/v1/status")
    print(f"[HTTP Honeypot] Control: /_control/set_action, /_control/status")
    app.run(host=host, port=port, debug=False, threaded=True)
