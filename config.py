"""Configuration for simulated and real honeypot modes."""
import os
from dataclasses import dataclass, field


@dataclass
class CowrieConfig:
    log_path: str = "/home/cowrie/cowrie-git/var/log/cowrie/cowrie.json"
    host: str = "0.0.0.0"
    ssh_port: int = 2222
    fake_fs_root: str = "/home/cowrie/cowrie-git/honeyfs"


@dataclass
class HTTPHoneypotConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    log_path: str = "logs/http_honeypot.json"


@dataclass
class SessionConfig:
    timeout_seconds: float = 300.0
    max_session_duration: float = 3600.0
    min_events_for_episode: int = 3


@dataclass
class TrainingConfig:
    model_path: str = "models/best_agent.pth"
    online_lr: float = 0.0001
    mixed_replay_ratio: float = 0.3
    checkpoint_interval: int = 50
    eval_interval: int = 25


@dataclass
class HoneypotConfig:
    mode: str = "simulated"
    cowrie: CowrieConfig = field(default_factory=CowrieConfig)
    http_honeypot: HTTPHoneypotConfig = field(default_factory=HTTPHoneypotConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    dashboard_host: str = "localhost"
    dashboard_port: int = 5000
    lab_network: str = "192.168.56.0/24"

    @classmethod
    def from_env(cls) -> "HoneypotConfig":
        """Override defaults with environment variables where set."""
        config = cls()
        config.mode = os.environ.get("HONEYPOT_MODE", config.mode)
        config.cowrie.log_path = os.environ.get("COWRIE_LOG_PATH", config.cowrie.log_path)
        config.http_honeypot.port = int(os.environ.get("HTTP_HONEYPOT_PORT", str(config.http_honeypot.port)))
        config.http_honeypot.log_path = os.environ.get("HTTP_LOG_PATH", config.http_honeypot.log_path)
        config.training.model_path = os.environ.get("MODEL_PATH", config.training.model_path)
        config.dashboard_host = os.environ.get("DASHBOARD_HOST", config.dashboard_host)
        config.dashboard_port = int(os.environ.get("DASHBOARD_PORT", str(config.dashboard_port)))
        return config


if __name__ == '__main__':
    config = HoneypotConfig.from_env()
    print(f"Mode: {config.mode}")
    print(f"Cowrie log: {config.cowrie.log_path}")
    print(f"HTTP port: {config.http_honeypot.port}")
    print(f"Session timeout: {config.session.timeout_seconds}s")
    print(f"Model path: {config.training.model_path}")
    print("[OK] Config loaded successfully")
