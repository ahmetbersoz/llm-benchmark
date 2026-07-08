"""Configuration loading.

Reads the YAML config file and applies the OLLAMA_HOST environment override.
"""

import os

import yaml


def _normalize_host(host):
    """Ensure the host has a scheme and no trailing slash.

    Accepts values like "localhost:11434" or "http://127.0.0.1:11434".
    """
    host = str(host).strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/")


def load_config(path="config.yaml"):
    """Load the YAML config and apply environment overrides.

    The OLLAMA_HOST environment variable, if set, takes precedence over the
    `ollama.host` value from the file.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg.setdefault("ollama", {})
    env_host = os.environ.get("OLLAMA_HOST")
    if env_host:
        cfg["ollama"]["host"] = _normalize_host(env_host)
    else:
        cfg["ollama"]["host"] = _normalize_host(
            cfg["ollama"].get("host", "http://localhost:11434")
        )

    return cfg
