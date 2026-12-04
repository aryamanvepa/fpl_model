"""Two interchangeable LLM backends for Model 4's synthesis step: a local
Ollama model (free, private, needs Ollama installed and running) and a cloud
Anthropic model (needs ANTHROPIC_API_KEY). Both expose the same
`synthesize(prompt) -> str` shape so the rest of the pipeline doesn't care
which one produced the answer. Plain `requests` calls, no SDK dependency.
"""

import os

import requests

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")


def call_ollama(prompt: str, model: str = OLLAMA_MODEL, host: str = OLLAMA_HOST, timeout: int = 180) -> str:
    try:
        resp = requests.post(
            f"{host}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=timeout,
        )
    except requests.ConnectionError as e:
        raise RuntimeError(
            f"Couldn't reach Ollama at {host}. Is it installed and running? "
            f"(`ollama serve`, and `ollama pull {model}` if you haven't already)"
        ) from e
    resp.raise_for_status()
    return resp.json()["response"]


def call_anthropic(prompt: str, model: str = ANTHROPIC_MODEL, api_key: str | None = None, timeout: int = 120) -> str:
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Export it in your environment to use the cloud backend."
        )
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["content"][0]["text"]


BACKENDS = {"ollama": call_ollama, "anthropic": call_anthropic}


def get_backend(name: str):
    if name not in BACKENDS:
        raise ValueError(f"Unknown backend '{name}'. Choose one of: {list(BACKENDS)}")
    return BACKENDS[name]


def ollama_reachable(host: str = OLLAMA_HOST, timeout: float = 3) -> bool:
    try:
        requests.get(f"{host}/api/tags", timeout=timeout).raise_for_status()
        return True
    except requests.RequestException:
        return False


def resolve_backend(preference: str | None = None) -> str | None:
    """Pick Model 4's LLM backend for an unattended run.

    `preference` (or the FPL_LLM_BACKEND env var) may be "anthropic",
    "ollama", "none", or "auto" (the default): the cloud API when
    ANTHROPIC_API_KEY is set, else a local Ollama if one answers, else None,
    meaning no live review this run. A CI runner has no Ollama, so "auto"
    there means "Anthropic if a key was provided, otherwise skip Model 4's
    LLM call" rather than waiting on a connection that can't succeed."""
    choice = (preference or os.environ.get("FPL_LLM_BACKEND") or "auto").strip().lower()
    if choice == "none":
        return None
    if choice in BACKENDS:
        return choice
    if choice != "auto":
        raise ValueError(f"Unknown FPL_LLM_BACKEND '{choice}'. Use auto, none, or one of: {list(BACKENDS)}")
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if ollama_reachable():
        return "ollama"
    return None
