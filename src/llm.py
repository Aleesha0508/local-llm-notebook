import json
import requests
from config import OLLAMA_URL, LLM_MODEL, NUM_CTX, TEMPERATURE


def _payload(messages: list[dict], stream: bool) -> dict:
    return {"model": LLM_MODEL, "messages": messages, "stream": stream,
            "options": {"temperature": TEMPERATURE, "num_ctx": NUM_CTX}}


def chat(messages: list[dict]) -> str:
    """Single blocking call to the local model."""
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=_payload(messages, False), timeout=300)
        r.raise_for_status()
    except requests.ConnectionError:
        raise RuntimeError("Can't reach Ollama. Is it running? (`ollama serve`)")
    except requests.HTTPError as e:
        raise RuntimeError(f"Ollama error: {e.response.text}")
    return r.json()["message"]["content"].strip()


def chat_stream(messages: list[dict]):
    """Yield tokens as they're generated (used by the UI later)."""
    with requests.post(f"{OLLAMA_URL}/api/chat", json=_payload(messages, True),
                       stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                yield json.loads(line).get("message", {}).get("content", "")