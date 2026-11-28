"""Approved chat model IDs and their exact provider targets.

Only add model IDs after provider, pricing, and budget review.
"""
_CHAT_MODEL_TARGETS = {
    "openai/chatgpt": ("openai", "gpt-6-luna"),
    "gpt-6-luna": ("openai", "gpt-6-luna"),
    "openai/gpt-oss-120b": ("groq", "openai/gpt-oss-120b"),
    "gemini": ("gemini", "models/gemini-2.5-flash"),
    "models/gemini-2.5-flash": ("gemini", "models/gemini-2.5-flash"),
}
ALLOWED_CHAT_MODELS = frozenset(_CHAT_MODEL_TARGETS)


def normalize_allowed_model(value):
    if not isinstance(value, str):
        raise ValueError("Invalid AI model configuration.")
    normalized = value.strip().lower()
    if normalized not in ALLOWED_CHAT_MODELS:
        raise ValueError("The selected AI model is not permitted.")
    return normalized


def resolve_chat_model(value):
    return _CHAT_MODEL_TARGETS[normalize_allowed_model(value)]
