import os


def get_env(name: str, default: str | None = None) -> str | None:
    """Read an env var, stripping inline '# comment' tails (compose env_file style)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.split("#", 1)[0].strip()
    return value or default
