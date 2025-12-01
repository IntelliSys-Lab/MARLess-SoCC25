"""Policy mapping functions for multi-agent reinforcement learning."""
from typing import Any, Callable, Optional

PolicyMappingFn = Callable[[str, Optional[Any], Optional[Any]], str]


def no_sharing_fn(agent_id: str, episode: Optional[Any] = None, worker: Optional[Any] = None) -> str:
    return f"{agent_id}_policy"


def static_sharing_fn(agent_id: str, episode: Optional[Any] = None, worker: Optional[Any] = None) -> str:
    prefix = agent_id.split("_")[0]
    return f"{prefix}_sharing_policy"


def get_policy_mapping_fn(env: Any, env_name: str, mode: str) -> list[PolicyMappingFn]:
    result: list[PolicyMappingFn] = []

    if mode in ("dynamic_sharing", "test"):
        result.append(no_sharing_fn)

    if mode == "no_sharing":
        result.append(no_sharing_fn)
    elif mode in ("static_sharing", "dynamic_sharing", "test"):
        result.append(static_sharing_fn)
    elif mode in ("selective_sharing", "dynamic_selective_sharing"):
        from marless.parameter_sharing import get_selective_sharing_fn
        result.append(get_selective_sharing_fn(env))
    else:
        raise ValueError(f"Unknown sharing mode: {mode}")

    return result
