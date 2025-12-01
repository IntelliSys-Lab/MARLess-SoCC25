"""Environment factory for creating RL environments."""
from argparse import Namespace
from typing import Any, Callable

from pettingzoo.mpe import simple_adversary_v3, simple_speaker_listener_v4, simple_spread_v3

EnvCreator = Callable[[], Any]

SUPPORTED_ENVIRONMENTS = ['simple_adversary', 'simple_speaker_listener', 'simple_spread', 'smac']


def get_env_creator(args: Namespace) -> EnvCreator:
    env_name = args.env
    num_agents = args.num_agents

    if env_name == 'simple_adversary':
        if args.parallel:
            def env_creator() -> Any:
                return simple_adversary_v3.parallel_env(N=num_agents)
        else:
            def env_creator() -> Any:
                return simple_adversary_v3.env(N=num_agents)
    elif env_name == 'simple_speaker_listener':
        def env_creator() -> Any:
            return simple_speaker_listener_v4.env()
    elif env_name == 'simple_spread':
        if args.parallel:
            def env_creator() -> Any:
                return simple_spread_v3.parallel_env(N=num_agents)
        else:
            def env_creator() -> Any:
                return simple_spread_v3.env(N=num_agents)
    elif env_name == 'smac':
        from marless.environments.smac2 import RLlibSMAC
        def env_creator() -> Any:
            return RLlibSMAC(map_name=args.task)
    else:
        raise ValueError(f"Unknown environment: {env_name}. Supported: {SUPPORTED_ENVIRONMENTS}")

    return env_creator
