"""Algorithm factory for creating RL algorithms."""
from argparse import Namespace
import random
from typing import Any, Callable

from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.dqn.dqn import DQNConfig
from ray.rllib.env.env_runner import EnvRunner
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.policy import PolicySpec

from marless.centralized_value.models import JointQMLP
from marless_experiments.config import (
    NETWORK_HIDDEN_SIZES_DEFAULT,
    NETWORK_HIDDEN_SIZES_SMAC,
    REPLAY_BUFFER_CAPACITY_DEFAULT,
    REPLAY_BUFFER_CAPACITY_SMAC,
    REPLAY_BUFFER_CAPACITY_VDN,
    REPLAY_BUFFER_ALPHA,
    REPLAY_BUFFER_BETA,
)

SUPPORTED_ALGORITHMS = ['PPO', 'DQN', 'MAPPO', 'VDN']

EnvCreator = Callable[[], Any]


def _get_network_hidden_sizes(env_name: str) -> list[int]:
    return NETWORK_HIDDEN_SIZES_SMAC if env_name == 'smac' else NETWORK_HIDDEN_SIZES_DEFAULT


def _get_replay_buffer_capacity(env_name: str) -> int:
    return REPLAY_BUFFER_CAPACITY_SMAC if env_name == 'smac' else REPLAY_BUFFER_CAPACITY_DEFAULT


def _build_ppo_algo(args: Namespace, policies: dict, mapping_fn: list, env_creator: EnvCreator) -> Algorithm:
    config = (
        PPOConfig()
        .environment("mpe")
        .env_runners(
            batch_mode="complete_episodes",
            num_env_runners=args.num_actors
        )
        .framework("torch")
        .training(
            model={"fcnet_hiddens": _get_network_hidden_sizes(args.env)},
            lr=float(args.lr)
        )
        .evaluation(
            evaluation_num_env_runners=1,
            evaluation_duration=100
        )
        .multi_agent(
            policies=policies,
            policy_mapping_fn=mapping_fn[0]
        )
    )
    if args.env == 'smac':
        config.marless_config['using_smac'] = True
        config.marless_config['env_info'] = env_creator().get_env_info()
    else:
        config.marless_config['using_smac'] = False
    if args.num_gpus:
        config.resources(num_gpus=args.num_gpus)
    config.simple_optimizer = False
    return config.build()


def _build_dqn_algo(args: Namespace, policies: dict, mapping_fn: list) -> Algorithm:
    config = (
        DQNConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment("mpe")
        .env_runners(
            batch_mode="complete_episodes",
            num_env_runners=args.num_actors
        )
        .framework("torch")
        .training(
            model={"fcnet_hiddens": _get_network_hidden_sizes(args.env)},
            lr=float(args.lr),
            replay_buffer_config={
                "type": 'MultiAgentPrioritizedReplayBuffer',
                "capacity": _get_replay_buffer_capacity(args.env),
                "alpha": REPLAY_BUFFER_ALPHA,
                "beta": REPLAY_BUFFER_BETA,
            }
        )
        .multi_agent(
            policies=policies,
            policy_mapping_fn=mapping_fn[0]
        )
    )
    config.marless_config['using_smac'] = args.env == 'smac'
    config.model['custom_model_config']['using_DQN'] = True
    if args.num_gpus:
        config.resources(num_gpus=args.num_gpus)
    return config.build()


def _build_mappo_algo(args: Namespace, policies: dict, mapping_fn: list) -> Algorithm:
    from marless.centralized_critic import TorchCentralizedCriticModel, CentralizedCritic
    ModelCatalog.register_custom_model("cc_model", TorchCentralizedCriticModel)

    config = (
        PPOConfig()
        .environment("mpe")
        .env_runners(
            batch_mode="complete_episodes",
            num_env_runners=args.num_actors
        )
        .framework("torch")
        .training(
            model={
                "custom_model": "cc_model",
                "fcnet_hiddens": _get_network_hidden_sizes(args.env)
            },
            lr=float(args.lr)
        )
        .evaluation(evaluation_num_env_runners=1)
        .multi_agent(
            policies=policies,
            policy_mapping_fn=mapping_fn[0]
        )
    )
    config.simple_optimizer = False
    config.marless_config['using_smac'] = args.env == 'smac'
    return CentralizedCritic(config)


def _build_vdn_algo(args: Namespace, policies: dict, mapping_fn: list) -> Algorithm:
    ModelCatalog.register_custom_model("jointq_model", JointQMLP)

    config = (
        DQNConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment("mpe")
        .env_runners(
            batch_mode="complete_episodes",
            num_env_runners=args.num_actors
        )
        .framework("torch")
        .training(
            model={
                "custom_model": "jointq_model",
                "custom_model_config": {
                    "model_arch_args": {
                        "core_arch": "mlp",
                        "encode_layer": "128-256",
                        "fc_layer": 2,
                        "hidden_state_size": 256
                    },
                    "num_agents": args.num_agents,
                    "mixer": "vdn",
                    "optimizer": "rmsprop",
                }
            },
            lr=float(args.lr),
            replay_buffer_config={
                "type": 'MultiAgentPrioritizedReplayBuffer',
                "capacity": REPLAY_BUFFER_CAPACITY_VDN,
                "alpha": REPLAY_BUFFER_ALPHA,
                "beta": REPLAY_BUFFER_BETA,
            },
        )
        .evaluation(evaluation_num_env_runners=1)
        .multi_agent(
            policies=policies,
            policy_mapping_fn=mapping_fn[0]
        )
    )
    config.marless_config['using_smac'] = args.env == 'smac'
    config.marless_config['using_vdn'] = True
    return config.build()


def _load_from_checkpoint(
    args: Namespace,
    policies: dict[str, PolicySpec],
    policy_to_agent: dict[str, list],
    mapping_fn: list
) -> Algorithm:
    print('Loading checkpoint')
    algo = Algorithm.from_checkpoint(args.from_checkpoint)
    print('Done.')

    for policy_id in policies.keys():
        if not algo.get_policy(policy_id=policy_id):
            existing_related_policies = [
                agent + '_policy'
                for agent in policy_to_agent[policy_id]
                if algo.get_policy(policy_id=agent + '_policy')
            ]
            if len(existing_related_policies) > 0:
                print(f'Picking {policy_id} from {existing_related_policies}...')
                choice = random.choice(existing_related_policies)
                print(f'{choice} was selected.')
                policies[policy_id] = algo.get_policy(choice)
            algo.add_policy(policy_id=policy_id, policy=policies[policy_id])

    policies_to_train = list(policies.keys())

    def update_policy_mapping_fn(env_runner: EnvRunner):
        env_runner.set_policy_mapping_fn(mapping_fn[0])
        env_runner.set_is_policy_to_train(policies_to_train)

    print(algo.env_runner_group.foreach_worker(
        func=update_policy_mapping_fn, local_env_runner=True))

    return algo


def get_algo(
    args: Namespace,
    mapping_fn: list,
    policies: dict[str, PolicySpec],
    policy_to_agent: dict[str, list],
    env_creator: EnvCreator = None
) -> Algorithm:
    if args.from_checkpoint:
        algo = _load_from_checkpoint(args, policies, policy_to_agent, mapping_fn)
    elif args.algo == 'PPO':
        algo = _build_ppo_algo(args, policies, mapping_fn, env_creator)
    elif args.algo == 'DQN':
        algo = _build_dqn_algo(args, policies, mapping_fn)
    elif args.algo == 'MAPPO':
        algo = _build_mappo_algo(args, policies, mapping_fn)
    elif args.algo == 'VDN':
        algo = _build_vdn_algo(args, policies, mapping_fn)
    else:
        raise ValueError(f"Unknown algorithm: {args.algo}. Supported: {SUPPORTED_ALGORITHMS}")

    algo.agent_learners = {}
    return algo
