# @OldAPIStack

# ***********************************************************************************
# IMPORTANT NOTE: This script uses the old API stack and will soon be replaced by
# `ray.rllib.examples.multi_agent.pettingzoo_shared_value_function.py`!
# ***********************************************************************************

"""An example of customizing PPO to leverage a centralized critic.

Here the model and policy are hard-coded to implement a centralized critic
for TwoStepGame, but you can adapt this for your own use cases.

Compared to simply running `rllib/examples/two_step_game.py --run=PPO`,
this centralized critic version reaches vf_explained_variance=1.0 more stably
since it takes into account the opponent actions as well as the policy's.
Note that this is also using two independent policies instead of weight-sharing
with one.

See also: centralized_critic_2.py for a simpler approach that instead
modifies the environment.
"""

import argparse
import json
import time
from gymnasium.spaces import Discrete
from marless.storage import get_redis_connection
import numpy as np
import os
from datetime import datetime

import ray
from ray import air, tune
from ray.air.constants import TRAINING_ITERATION
from ray.rllib.algorithms.ppo.ppo import PPO, PPOConfig
from ray.rllib.algorithms.ppo.ppo_tf_policy import (
    PPOTF1Policy,
    PPOTF2Policy,
)
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
from ray.rllib.evaluation.postprocessing import compute_advantages, Postprocessing
from ray.rllib.examples.envs.classes.two_step_game import TwoStepGame
from ray.rllib.examples._old_api_stack.models.centralized_critic_models import (
    CentralizedCriticModel,
    TorchCentralizedCriticModel,
)
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.policy import PolicySpec
from ray.rllib.policy.sample_batch import SampleBatch
from ray.rllib.utils.annotations import override
from ray.rllib.utils.framework import try_import_tf, try_import_torch
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EPISODE_RETURN_MEAN,
    NUM_ENV_STEPS_SAMPLED_LIFETIME,
)
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.utils.test_utils import check_learning_achieved
from ray.rllib.utils.tf_utils import explained_variance, make_tf_callable
from ray.rllib.utils.torch_utils import convert_to_torch_tensor
from ray.tune.registry import register_env

tf1, tf, tfv = try_import_tf()
torch, nn = try_import_torch()

OPPONENT_OBS = "opponent_obs"
OPPONENT_ACTION = "opponent_action"

parser = argparse.ArgumentParser()
parser.add_argument(
    "--framework",
    choices=["tf", "tf2", "torch"],
    default="torch",
    help="The DL framework specifier.",
)
parser.add_argument(
    "--as-test",
    action="store_true",
    help="Whether this script should be run as a test: --stop-reward must "
    "be achieved within --stop-timesteps AND --stop-iters.",
)
parser.add_argument(
    "--stop-iters", type=int, default=100, help="Number of iterations to train."
)
parser.add_argument(
    "--stop-timesteps", type=int, default=100000, help="Number of timesteps to train."
)
parser.add_argument(
    "--stop-reward", type=float, default=7.99, help="Reward at which we stop training."
)


class CentralizedValueMixin:
    """Add method to evaluate the central value function from the model."""

    def __init__(self):
        if self.config["framework"] != "torch":
            self.compute_central_vf = make_tf_callable(self.get_session())(
                self.model.central_value_function
            )
        else:
            self.compute_central_vf = self.model.central_value_function


# Grabs the opponent obs/act and includes it in the experience train_batch,
# and computes GAE using the central vf predictions.
def centralized_critic_postprocessing(
    policy, sample_batch, other_agent_batches=None, episode=None
):
    pytorch = policy.config["framework"] == "torch"
    if (pytorch and hasattr(policy, "compute_central_vf")) or (
        not pytorch and policy.loss_initialized()
    ):
        assert other_agent_batches is not None
        if policy.config["enable_connectors"]:
            opponent_batch_list = [_[2] for _ in list(other_agent_batches.values())]
        else:
            opponent_batch_list = [_[1] for _ in list(other_agent_batches.values())]

        def reshape_if_needed(array):
            if array.ndim == 1:
                return array[:, np.newaxis]  # e.g., Reshape (25,) to (25, 1)
            return array

        # Extract observations and actions from each opponent batch
        all_opponent_obs = [opponent_batch[SampleBatch.CUR_OBS]
                            for opponent_batch in opponent_batch_list]
        all_opponent_actions = [opponent_batch[SampleBatch.ACTIONS]
                                for opponent_batch in opponent_batch_list]

        if policy.config['marless_config']['using_smac']:
            # Determine the minimum length across all agent batches
            min_length = min(
                [len(obs) for obs in all_opponent_obs] + [len(sample_batch[SampleBatch.CUR_OBS])]
            )

            # Slice each batch to the minimum length using the slice method
            all_opponent_obs = [reshape_if_needed(opponent_batch.slice(0, min_length)[SampleBatch.CUR_OBS])
                                for opponent_batch in opponent_batch_list]
            all_opponent_actions = [reshape_if_needed(opponent_batch.slice(0, min_length)[SampleBatch.ACTIONS])
                                    for opponent_batch in opponent_batch_list]

            # Slice the sample batch to the minimum length
            sample_batch = sample_batch.slice(0, min_length)
        else:
            print('using concatenated batch')
            all_opponent_obs = [reshape_if_needed(opponent_batch[SampleBatch.CUR_OBS])
                                for opponent_batch in opponent_batch_list]
            all_opponent_actions = [reshape_if_needed(opponent_batch[SampleBatch.ACTIONS])
                                    for opponent_batch in opponent_batch_list]

        # Concatenate the lists along the first axis (batch dimension)
        concatenated_opponent_obs = np.concatenate(all_opponent_obs, axis=1)
        concatenated_opponent_actions = np.concatenate(all_opponent_actions, axis=1)

        # Assign the concatenated arrays to sample_batch
        sample_batch[OPPONENT_OBS] = concatenated_opponent_obs
        sample_batch[OPPONENT_ACTION] = concatenated_opponent_actions

        # Overwrite default VF prediction with the central VF
        sample_batch[SampleBatch.VF_PREDS] = (
            policy.compute_central_vf(
                convert_to_torch_tensor(
                    sample_batch[SampleBatch.CUR_OBS], policy.device
                ),
                convert_to_torch_tensor(sample_batch[OPPONENT_OBS], policy.device),
                convert_to_torch_tensor(
                    sample_batch[OPPONENT_ACTION], policy.device
                ),
            )
            .cpu()
            .detach()
            .numpy()
        )
    else:
        # Policy hasn't been initialized yet, use zeros.
        # sample_batch[SampleBatch.NEXT_OBS]
        # min_length = len(sample_batch[SampleBatch.CUR_OBS])
        # sample_batch[OPPONENT_OBS] = np.zeros((min_length, policy.model.model_config['global_obs_dim'] - sample_batch[SampleBatch.CUR_OBS].shape[1]))
        # sample_batch[OPPONENT_ACTION] = np.zeros((min_length, policy.model.model_config['global_act_dim'] - 1 if len(sample_batch[SampleBatch.ACTIONS].shape) == 1 else sample_batch[SampleBatch.ACTIONS].shape[1]))
        # sample_batch[SampleBatch.VF_PREDS] = np.zeros_like(
        #     sample_batch[SampleBatch.REWARDS], dtype=np.float32
        # )
        sample_batch[SampleBatch.NEXT_OBS]
        min_length = len(sample_batch[SampleBatch.CUR_OBS])
        sample_batch[OPPONENT_OBS] = np.zeros((min_length, 358*7))
        sample_batch[OPPONENT_ACTION] = np.zeros((min_length, policy.model.model_config['global_act_dim'] - 1 if len(sample_batch[SampleBatch.ACTIONS].shape) == 1 else sample_batch[SampleBatch.ACTIONS].shape[1]))
        sample_batch[SampleBatch.VF_PREDS] = np.zeros_like(
            sample_batch[SampleBatch.REWARDS], dtype=np.float32
        )

    completed = sample_batch[SampleBatch.TERMINATEDS][-1]
    if completed:
        last_r = 0.0
    else:
        last_r = sample_batch[SampleBatch.VF_PREDS][-1]

    train_batch = compute_advantages(
        sample_batch,
        last_r,
        policy.config["gamma"],
        policy.config["lambda"],
        use_gae=policy.config["use_gae"],
    )
    return train_batch


# Copied from PPO but optimizing the central value function.
def loss_with_central_critic(policy, base_policy, model, dist_class, train_batch):
    # Save original value function.
    vf_saved = model.value_function

    # Calculate loss with a custom value function.
    model.value_function = lambda: policy.model.central_value_function(
        train_batch[SampleBatch.CUR_OBS],
        train_batch[OPPONENT_OBS],
        train_batch[OPPONENT_ACTION],
    )
    policy._central_value_out = model.value_function()
    loss = base_policy.loss(model, dist_class, train_batch)

    # Restore original value function.
    model.value_function = vf_saved

    return loss


def central_vf_stats(policy, train_batch):
    # Report the explained variance of the central value function.
    return {
        "vf_explained_var": explained_variance(
            train_batch[Postprocessing.VALUE_TARGETS], policy._central_value_out
        )
    }


def get_ccppo_policy(base):
    class CCPPOTFPolicy(CentralizedValueMixin, base):
        def __init__(self, observation_space, action_space, config):
            base.__init__(self, observation_space, action_space, config)
            CentralizedValueMixin.__init__(self)

        @override(base)
        def loss(self, model, dist_class, train_batch):
            # Use super() to get to the base PPO policy.
            # This special loss function utilizes a shared
            # value function defined on self, and the loss function
            # defined on PPO policies.
            return loss_with_central_critic(
                self, super(), model, dist_class, train_batch
            )

        @override(base)
        def postprocess_trajectory(
            self, sample_batch, other_agent_batches=None, episode=None
        ):
            return centralized_critic_postprocessing(
                self, sample_batch, other_agent_batches, episode
            )

        @override(base)
        def stats_fn(self, train_batch: SampleBatch):
            stats = super().stats_fn(train_batch)
            stats.update(central_vf_stats(self, train_batch))
            return stats

    return CCPPOTFPolicy


CCPPOStaticGraphTFPolicy = get_ccppo_policy(PPOTF1Policy)
CCPPOEagerTFPolicy = get_ccppo_policy(PPOTF2Policy)


class CCPPOTorchPolicy(CentralizedValueMixin, PPOTorchPolicy):
    def __init__(self, observation_space, action_space, config):
        PPOTorchPolicy.__init__(self, observation_space, action_space, config)
        CentralizedValueMixin.__init__(self)

    @override(PPOTorchPolicy)
    def loss(self, model, dist_class, train_batch):
        return loss_with_central_critic(self, super(), model, dist_class, train_batch)

    @override(PPOTorchPolicy)
    def postprocess_trajectory(
        self, sample_batch, other_agent_batches=None, episode=None
    ):
        return centralized_critic_postprocessing(
            self, sample_batch, other_agent_batches, episode
        )


class CentralizedCritic(PPO):
    @classmethod
    @override(PPO)
    def get_default_policy_class(cls, config):
        if config["framework"] == "torch":
            return CCPPOTorchPolicy
        elif config["framework"] == "tf":
            return CCPPOStaticGraphTFPolicy
        else:
            return CCPPOEagerTFPolicy


if __name__ == "__main__":
    # ray.init(address='auto')
    args = parser.parse_args()

    ModelCatalog.register_custom_model(
        "cc_model",
        TorchCentralizedCriticModel
        if args.framework == "torch"
        else CentralizedCriticModel,
    )

    def policy_mapping(agent_id, episode, worker):
        if agent_id.split('_')[0] == 'agent':
            return agent_id + '_policy'
        return 'adversary_0_policy'
        # return 'agent_0_policy' if agent_id == 'speaker_0' else 'agent_1_policy'

    from pettingzoo.mpe import simple_tag_v3, simple_adversary_v3, simple_reference_v3, simple_speaker_listener_v4
    from ray.rllib.env import ParallelPettingZooEnv
    def env_creator(config): return simple_reference_v3.parallel_env(
        max_cycles=25, continuous_actions=False)
    register_env('mpe', lambda config: ParallelPettingZooEnv(env_creator(config)))

    config = (
        PPOConfig()
        .environment(
            env='mpe'
        )
        .framework('torch')
        .env_runners(
            batch_mode="truncate_episodes",
            num_env_runners=4,
            # rollout_fragment_length=25
        )
        .training(
            model={"custom_model": "cc_model"},
            # lr=1e-2
        )
        .evaluation(evaluation_num_env_runners=1)
        .multi_agent(
            policies={
                'agent_0_policy': PolicySpec(),
                'agent_1_policy': PolicySpec(),
                # 'adversary_0_policy': PolicySpec(),
            },
            policy_mapping_fn=policy_mapping
        )
        # Use GPUs iff `RLLIB_NUM_GPUS` env var set to > 0.
        .resources(num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", "0")))
    )

    # stop = {
    #     TRAINING_ITERATION: args.stop_iters,
    #     NUM_ENV_STEPS_SAMPLED_LIFETIME: args.stop_timesteps,
    #     f"{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}": args.stop_reward,
    # }

    config.simple_optimizer = False
    # algo = config.build()  # 2. build the algorithm,
    algo = CentralizedCritic(config)

    sharing = False

    rewards = []

    window = []

    sharing = False

    # policy_list = ['agent_0_policy', 'agent_1_policy', 'adversary_0_policy']

    tolerance = 4

    start_time = time.time()

    redis = get_redis_connection()

    redis.flushdb()
    print(type(algo))
    for epoch in range(1000):
        result = algo.train()  # 3. train it,

        tmp = result['env_runners']['policy_reward_mean']
        print(result['env_runners'])
        if not sharing:
            tmp.pop('sharing_policy', None)
        else:
            tmp.pop('agent_0_policy', None)
            tmp.pop('agent_1_policy', None)
            tmp['sharing_policy'] = tmp['sharing_policy'] * 2

        print('-------------------------')
        print(f'epoch {epoch}:')
        print(f'policy rewards: {tmp}')
        print(f'total rewards: {sum(tmp.values())/2}')
        print('-------------------------')

        rewards.append({'epoch': epoch, 'timestamp': time.time(),
                        'rewards': tmp, 'sharing': sharing})
        window.append(tmp)
    # tuner = tune.Tuner(
    #     CentralizedCritic,
    #     param_space=config.to_dict(),
    #     run_config=air.RunConfig(stop=stop, verbose=1),
    # )
    # results = tuner.fit()

    # if args.as_test:
    #     check_learning_achieved(results, args.stop_reward)


    def convert_to_json(results):
        for epoch in results:
            for key in epoch['rewards']:
                epoch['rewards'][key] = float(epoch['rewards'][key])
        return json.dumps(results)


    with open('marless/results/CC_PPO_marless_no_sharing - reference - ' + str(datetime.now()) + '.json', 'w') as f:
        f.write(convert_to_json(rewards))

    print(rewards)
    print(algo.evaluate())  # 4. and evaluate it.
