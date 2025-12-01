import logging
import pickle
import time
from marless.scalable_actors import eval_hessian,remote_eval_hessian
from marless.utils.tracing import marless_tracing
import numpy as np
import math
from typing import Dict

import ray
from ray.rllib.policy.policy import Policy
from ray.rllib.policy.sample_batch import DEFAULT_POLICY_ID
from ray.rllib.utils.annotations import OldAPIStack
from ray.rllib.utils.framework import try_import_tf
from ray.rllib.utils.deprecation import deprecation_warning
from ray.rllib.utils.metrics import (
    NUM_ENV_STEPS_TRAINED,
    NUM_AGENT_STEPS_TRAINED,
    LEARN_ON_BATCH_TIMER,
    LOAD_BATCH_TIMER,
)
from ray.rllib.utils.metrics.learner_info import LearnerInfoBuilder
from ray.rllib.utils.sgd import do_minibatch_sgd
from ray.util import log_once

import multiprocessing
import copy

from marless.storage import get_redis_connection, get_policy_state, set_policy_state, add_eigen_ratio

tf1, tf, tfv = try_import_tf()

logger = logging.getLogger(__name__)


@OldAPIStack
def train_one_step(algorithm, train_batch, policies_to_train=None) -> Dict:
    """Function that improves the all policies in `train_batch` on the local worker.

    .. testcode::
        :skipif: True

        from ray.rllib.execution.rollout_ops import synchronous_parallel_sample
        algo = [...]
        train_batch = synchronous_parallel_sample(algo.env_runner_group)
        # This trains the policy on one batch.
        print(train_one_step(algo, train_batch)))

    .. testoutput::

        {"default_policy": ...}

    Updates the NUM_ENV_STEPS_TRAINED and NUM_AGENT_STEPS_TRAINED counters as well as
    the LEARN_ON_BATCH_TIMER timer of the `algorithm` object.
    """
    config = algorithm.config
    workers = algorithm.env_runner_group
    local_worker = workers.local_env_runner
    num_sgd_iter = config.get("num_epochs", config.get("num_sgd_iter", 1))
    minibatch_size = config.get("minibatch_size")
    if minibatch_size is None:
        minibatch_size = config.get("sgd_minibatch_size", 0)

    learn_timer = algorithm._timers[LEARN_ON_BATCH_TIMER]
    with learn_timer:
        # Subsample minibatches (size=`minibatch_size`) from the
        # train batch and loop through train batch `num_sgd_iter` times.
        if num_sgd_iter > 1 or minibatch_size > 0:
            logger.warning('doing do_minibatch_sgd')
            info = do_minibatch_sgd(
                train_batch,
                {
                    pid: local_worker.get_policy(pid)
                    for pid in policies_to_train
                    or local_worker.get_policies_to_train(train_batch)
                },
                local_worker,
                num_sgd_iter,
                minibatch_size,
                [],
            )
        # Single update step using train batch.
        else:
            logger.warning('doing learn_on_batch')
            info = local_worker.learn_on_batch(train_batch)

    algorithm.eigen_ratios = info['eigen']
    info.pop('eigen')

    learn_timer.push_units_processed(train_batch.count)
    algorithm._counters[NUM_ENV_STEPS_TRAINED] += train_batch.count
    algorithm._counters[NUM_AGENT_STEPS_TRAINED] += train_batch.agent_steps()

    if algorithm.reward_estimators:
        info[DEFAULT_POLICY_ID]["off_policy_estimation"] = {}
        for name, estimator in algorithm.reward_estimators.items():
            info[DEFAULT_POLICY_ID]["off_policy_estimation"][name] = estimator.train(
                train_batch
            )
    return info


@ray.remote(num_cpus=1)
class ServerlessAgentLearner:
    def __init__(self, policy_id, policy_state, batch) -> None:
        self.start = time.time()
        self.policy_id = policy_id
        self.policy = Policy.from_state(policy_state)
        self.raw_batch = copy.deepcopy(batch)
        self.raw_batch = self.raw_batch.slice(0, max(len(self.raw_batch) // 1000, 100))
        self.samples_per_device = self.policy.load_batch_into_buffer(
            batch, buffer_index=0)
        self.redis = get_redis_connection()
        self.no_scaling = self.redis.get('marless:no_scaling')
        self.no_scaling = int(self.no_scaling) if self.no_scaling else False

    def set_policy(self, policy_id, batch):
        self.start = time.time()
        self.policy_id = policy_id
        policy_state = get_policy_state(self.redis, self.policy_id)
        if policy_state:
            self.policy.set_state(policy_state)
        self.raw_batch = copy.deepcopy(batch)
        print(f'original batch size: {len(self.raw_batch)}')
        self.raw_batch = self.raw_batch.slice(0, max(len(self.raw_batch) // 1000, 100))
        print(f'Using {len(self.raw_batch)} to calculate eigenvalues')
        self.samples_per_device = self.policy.load_batch_into_buffer(
            batch, buffer_index=0)

    def apply(self, num_sgd_iter, per_device_batch_size):
        try:
            # with marless_tracing('AgentLearner:learn', start=self.start):
            num_batches = max(1, int(self.samples_per_device) //
                              int(per_device_batch_size))
            print(f'Training Policy {self.policy_id} with {num_batches} batches')
            results_list = []
            for _ in range(num_sgd_iter):
                permutation = np.random.permutation(num_batches)
                for batch_index in range(num_batches):
                    # Learn on the pre-loaded data in the buffer.
                    # Note: For minibatch SGD, the data is an offset into
                    # the pre-loaded entire train batch.
                    results = self.policy.learn_on_loaded_batch(
                        permutation[batch_index] * per_device_batch_size, buffer_index=0
                    )
                    results_list.append(results)
            set_policy_state(self.redis, self.policy_id, self.policy.get_state())
            self.redis.rpush('training_results', pickle.dumps({
                'policy_id': self.policy_id, 'results_list': results_list}))
            # Calculate R value using hessian eigenvalues
            # if not self.no_scaling:
            #     # with marless_tracing('AgentLearner:calculating_hessian_eigen', start=time.time()):
            #         # with marless_tracing('AgentLearner:calculating_hessian_eigen:eval_hessian', start=time.time()):
            #     hessian_eigen_cv, hessian_eigen_ratio = eval_hessian(
            #         policy_state=self.policy.get_state(),
            #         estimate_batch=self.raw_batch,
            #     )
            #         # with marless_tracing('AgentLearner:calculating_hessian_eigen:write_to_redis', start=time.time()):
            #             # print('R value: ',hessian_eigen_ratio)
            #     add_eigen_ratio(self.redis, self.policy_id, hessian_eigen_ratio)
            return
        except Exception as e:
            logger.error(f"Exception in train: {e}")
            raise

    def get_eigen_ratio(self):
        hessian_eigen_cv, hessian_eigen_ratio = eval_hessian(
            policy_state=self.policy.get_state(),
            estimate_batch=self.raw_batch,
            device=self.policy.device
        )
        return hessian_eigen_ratio


@OldAPIStack
def multi_gpu_train_one_step(algorithm, train_batch) -> Dict:
    """Multi-GPU version of train_one_step.

    Uses the policies' `load_batch_into_buffer` and `learn_on_loaded_batch` methods
    to be more efficient wrt CPU/GPU data transfers. For example, when doing multiple
    passes through a train batch (e.g. for PPO) using `config.num_sgd_iter`, the
    actual train batch is only split once and loaded once into the GPU(s).

    .. testcode::
        :skipif: True

        from ray.rllib.execution.rollout_ops import synchronous_parallel_sample
        algo = [...]
        train_batch = synchronous_parallel_sample(algo.env_runner_group)
        # This trains the policy on one batch.
        print(multi_gpu_train_one_step(algo, train_batch)))

    .. testoutput::

        {"default_policy": ...}

    Updates the NUM_ENV_STEPS_TRAINED and NUM_AGENT_STEPS_TRAINED counters as well as
    the LOAD_BATCH_TIMER and LEARN_ON_BATCH_TIMER timers of the Algorithm instance.
    """
    if log_once("mulit_gpu_train_one_step_deprecation_warning"):
        deprecation_warning(
            old=("ray.rllib.execution.train_ops." "multi_gpu_train_one_step")
        )
    config = algorithm.config
    workers = algorithm.env_runner_group
    local_worker = workers.local_env_runner
    num_sgd_iter = config.get("num_epochs", config.get("num_sgd_iter", 1))
    minibatch_size = config.get("minibatch_size")
    if minibatch_size is None:
        minibatch_size = config["train_batch_size"]

    # Determine the number of devices (GPUs or 1 CPU) we use.
    num_devices = int(math.ceil(config["num_gpus"] or 1))

    # Make sure total batch size is dividable by the number of devices.
    # Batch size per tower.
    per_device_batch_size = minibatch_size // num_devices
    # Total batch size.
    batch_size = per_device_batch_size * num_devices
    assert batch_size % num_devices == 0
    assert batch_size >= num_devices, "Batch size too small!"

    # Handle everything as if multi-agent.
    train_batch = train_batch.as_multi_agent()

    num_policies = len(train_batch.policy_batches.keys())

    # Load data into GPUs.
    load_timer = algorithm._timers[LOAD_BATCH_TIMER]
    with load_timer:
        num_loaded_samples = {}
        for policy_id, batch in train_batch.policy_batches.items():
            # Not a policy-to-train.
            if (
                local_worker.is_policy_to_train is not None
                and not local_worker.is_policy_to_train(policy_id, train_batch)
            ):
                continue

            # Decompress SampleBatch, in case some columns are compressed.
            batch.decompress_if_needed()

            # Load the entire train batch into the Policy's only buffer
            # (idx=0). Policies only have >1 buffers, if we are training
            # asynchronously.

            # MARLess
            if config["num_gpus"] == 0:
                num_loaded_samples[policy_id] = batch
                if not algorithm.agent_learners.__contains__(policy_id):
                    algorithm.agent_learners[policy_id] = ServerlessAgentLearner.options(name='AgentLearner_' + str(policy_id), num_gpus=num_devices / num_policies if config["num_gpus"] else 0).remote(
                        policy_id, local_worker.policy_map[policy_id].get_state(), batch)
                else:
                    algorithm.agent_learners[policy_id].set_policy.remote(
                        policy_id, batch)
            else:
                num_loaded_samples[policy_id] = local_worker.policy_map[
                    policy_id
                ].load_batch_into_buffer(batch, buffer_index=0)
                local_worker.policy_map[
                    policy_id
                ].raw_batch = copy.deepcopy(batch)
                # Execute minibatch SGD on loaded data.
    learn_timer = algorithm._timers[LEARN_ON_BATCH_TIMER]
    with learn_timer:
        # Use LearnerInfoBuilder as a unified way to build the final
        # results dict from `learn_on_loaded_batch` call(s).
        # This makes sure results dicts always have the same structure
        # no matter the setup (multi-GPU, multi-agent, minibatch SGD,
        # tf vs torch).
        learner_info_builder = LearnerInfoBuilder(num_devices=num_devices)

        if config["num_gpus"] > 0:
            eigen_by_policy = {}
            for policy_id, samples_per_device in num_loaded_samples.items():
                policy = local_worker.policy_map[policy_id]
                num_batches = max(1, int(samples_per_device) //
                                  int(per_device_batch_size))
                logger.debug("== sgd epochs for {} ==".format(policy_id))
                for _ in range(num_sgd_iter):
                    permutation = np.random.permutation(num_batches)
                    for batch_index in range(num_batches):
                        # Learn on the pre-loaded data in the buffer.
                        # Note: For minibatch SGD, the data is an offset into
                        # the pre-loaded entire train batch.
                        results = policy.learn_on_loaded_batch(
                            permutation[batch_index] * per_device_batch_size, buffer_index=0
                        )
                        learner_info_builder.add_learn_on_batch_results(
                            results, policy_id)
                eigen_by_policy[policy_id] = remote_eval_hessian.remote(
                    policy.get_state(), policy.raw_batch.slice(0, max(len(policy.raw_batch) // 1000, 100)), 'cpu')
        else:
            tmp_start = time.time()
            ray.get([algorithm.agent_learners[policy_id].apply.remote(
                num_sgd_iter=num_sgd_iter,
                per_device_batch_size=per_device_batch_size
            ) for policy_id, batch in num_loaded_samples.items()])
            print(f'spent {time.time()-tmp_start} seconds in learners')
            eigen_by_policy = {policy_id: algorithm.agent_learners[policy_id].get_eigen_ratio.remote(
            ) for policy_id in num_loaded_samples.keys()}
            print(f'spent {time.time()-tmp_start} seconds in eigen')
            redis = get_redis_connection()
            _ = redis.lpop('training_results')
            while _:
                _ = pickle.loads(_)
                policy_id = _['policy_id']
                # ray.kill(agent_learners[policy_id])
                policy_state = get_policy_state(redis, policy_id)
                local_worker.policy_map[policy_id].set_state(policy_state)
                for __ in _['results_list']:
                    learner_info_builder.add_learn_on_batch_results(__, policy_id)
                _ = redis.lpop('training_results')

        # Tower reduce and finalize results.
        learner_info = learner_info_builder.finalize()

    load_timer.push_units_processed(train_batch.count)
    learn_timer.push_units_processed(train_batch.count)

    # TODO: Move this into Algorithm's `training_step` method for
    #  better transparency.
    algorithm._counters[NUM_ENV_STEPS_TRAINED] += train_batch.count
    algorithm._counters[NUM_AGENT_STEPS_TRAINED] += train_batch.agent_steps()

    if algorithm.reward_estimators:
        learner_info[DEFAULT_POLICY_ID]["off_policy_estimation"] = {}
        for name, estimator in algorithm.reward_estimators.items():
            learner_info[DEFAULT_POLICY_ID]["off_policy_estimation"][
                name
            ] = estimator.train(train_batch)

    # print(eigen_by_policy)
    algorithm.eigen_ratios = eigen_by_policy
    # print(algorithm.eigen_ratios)
    return learner_info
