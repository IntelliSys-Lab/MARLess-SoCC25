from argparse import ArgumentParser
from collections import deque
import csv
from datetime import datetime
import json
import pickle
import time

from marless.parameter_sharing import detect_decrease, get_parameter_sharing_fn
from marless.policy_mapping import no_sharing_fn, get_policy_mapping_fn
from marless.scalable_actors import compute_boost_score_by_policy, compute_final_actor_num
from marless.storage import clear_profiling_traces, clear_trajectories, get_agent_similarity, get_all_traces, get_redis_connection, set_agent_to_index, set_policy_state
from marless_experiments.environments import get_env_creator
from marless_experiments.algorithms import get_algo
from marless_experiments.config import (
    SLIDING_WINDOW_SIZE,
    INITIAL_NUM_POLICY,
    BOOST_SCORE_WEIGHT,
    ADVERSARY_AGENT_PREFIX,
    RedisKeys,
    get_experiment_config,
)
import pandas as pd
import ray
from ray.rllib.env import ParallelPettingZooEnv
from ray.rllib.env.env_runner import EnvRunner
from ray.rllib.env.wrappers.pettingzoo_env import PettingZooEnv
from ray.rllib.policy.policy import PolicySpec
from ray.tune.registry import register_env
from gymnasium.spaces import Dict as GymDict, Tuple


def convert_to_json(results):
    for epoch in results:
        for key in epoch['rewards']:
            epoch['rewards'][key] = float(epoch['rewards'][key])
    return json.dumps(results)


def switch_sharing(algo, sharing: int, policy_to_agent: dict, agents: list, mode: str = None, eigen_by_policy=None, num_policy: int = INITIAL_NUM_POLICY):
    if not sharing:
        if mode == 'test':
            good_agents = [agent for agent in agents if agent.split('_')[0] != ADVERSARY_AGENT_PREFIX]
            new_num_policy = num_policy * 2 if num_policy * 2 < len(good_agents) else len(good_agents) - 2
            print(f'Current policy num: {new_num_policy}')

            if new_num_policy == len(good_agents):
                sharing = 0
                return algo, sharing, policy_to_agent, num_policy

            kl_agents, kl_matrix = get_agent_similarity(redis)
            new_mapping_fn = get_parameter_sharing_fn(kl_agents, kl_matrix, new_num_policy)
            num_policy = new_num_policy
            policy_to_agent = {}
            for agent in agents:
                policy_id = new_mapping_fn(agent, None, None)
                policies[policy_id] = PolicySpec()
                if policy_id not in policy_to_agent:
                    policy_to_agent[policy_id] = set()
                policy_to_agent[policy_id].add(agent)
        else:
            sharing = 1
            new_mapping_fn = mapping_fn[0]

        for policy_id in policy_to_agent:   # for all sharing policies
            # choice = random.choice(list(policy_to_agent[policy_id]))
            choices = {agent: eigen_by_policy[agent + '_policy']
                       for agent in list(policy_to_agent[policy_id])}
            print('Policy choices: ', choices)
            choice = max(choices, key=choices.get)
            sharing_policy = algo.get_policy(choice + '_policy')

            algo.agent_learners[policy_id] = algo.agent_learners[choice + '_policy']
            set_policy_state(redis, policy_id, sharing_policy.get_state())
            if algo.get_policy(policy_id):
                algo.remove_policy(policy_id)
            print(
                f'choosing {choice} as base policy for {policy_id}')
            algo.add_policy(policy_id=policy_id, policy=sharing_policy)
            print('adding sharing policy')

        policies_to_train = list(policy_to_agent.keys())
        print(policies_to_train)
        print(policy_to_agent)
        print(agents)
        print(algo.agent_learners)

        def update_policy_mapping_fn(env_runner: EnvRunner):
            print(str(datetime.now()) + ' updating to sharing')
            env_runner.set_policy_mapping_fn(new_mapping_fn)
            env_runner.set_is_policy_to_train(policies_to_train)
    else:
        for agent in agents:
            if f'{agent}_policy' not in policy_to_agent:
                if algo.get_policy(f'{agent}_policy'):
                    algo.remove_policy(f'{agent}_policy')

        new_policy_to_agent = {}
        for policy_id in policy_to_agent.keys():
            sharing_policy = algo.get_policy(policy_id)
            print(policy_id)
            print(f'Getting sharing policy {sharing_policy}')
            for agent in policy_to_agent[policy_id]:
                if f'{agent}_policy' not in policy_to_agent or not algo.get_policy(f'{agent}_policy'):
                    algo.add_policy(policy_id=f'{agent}_policy', policy=sharing_policy)
                    set_policy_state(redis, f'{agent}_policy',
                                     sharing_policy.get_state())
                new_policy_to_agent[f'{agent}_policy'] = [agent]

        policy_to_agent = new_policy_to_agent

        def update_policy_mapping_fn(env_runner: EnvRunner):
            print(str(datetime.now()) + ' updating to default')
            env_runner.set_policy_mapping_fn(no_sharing_fn)
            env_runner.set_is_policy_to_train(
                [f'{agent}_policy' for agent in agents])
        sharing = 0

    print(algo.env_runner_group.foreach_worker(
        func=update_policy_mapping_fn, local_env_runner=True))

    return algo, sharing, policy_to_agent, num_policy


parser = ArgumentParser(prog='Marless Experiments')

parser.add_argument('--algo',
                    type=str,
                    choices=['PPO', 'DQN', 'MAPPO', 'VDN'],
                    default='PPO')
parser.add_argument('--max_epoch', type=int, default=100)
parser.add_argument('--lr', type=float, default=5e-5)
parser.add_argument('--env',
                    type=str,
                    choices=['simple_adversary',
                             'simple_reference', 'simple_spread', 'smac'],
                    required=True)
parser.add_argument('--task', type=str)
parser.add_argument('--num_agents', type=int, default=2)
parser.add_argument('--mode',
                    type=str,
                    choices=['no_sharing', 'static_sharing',
                             'dynamic_sharing', 'selective_sharing', 'dynamic_selective_sharing', 'test'],
                    default='dynamic_sharing')
parser.add_argument('--dir', type=str, default='marless/marless_experiments/results')
parser.add_argument('--num_actors', type=int, default=6)
parser.add_argument('--from_checkpoint',
                    type=str,
                    # default='/home/exouser/marless/marless/checkpoints/PPO_checkpoint_6_agents_adversary - 2024-10-17 01:28:59.048439'
                    )
parser.add_argument('--save', action='store_true')
parser.add_argument('--cc', action='store_true')
parser.add_argument('--early_stop_sharing', action='store_true')
parser.add_argument('--parallel', action='store_true', default=False)
parser.add_argument('--record_similarity', action='store_true', default=False)
parser.add_argument('--no_scaling', action='store_true', default=False)
parser.add_argument('--num_gpus', type=int, default=None)

args = parser.parse_args()

if __name__ == '__main__':
    exp_name = f'{args.algo}-{("parallel_" if args.parallel else "")+args.env}-{args.num_agents}_agents-{args.max_epoch}_rounds-{args.num_actors}_actors-{args.mode+("-early_stop_sharing" if args.early_stop_sharing else "")}-{str(datetime.now())}'
    result_path = args.dir + '/' + exp_name + '.csv'
    # trace_path = args.dir + '/traces/' + exp_name + '.json'
    checkpoint_path = args.dir + '/' + exp_name
    # similarity_path = args.dir + '/similarity/' + exp_name + '.csv'
    # num_actors_history_path = args.dir + '/num_actors/' + exp_name + '.csv'

    import psutil
    import os

    process = psutil.Process(os.getpid())

    print('===========================================================================')
    print(f'Creating experiment for:\n{exp_name}')
    print('===========================================================================')

    # Load experiment-specific config
    exp_config = get_experiment_config(args.algo, args.env, args.task)
    print(f'Using config: {exp_config}')

    print('Creating preprocess environment...')
    env_creator = get_env_creator(args)
    temp_env = env_creator()
    temp_env.reset()
    agents = temp_env.agents
    num_agents = len(agents)

    if args.env != 'smac':
        if args.parallel:
            if args.algo != 'VDN':
                register_env('mpe', lambda _: ParallelPettingZooEnv(env_creator()))
            else:
                obs_space = Tuple([temp_env.observation_space(agents[0])] * num_agents)
                act_space = Tuple([temp_env.action_space(agents[0])] * num_agents)
                print(obs_space, act_space)
                grouping = {"agent_0": agents}
                register_env('mpe', lambda _: ParallelPettingZooEnv(env_creator()).with_agent_groups(
                    groups=grouping, obs_space=obs_space, act_space=act_space))
        else:
            register_env('mpe', lambda _: PettingZooEnv(env_creator()))
    else:
        if args.algo != 'VDN':
            register_env('mpe', lambda _: env_creator())
        else:
            obs_space = Tuple([GymDict(temp_env.observation_space.spaces)] * num_agents)
            act_space = Tuple([temp_env.action_space] * num_agents)
            # temp_env.observation_space.spaces
            print(obs_space, act_space)
            grouping = {"agent_0": agents}
            register_env('mpe', lambda _: env_creator().with_agent_groups(
                groups=grouping, obs_space=obs_space, act_space=act_space))

    print('Done.')

    print('Creating policy mapping solution...')
    mapping_fn = get_policy_mapping_fn(temp_env, args.env, args.mode)
    print(f'mapping_fn = {mapping_fn}')
    print('Done.')

    print('Creating all possible policy specs...')
    policies = {}
    policy_to_agent = {}
    func = mapping_fn[0]
    for agent in agents:
        policy_id = func(agent, None, None)
        policies[policy_id] = PolicySpec()
        if policy_id not in policy_to_agent:
            policy_to_agent[policy_id] = set()
        policy_to_agent[policy_id].add(agent)
    print(policies)
    print(policy_to_agent)
    print('Done.')

    print('Creating algorithm running class...')
    algo = get_algo(args=args, mapping_fn=mapping_fn,
                    policies=policies, policy_to_agent=policy_to_agent,
                    env_creator=env_creator)
    print('Done.')

    print('Reset Redis...')
    redis = get_redis_connection()
    redis.flushdb()
    if args.no_scaling:
        redis.set(RedisKeys.NO_SCALING, 1)
    print('Done.')

    print('Running experiment...')
    sharing = 1 if args.mode == 'static_sharing' else 0
    print(sharing)

    rewards = []
    tolerance = exp_config['tolerant']
    window = deque(maxlen=tolerance)
    mem_time_traces = []

    R_by_policy = {policy_id: deque(maxlen=SLIDING_WINDOW_SIZE)
                   for policy_id in policy_to_agent.keys() if policy_id.split('_')[0] != ADVERSARY_AGENT_PREFIX}

    scaled_num_actor = args.num_actors
    current_num_policy = INITIAL_NUM_POLICY

    redis.set(RedisKeys.POLICY_TO_AGENT, pickle.dumps(policy_to_agent))
    set_agent_to_index(redis, agents)

    log_data = pd.DataFrame(
        columns=["Epoch", "Wallclock Time", "Similarity01", "Similarity02", "Similarity12"])

    csv_round = [
        [
            'round',
            'wall_clock_time',
            'duration',
            'min_reward',
            'mean_reward',
            'max_reward',
            'actor_num',
            'policy_num',
            'actor_time',
            'learner_time'
        ]
    ]

    start_time = time.time()
    training_start = time.time()
    round_start = training_start

    for epoch in range(args.max_epoch):
        clear_trajectories(redis)
        result = algo.train()
        # print(result)
        # result['env_runners'] = result['evaluation']['env_runners']
        # print(result)
        cur_time = time.time()
        try:
            tmp_res = result['env_runners']['episode_reward_mean']
            min_rew = result['env_runners']['episode_reward_min']
            max_rew = result['env_runners']['episode_reward_max']
        except KeyError:
            tmp_res = result['env_runners']['episode_return_mean']
            min_rew = result['env_runners']['episode_return_min']
            max_rew = result['env_runners']['episode_return_max']
        sample_time_ms = result['timers']['sample_time_ms'] if 'sample_time_ms' in result['timers'] else 0
        synch_time_ms = result['timers']['synch_weights_time_ms'] if 'synch_weights_time_ms' in result['timers'] else 0
        load_time_ms = result['timers']['load_time_ms'] if 'load_time_ms' in result['timers'] else 0
        learn_time_ms = result['timers']['learn_time_ms'] if 'learn_time_ms' in result['timers'] else 0
        csv_round.append(
            [
                epoch + 1,
                cur_time - training_start,
                cur_time - round_start,
                min_rew,
                tmp_res,
                max_rew,
                scaled_num_actor,
                len(policy_to_agent.keys()),
                (sample_time_ms +
                 synch_time_ms) / 1000,
                (learn_time_ms +
                 load_time_ms) / 1000
            ]
        )
        round_start = cur_time
        print(f"load time:{load_time_ms/1000}")
        print(f"learn time:{learn_time_ms/1000}")

        print('-------------------------')
        print(f'epoch {epoch}:')
        print(result['env_runners']['custom_metrics'])
        # print(result)
        print(result['env_runners']['episodes_timesteps_total'])
        # print(f'policy rewards: {tmp_res}')
        print(f'total rewards: {tmp_res}')
        cpu_percent = process.cpu_percent(interval=1)
        memory_info = process.memory_info()
        print(f"CPU Usage: {cpu_percent:.2f}%")
        # Resident Set Size (RSS) in MB
        print(f"Memory Usage (RSS): {memory_info.rss / 1024 ** 2:.2f} MB")
        # Virtual Memory Size (VMS) in MB
        print(f"Memory Usage (VMS): {memory_info.vms / 1024 ** 2:.2f} MB")
        mem_time_traces.append(
            ('coordinator', start_time, time.time(), memory_info.rss / 1024 ** 2))
        start_time = time.time()
        mem_time_traces.extend(get_all_traces(redis))
        clear_profiling_traces(redis)
        print('-------------------------')
        rewards.append({'epoch': epoch, 'timestamp': time.time(),
                        'rewards': tmp_res, 'sharing': sharing})

        # Parameter sharing
        # if epoch >= 25:
        window.append(tmp_res)
        if args.mode in ['dynamic_sharing', 'dynamic_selective_sharing', 'test'] and len(window) >= tolerance and detect_decrease(window, exp_config['gamma']):
            # if epoch % 3 == 0:
            if (not args.early_stop_sharing) and args.max_epoch > epoch:
                print('Performance decreasing! Switching policies...')
                tmp_start = time.time()
                print('Original policies: ', policy_to_agent)
                eigen_by_policy = {policy_id: ray.get(
                    eigen) for policy_id, eigen in algo.eigen_ratios.items()}
                algo, sharing, policy_to_agent, current_num_policy = switch_sharing(
                    algo=algo, sharing=sharing, policy_to_agent=policy_to_agent,
                    agents=agents, mode=args.mode, eigen_by_policy=eigen_by_policy,
                    num_policy=current_num_policy)
                # sharing = not sharing
                print('New policies:', policy_to_agent)
                redis.set(RedisKeys.POLICY_TO_AGENT, pickle.dumps(policy_to_agent))
                window = []
                R_by_policy = {policy_id: deque(maxlen=SLIDING_WINDOW_SIZE) for policy_id in policy_to_agent.keys(
                ) if policy_id.split('_')[0] != ADVERSARY_AGENT_PREFIX}

                redis.set(RedisKeys.NUM_ACTOR, args.num_actors)
                print(f'spent {time.time()-tmp_start} seconds switching policies')
                continue
        tmp_start = time.time()
        try:
            eigen_by_policy = {policy_id: ray.get(
                eigen) for policy_id, eigen in algo.eigen_ratios.items()}
            print(f'spent {time.time()-tmp_start}s for eigen: {eigen_by_policy}')
        except (AttributeError, ray.exceptions.RayError):
            continue
        # Scale actors
        if epoch < args.max_epoch:
            if not args.no_scaling:
                tmp_start = time.time()
                for policy_id in policy_to_agent.keys():
                    if policy_id.split('_')[0] != ADVERSARY_AGENT_PREFIX and policy_id in eigen_by_policy:
                        eigen = eigen_by_policy[policy_id]
                        R_by_policy[policy_id].append(eigen)

                policy_scores = compute_boost_score_by_policy(R_by_policy, BOOST_SCORE_WEIGHT)

                scaled_num_actor = compute_final_actor_num(
                    policy_to_agent, policy_scores,
                    max_num=algo.env_runner_group.num_healthy_remote_workers(),
                    min_num=algo.env_runner_group.num_healthy_remote_workers() // args.num_agents,
                    beta=exp_config['beta'],
                )
                redis.set(RedisKeys.NUM_ACTOR, scaled_num_actor)
                print(
                    f'New actor amount:{scaled_num_actor}/{algo.env_runner_group.num_healthy_remote_workers()}')
                print(f'spent {time.time()-tmp_start} seconds scaling actors')

    # print(rewards)
    # print(algo.evaluate())
    print('Done.')

    print(f'Saving results to {result_path}')

    with open(result_path, 'w') as f:
        writer = csv.writer(f)
        writer.writerows(csv_round)
    print('Done.')

    if args.save:
        print(f'Saving trained models to {checkpoint_path}')
        algo.save(checkpoint_path)
        print('Done.')
