from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pettingzoo.mpe import simple_adversary_v3
from ray.rllib import Policy


def collect_trajectory(env_creator, policies):
    # Create a new environment instance within this thread
    env = env_creator()
    single_trajectory = {agent: [] for agent in env.possible_agents}
    obs = env.reset()[0]
    actions = {agent: policies[agent].compute_single_action(
        obs[agent])[0] for agent in env.agents}

    while env.agents:
        obs, rewards, terminations, truncations, infos = env.step(actions=actions)
        actions = {agent: policies[agent].compute_single_action(
            obs[agent])[0] for agent in env.agents}

        for agent in env.agents:
            single_trajectory[agent].append(
                (obs[agent], actions[agent], rewards[agent]))

    env.close()
    return single_trajectory


def merge_trajectories(trajectories_list):
    # Merge trajectories from multiple threads
    merged_trajectories = {agent: [] for agent in trajectories_list[0].keys()}

    for traj in trajectories_list:
        for agent, data in traj.items():
            merged_trajectories[agent].extend(data)

    return merged_trajectories


def collect_trajectories(env_creator, policies: dict[str, Policy], num_workers=100):
    # Create a temporary environment instance to get max_rounds
    temp_env = env_creator()
    temp_env.close()

    num_threads = num_workers

    # Use ThreadPoolExecutor to manage concurrent trajectory collection
    trajectories_list = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(collect_trajectory, env_creator,
                                   policies) for _ in range(num_threads)]

        for future in as_completed(futures):
            trajectories_list.append(future.result())

    # Merge all trajectories into a single dictionary
    merged_trajectories = merge_trajectories(trajectories_list)
    return merged_trajectories


def save_trajectories_to_json(trajectories, filename="trajectories.json"):
    # Convert trajectories to a JSON-serializable format
    json_compatible_trajectories = {
        agent: [(obs.tolist(), float(action), float(reward))
                for obs, action, reward in data]
        for agent, data in trajectories.items()
    }

    # Save to a JSON file
    with open(filename, 'w') as json_file:
        json.dump(json_compatible_trajectories, json_file, indent=4)
    print(f"Trajectories saved to {filename}")


def env_creator(): return simple_adversary_v3.parallel_env(N=6)


policies = {}
for agent in env_creator().possible_agents:
    policies[agent] = Policy.from_checkpoint(
        f'/home/exouser/marless/marless/marless_experiments/results/PPO|simple_adversary|6_agents|195_rounds|selective_sharing|2024-10-24 01:43:09.116648/policies/{agent}_policy'
    )

trajectories = collect_trajectories(env_creator, policies, num_workers=20)
print({agent: len(data) for agent, data in trajectories.items()})

# Remove 'adversary_0' from trajectories as per requirement
trajectories.pop('adversary_0', None)

save_trajectories_to_json(
    trajectories, 'marless/marless_experiments/results/sampled_trajectories.json')
