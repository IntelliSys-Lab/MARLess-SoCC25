import json
import imageio
import numpy as np
from PIL import Image, ImageDraw
from pettingzoo.mpe import simple_adversary_v3
from ray.rllib import Policy
from ray.rllib.algorithms import Algorithm
from concurrent.futures import ProcessPoolExecutor, as_completed

method = '5_rounds'


def load_policies():
    agents = env_creator().possible_agents
    if method == 'selective_sharing':
        policy_mapping = {"adversary_0": "adversary_0_sharing_policy", "agent_0": "sharing_2", "agent_1": "sharing_2",
                          "agent_2": "sharing_0", "agent_3": "sharing_1", "agent_4": "sharing_1",
                          "agent_5": "sharing_2"}
    elif method == 'static_sharing':
        policy_mapping = {agent: 'agent_sharing_policy' if agent != 'adversary_0' else 'adversary_sharing_policy' for
                          agent in agents}
    else:
        policy_mapping = {agent: f'{agent}_policy' for agent in agents}
    policies = {}
    for agent in agents:
        policies[agent] = Policy.from_checkpoint(
            f'C:/Users/10374/PycharmProjects/pythonProject/{method}/policies/{policy_mapping[agent]}'
        )
    return policies


def collect_trajectory_with_frames(env_creator):  # Load policies
    policies = load_policies()
    # Create environment with 'rgb_array' mode to capture frames
    env = env_creator()
    env.render_mode = 'rgb_array'
    single_trajectory = {agent: [] for agent in env.possible_agents}
    frames = []

    # Reset environment and initialize observations and actions
    obs = env.reset()[0]
    actions = {agent: policies[agent].compute_single_action(
        obs[agent])[0] for agent in env.agents}

    # Define the logical bounds for scaling, assuming -1 to 1 is the logical range
    logical_bounds = (-1, 1, -1, 1)  # (min_x, max_x, min_y, max_y)

    while env.agents:
        # Capture frame
        frame = env.render()
        if frame is not None:
            # Convert frame to PIL Image for drawing
            frame_with_text = Image.fromarray(np.array(frame))
            draw = ImageDraw.Draw(frame_with_text)
            frame_width, frame_height = frame_with_text.size

            # Draw agent names at scaled positions
            for agent in env.agents:
                # Extract agent position (assuming it’s in the first two elements of the observation)
                position = obs[agent][:2]

                # Scale the position to fit within the frame based on logical bounds
                x = int((-position[0] - logical_bounds[0]) /
                        (logical_bounds[1] - logical_bounds[0]) * frame_width)
                y = int((position[1] - logical_bounds[2]) /
                        (logical_bounds[3] - logical_bounds[2]) * frame_height)

                # Draw the agent's name near its position
                draw.text((x, y), agent, fill="black")

            # Append the modified frame
            frames.append(np.array(frame_with_text))

        # Step environment with actions
        obs, rewards, terminations, truncations, infos = env.step(actions=actions)
        actions = {agent: policies[agent].compute_single_action(
            obs[agent])[0] for agent in env.agents}

        # Save observations, actions, rewards
        for agent in env.agents:
            single_trajectory[agent].append(
                (obs[agent], actions[agent], rewards[agent]))

    env.close()
    return single_trajectory, frames


def collect_trajectory(env_creator):  # Load policies
    policies = load_policies()
    # Create environment with 'rgb_array' mode to capture frames
    env = env_creator()
    single_trajectory = {agent: [] for agent in env.possible_agents}

    # Reset environment and initialize observations and actions
    obs = env.reset()[0]
    actions = {agent: policies[agent].compute_single_action(
        obs[agent])[0] for agent in env.agents}

    while env.agents:
        # Step environment with actions
        obs, rewards, terminations, truncations, infos = env.step(actions=actions)
        actions = {agent: policies[agent].compute_single_action(
            obs[agent])[0] for agent in env.agents}

        # Save observations, actions, rewards
        for agent in env.agents:
            single_trajectory[agent].append(
                (obs[agent], actions[agent], rewards[agent]))

    env.close()
    return single_trajectory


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


def save_frames_as_gif(frames, filename="trajectory.gif", fps=10):
    # Save frames as a GIF
    with imageio.get_writer(filename, mode="I", fps=fps) as writer:
        for frame in frames:
            writer.append_data(frame)
    print(f"GIF saved as {filename}")


def env_creator():
    return simple_adversary_v3.parallel_env(N=6, render_mode='rgb_array', max_cycles=200)


def merge_trajectories(trajectories_list):
    # Merge trajectories from multiple threads
    merged_trajectories = {agent: [] for agent in trajectories_list[0].keys()}

    for traj in trajectories_list:
        for agent, data in traj.items():
            merged_trajectories[agent].extend(data)

    return merged_trajectories


if __name__ == '__main__':
    # Collect trajectory and frames without multi-threading
    trajectories, frames = collect_trajectory_with_frames(env_creator)

    # Save the trajectory data
    save_trajectories_to_json(trajectories, 'results/sampled_trajectories.json')

    # Save the captured frames as a GIF
    save_frames_as_gif(frames, f"results/trajectory_replay_{method}.gif", fps=10)

    trajectories_list = []
    num_workers = 10
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(collect_trajectory, env_creator
                                   ) for _ in range(num_workers)]

        for future in as_completed(futures):
            trajectories_list.append(future.result())

    # Merge all trajectories into a single dictionary
    merged_trajectories = merge_trajectories(trajectories_list)
    save_trajectories_to_json(merged_trajectories, "trajectories.json")

    # Extract observations from merged_trajectories
    all_observations = []
    for agent, agent_data in merged_trajectories.items():
        if agent != 'adversary_0':
            for trajectory in agent_data:
                # First item in each trajectory is the observation
                observation = trajectory[0]
                all_observations.append(observation)

    all_observations = np.array(all_observations)

    policies = load_policies()
    temp_env = env_creator()
    act_result = {agent: policies[agent].compute_actions(all_observations, explore=False)[0] for agent in
                  temp_env.possible_agents if
                  agent != 'adversary_0'}
    print(act_result)

    actions_matrix = np.stack(list(act_result.values()))
    from sklearn.metrics.pairwise import cosine_similarity
    import pandas as pd

    cosine_similarities = cosine_similarity(actions_matrix)

    cosine_sim_df = pd.DataFrame(cosine_similarities,
                                 index=act_result.keys(),
                                 columns=act_result.keys())

    print(cosine_sim_df.to_markdown())
