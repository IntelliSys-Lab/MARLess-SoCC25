# Import necessary libraries
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pettingzoo.mpe import simple_adversary_v3
from ray.rllib import Policy
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Function to collect trajectories


def plot_3d_agent_trajectories(agent_obs_reduced, agent_actions):
    fig = plt.figure(dpi=200)  # Set higher DPI for better resolution
    ax = fig.add_subplot(111, projection='3d')

    # Define colors for each agent
    colors = plt.cm.tab10(np.linspace(0, 1, len(agent_obs_reduced)))

    # Plot each agent's trajectory
    for i, (agent, obs_reduced) in enumerate(agent_obs_reduced.items()):
        obs_dim1 = obs_reduced[:, 0]
        obs_dim2 = obs_reduced[:, 1]
        actions = np.array(agent_actions[agent])

        # Plot agent data with unique color
        ax.scatter(obs_dim1, obs_dim2, actions,
                   label=agent, color=colors[i], marker='o', s=5)

    # Labels, legend, and color bar
    ax.set_xlabel('Observation Dimension 1')
    ax.set_ylabel('Observation Dimension 2')
    ax.set_zlabel('Action')
    plt.legend(title="Agents")
    plt.title("3D Agent Distribution in Observation-Action Space")
    plt.savefig('marless/marless_experiments/3d_plot.png',
                dpi=200)  # Save with higher DPI
    plt.show()

# Function to plot in 2D


def plot_2d_agent_trajectories(agent_obs_data, agent_actions):
    fig, ax = plt.subplots(dpi=200)  # Set higher DPI for better resolution

    # Define colors for each agent
    colors = plt.cm.tab10(np.linspace(0, 1, len(agent_obs_data)))

    # Perform PCA to reduce observations to 1D for the x-axis in 2D plot
    pca_2d = PCA(n_components=1)
    for i, (agent, obs_data) in enumerate(agent_obs_data.items()):
        # Apply PCA and get the single observation dimension
        obs_reduced_1d = pca_2d.fit_transform(np.array(obs_data))
        actions = np.array(agent_actions[agent])

        # Plot agent data with unique color
        ax.scatter(obs_reduced_1d, actions, label=agent,
                   color=colors[i], marker='o', alpha=0.7, s=10)

    # Labels, legend, and title
    ax.set_xlabel('Observation Dimension (reduced)')
    ax.set_ylabel('Action')
    plt.legend(title="Agents")
    plt.title("2D Agent Distribution in Observation-Action Space")
    plt.savefig('marless/marless_experiments/2d_plot.png',
                dpi=200)  # Save with higher DPI
    plt.show()

# Function to slice the 3D data and plot multiple subplots based on action ranges


# Function to slice the 3D data and plot multiple subplots based on action ranges
def plot_sliced_action_layers(agent_obs_reduced, agent_actions, num_slices=5):
    # Calculate action value ranges for slicing
    all_actions = np.concatenate(list(agent_actions.values()))
    action_min, action_max = all_actions.min(), all_actions.max()
    action_ranges = np.linspace(action_min, action_max, num_slices + 1)

    # Calculate layout for subplots: two rows
    n_cols = math.ceil(num_slices / 2)
    fig, axes = plt.subplots(2, n_cols, figsize=(15, 10), dpi=200)
    axes = axes.flatten()  # Flatten axes array for easier indexing

    # Define colors for each agent
    colors = plt.cm.tab10(np.linspace(0, 1, len(agent_obs_reduced)))

    # Iterate through each slice range
    for i in range(num_slices):
        ax = axes[i]
        action_lower, action_upper = action_ranges[i], action_ranges[i + 1]

        for j, (agent, obs_reduced) in enumerate(agent_obs_reduced.items()):
            actions = np.array(agent_actions[agent])

            # Filter observations based on the current action slice
            if i == num_slices - 1:
                # Include action_max in the final slice
                mask = (actions >= action_lower) & (actions <= action_upper)
            else:
                mask = (actions >= action_lower) & (actions < action_upper)

            obs_slice = obs_reduced[mask]

            # Scatter plot for the current slice
            if len(obs_slice) > 0:
                ax.scatter(obs_slice[:, 0], obs_slice[:, 1],
                           color=colors[j], label=agent, alpha=0.7, marker='o', s=10)

        # Labeling and title for each slice
        ax.set_xlabel("Observation Dimension 1")
        ax.set_ylabel("Observation Dimension 2")
        ax.set_title(f"Actions: {action_lower:.2f} to {action_upper:.2f}")
        ax.legend(title="Agents", loc="best")

    # Remove any empty subplots (if num_slices is odd)
    for i in range(num_slices, len(axes)):
        fig.delaxes(axes[i])

    plt.suptitle("2D Slices of Observation Space by Action Levels")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('marless/marless_experiments/2d_sliced_plot.png', dpi=200)
    plt.show()


def plot_all(filepath='marless/marless_experiments/results/sampled_trajectories.json'):
    with open(filepath, 'r') as json_file:
        trajectories = json.load(json_file)
    # Prepare agent-specific data for PCA and plotting
    agent_obs_reduced = {}
    agent_actions = {}

    pca = PCA(n_components=2)  # Instantiate PCA once for the 3D plot
    for agent, traj in trajectories.items():
        obs_data = [obs for obs, _, _ in traj]
        action_data = [action for _, action, _ in traj]

        # Perform PCA for the agent's observations for 3D plot
        obs_reduced = pca.fit_transform(np.array(obs_data))

        # Store reduced observations and actions for each agent
        agent_obs_reduced[agent] = obs_reduced
        agent_actions[agent] = action_data

    print(len(agent_obs_reduced[agent]))

    # Call plotting functions
    plot_3d_agent_trajectories(agent_obs_reduced, agent_actions)
    plot_2d_agent_trajectories({agent: [obs for obs, _, _ in trajectories[agent]] for agent in trajectories},
                               agent_actions)
    plot_sliced_action_layers(agent_obs_reduced, agent_actions, num_slices=5)


plot_all()
