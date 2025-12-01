from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
from marless.utils.tracing import marless_tracing
import ray
from ray.rllib import SampleBatch
from sklearn.neighbors import KernelDensity
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.cluster import KMeans

# Encoder to take agent ID and generate latent z (mean and logvar)


class Encoder(nn.Module):
    def __init__(self, num_agents, latent_dim):
        super(Encoder, self).__init__()
        self.agent_embedding = nn.Embedding(num_agents, latent_dim)
        self.fc_mu = nn.Linear(latent_dim, latent_dim)  # Mean of z
        self.fc_logvar = nn.Linear(latent_dim, latent_dim)  # Log-variance of z

    def forward(self, agent_id):
        z = self.agent_embedding(agent_id)
        mu = self.fc_mu(z)
        logvar = self.fc_logvar(z)
        return mu, logvar

# Decoder to take (obs, act, z) and predict (next_obs, next_reward)


class Decoder(nn.Module):
    def __init__(self, obs_dim, act_dim, latent_dim):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(obs_dim + act_dim + latent_dim, 128)
        self.fc2_obs = nn.Linear(128, obs_dim)  # Output layer for next observation
        self.fc2_rew = nn.Linear(128, 1)        # Output layer for next reward

    def forward(self, obs, action, z):
        x = torch.cat([obs, action, z], dim=-1)
        x = torch.relu(self.fc1(x))
        next_obs = self.fc2_obs(x)
        next_reward = self.fc2_rew(x)
        return next_obs, next_reward

# Function to compute the KL-divergence between two distributions


def kl_divergence(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

# Sampling latent variable z from the distribution defined by (mu, logvar)


def sample_z(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


def collect_trajectories(env, num_episodes=100):
    trajectories = {agent: [] for agent in env.possible_agents}

    for _ in range(num_episodes):
        env.reset()
        for agent in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            if termination or truncation:
                action = None
            else:
                action = env.action_space(agent).sample()

            env.step(action)

            if not termination and not truncation:
                trajectories[agent].append((observation, action, reward))

    env.close()
    return trajectories


def get_selective_sharing_fn(env):
    # def process_trajectories(trajectories):
    #     final_trajectories = {agent: [] for agent in trajectories}

    #     for agent, traj in trajectories.items():
    #         for i in range(len(traj) - 1):
    #             obs, action, reward = traj[i]
    #             next_obs, _, next_reward = traj[i + 1]
    #             final_trajectories[agent].append(
    #                 (obs, action, reward, next_obs, next_reward))

    #     return final_trajectories

    # def categorize_agents_by_spaces(env):
    #     categories = {}
    #     for agent in env.possible_agents:
    #         obs_space = env.observation_space(agent).shape
    #         action_space = env.action_space(agent).n if hasattr(
    #             env.action_space(agent), 'n') else env.action_space(agent).shape

    #         category_key = (obs_space, action_space)
    #         if category_key not in categories:
    #             categories[category_key] = []
    #         categories[category_key].append(agent)

    #     return categories

    # def prepare_encoder_decoder_data(trajectories, agents):
    #     data = []
    #     agent_ids = []
    #     for idx, agent in enumerate(agents):
    #         for (obs, action, reward, next_obs, next_reward) in trajectories[agent]:
    #             obs = np.array(obs, dtype=np.float32)
    #             action = np.array([action], dtype=np.float32)
    #             reward = np.array([reward], dtype=np.float32)
    #             next_obs = np.array(next_obs, dtype=np.float32)
    #             next_reward = np.array([next_reward], dtype=np.float32)

    #             combined_data = (obs, action, reward, next_obs, next_reward)
    #             data.append(combined_data)
    #             agent_ids.append(idx)  # Store the agent's index (ID)

    #     return np.array(data, dtype=object), np.array(agent_ids, dtype=np.int32)

    # def train_encoder_decoder(data, agent_ids, input_dim, act_dim, latent_dim=16, epochs=10, batch_size=64):
    #     num_agents = len(np.unique(agent_ids))

    #     encoder = Encoder(num_agents, latent_dim)
    #     decoder = Decoder(input_dim, act_dim, latent_dim)

    #     optimizer = optim.Adam(list(encoder.parameters()) +
    #                            list(decoder.parameters()), lr=1e-3)
    #     criterion_obs = nn.MSELoss()
    #     criterion_rew = nn.MSELoss()

    #     for epoch in range(epochs):
    #         encoder.train()
    #         decoder.train()

    #         perm = torch.randperm(len(data))
    #         data = data[perm]
    #         agent_ids = agent_ids[perm]

    #         epoch_loss = 0
    #         for i in range(0, len(data), batch_size):
    #             batch_data = data[i:i + batch_size]
    #             batch_agent_ids = torch.tensor(
    #                 agent_ids[i:i + batch_size], dtype=torch.long)

    #             # Unpack the batch data
    #             obs_batch = torch.tensor(
    #                 np.stack(batch_data[:, 0]), dtype=torch.float32)
    #             act_batch = torch.tensor(
    #                 np.stack(batch_data[:, 1]), dtype=torch.float32)
    #             next_obs_batch = torch.tensor(
    #                 np.stack(batch_data[:, 3]), dtype=torch.float32)
    #             next_rew_batch = torch.tensor(
    #                 np.stack(batch_data[:, 4]), dtype=torch.float32)

    #             # Pass agent IDs through encoder to get mu and logvar
    #             mu, logvar = encoder(batch_agent_ids)

    #             # Sample latent variable z from the distribution (mu, logvar)
    #             latent_z = sample_z(mu, logvar)

    #             # Pass through decoder to get predicted next_obs and next_rew
    #             pred_next_obs, pred_next_rew = decoder(obs_batch, act_batch, latent_z)

    #             # Compute reconstruction losses
    #             loss_obs = criterion_obs(pred_next_obs, next_obs_batch)
    #             loss_rew = criterion_rew(pred_next_rew, next_rew_batch)

    #             # Compute KL-divergence loss
    #             kl_loss = kl_divergence(mu, logvar)

    #             # Total loss is reconstruction loss + KL-divergence
    #             loss = loss_obs + loss_rew + kl_loss

    #             optimizer.zero_grad()
    #             loss.backward()
    #             optimizer.step()

    #             epoch_loss += loss.item()

    #         print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")

    #     return encoder, decoder

    # trajectories = process_trajectories(collect_trajectories(env))
    # categories = categorize_agents_by_spaces(env)

    # encoders = {}
    # decoders = {}
    # agent_to_cluster = {}

    # # Generate latent encodings for the agents in this category
    # def generate_latent_encodings(encoder, agents):
    #     agent_latents = {}

    #     for idx, agent in enumerate(agents):
    #         # Select the data corresponding to the current agent
    #         # Pass the agent's ID through the encoder to get latent representation
    #         agent_id_tensor = torch.tensor([idx], dtype=torch.long)
    #         with torch.no_grad():
    #             mu, logvar = encoder(agent_id_tensor)
    #             latent_z = sample_z(mu, logvar)
    #             agent_latents[agent] = latent_z.numpy()

    #     return agent_latents

    # # Perform K-means clustering on the agent latent encodings
    # def perform_clustering(agent_latents, num_clusters):
    #     agent_names = list(agent_latents.keys())
    #     latent_matrix = np.array([agent_latents[agent].flatten()
    #                              for agent in agent_names])

    #     # Perform K-Means clustering
    #     kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    #     clusters = kmeans.fit_predict(latent_matrix)

    #     # Create a mapping from agent to its assigned cluster
    #     agent_to_cluster = {
    #         agent_names[i]: f'sharing_{clusters[i]}' for i in range(len(agent_names))}

    #     return agent_to_cluster

    # # Apply clustering after encoder-decoder training
    # for category_key, agents in categories.items():
    # if len(agents) == 1:
    #     agent_to_cluster[agents[0]] = agents[0] + '_sharing_policy'
    #     continue

    # print(
    #     f"Training encoder-decoder for category: {category_key} with agents: {agents}")
    # data, agent_ids = prepare_encoder_decoder_data(trajectories, agents)

    # if len(data) == 0:
    #     print(
    #         f"No data for category {category_key}. Skipping encoder-decoder training.")
    #     continue

    # input_dim = data[0][0].shape[0]  # Observation space dimension
    # act_dim = data[0][1].shape[0]    # Action space dimension

    # start = time.time()
    # encoder, decoder = train_encoder_decoder(data, agent_ids, input_dim, act_dim)
    # print(f'Total training time for {category_key}: {time.time()-start}')

    # encoders[category_key] = encoder
    # decoders[category_key] = decoder

    # # Generate latent encodings for the agents in this category
    # agent_latents = generate_latent_encodings(encoder, agents)

    # # Perform clustering based on latent encodings
    # num_clusters = len(agents) // 2 if len(agents) > 1 else 1
    # category_clusters = perform_clustering(agent_latents, num_clusters)

    # # Update agent-to-cluster mapping
    # agent_to_cluster.update(category_clusters)

    agent_to_cluster = {"adversary_0": "adversary_0_sharing_policy", "agent_0": "sharing_2", "agent_1": "sharing_2",
                        "agent_2": "sharing_0", "agent_3": "sharing_1", "agent_4": "sharing_1", "agent_5": "sharing_2"}

    def mapping_fn(agent_id, episode, worker):
        return agent_to_cluster[agent_id]

    print("Final Agent to Cluster Mapping:", agent_to_cluster)
    with open('/home/exouser/marless/marless/marless_experiments/results/selective_sharing.json', 'w') as f:
        f.write(json.dumps(agent_to_cluster))
    return mapping_fn


def detect_decrease(performance_history: list, threshold: bool):
    start = time.time()
    x = np.arange(len(performance_history))
    slope, _ = np.polyfit(x, performance_history, 1)
    print(f'Current tendency: {slope}')
    print(f'Spent {time.time()-start} seconds detecting decrease')
    return slope < threshold


def get_trajectory_by_agent(agent_to_idx, idx_to_agent, t: list[SampleBatch]):
    print(agent_to_idx, idx_to_agent)
    trajectory_by_agent = {agent: [] for agent in agent_to_idx.keys()}
    # print(len(t[0]))
    for trajectory in t[-3:-1]:
        for policy_id, batch in trajectory.policy_batches.items():
            # print(policy_id, len(batch))
            for row in batch.rows():
                # print(row[SampleBatch.AGENT_INDEX])
                trajectory_by_agent[idx_to_agent[row[SampleBatch.AGENT_INDEX]]].append(
                    np.hstack((row[SampleBatch.OBS].flatten(),
                               row[SampleBatch.NEXT_OBS].flatten(),
                               np.array(row[SampleBatch.ACTIONS]).flatten(),
                               np.array(row[SampleBatch.REWARDS]).flatten()
                               )))
    # raise
    # print([len(t_by_a) for t_by_a in trajectory_by_agent.values()])
    return trajectory_by_agent


@ray.remote
def get_kl_divergence(trajectories):
    from marless.storage import get_all_trajectories, get_redis_connection, get_agent_to_index, set_agent_similarity, set_similarity_status
    redis = get_redis_connection()
    # trajectories = get_all_trajectories(redis)
    agent_to_idx = get_agent_to_index(redis)
    idx_to_agent = {idx: agent for agent, idx in agent_to_idx.items()}

    def normalize_kl_matrix(kl_matrix):
        max_kl = np.max(kl_matrix)
        min_kl = np.min(kl_matrix)
        normalized_kl = (max_kl - kl_matrix) / (max_kl - min_kl)
        return normalized_kl

    def compute_kl_divergence(trajectory_by_agent):
        agents = list(trajectory_by_agent.keys())
        agents = [agent for agent in agents if agent.split('_')[0] != 'adversary']
        n_agents = len(agents)
        kl_matrix = np.zeros((n_agents, n_agents))

        kde_models = {}
        for agent, data in trajectory_by_agent.items():
            try:
                kde = KernelDensity(kernel="gaussian", bandwidth=0.1).fit(data)
                kde_models[agent] = kde
            except Exception as e:
                print(e)
                print('still waiting for more trajectories...')
                print(len(trajectories))
                print(trajectory_by_agent)
                print(trajectories[0])
                for policy_id, batch in trajectories[0].policy_batches.items():
                    # print(policy_id, len(batch))
                    for row in batch.rows():
                        # print(row[SampleBatch.AGENT_INDEX],
                        #       idx_to_agent[row[SampleBatch.AGENT_INDEX]])
                        trajectory_by_agent[idx_to_agent[row[SampleBatch.AGENT_INDEX]]].append(
                            np.hstack((row[SampleBatch.OBS].flatten(),
                                       row[SampleBatch.NEXT_OBS].flatten(),
                                       np.array(row[SampleBatch.ACTIONS]).flatten(),
                                       np.array(row[SampleBatch.REWARDS]).flatten()
                                       )))
                print('===============================================')
                print({k: len(v) for k, v in trajectory_by_agent.items()})
                kde = KernelDensity(kernel="gaussian", bandwidth=0.1).fit(data)
                kde_models[agent] = kde
                # return
            # kde = KernelDensity(kernel="gaussian", bandwidth=0.5).fit(data)

        for i in range(n_agents):
            for j in range(n_agents):
                if i != j:
                    agent_i = agents[i]
                    agent_j = agents[j]

                    p_scores = kde_models[agent_i].score_samples(
                        trajectory_by_agent[agent_i])
                    q_scores = kde_models[agent_j].score_samples(
                        trajectory_by_agent[agent_i])

                    # Normalize scores to prevent overflow
                    p = np.exp(p_scores - np.max(p_scores))
                    q = np.exp(q_scores - np.max(q_scores))

                    # Re-normalize probabilities to sum to 1
                    p /= np.sum(p)
                    q /= np.sum(q)

                    # p = np.exp(kde_models[agent_i].score_samples(
                    #     trajectory_by_agent[agent_i]))
                    # q = np.exp(kde_models[agent_j].score_samples(
                    #     trajectory_by_agent[agent_i]))

                    p = np.clip(p, 1e-8, None)
                    q = np.clip(q, 1e-8, None)

                    kl_div = np.sum(p * np.log(p / q)) / len(p)
                    kl_matrix[i, j] = kl_div

        return agents, kl_matrix

    trajectory_by_agent = get_trajectory_by_agent(
        agent_to_idx, idx_to_agent, trajectories)

    try:
        agents, kl_matrix = compute_kl_divergence(trajectory_by_agent)
    except:
        return

    kl_matrix = normalize_kl_matrix(kl_matrix)

    set_agent_similarity(redis, agents, kl_matrix)
    set_similarity_status(redis, 1)

    return agents, kl_matrix


def get_parameter_sharing_fn(agents, kl_matrix, k: int):
    # with marless_tracing('ParameterSharing',time.time()):
    # agents, kl_matrix = get_kl_divergence()
    n_clusters = k
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(kl_matrix)

    agent_to_cluster = {agent: f'sharing_{int(labels[idx])}' for idx, agent in enumerate(
        agents)}

    agent_to_cluster['adversary_0'] = 'adversary_sharing_policy'
    print(labels)
    print(agent_to_cluster)

    def mapping_fn(agent_id, episode, worker):
        return agent_to_cluster[agent_id]

    return mapping_fn


# def get_test_sharing_fn(policies, env_creator, agents, k: int):
#     print('Calculating the possible set for next sharing...')
#     # def load_policies()

#     def collect_trajectory(env_creator):
#         # policies = load_policies()
#         # Create environment with 'rgb_array' mode to capture frames
#         env = env_creator()
#         single_trajectory = {agent: [] for agent in env.possible_agents}

#         # Reset environment and initialize observations and actions
#         obs = env.reset()[0]
#         actions = {agent: policies[agent].compute_single_action(
#             obs[agent])[0] for agent in env.agents}

#         while env.agents:
#             # Step environment with actions
#             obs, rewards, terminations, truncations, infos = env.step(actions=actions)
#             actions = {agent: policies[agent].compute_single_action(
#                 obs[agent])[0] for agent in env.agents}

#             # Save observations, actions, rewards
#             for agent in env.agents:
#                 single_trajectory[agent].append(
#                     (obs[agent], actions[agent], rewards[agent]))

#         env.close()
#         return single_trajectory

#     def merge_trajectories(trajectories_list):
#         # Merge trajectories from multiple threads
#         merged_trajectories = {agent: [] for agent in trajectories_list[0].keys()}

#         for traj in trajectories_list:
#             for agent, data in traj.items():
#                 merged_trajectories[agent].extend(data)

#         return merged_trajectories

#     trajectories_list = []
#     num_workers = 10
#     # with ProcessPoolExecutor(max_workers=num_workers) as executor:
#     #     futures = [executor.submit(collect_trajectory, env_creator
#     #                                ) for _ in range(num_workers)]

#     #     for future in as_completed(futures):
#     #         trajectories_list.append(future.result())
#     from pettingzoo.mpe import simple_adversary_v3

#     def creator():
#         return simple_adversary_v3.parallel_env(N=6)
#     for _ in range(num_workers):
#         trajectories_list.append(collect_trajectory(env_creator=env_creator))

#     merged_trajectories = merge_trajectories(trajectories_list)

#     all_observations = []
#     for agent, agent_data in merged_trajectories.items():
#         if agent != 'adversary_0':
#             for trajectory in agent_data:
#                 # First item in each trajectory is the observation
#                 observation = trajectory[0]
#                 all_observations.append(observation)

#     all_observations = np.array(all_observations)

#     act_result = {agent: policies[agent].compute_actions(all_observations, explore=True)[0] for agent in
#                   policies.keys() if
#                   agent != 'adversary_0'}

#     actions_matrix = np.stack(list(act_result.values()))
#     from sklearn.metrics.pairwise import cosine_similarity
#     import pandas as pd

#     cosine_similarities = cosine_similarity(actions_matrix)

#     # clustering
#     from sklearn.cluster import KMeans

#     num_clusters = k
#     print(num_clusters)

#     cosine_distances = 1 - cosine_similarities

#     kmeans_model = KMeans(n_clusters=num_clusters, random_state=0)
#     cluster_labels = kmeans_model.fit_predict(cosine_distances)

#     # print(cluster_labels)
#     good_agents = [agent for agent in agents if agent.split('_')[0] != 'adversary']
#     agent_to_cluster = {agent: f'sharing_{int(cluster_labels[idx])}' for idx, agent in enumerate(
#         good_agents)}

#     agent_to_cluster['adversary_0'] = 'adversary_sharing_policy'
#     print(cluster_labels)
#     print(agent_to_cluster)

#     def mapping_fn(agent_id, episode, worker):
#         return agent_to_cluster[agent_id]

#     return mapping_fn


def calculate_similarity(policies):

    def collect_trajectory(env_creator):
        # policies = load_policies()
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

    def merge_trajectories(trajectories_list):
        # Merge trajectories from multiple threads
        merged_trajectories = {agent: [] for agent in trajectories_list[0].keys()}

        for traj in trajectories_list:
            for agent, data in traj.items():
                merged_trajectories[agent].extend(data)

        return merged_trajectories

    trajectories_list = []
    num_workers = 10
    # with ProcessPoolExecutor(max_workers=num_workers) as executor:
    #     futures = [executor.submit(collect_trajectory, env_creator
    #                                ) for _ in range(num_workers)]

    #     for future in as_completed(futures):
    #         trajectories_list.append(future.result())
    from pettingzoo.mpe import simple_adversary_v3

    def creator():
        return simple_adversary_v3.parallel_env(N=3)
    for _ in range(num_workers):
        trajectories_list.append(collect_trajectory(env_creator=creator))

    merged_trajectories = merge_trajectories(trajectories_list)

    all_observations = []
    for agent, agent_data in merged_trajectories.items():
        if agent != 'adversary_0':
            for trajectory in agent_data:
                # First item in each trajectory is the observation
                observation = trajectory[0]
                all_observations.append(observation)

    all_observations = np.array(all_observations)

    act_result = {agent: policies[agent].compute_actions(all_observations, explore=False)[0] for agent in
                  policies.keys() if
                  agent != 'adversary_0'}

    actions_matrix = np.stack(list(act_result.values()))
    from sklearn.metrics.pairwise import cosine_similarity
    import pandas as pd

    print(actions_matrix.shape)
    cosine_similarities = cosine_similarity(actions_matrix)

    return cosine_similarities
