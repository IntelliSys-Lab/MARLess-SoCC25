import pandas as pd
import glob

# Specify the directory where CSV files are stored
path = 'marless/marless_experiments/VDN/baseline/simple_spread/'
csv_files = glob.glob(path + "VDN*.csv")
print(csv_files)

# List to hold all dataframes
dataframes = []

# Variables to hold total actor and learner times across files
total_actor_times = []
total_learner_times = []
total_actor_times_serverful = []
total_learner_times_serverful = []


def calculate_total_times(df):
    total_actor_time = (df['actor_num'] * df['actor_time']).sum()
    total_learner_time = (df['policy_num'] * df['learner_time']).sum()
    return total_actor_time, total_learner_time


def calculate_total_times_serverful(df):
    total_actor_time = (df['actor_time']).sum()
    total_learner_time = (df['learner_time']).sum()
    return total_actor_time, total_learner_time


# Read and store all CSV files
for file in csv_files:
    df = pd.read_csv(file)
    dataframes.append(df)
    actor_time, learner_time = calculate_total_times(df)
    total_actor_times.append(actor_time)
    total_learner_times.append(learner_time)
    actor_time, learner_time = calculate_total_times_serverful(df)
    total_actor_times_serverful.append(actor_time)
    total_learner_times_serverful.append(learner_time)

# Calculate min, max, mean, and standard deviation total times
min_total_time = min(total_actor_times[i] + total_learner_times[i]
                     for i in range(len(total_actor_times)))
max_total_time = max(total_actor_times[i] + total_learner_times[i]
                     for i in range(len(total_actor_times)))
mean_total_time = sum(total_actor_times[i] + total_learner_times[i]
                      for i in range(len(total_actor_times))) / len(total_actor_times)

std_total_time = pd.Series([total_actor_times[i] + total_learner_times[i]
                            for i in range(len(total_actor_times))]).std()

# Calculate mean and standard deviation for actor and learner times
mean_total_actor_time = sum(total_actor_times) / len(total_actor_times)
mean_total_learner_time = sum(total_learner_times) / len(total_learner_times)

std_total_actor_time = pd.Series(total_actor_times).std()
std_total_learner_time = pd.Series(total_learner_times).std()

mean_total_actor_time_serverful = sum(
    total_actor_times_serverful) / len(total_actor_times_serverful)
mean_total_learner_time_serverful = sum(
    total_learner_times_serverful) / len(total_learner_times_serverful)

std_total_actor_time_serverful = pd.Series(total_actor_times_serverful).std()
std_total_learner_time_serverful = pd.Series(total_learner_times_serverful).std()

# Calculate costs
serverless_learner_cost = 0.0000166667 * 2048 / 1024 * mean_total_learner_time
serverful_learner_cost = 2.448 / 3600 * mean_total_learner_time_serverful
serverless_actor_cost = 0.0000166667 * 1024 / 1024 * mean_total_actor_time
serverful_actor_cost = 2.448 / 3600 * mean_total_actor_time_serverful

# Calculate standard deviation of costs
std_serverless_learner_cost = 0.0000166667 * 1090 / 1024 * std_total_learner_time
std_serverful_learner_cost = 2.448 / 3600 * std_total_learner_time_serverful
std_serverless_actor_cost = 0.0000166667 * 1090 / 1024 * std_total_actor_time
std_serverful_actor_cost = 2.448 / 3600 * std_total_actor_time_serverful

# Save the summary statistics to a separate CSV file
summary_df = pd.DataFrame({
    'mean_total_actor_time': [mean_total_actor_time],
    'std_total_actor_time': [std_total_actor_time],
    'mean_total_learner_time': [mean_total_learner_time],
    'std_total_learner_time': [std_total_learner_time],
    'mean_total_actor_time_serverful': [mean_total_actor_time_serverful],
    'std_total_actor_time_serverful': [std_total_actor_time_serverful],
    'mean_total_learner_time_serverful': [mean_total_learner_time_serverful],
    'std_total_learner_time_serverful': [std_total_learner_time_serverful],
    'max_total_time': [max_total_time],
    'mean_total_time': [mean_total_time],
    'std_total_time': [std_total_time],
    'min_total_time': [min_total_time],
    'serverless_learner_cost': [serverless_learner_cost],
    'serverless_actor_cost': [serverless_actor_cost],
    'std_serverless_cost': [std_serverless_actor_cost + std_serverful_learner_cost],
    'serverful_learner_cost': [serverful_learner_cost],
    'serverful_actor_cost': [serverful_actor_cost],
    'std_serverful_cost': [std_serverful_actor_cost + std_serverful_learner_cost],
})
summary_df.to_csv(path + "total_time_summary.csv", index=False)

# Concatenate dataframes vertically
combined_df = pd.concat(dataframes, ignore_index=True)

# Group by 'round' and calculate aggregated statistics
aggregated_df = combined_df.groupby('round').agg({
    'wall_clock_time': 'mean',  # Average wall_clock_time
    'duration': 'mean',        # Average duration
    'mean_reward': ['min', 'mean', 'max'],  # Average, max, and min mean_reward
    'actor_num': 'mean',       # Average actor_num
    'policy_num': 'mean',      # Average policy_num
    'actor_time': 'mean',      # Average actor_time
    'learner_time': 'mean'     # Average learner_time
}).reset_index()

# Flatten multi-level columns
aggregated_df.columns = [
    '_'.join(col).strip('_') if isinstance(col, tuple) else col
    for col in aggregated_df.columns
]

# Rename columns to desired names
aggregated_df.rename(columns={
    'mean_reward_min': 'min_mean_reward',
    'mean_reward_mean': 'mean_reward',
    'mean_reward_max': 'max_mean_reward',
}, inplace=True)

# Save the aggregated dataframe to a new CSV file
aggregated_df.to_csv(path + "aggregated_results.csv", index=False)

print(f"Aggregation completed. Results saved to '{path}aggregated_results.csv'.")
print(f"Total time summary saved to '{path}total_time_summary.csv'.")
