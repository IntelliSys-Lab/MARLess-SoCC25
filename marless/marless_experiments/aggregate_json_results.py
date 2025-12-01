import json
import pandas as pd
import glob

# Specify the directory where JSON files are stored
path = 'marless/marless_experiments/official_results/without_sharing_without_scaling/'
json_files = glob.glob(path + "PPO*.json")

# List to hold all data entries
data_entries = []

# Parse JSON files
for file in json_files:
    with open(file, 'r') as f:
        data = json.load(f)
        file_min_timestamp = min(entry["timestamp"] for entry in data)  # Minimum timestamp per file
        for entry in data:
            epoch = entry["epoch"]
            timestamp = entry["timestamp"] - file_min_timestamp + 15  # Align each file's timestamp
            rewards = sum(entry["rewards"].values())  # Sum rewards
            data_entries.append({
                "round": epoch + 1,  # round = epoch + 1
                "timestamp": timestamp,
                "total_rewards": rewards  # Store total rewards
            })

# Convert to DataFrame
df = pd.DataFrame(data_entries)

# Group by round and calculate required metrics
aggregated_df = df.groupby("round").agg({
    "timestamp": "mean",  # Average wall_clock_time
    "total_rewards": ["mean", "min", "max"]  # Mean, min, and max total rewards
}).reset_index()

# Flatten multi-level columns
aggregated_df.columns = [
    '_'.join(col).strip('_') if isinstance(col, tuple) else col
    for col in aggregated_df.columns
]

# Rename columns to desired names
aggregated_df.rename(columns={
    "timestamp": "wall_clock_time",
    "total_rewards_mean": "mean_reward",
    "total_rewards_min": "min_reward",
    "total_rewards_max": "max_reward"
}, inplace=True)

# Save the aggregated dataframe to a new CSV file
aggregated_df.to_csv(path + "aggregated_json_results.csv", index=False)

print(f"Aggregation completed. Results saved to '{path}aggregated_json_results.csv'.")
