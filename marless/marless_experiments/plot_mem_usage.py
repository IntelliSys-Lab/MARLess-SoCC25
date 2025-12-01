from collections import defaultdict
import json
import csv
import matplotlib.pyplot as plt


def load_json(file_path):
    """Load JSON data from a file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def calculate_memory_time(data, extend_duration=False):
    """
    Calculate total memory-time for each component.
    Also returns the average duration for each component.
    If `extend_duration` is True, extend durations under the relevant coordinator.
    """
    memory_time = {}
    duration_info = {}

    coordinators = []
    time_shift = min([entry[1] for entry in data])

    # Step 1: Collect all coordinator durations
    for entry in data:
        if entry[0] == "coordinator":
            coordinators.append((entry[1] - time_shift, entry[2] - time_shift))

    # Step 2: Process all entries
    for entry in data:
        component, start, end, avg_memory = entry

        # Adjust start and end times by the time_shift
        start -= time_shift
        end -= time_shift

        # If extend_duration is True, match the component to its coordinator
        if extend_duration and component != "coordinator":
            for c_start, c_end in coordinators:
                if start >= c_start and end <= c_end:
                    start, end = c_start, c_end
                    break

        # Calculate memory-time for the component
        duration = end - start
        mem_time = avg_memory * duration

        # Accumulate total memory-time for the component
        if component not in memory_time:
            memory_time[component] = 0
        memory_time[component] += mem_time

        if component not in duration_info:
            duration_info[component] = {"total_duration": 0, "count": 0}
        duration_info[component]["total_duration"] += duration
        duration_info[component]["count"] += 1

    average_duration = {}
    total_duration = {}
    for comp, info in duration_info.items():
        average_duration[comp] = info["total_duration"] / info["count"]
        total_duration[comp] = info["total_duration"]

    return memory_time, average_duration, total_duration


def plot_profiling(data, title="Profiling Time Breakdown"):
    filtered_data = [(c, s, e, m) for (c, s, e, m) in data if c != "coordinator"]
    if not filtered_data:
        print("No non-coordinator data to plot.")
        return

    # 找出全局最小start，用于归一化处理
    min_start = min(entry[1] for entry in filtered_data)

    # 对 start 和 end 进行归一化
    normalized_data = []
    for c, s, e, m in filtered_data:
        normalized_data.append((c, s - min_start, e - min_start, m))

    # 获取组件列表（不含coordinator）
    components = sorted(set([entry[0] for entry in normalized_data]))

    # 为每个component分配一个颜色，这里使用matplotlib的tab10调色板
    color_map = {}
    color_cycle = plt.cm.get_cmap('tab10', len(components))
    for i, comp in enumerate(components):
        color_map[comp] = color_cycle(i)

    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 3))

    # 将所有组件绘制在同一水平线上(y=0)，高度为0.8
    y_pos = 0
    y_height = 0.8

    # 绘制
    for (component, start, end, avg_memory) in normalized_data:
        duration = end - start
        color = color_map[component]
        ax.broken_barh([(start, duration)], (y_pos, y_height),
                       facecolors=color, edgecolor='black', alpha=0.8)

    ax.set_xlabel("Time (normalized)")
    ax.set_yticks([])  # 因为都在同一条线上，不需要y轴刻度
    ax.set_title(title)

    # 添加图例：每个component对应一块颜色
    legend_handles = []
    for comp in components:
        legend_handles.append(plt.Line2D([0], [0], color=color_map[comp], lw=10))
    ax.legend(legend_handles, components, title="Components",
              bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig(file_path.split('.')[0] + '.svg')


def plot_hierarchical_profiling(data, target_component, title="Hierarchical Profiling Time Breakdown"):
    filtered_data = []
    target_prefix = target_component + ":"
    for c, s, e, m in data:
        if c == target_component or c.startswith(target_prefix):
            filtered_data.append((c, s, e, m))

    if not filtered_data:
        print(f"No data found for the target component: {target_component}")
        return

    # 按层级分组并计算每个组件的总时间
    level_component_times = defaultdict(lambda: defaultdict(list))
    for component, start, end, avg_memory in filtered_data:
        level = component.count(":")  # 通过":"的数量判断层级
        duration = end - start
        level_component_times[level][component].append(duration)

    # 计算每个层级的总时间
    level_total_times = {}
    level_component_total_times = {}
    
    total_length = len(level_component_times[1][target_component])
    # total_length = 1
    print(total_length)
    for level, components in level_component_times.items():
        component_total_times = {
            comp: sum(times) / total_length for comp, times in components.items()}
        level_total_times[level] = sum(component_total_times.values())
        level_component_total_times[level] = component_total_times

    # 生成组件到颜色的映射
    unique_components = set(
        c for comps in level_component_total_times.values() for c in comps.keys())
    color_map = plt.cm.get_cmap('tab20', len(unique_components))
    component_color_map = {component: color_map(
        i) for i, component in enumerate(sorted(unique_components))}

    # 绘制堆叠柱状图
    fig, ax = plt.subplots(figsize=(12, 5))
    levels_sorted = sorted(level_total_times.keys())
    bottom_values = [0] * len(levels_sorted)

    for level in levels_sorted:
        level_components = level_component_total_times[level]
        for component, total_time in level_components.items():
            proportion = total_time / \
                sum(level_components.values()) * level_total_times[level]
            ax.bar(
                level, proportion, bottom=bottom_values[levels_sorted.index(level)],
                color=component_color_map[component],
                edgecolor='black'
            )
            bottom_values[levels_sorted.index(level)] += proportion

    # 设置图表
    # ax.set_xlabel("Hierarchy level")
    ax.set_ylabel("Average lantency (s)")
    ax.set_title(title)
    ax.set_xticks(levels_sorted)
    ax.set_xticklabels([f"Level {level}" for level in levels_sorted])

    # 添加图例
    handles = [
        plt.Line2D([0], [0], color=color, lw=10, label=component)
        for component, color in component_color_map.items()
    ]
    ax.legend(handles=handles, title="Components",
              bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig(file_path.split('.')[0] + target_component + '.png')


def save_memory_time_to_csv(memory_time, avg_duration, total_duration, csv_file_path):
    """Save the memory-time data to a CSV file."""
    print(f'saving to {csv_file_path}')
    with open(csv_file_path, 'w') as csvfile:
        fieldnames = [
            'Component', 'Total Memory-Time (MB-seconds)', 'Average Latency', 'End-to-end Latency']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for component, total_mem_time in memory_time.items():
            writer.writerow({'Component': component, 'Total Memory-Time (MB-seconds)': total_mem_time,
                            'Average Latency': avg_duration[component], 'End-to-end Latency': total_duration[component]})


save_path = '/home/exouser/marless/marless/marless_experiments/results/traces'

# File paths
file_paths = [
    # "/home/exouser/marless/marless/marless_experiments/results/traces/PPO|simple_adversary|6_agents|100_rounds|test|2024-11-26 07:16:59.332606.json",
    # "/home/exouser/marless/marless/marless_experiments/results/traces/PPO|simple_adversary|6_agents|100_rounds|no_sharing|2024-11-26 07:08:06.601330.json",
    # "/home/exouser/marless/marless/marless_experiments/results/traces/PPO|simple_adversary|6_agents|100_rounds|no_sharing|2024-11-26 07:08:06.601330.json",
    # '/home/exouser/marless/marless/marless_experiments/results/traces/PPO|parallel_simple_adversary|6_agents|100_rounds|60_actors|test|2024-12-19 04:36:41.333327.json',
    # '/home/exouser/marless/marless/marless_experiments/results/traces/PPO|parallel_simple_adversary|6_agents|100_rounds|60_actors|no_sharing|2024-12-18 00:16:15.150520.json',
    # '/home/exouser/marless/marless/marless_experiments/results/traces/PPO|parallel_simple_adversary|6_agents|100_rounds|60_actors|test|2024-12-18 00:49:05.538326.json'

    # '/home/exouser/marless/marless/marless_experiments/official_results/full_version/tracing.json',
    # '/home/exouser/marless/marless/marless_experiments/official_results/without_scaling/tracing.json',
    # '/home/exouser/marless/marless/marless_experiments/official_results/without_sharing_max_scaling/tracing.json',
    # '/home/exouser/marless/marless/marless_experiments/official_results/without_sharing_min_scaling/tracing.json',
    # '/home/exouser/marless/marless/marless_experiments/official_results/without_sharing_avg_scaling/tracing.json',
    # '/home/exouser/marless/marless/marless_experiments/official_results/without_sharing_without_scaling/tracing.json',

    '/home/exouser/marless/marless/marless_experiments/official_results/debug/tracing.json',
    '/home/exouser/marless/marless/marless_experiments/official_results/debug/30_no_sharing_tracing.json',
    '/home/exouser/marless/marless/marless_experiments/official_results/debug/50_no_sharing_tracing.json',
    '/home/exouser/marless/marless/marless_experiments/official_results/debug/50_no_sharing_1_tracing.json',
    
]

# Labels for each dataset
labels = ["Memory Usage (marless)", "Memory Usage (w/o parameter sharing)",
          "Memory Usage (w/o scaling)"]

# Process files and calculate memory-time for each component
for i, file_path in enumerate(file_paths):
    data = load_json(file_path)

    # plot_profiling(data)

    plot_hierarchical_profiling(data, 'AgentLearner:calculating_hessian_eigen')

    # memory_time, avg_duration, total_duration = calculate_memory_time(data, extend_duration=False)

    # Save the memory-time data to a CSV file
    # save_memory_time_to_csv(memory_time, avg_duration, total_duration, file_path.split('.')[0]+'.csv')


# def calculate_memory_usage(data, extend_duration=False):
#     """
#     Calculate total memory usage at exact timesteps.
#     If extend_duration is True, extend durations under the relevant coordinator.
#     """
#     memory_usage = {}
#     coordinators = []
#     time_shift = min([entry[1] for entry in data])

#     # Step 1: Collect all coordinator durations
#     for entry in data:
#         if entry[0] == "coordinator":
#             coordinators.append((entry[1] - time_shift, entry[2] - time_shift))

#     # Step 2: Process all entries
#     adjusted_entries = []
#     for entry in data:
#         component, start, end, avg_memory = entry

#         # Adjust start and end times by the time_shift
#         start -= time_shift
#         end -= time_shift

#         # If extend_duration is True, match the component to its coordinator
#         if extend_duration and component != "coordinator":
#             # Find the coordinator this component belongs to
#             for c_start, c_end in coordinators:
#                 if start >= c_start and end <= c_end:
#                     start, end = c_start, c_end
#                     break

#         # Add the adjusted entry
#         adjusted_entries.append((start, end, avg_memory))

#     # Step 3: Calculate total memory usage at each exact timestep
#     current_time = 0
#     max_time = max(entry[1] for entry in adjusted_entries)
#     while current_time <= max_time:
#         total_memory = sum(
#             avg_memory
#             for start, end, avg_memory in adjusted_entries
#             if start <= current_time <= end
#         )
#         memory_usage[current_time] = total_memory
#         current_time += 1e-3  # Increment in small steps to mimic wallclock granularity

#     return memory_usage

# memory_usages = []
# for i, file_path in enumerate(file_paths):
#     data = load_json(file_path)

#     if i == 0:  # First file
#         memory_usage = calculate_memory_usage(data)
#     elif i == 1:  # Second file
#         memory_usage = calculate_memory_usage(data)
#     elif i == 2:  # Third file with extended durations
#         memory_usage = calculate_memory_usage(data)

#     memory_usages.append(memory_usage)


# def plot_memory_usage_subplots(memory_usages, labels, title):
#     """Plot memory usage for each dataset in separate subplots with shared axes and filled areas."""
#     num_plots = len(memory_usages)
#     fig, axes = plt.subplots(num_plots, 1, figsize=(12, 4 * num_plots), sharex=True, sharey=True)

#     for i, (memory_usage, label) in enumerate(zip(memory_usages, labels)):
#         times = sorted(memory_usage.keys())
#         total_memory = [memory_usage[t] for t in times]

#         # Plot in the respective subplot
#         ax = axes[i] if num_plots > 1 else axes  # In case there's only one subplot
#         ax.plot(times, total_memory, label=label)
#         ax.fill_between(times, total_memory, alpha=0.3)  # Fill area below the curve
#         ax.set_title(label)
#         ax.set_xlabel("Wallclock Time")
#         ax.set_ylabel("Total Memory Usage (MB)")
#         ax.grid()
#         ax.legend()

#     # Set the overall title for the figure
#     fig.suptitle(title, fontsize=16)
#     plt.tight_layout(rect=[0, 0, 1, 0.97])
#     plt.savefig(f'{save_path}/{title}.png')
#     plt.show()


# # Plot memory usage datasets in subplots
# plot_memory_usage_subplots(memory_usages, labels, "Memory Usage Comparison")
