import time
import tracemalloc
import psutil
import os
from contextlib import contextmanager

import threading


@contextmanager
def marless_tracing(name="Code Block", start=None):
    """
    Context manager for tracing execution time and average memory usage.

    Args:
        name (str): Name or description of the code block being traced.
    """
    # Variables to store memory samples
    memory_samples = []
    running = True

    process = psutil.Process(os.getpid())
    memory_samples.append(process.memory_info().rss)
    # Function to monitor memory usage
    # def monitor_memory():
    #     process = psutil.Process(os.getpid())
    #     while running:
    #         memory_samples.append(process.memory_info().rss)  # RSS in bytes
    #         time.sleep(0.1)  # Sample every 0.1 seconds

    # # Start memory monitoring in a separate thread
    # monitor_thread = threading.Thread(target=monitor_memory)
    # monitor_thread.start()

    # Record start time
    start_time = time.time()

    try:
        yield  # Run the code block
    finally:
        # Record end time
        end_time = time.time()
        # Stop monitoring
        running = False
        # monitor_thread.join()  # Wait for the thread to finish

        memory_samples.append(process.memory_info().rss)

        # Calculate average memory usage
        avg_memory = sum(memory_samples) / len(memory_samples) if memory_samples else 0

        # Print results
        print(f"Tracing: {name}")
        print(f"Execution Time: {end_time - start_time:.2f} seconds")
        print(f"Average Memory Usage: {avg_memory / 1024 ** 2:.2f} MB")
        print("-" * 50)

        from marless.storage import add_profiling_trace, get_redis_connection

        redis = get_redis_connection()
        add_profiling_trace(redis, name, start if start else start_time,
                            end_time, avg_memory / 1024 ** 2)
