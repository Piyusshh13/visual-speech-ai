import time
import psutil
import os

from backend.model_loader import load_model

process = psutil.Process(os.getpid())


def get_memory_mb():
    return process.memory_info().rss / (1024 ** 2)


print("Loading pretrained VSR model...")

memory_before = get_memory_mb()
start = time.perf_counter()

resources = load_model()

loading_time = time.perf_counter() - start
memory_after = get_memory_mb()

model = resources["modelmodule"]

total_params = sum(
    p.numel() for p in model.parameters()
)

print("\n========== MODEL LOADING RESULTS ==========")

print(f"Device: {resources['device']}")
print(f"Total parameters: {total_params:,}")
print(f"Loading time: {loading_time:.2f} seconds")
print(f"RAM before loading: {memory_before:.2f} MiB")
print(f"RAM after loading: {memory_after:.2f} MiB")
print(f"RAM increase: {memory_after - memory_before:.2f} MiB")

print(f"Training mode: {model.training}")
print("Model loaded successfully")