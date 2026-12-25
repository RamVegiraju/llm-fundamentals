"""Estimate single-GPU serving memory. Install transformers and run
python sample_calculator.py to fetch the model config and print the estimate.
"""

import math

from transformers import AutoConfig

# Deployment assumptions (1 GB = 10^9 bytes)
model_id = "mistralai/Mistral-7B-v0.3"
parameters = 7.3e9  # Approximate number of model weights
gpu_memory_gb = 80  # Total GPU memory budget
runtime_memory_gb = 8  # Reserve for activations, temporary buffers and overhead

sequence_length = 8192  # Cached tokens per request, including prompt and output
concurrency = 32  # Requests resident on the GPU at once

weight_bytes = 2  # Bytes per weight (BF16)
kv_bytes = 2  # Bytes per cached key or value element (BF16)

config = AutoConfig.from_pretrained(model_id)
num_layers = config.num_hidden_layers  # Each layer stores its own keys and values
hidden_size = config.hidden_size  # Features per token
num_heads = config.num_attention_heads  # Query heads per layer
num_kv_heads = config.num_key_value_heads  # KV heads shared across query heads

head_dim = getattr(config, "head_dim", None)
if head_dim is None:
    head_dim = hidden_size // num_heads  # Features per attention head

weight_memory = parameters * weight_bytes / 1e9

# Each KV head stores one key and one value vector per token per layer.
kv_per_token = 2 * num_layers * num_kv_heads * head_dim * kv_bytes
kv_per_sequence = kv_per_token * sequence_length / 1e9
kv_memory = kv_per_sequence * concurrency
total_memory = weight_memory + kv_memory + runtime_memory_gb

# Count whole sequences that fit after reserving weights and runtime memory.
available_kv_memory = max(0, gpu_memory_gb - weight_memory - runtime_memory_gb)
max_concurrency = math.floor(available_kv_memory / kv_per_sequence)

print(f"Model: {model_id}")
print(f"Transformer layers: {num_layers}")
print(f"Hidden dimension: {hidden_size}")
print(f"Query heads: {num_heads}")
print(f"KV heads: {num_kv_heads}")
print(f"Head dimension: {head_dim}")

print("\n--- GPU Memory Accounting ---")
print(f"Weights: {weight_memory:.2f} GB")
print(f"KV per token: {kv_per_token / 1024:.2f} KiB")
print(f"KV per sequence: {kv_per_sequence:.3f} GB")
print(f"Total KV cache: {kv_memory:.2f} GB")
print(f"Runtime memory: {runtime_memory_gb:.2f} GB")
print(f"Total memory: {total_memory:.2f} GB")
print(f"Remaining memory: {gpu_memory_gb - total_memory:.2f} GB")
print(f"Max theoretical concurrency: {max_concurrency}")
