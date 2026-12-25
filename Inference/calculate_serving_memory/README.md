# LLM fundamentals

## Inference memory

Estimate how many full-length requests fit on one GPU using the model weights, key-value (KV) cache and a fixed runtime reserve.

| File | Purpose |
| --- | --- |
| [sample_calculator.py](sample_calculator.py) | Fetches the Mistral architecture and estimates memory use and theoretical concurrency. |

Run with Python 3 in a virtual environment. The first run needs internet access to fetch the model configuration.

```sh
python -m pip install transformers
python sample_calculator.py
```

The defaults assume an 80 GB GPU, 8 GB of runtime overhead and BF16 weights and cache. At 32 requests with 8,192 tokens each, the estimate is 56.96 GB. Edit the deployment assumptions at the top of the script to explore other workloads.

Each token requires 128 KiB of KV cache. Each of the 32 layers stores a key and a value for each of 8 KV heads, with 128 BF16 elements per vector. The script reports GPU memory in decimal GB.

[Model configuration](https://huggingface.co/mistralai/Mistral-7B-v0.3/blob/main/config.json) · [KV cache layout](https://huggingface.co/docs/transformers/en/cache_explanation#cache-storage-implementation)
