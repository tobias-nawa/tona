date: 2026-11-29
question: Qwen3-Embedding-0.6B Q8_0 (#66): CPU reference and CUDA path correctness and throughput on DGX Spark (sm_121) against llama.cpp b11876
setup: Qwen3-Embedding-0.6B-Q8_0.gguf, 43 fixed texts (tokens/vectors) and 4,537 repo chunks (3 timed passes) on DGX Spark
result: 43/43 tokens identical; vectors min cos 0.99928 vs engine CPU, mean 0.99962 over 4,537 chunks (top-10 neighbor overlap 0.9788); CUDA throughput 14,300 to **56,200 tok/s** (41.6 s)
file: research/measurements/2026-11-29-qwen3-embedding.md
