# RTX 4050 Laptop — Single-Node Benchmarks

| Suite | GPU placement | Backends | Files and results |
|---|---|---|---|
| [Full GPU](full-gpu/README.md) | Full GPU offload (`-ngl 99`) | llama.cpp, Ollama, ExLlamaV3 | [full-gpu/](full-gpu/) |
| [Hybrid](hybrid/README.md) | Partial GPU + CPU/RAM offload (`-ngl 8` / `num_gpu 8`) | llama.cpp, Ollama | [hybrid/](hybrid/) |

Each folder contains its own benchmark scripts, engine helpers, report and chart generators, methodology, and `artifacts/` directory. Run commands from the corresponding suite folder. See each README for the sweep, setup, metrics, and resume instructions.
