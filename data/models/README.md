# Model configs

Each file is the `config.json` of one model, copied without change from its public repository on Hugging Face. A
`config.json` gives the dimensions of a model, for example the layer count and the hidden size. It has no weights.

To simulate one of these models, give the file as `model:` in an
[Experiment](../../docs/experiment-yaml.md). To simulate another model, give the path of its `config.json`.

| File | Source | Licence |
| --- | --- | --- |
| `llama_3_2_1b.json` | https://huggingface.co/meta-llama/Llama-3.2-1B/resolve/main/config.json | Llama 3.2 Community License |
| `qwen3_30b_a3b.json` | https://huggingface.co/Qwen/Qwen3-30B-A3B/resolve/main/config.json | Apache-2.0 |
| `qwen3_32b.json` | https://huggingface.co/Qwen/Qwen3-32B/resolve/main/config.json | Apache-2.0 |
| `qwen3_8b.json` | https://huggingface.co/Qwen/Qwen3-8B/resolve/main/config.json | Apache-2.0 |
