# Dependencies, model and network access

License names are those stated by the projects. Check them again before you redistribute anything.

## Python packages

| Package | License | Needed for |
|---|---|---|
| NumPy | BSD-3-Clause, parts under other permissive licenses | always |
| Pillow | MIT-CMU | always |
| PyTorch | BSD-3-Clause, parts under Apache-2.0, MIT and other permissive licenses | extra `embeddings` |
| Transformers | Apache-2.0 | extra `embeddings` |
| huggingface_hub, safetensors, tokenizers | Apache-2.0 | installed by Transformers |
| pytest, build | MIT | extra `dev` |
| Cleanlab | Apache-2.0 | only `benchmarks/` |
| scikit-learn, PyArrow | BSD-3-Clause, Apache-2.0 | only `benchmarks/` |
| Playwright | Apache-2.0 | only `scripts/make_screenshot.py` |

VisionRigor does not contain code of these packages. `pip` installs them from their own sources, with
their own licenses. PyTorch builds for NVIDIA GPUs bring NVIDIA libraries with separate terms.

## Pretrained model

| | |
|---|---|
| Model | DINOv2 Small, `facebook/dinov2-small` |
| Source | Hugging Face Hub, a fixed revision, see `src/visionrigor/embeddings.py` |
| License | Apache-2.0, according to its model card |
| Size | 88 MB |
| Stored in | the Hugging Face cache, usually `~/.cache/huggingface` |

The weights are not part of this repository or its packages. They are fetched only with
`--download-model`. The fixed revision keeps results comparable: if it ever changes, old embeddings are
not reused.

## Network access

| Step | Network |
|---|---|
| `pip install` | package index |
| First audit or filter with `--download-model` | Hugging Face, to fetch the weights. Without a login, with telemetry turned off |
| Every later audit, and all other commands | none |
| Review pages | none. Their security policy blocks all requests |
| `visionrigor vlm` | the local Ollama server only |

Inference runs on your computer, on the CPU or GPU.

## What is stored

| Where | What |
|---|---|
| Result directory | tables with file names, pages with pictures, settings with the path of the dataset |
| `embedding_cache/` next to it, or `--cache` | embeddings, and miniatures of 16 x 16 pixels for finding copies, by content hash |
| `visionrigor filter` | the lists in the result directory. The trained classifier is not stored, it is trained again in every run |
| Browser storage | your notes, until you clear the data of the browser |

Everything in this table is private if your dataset is.
