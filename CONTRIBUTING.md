# Contributing

Thank you for your interest. VisionRigor is maintained by one person, so small and focused changes have the
best chance. For anything larger, please open an issue first.

## Setup

```bash
git clone https://github.com/paulius-se/visionrigor.git
cd visionrigor
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # add embeddings for the filter tests: ".[dev,embeddings]"
pytest
```

The tests need no GPU, network, model or Ollama. Without PyTorch, the tests of the filter are skipped.
`pytest -m integration` uses the real embedding model if it is already on your computer.

## Pull requests

- One topic per pull request, with a test for changed behaviour.
- Tests draw their own pictures. Do not add photographs, not even free ones.
- `numpy` and `pillow` are the only required packages. Please discuss new ones first.
- Name the encoding when you open text files, and use `pathlib`. The tests also run on Windows.
- Run `python scripts/check_privacy.py` before you commit.
- A change of a ranking or a default needs evidence from data that was not used to choose it. See
  [docs/benchmarks.md](docs/benchmarks.md) for what has been used already.

## Issues

Describe what you did, what you expected and what happened, with the output of `visionrigor --version` and your
operating system. If possible, show the problem with `visionrigor demo`.

**Never attach private data:** no images of your dataset, no review pages or screenshots of them, no result
tables, no embeddings, and no file names or paths that reveal something about your data.

## License

Contributions are licensed under [Apache-2.0](LICENSE), like the project.
