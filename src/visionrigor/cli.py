"""The `visionrigor` command."""

from __future__ import annotations

import sys

from visionrigor import __version__

USAGE = """usage: visionrigor COMMAND [options]

Find mislabeled images, visual outliers and duplicates in image classification datasets.
Everything runs on this computer.

  audit DATASET               rank unusual images, find duplicates, write a review page
  review RUN                  another review page: one class, single images, or a blind review
  evaluate RUN --annotations  compare human annotations with the ranking
  compare A B                 look for the same images in two splits, such as train and test
  filter DATASET              optional: sort images into keep, possible mislabel and unsure
  demo DIR                    draw a synthetic dataset with planted problems

  vlm run | report            experimental: check labels with local vision-language models

visionrigor COMMAND --help shows the options of a command."""

VLM_USAGE = """usage: visionrigor vlm run | report [options]

Experimental: check labels with local vision-language models. Needs Ollama, see docs/vlm-benchmark.md.

  vlm run       show images to the models and measure their answers
  vlm report    build the report of an experiment again

visionrigor vlm run --help shows the options of a command."""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # class names that the encoding of a Windows log cannot show
            stream.reconfigure(errors="backslashreplace")
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0 if argv else 2
    if argv[0] in ("-V", "--version"):
        print(f"visionrigor {__version__}")
        return 0
    command, rest = argv[0], argv[1:]
    if command == "vlm":
        if not rest or rest[0] in ("-h", "--help", "help"):
            print(VLM_USAGE)
            return 0 if rest else 2
        command, rest = f"vlm {rest[0]}", rest[1:]

    # Imported late, so that --help is fast and a command only needs its own dependencies.
    if command == "audit":
        from visionrigor.audit import main as start
    elif command == "review":
        from visionrigor.review import main as start
    elif command == "evaluate":
        from visionrigor.evaluation import main as start
    elif command == "compare":
        from visionrigor.compare import main as start
    elif command == "filter":
        from visionrigor.filtering import main as start
    elif command == "demo":
        from visionrigor.demo import main as start
    elif command == "vlm run":
        from visionrigor.vlm.benchmark import main as start
    elif command == "vlm report":
        from visionrigor.vlm.evaluate import main as start
    else:
        print(f"error: unknown command '{command}'\n\n{USAGE}", file=sys.stderr)
        return 2

    from visionrigor.dataset import DatasetError
    from visionrigor.embeddings import EmbeddingError

    try:
        return start(rest)
    except (DatasetError, EmbeddingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Embeddings computed so far are cached.", file=sys.stderr)
        return 130
