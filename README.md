# VisionRigor

**Fast, local-first quality auditing for computer vision datasets.**

[![CI](https://github.com/paulius-se/visionrigor/actions/workflows/ci.yml/badge.svg)](https://github.com/paulius-se/visionrigor/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/paulius-se/visionrigor/blob/main/pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/paulius-se/visionrigor/blob/main/LICENSE)

VisionRigor helps you find images in a classification dataset that may not belong there: wrong labels, unusable
pictures, and copies shared by training and test data. It is for people who train image classifiers and
cannot look at every image themselves. It sorts the images by how unusual they look for their class. You check
the top of the list in your browser and decide.

![The review page. An orange ring is labelled "square". Below it are the most similar squares and the most similar images of other classes, all rings, then the scores and the buttons to judge the label.](https://github.com/paulius-se/visionrigor/raw/main/docs/assets/review-demo.png)

*The review page with the synthetic demo dataset. The ring was put among the squares on purpose.*

Try it with drawn shapes and planted mistakes. You need Git and Python 3.11 or newer:

```bash
git clone https://github.com/paulius-se/visionrigor.git
cd visionrigor
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -e ".[embeddings]"
visionrigor demo demo_data
visionrigor audit demo_data/train --output results/demo --download-model
```

Then open `results/demo/review.html` in a browser. If a step fails, see [Installation](#installation).

- **Local.** Images never leave your computer. No account, no API key, no telemetry.
- **Small.** One pretrained vision model computes image embeddings. No GPU is required.
- **A person decides.** The order shows where to look first. It does not prove that a label is right or wrong,
  and VisionRigor never changes your dataset.

> VisionRigor is in early development. Commands and file formats may still change.

## Which command for what

| | [`audit`](#quick-start) | [`filter`](#automatic-filtering-optional) | [`compare`](#copies-in-train-and-test) |
|---|---|---|---|
| Question | Which images should a person look at first? | How can a dataset be sorted that is too large to look through? | Do two splits share images? |
| How | measures how well each image fits its class. Nothing is trained | also trains a small linear classifier on the embeddings. It judges only images it was not trained on, or uses separate reference data | compares files, pixels and embeddings |
| Result | a ranking and a review page | lists: keep, possible mislabel, unsure, and the most suspicious ones | pairs of copies and very similar images |
| Keep in mind | unusual does not mean wrong | it also removes correct but difficult images | very similar does not mean copied |

Start with `audit`. Results on public datasets, also compared with Cleanlab, are in
[docs/benchmarks.md](https://github.com/paulius-se/visionrigor/blob/main/docs/benchmarks.md). Which ranking works best depends on the dataset.

## Installation

You need [Git](https://git-scm.com) and Python 3.11 or newer. Check the version first:

```bash
python3 --version
```

The Python that Apple provides on a Mac is older. With it, the installation stops with a misleading
message about a missing `setup.py`. Install a current version from
[python.org](https://www.python.org/downloads/) or with `brew install python`, then open a new terminal.

```bash
git clone https://github.com/paulius-se/visionrigor.git
cd visionrigor
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -e ".[embeddings]"
```

In every new terminal, run the `activate` line again before you use `visionrigor`.

The `embeddings` extra installs PyTorch and Transformers. This takes about 1 GB of disk space on a Mac,
and can take several times as much on Linux, where PyTorch brings libraries for NVIDIA GPUs. Without the
extra, you can still evaluate annotations and compare splits with `--no-embeddings`.

The first audit needs the model weights (88 MB from Hugging Face). They are only downloaded if you
allow it with `--download-model`. After that everything works offline.

**Platforms.** VisionRigor is developed on macOS with Apple silicon, and only there it was used with the real
embedding model. The automatic tests also run on Linux and Windows, with a stand-in for the model. NVIDIA GPUs
(`--device cuda`) are not tested. If a GPU is missing or fails, the CPU is used.

## Quick start

The demo dataset comes with the truth about its planted mistakes, so all steps can be tried:

```bash
visionrigor demo demo_data
visionrigor audit demo_data/train --output results/demo --download-model
visionrigor evaluate results/demo --annotations demo_data/planted.csv
visionrigor compare demo_data/train demo_data/test
```

Then your own dataset:

```bash
visionrigor audit path/to/dataset
```

The audit prints where its results are, for the first one `results/run_001`. Open `review.html` from that
directory in a browser, judge some images, click **Export CSV**, and evaluate:

```bash
visionrigor evaluate results/run_001 --annotations ~/Downloads/annotations_dataset_run_001.csv
```

The name of the exported file contains the names of your dataset folder and of the result directory.
Then continue with [a cleaner dataset](#from-the-review-to-a-cleaner-dataset).

## Dataset format

One folder per class, with JPEG, PNG or WebP files. Subfolders inside a class are fine.

```
dataset/
    apple/      001.jpg  002.jpg  ...
    banana/     001.jpg  ...
    0042/       001.jpg  ...        any name or code works
```

If the folders have codes, `--class-map classes.csv` supplies readable names. The file has the
columns `class_id,description`. Semicolons work as well.

## Commands

| Command | Purpose |
|---|---|
| `visionrigor audit DATASET` | Rank unusual images, find duplicates, write tables and a review page |
| `visionrigor review RUN` | Write another page: `--select apple`, `--top-k 500`, `--per-class`, or `--blind` |
| `visionrigor evaluate RUN --annotations FILE...` | Merge annotations, compare them with the ranking |
| `visionrigor compare A B` | Find the same or nearly the same images in two splits |
| `visionrigor filter DATASET` | Optional: sort all images into keep, possible mislabel and unsure, and list the most suspicious ones |
| `visionrigor demo DIR` | Draw the synthetic dataset |

```bash
visionrigor audit ./dataset --output ./results/run_01    # choose the result directory
visionrigor audit ./dataset --top-k 100                  # fewer images on the review page
visionrigor audit ./dataset --device cpu                 # or mps, cuda. Default: Apple GPU, else CPU
visionrigor audit ./dataset --images-per-class 200       # a reproducible random subset
visionrigor audit ./dataset --batch-size 8 --cooldown 0.2 --max-runtime 30   # go easy on a laptop
visionrigor compare ./train ./test --no-embeddings       # copies only, no model needed
visionrigor filter ./dataset --reference ./train         # judge with a classifier trained on other data
visionrigor filter ./dataset --set-aside 2               # a review budget of 2% instead of 1%
visionrigor filter ./dataset --order combined            # most suspicious: unlikely label and unusual look
```

`visionrigor COMMAND --help` lists all options.

## Example output

From the synthetic demo:

```
Dataset: 200 images, 5 classes of 40 to 40 images
Embeddings: 0 cached, 200 to compute

Most unusual images:
    1. circle/002.png  labelled circle, closest other class square
    2. square/001.png  labelled square, closest other class ring
    3. ring/001.png  labelled ring, closest other class square
    ...
Duplicate pairs: 0 exact, 0 near-identical, 172 very similar (to be checked)
```

A result directory contains:

| File | Content |
|---|---|
| `review.html` | Page to judge the most unusual images |
| `summary.md` | Overview, classes, confusions, duplicates, measured times |
| `anomaly_scores.csv` | All images with every score, global rank and rank within the class |
| `class_summary.csv`, `confusions.csv` | Per class, and which classes lie close together |
| `duplicates.csv` | Copies and very similar images within the dataset |
| `config.json` | Settings, model revision and versions, to repeat the run |

## How the ranking works

Each image becomes a vector of 384 numbers with DINOv2 Small. Similar pictures get similar
vectors. Five scores ask how well an image fits the label it has:

| Score | High if |
|---|---|
| A. Centroid distance | it is far from the average of the other images of its class |
| B. Class neighbours | even its 5 most similar class members are not very similar |
| C. Margin | the average of another class is closer than its own |
| D. Label disagreement | its 5 or 10 most similar images have other labels |
| E. Combined | the mean percentile rank of A, B, C and D (10) is high |

The combined rank is the default order. Its parts have equal weights, which were not tuned.
For classes that look alike, sorting *within* one class by score D can be more useful than the
global order. The review page offers both.

## Reviewing

The page works without a server and loads nothing from the internet. For each image it shows the
label, the most similar images of the same class and of other classes, and on request the scores.

Six answers are possible: *Correct label, Incorrect label, Unassessable, Ambiguous, Other quality
issue, Skip*. A kind of issue, the correct class and a comment are optional. Keys `1` to `6` judge
an image and move on, `J`/`K` move, `N` finds the next open image, `?` shows all shortcuts.

Your notes are stored in the browser and are still there after a new audit of the same dataset.
Export them as CSV to keep them. **Import CSV** loads an export into another browser. It never
replaces an existing note that differs.

### Is the ranking any good for your data?

```bash
visionrigor review results/run_001 --blind --top 50 --control 50
visionrigor evaluate results/run_001 --annotations ~/Downloads/annotations_dataset_blind.csv
```

The blind page mixes the highest-ranked images with random ones and does not say which is which.
The evaluation then compares both groups, with confidence intervals. Do not open
`blind_review_selection.csv` before you are done.

## Evaluating annotations

`visionrigor evaluate` accepts one or more exports. An annotation belongs to the content of an
image and its class folder, so it stays valid if files are renamed or the dataset grows.

- Contradicting annotations are listed and left out, never resolved silently. `--prefer-last` lets
  later files win.
- Possible slips are pointed out, such as "incorrect" with a comment that names the assigned class.
- Images without annotation count as *not reviewed*, never as correct. Where the review has gaps,
  precision is given as a range.
- Label errors and image quality problems are counted separately.
- Recall is not reported, because it would need every image to be checked.

The merged annotations are saved as `annotations_merged.csv`. See
[docs/annotation-format.md](https://github.com/paulius-se/visionrigor/blob/main/docs/annotation-format.md) for the columns.

## From the review to a cleaner dataset

VisionRigor never changes your images, so this last step is yours. What usually makes sense:

| Your answer | What to do |
|---|---|
| *Incorrect label* | Move the image to its correct class, or leave it out |
| *Unassessable* | Leave it out. Such images can be useful for training a model that rejects bad input |
| *Ambiguous* | Decide on one rule for the whole class, then apply it to all similar images |
| *Correct label* | Keep it, even if it looks unusual. Rare views make a dataset better |

This script makes a copy of the dataset without the wrong and the unassessable images. The original stays
as it is:

```python
import csv, shutil
from pathlib import Path

shutil.copytree("dataset", "dataset_clean")
with open("results/run_001/evaluation/annotations_merged.csv", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        if row["annotation"] in ("Incorrect label", "Unassessable"):
            Path("dataset_clean", row["image_path"]).unlink()
```

Then audit `dataset_clean`. That is quick, because the embeddings are cached. If wrong labels still turn up
at the top, review more images with `visionrigor review results/run_002 --top-k 500`. Whether the cleaner
dataset gives a better model can only be shown by a test set that was checked by a person.

## Automatic filtering (optional)

`audit` sorts images for a person. If a dataset is too large for that, `filter` makes a decision for
every image:

```bash
visionrigor filter ./dataset                        # learns from the dataset itself
visionrigor filter ./dataset --reference ./train    # learns from another dataset
```

A linear classifier is trained on the embeddings and the labels as they are. It never judges an
image it was trained on: without a reference, the dataset is split into five parts, and each part is
judged by a classifier trained on the other four. Copies of a picture always stay in the same part.
Images that are also in the reference are left out and listed in `filter_excluded.csv`.

| Decision | Meaning | List |
|---|---|---|
| `KEEP` | the classifier predicts the assigned class with at least 0.90 | `filter_keep.csv` |
| `POSSIBLE_MISLABEL` | it predicts another class with at least 0.90 | `filter_possible_mislabel.csv` |
| `UNSURE` | everything else, and classes with fewer than five training examples | `filter_unsure.csv` |

`--keep-confidence` and `--mislabel-confidence` change the two limits. Each list has the assigned and
the predicted class, the probability of both, the reason, and three ranks. No image is moved, changed or
relabelled. The same data and settings give the same lists.

`--order` decides which images count as most suspicious and come first in every list:

| Order | Sorted by | First come images |
|---|---|---|
| `classifier` (default) | `classifier_rank` | whose assigned class got the lowest probability |
| `combined` | `overall_rank` | that also look unusual for their class: the mean of `classifier_rank` and of `anomaly_rank`, the rank of the audit |

Neither is best everywhere. On public datasets with labels checked by people, `combined` found more wrong
labels among food photos from the web (Food-101N) with a budget of 2% or more, and `classifier` found
more in the ImageNet validation set, see [docs/benchmarks.md](https://github.com/paulius-se/visionrigor/blob/main/docs/benchmarks.md). The decisions are the same
with both.

`--set-aside PERCENT` is a budget for review or exclusion. That share of the images, first in
the chosen order, is also written to `filter_set_aside.csv`, whatever their decision. You choose how many
images you can look at, or can afford to lose. The default of 1% is an arbitrary starting point. It says
nothing about how many labels are wrong in your dataset, and it is not a share that can be left out
unseen in general: the list can contain correct images, and mistakes remain outside it. Look through it
before you decide. Images of classes with fewer than five training examples are never set aside.

Before you use the lists, consider:

- **Do not relabel images automatically with the predicted class.** The classifier can be confident and
  wrong, for example with look-alike classes or several objects in one picture. Check
  `POSSIBLE_MISLABEL` by eye.
- **Correct but difficult images are lost** if you leave out `UNSURE` or the set-aside list. Unusual
  views, rare varieties and look-alike classes often end up there. Without them a training set is less
  diverse, and a model trained on it may generalize worse. `summary.md` shows how much every class loses.
- **It was not measured whether excluding images improves a trained model.** Compare both versions on a
  test set that was checked by a person and not filtered.
- **Do not filter a test set and then compare accuracies.** Without difficult images every model looks better.
- **The probabilities are the confidence of the classifier, not calibrated.** 0.90 does not mean that
  90% of the labels are right. Check a random sample of `KEEP` to learn how many errors are left.
- The classifier learns from your labels, including the wrong ones. If a class is mislabelled
  systematically, it learns the mistake.

## Copies in train and test

`visionrigor compare` separates four kinds of match:

| Match | Meaning |
|---|---|
| `exact_file` | the same bytes |
| `identical_pixels` | another file with the same decoded picture |
| `near_identical` | almost the same colours in every part, for example recompressed or resized |
| `very_similar` | close embeddings, different pixels |

The first two are certain. The third deserves a look. **The fourth is no evidence of leakage by
itself:** two photos of similar objects are often that close.

## Performance

- Embedding takes most of the time. How long depends on the device and the size of the photos. Every
  report lists the time measured for each step, so a run with `--images-per-class 20` is a quick way
  to estimate a large one.
- Embeddings are cached by image content and model settings. A second audit, a comparison or an
  interrupted run only computes what is missing.
- Neighbour searches compare all images with each other in blocks. The full similarity matrix is never
  created. Their time grows with the square of the number of images, but they only take a noticeable
  share of the time for very large datasets.
- `--cooldown`, `--batch-size` and `--max-runtime` limit the load.

## Privacy

Everything runs on your computer. The only network access is the model download you allow, and it
sends nothing about your images. Details are in [docs/dependencies.md](https://github.com/paulius-se/visionrigor/blob/main/docs/dependencies.md).

**Results are as private as your dataset.** The HTML pages contain pictures, and tables contain file
names and paths. Embeddings also reveal something about the images. `.gitignore` excludes
these files, and a check looks for what slips through:

```bash
python scripts/check_privacy.py             # files that git tracks or would add
python scripts/check_privacy.py --history   # also all earlier versions
```

Add your own words to look for, such as names of customers or products, to
`local/private_terms.txt`, which is ignored by git.

## Limitations

- A high rank means "unusual", not "wrong". Rare but correct images rank high too.
- **Look-alike classes are hard.** If the difference is a small sticker or a text, embeddings hardly
  see it.
- If most images of a class are wrong, the wrong ones look normal.
- Small classes give a rough idea of what is typical. A class with one image cannot be judged.
- The model looks at the centre of the picture at low resolution. Details near the border can be lost.
- One label per image. Detection and segmentation datasets are not supported.
- Nothing found among a few random images does not mean there is nothing. Read the intervals.

## Experimental: vision-language models

VisionRigor started as a test of whether local vision-language models can check labels. That part is
still available, needs [Ollama](https://ollama.com), and is not required for anything above. See
[docs/vlm-benchmark.md](https://github.com/paulius-se/visionrigor/blob/main/docs/vlm-benchmark.md).

## Development

```bash
pip install -e ".[dev]"
pytest                          # no GPU, network, model or Ollama needed
pytest -m integration           # with the real embedding model, if it is on this computer
python -m build && python scripts/check_privacy.py --dist dist/*
```

[CONTRIBUTING.md](https://github.com/paulius-se/visionrigor/blob/main/CONTRIBUTING.md) says how to help, [SECURITY.md](https://github.com/paulius-se/visionrigor/blob/main/SECURITY.md) how to report a vulnerability,
and [CHANGELOG.md](https://github.com/paulius-se/visionrigor/blob/main/CHANGELOG.md) what has changed. `scripts/make_screenshot.py` takes the picture at the top again.

```
src/visionrigor/    audit, review, evaluate, compare, filter, demo. vlm/ is the experimental part
tests/              fast tests with generated images
scripts/            privacy check, screenshot of the review page
benchmarks/         repeats the comparison on public datasets
docs/               benchmarks, formats, dependencies, vision-language benchmark
```

Please do not add pictures or results of real datasets to the repository, or to an issue.

## License

Apache License 2.0, see [LICENSE](https://github.com/paulius-se/visionrigor/blob/main/LICENSE). Copyright 2026 Paulius Serafinavičius.

The Python packages and the embedding model have their own licenses, see
[docs/dependencies.md](https://github.com/paulius-se/visionrigor/blob/main/docs/dependencies.md).
