# Benchmark of local vision-language models

Experimental and optional. It asks one question: can vision-language models that run on your own
computer check the labels of an image classification dataset?

It sends images to models in a local [Ollama](https://ollama.com) server and measures how often they
catch wrong labels, how often they raise false alarms, how they handle unclear images, and how long
it all takes. Cloud models are never used, and models are never downloaded for you. Install the ones
you want with `ollama pull <model>`.

```bash
visionrigor vlm run --list-models
visionrigor vlm run --smoke-test --all-vision-models
```

## Quick start with generated images

```bash
python examples/make_fixtures.py

visionrigor vlm run --dataset examples/fixtures/shapes --all-vision-models \
    --strategy both --negative-per-image 1

visionrigor vlm run --manifest examples/manifest.csv --all-vision-models --strategy both
```

The drawings only show that everything works. They say nothing about accuracy on photographs.

## First experiment on your own dataset

```bash
# 1. Check the selection. Writes nothing, makes no requests.
visionrigor vlm run --dataset ./dataset --max-classes 5 --images-per-class 20 \
    --negative-per-image 1 --strategy both --dry-run

# 2. Compare all installed models on the same images.
visionrigor vlm run --dataset ./dataset --all-vision-models --max-classes 5 \
    --images-per-class 20 --negative-per-image 1 --strategy both

# 3. Larger run with the best model.
visionrigor vlm run --dataset ./dataset --model <model> --max-classes 10 \
    --images-per-class 100 --negative-per-image 1 --strategy both

# 4. Check by hand what the report flagged, put the verdicts in a manifest,
#    and measure against verified labels.
visionrigor vlm run --manifest ./verified.csv --all-vision-models --strategy both
```

Step 4 matters most. Only `ground_truth` values checked by a person give accuracy figures.

Other useful commands:

```bash
visionrigor vlm run --resume results/experiment_001           # continue an interrupted run
visionrigor vlm run ... --max-runtime 30                      # stop cleanly after 30 minutes
visionrigor vlm run ... --max-image-size 256                  # also 384, 768, 1024, original
visionrigor vlm report results/experiment_001                     # rebuild reports, no inference
visionrigor vlm report results/experiment_001 --aliases more.csv  # settle unresolved subjects
```

Live progress counts images, not requests. With wrong labels added, an image is asked about
several times and counts as done after its last answer. The time per image covers all of these
requests, as in the report. With `--strategy both`, each strategy is counted separately.

## Input

**Directory:** one subdirectory per class, with JPEG, PNG or WebP files. The directory name is
the expected label, unless `--class-map` supplies a better one.

**Manifest:** a CSV with `image_path,expected_label` and an optional `ground_truth` of `MATCH`,
`MISMATCH`, `UNCERTAIN` or `UNASSESSABLE`. Paths are relative to the CSV file.

| Optional file | Format | Purpose |
|---|---|---|
| `--class-map` | `class_id,description` with header | Readable names for directories with IDs or codes |
| `--confusing-pairs` | two class names per line, no header | Similar classes, tested as separate hard negatives |
| `--aliases` | `alias,label` with header | Synonyms for independently named subjects |

Examples are in `examples/`. Semicolons work as separators too, as spreadsheet apps often write them.

## Strategies

- **direct** shows the image and the expected label and asks for `MATCH`, `MISMATCH`,
  `UNCERTAIN` or `UNASSESSABLE`. `--explain` also asks for one sentence of evidence, which
  changes speed and possibly answers, so benchmark it as its own configuration.
- **independent** shows only the image and asks what it is. Each image is processed once, and
  the answer is compared with every label by fixed rules. It counts as a mismatch only if the
  named subject is another known label. Anything else, such as "red apple" for "apple", is
  reported as unresolved rather than guessed.

Prompts are versioned files in `src/visionrigor/vlm/prompts/`. They never contain file names, directory names,
other labels or ground truth. Image metadata is removed before sending.

## Output

```
results/experiment_001/
    config.json         settings, model digests, full prompts
    manifest.csv        the selected images and pairs, saved before inference
    predictions.jsonl   every inference with raw response and timings, written immediately
    predictions.csv     one row per pair, model and strategy, for manual review
    summary.md          comparison tables, projections and cases to review
```

`results/` is ignored by Git. The files contain local paths and image names, so check them
before sharing.

## Reading the results

- **Three kinds of reference are never mixed:** original dataset labels (assumed right),
  synthetic wrong labels (assumed wrong), and human-verified ground truth. Without the last
  one, results show agreement with assumed labels, not accuracy.
- **Recall is end to end.** Abstentions, unresolved answers, invalid responses and failures on
  a mismatched pair all count as missed.
- **Small samples prove little.** No false alarm in 20 images still allows a true rate of
  about 16%. Every key rate comes with its counts and a 95% interval.
- **Prevalence decides usefulness.** With 1% wrong labels, a 5% false positive rate means that
  most flagged images are fine. The report projects precision for several prevalence levels.

`summary.md` ends with exact metric definitions.

## How runs are kept comparable

- All models get the same images, preprocessing, prompts and order, one request at a time.
- Temperature is 0, thinking is off, and model-specific repetition penalties are neutralised.
- Each model is unloaded first, so the cold start is real. A warm-up request follows before
  anything is measured.
- Ollama caches prompts, so requests for the same image are spread out. MLX models can even reuse
  prompts from an earlier, identical experiment. Requests served from the cache are left
  out of latency and throughput, and the report mentions them.
- A model must describe two generated images correctly before it is used. If it rejects
  structured output or the `think` parameter, the tool adapts and records that.
- Resume repeats failed requests, but not invalid answers: those are a result.

## Limitations

- Synthetic negatives are mostly easy. Real label errors tend to involve similar classes, so
  use `--confusing-pairs` and verified data before trusting recall.
- A deliberately "wrong" label can be right, for example when an image shows several objects
  or classes overlap ("fruit" and "apple").
- Independent identification matches exact names after simple normalisation. It does not know
  plurals or synonyms without an alias file, and needs mutually exclusive classes.
- Identical requests at temperature 0 can still differ slightly between runs and Ollama versions.
- `--max-runtime` includes model loading. With several models, later ones may not get a turn.
- Runtime projections are linear and ignore thermal throttling, which matters on laptops.
- Results are only reused within one experiment, not between experiments.
- Only one primary subject per image is considered.

## Embeddings instead of a language model

`visionrigor audit results/experiment_001` ranks the images of a finished experiment by embedding,
reuses the stored answers, and simulates how many model requests such a filter would have saved.
