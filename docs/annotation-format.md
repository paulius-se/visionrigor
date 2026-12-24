# Annotation format

The review page exports a CSV file, and `visionrigor evaluate` reads it. Commas and semicolons both
work as separators.

| Column | Required | Content |
|---|---|---|
| `image_sha256` | yes | SHA-256 of the image file |
| `dataset` | | Name of the dataset folder, for information |
| `class_id` | yes | Class folder the image was judged in |
| `assigned_class` | yes | Readable class name at that time |
| `image_path` | | Path in the dataset. Empty in blind reviews |
| `annotation` | yes | One of the answers below |
| `issue` | | Kind of issue |
| `corrected_class` | | The correct class |
| `comment` | | Free text |
| `annotated_at` | | Time in UTC |
| `source` | | File the annotation came from, filled in when files are merged |

**Answers:** `Correct label`, `Incorrect label`, `Unassessable`, `Ambiguous`, `Other quality issue`,
`Skip`.

**Kinds of issue:** `Empty image or background`, `Occlusion`, `Poor image quality`,
`Multiple objects`, `Incorrect crop`, `Unexpected object`, `Other`.

## Identity

An annotation is identified by `image_sha256` and `class_id` together. The same picture in two class
folders is two questions with two answers. Renaming a file keeps its annotation. Changing its content,
even by saving it again, makes it a new image.

`pair_id` in `anomaly_scores.csv` is only a position in one run. Never use it to match anything
between runs.

## Merging

- The same answer in several files counts once, and all comments are kept.
- Different answers, different corrections or different kinds of issue are a contradiction. Those
  images are left out and listed in `annotation_conflicts.csv`.
- `Skip` gives way to a real answer.
- If a new evaluation would lose or change something in `annotations_merged.csv`, the old file is
  kept as `annotations_merged.previous_1.csv`.

## Exports of version 0.0.1

Early exports have no `image_sha256` and no `class_id`. They are matched by `image_path` and
`assigned_class`, and only within the dataset they were made for. Evaluate them once with a run of that
dataset, and use the resulting `annotations_merged.csv` from then on.
