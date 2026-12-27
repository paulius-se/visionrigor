# Reproducing the benchmarks

These scripts repeat the comparison in [docs/benchmarks.md](../docs/benchmarks.md). They are not part of the
installed package. **No dataset is included or downloaded.** You get the files yourself, under the terms
of their owners.

## Steps

```bash
pip install -e ".[embeddings]" -r benchmarks/requirements.txt

python benchmarks/prepare.py cifar10h --archive cifar-10-python.tar.gz --counts cifar10h-counts.npy --output datasets/cifar10h
python benchmarks/run.py datasets/cifar10h --download-model
```

`prepare.py` writes the images as `images/<class>/<file>` and the checked labels as `reference.csv`.
`run.py` runs `visionrigor filter` with its default settings, ranks the same probabilities with Cleanlab, and
writes `report.md` and `results.json`. Options it does not know go to the filter, for example `--device cpu`.

`/datasets/` is ignored by git. Do not commit any of these files.
CIFAR-10H is the smallest and a good start.

## Where the files come from

| Command | Files | Terms, as stated by the source |
|---|---|---|
| `cifar10h` | [`cifar-10-python.tar.gz`](https://www.cs.toronto.edu/~kriz/cifar.html) and [`cifar10h-counts.npy`](https://github.com/jcpeterson/cifar-10h/tree/master/data) | CIFAR-10: none stated. CIFAR-10H: CC BY-NC-SA 4.0 |
| `food101n` | [`food-101n.zip`](https://www.kaggle.com/datasets/kuanghueilee/food-101n), 7.9 GB | non-commercial research only |
| `imagenet --parquet` | [the 14 files `validation-*.parquet`](https://huggingface.co/datasets/ILSVRC/imagenet-1k), 6.7 GB | non-commercial research, access after registration |
| `imagenet --reimagenet` | [`reannotation.jsonl`, `label_names.json`, `class_update_config.json`](https://huggingface.co/datasets/vrg-prague/ReImageNet) | CC BY 4.0, access after registration, not to be passed on |
| `imagenet --biologists` (optional) | [`Biodiversity_ImageNet_Image_data.csv`](https://github.com/RolnickLab/ImageNetBiodiversity/tree/main/annotated-data) | MIT |

Read the terms at the source before you use the data. They can change.

Versions used for the published results:

| Source | Version |
|---|---|
| ImageNet | Hugging Face revision `49e2ee26f3810fb5a7536bbf732a7b07389a47b5` |
| ReImageNet | Hugging Face revision `4230bf2b5f558681e4fd04078bbd5de5137d84f6` |
| Biologists' labels | commit `7d7fa7c3a7b2ef576e90bff6c6cb2b69b491045e` |
| CIFAR-10H | commit `389f22d9d300ec71a4c44735d46f550c94b957ab` |
| CIFAR-10 archive | MD5 `c58f30108f718f92721af3b95e74349a` |
| Food-101N archive | MD5 `e60dc5f5837d3d46cceae9e360259518` |

## Which code gave the published results

| Results | Evaluated code | Difference to version 0.1.0 |
|---|---|---|
| ImageNet, CIFAR-10H | commit `b76567b` | The lists were sorted by the combined rank. All ranks and decisions are computed the same way |
| Food-101N | commit `5e2c5ec` | Only the classifier order could be chosen. All ranks and decisions are computed the same way |

- The same ranks and decisions were confirmed with the later code, which has `--order`, on CIFAR-10H and
  Food-101N. ImageNet was not run again.
- `run.py` was written after the experiments. Its calculations were checked with the stored rankings of all three
  runs: every average precision, precision and recall is identical. The complete chain, from the downloaded files to the
  report, was only run on synthetic data.
- `prepare.py` gave the same reference labels as in the experiments, for all images of all three datasets.

Environment: Python 3.11, PyTorch 2.16.0, Transformers 5.27.1, NumPy 2.4.6, Pillow 13.0.0, macOS on Apple silicon
with its GPU, and the versions in [requirements.txt](requirements.txt).

## What can differ

- **Embeddings** depend slightly on the device and the versions of PyTorch and Pillow. A few images then change
  places, and the last digit of a result can change.
- **Intervals** come from random samples. The seed is fixed, but the original experiments drew their samples in
  another order. Expect small differences in the last digit.
- **Newer versions of the datasets** can have other labels.
