# Benchmarks on public datasets

Three public datasets have labels that people checked again. They show how well VisionRigor puts wrong
labels at the top of its lists, compared with random selection and with
[Cleanlab](https://github.com/cleanlab/cleanlab).

**In short:**

- Every ranking found many more wrong labels than a random selection of the same size.
- No ranking was best everywhere. The normalized margin was best on ImageNet and the weakest on
  Food-101N. The combined ranking of VisionRigor was the other way round.
- The results took part in decisions about VisionRigor. They are **not an independent test** of its
  current default settings, see [below](#how-these-results-were-used).

They say nothing about other kinds of images, or about whether a model gets better when it is trained
without the images that were found.

## Datasets

| | ImageNet, validation set | CIFAR-10H | Food-101N |
|---|---|---|---|
| Images used | 50,000 | 10,000 | 57,608 |
| Classes | 1,000 | 10 | 101 |
| Pictures | photos of many kinds | 32 x 32 pixels | food photos from the web |
| Checked by | ReImageNet: new labels by annotators | about 51 people per image | verification labels published with the dataset |
| An error is | the original class is not among the new labels | most people chose another class | the verification label is 0, "wrong" |
| Errors | 3,517 (7.0%) | 77 (0.8%) | 10,663 (18.5%) |

**ImageNet.** [ReImageNet](https://huggingface.co/datasets/vrg-prague/ReImageNet) gives every image
one or more new labels. An image counts as wrong if neither its original class nor a class that
ReImageNet lists as equivalent is among them. For 1,580 images the annotators were not sure, and 949 show
no object of any class. These 2,529 images stay in the ranking and count as "not wrong". The annotators saw
suggestions of other models, which can influence them. An image with several objects counts as correct if
one of them has the original class.

A second reference exists for 269 animal classes:
[labels by biologists](https://github.com/RolnickLab/ImageNetBiodiversity) for 13,450 images, of which
1,648 (12.3%) are wrong and 454 undecided. **The two references often disagree.** Of the images that are
wrong for the biologists, ReImageNet calls 573 wrong and 564 correct. No list of errors is the truth.

**CIFAR-10H.** [CIFAR-10H](https://github.com/jcpeterson/cifar-10h) holds the answers of about 51 people
for each of the 10,000 test images of [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). In 3 images
two classes are equally frequent. They count as not wrong. With 77 errors, all results are uncertain,
as the wide intervals show. People also make mistakes with pictures this small.

**Food-101N.** [Food-101N](https://kuanghuei.github.io/Food-101N) has 310,000 images with labels from
web searches. Only the images with a verification label were used. 57,609 are listed, one is missing in the
archive. How these images were selected and how many people looked at each is not documented.

## Method

1. **Embeddings.** [DINOv2 Small](https://huggingface.co/facebook/dinov2-small), revision `ed25f3a`, with
   its own preprocessing: shortest edge 256 pixels, centre crop 224, ImageNet normalisation. One vector with
   384 numbers per image, normalized to length 1. The model was not trained further.
2. **Classifier.** Multinomial logistic regression on the embeddings (scaled by 10, L2 penalty 1e-5,
   L-BFGS with at most 150 iterations). The dataset is split into 5 parts with seed 42, and copies of a
   picture stay together. Each part is judged by a classifier trained on the other four with the original
   labels, errors included. No image is judged by a classifier that saw it.
3. **Rankings.** All use the same embeddings, and all except the first the same probabilities:

   | Ranking | Most suspicious are images |
   |---|---|
   | DINOv2 anomaly | that look unusual for their class: the combined score of `visionrigor audit`. No classifier |
   | Classifier | whose assigned class has the lowest probability: `filter --order classifier`, the default |
   | Combined | with the best mean of both ranks: `filter --order combined` |
   | Cleanlab `find_label_issues` | that Cleanlab 2.9.0 flags with its default filter, by self-confidence. The others follow in the same order |
   | Normalized margin | whose assigned class has the lowest probability compared with the best other class, from Cleanlab |

   Cleanlab's `self_confidence` score alone gives exactly the order of the classifier ranking.
4. **Budgets.** The first 1%, 5% and 10% of each ranking. Precision is the share of errors among them.
5. **Average precision** summarizes the whole ranking. A random order reaches the share of errors in the
   dataset. In brackets: 95% intervals from 2,000 bootstrap samples of the images. Intervals over classes
   are up to 3.5 times as wide.

The protocol, the definition of errors and the code were fixed before the reference labels were compared
with a ranking. The comparison of the normalized margin with the classifier on ImageNet was added later and
is exploratory. No setting was tuned on these labels.

## Results

### Average precision (%)

| Ranking | ImageNet | CIFAR-10H | Food-101N |
|---|---|---|---|
| Random | 7.0 | 0.8 | 18.5 |
| DINOv2 anomaly | 14.7 [14.1–15.5] | 7.9 [4.7–14.4] | 74.2 [73.3–75.0] |
| Classifier | 19.5 [18.5–20.6] | 12.4 [7.4–20.0] | 69.2 [68.3–70.1] |
| Combined | 16.9 [16.2–17.8] | 10.5 [6.4–16.8] | **74.7** [73.9–75.6] |
| Cleanlab `find_label_issues` | 20.6 [19.6–21.8] | 12.2 [7.3–19.8] | 62.0 [61.1–63.0] |
| Normalized margin | **23.4** [22.1–24.7] | **12.9** [7.5–20.4] | 51.0 [50.1–52.0] |

On CIFAR-10H the differences between the methods are smaller than the uncertainty.

### Precision (%) in the first 1%, 5% and 10%

| Ranking | ImageNet | CIFAR-10H | Food-101N |
|---|---|---|---|
| Random | 7.0 / 7.0 / 7.0 | 0.8 / 0.8 / 0.8 | 18.5 / 18.5 / 18.5 |
| DINOv2 anomaly | 17.6 / 17.8 / 17.0 | 13.0 / 6.4 / 4.1 | 94.3 / 88.7 / 81.1 |
| Classifier | 28.4 / 25.8 / 22.8 | 17.0 / 8.6 / 5.6 | 92.9 / 86.5 / 77.1 |
| Combined | 21.2 / 20.8 / 19.9 | 14.0 / 8.0 / 5.1 | 93.4 / 89.6 / 82.2 |
| Cleanlab `find_label_issues` | 29.8 / 28.3 / 24.5 | 15.0 / 8.6 / 5.6 | 90.8 / 82.1 / 69.4 |
| Normalized margin | 45.2 / 30.7 / 25.3 | 15.0 / 8.4 / 5.7 | 66.8 / 57.6 / 53.5 |

CIFAR-10H has fewer errors than 1% of its images, so no method can reach more than 77% there at 1%.

### ImageNet, second reference: biologists' labels for animals (%)

| Ranking | Average precision | Precision at 1% / 5% / 10% |
|---|---|---|
| Random | 12.3 | 12.3 / 12.3 / 12.3 |
| DINOv2 anomaly | 32.3 [30.2–34.7] | 46.3 / 40.5 / 38.6 |
| Classifier | 39.7 [37.1–42.1] | 71.6 / 53.7 / 46.3 |
| Combined | 36.7 [34.3–39.1] | 55.2 / 48.1 / 44.0 |
| Cleanlab `find_label_issues` | 40.9 [38.4–43.4] | 74.6 / 56.7 / 44.9 |
| Normalized margin | 39.9 [37.4–42.4] | 65.7 / 55.1 / 45.7 |

### Keeping only the images marked `KEEP`

With the default limit of 0.90:

| | ImageNet | CIFAR-10H | Food-101N |
|---|---|---|---|
| Images kept | 49% | 93% | 35% |
| Errors before | 7.0% | 0.8% | 18.5% |
| Errors among the kept images | 2.0% | 0.3% | 1.2% |
| Images without an error that are lost | 48% | 7% | 57% |

Fewer errors, at a price: the images lost are mostly correct but difficult ones. What this does to a model
trained on the rest was not measured.

## Which ranking for which dataset

These are observations from three datasets, not rules:

- **`--order classifier`** did better on ImageNet: many classes that look alike, few images per class.
- **`--order combined`** did better on Food-101N: labels from web searches, several hundred images per class. The
  advantage was clear from a budget of 2%. At 1% there was no clear difference.
- **The normalized margin** was strongest at small budgets on ImageNet and weakest on Food-101N. It is not
  part of VisionRigor. `benchmarks/run.py` shows how to compute it with Cleanlab.

A possible reason is the kind of error. Confusions between similar classes hardly look unusual, but the classifier
notices them. Pictures of something else entirely do look unusual. This explanation was not tested.

If you do not know which kind of error your dataset has, look at the first images of both orders, or judge
a [blind sample](../README.md#is-the-ranking-any-good-for-your-data).

## How these results were used

- The combined ranking was the first default of `visionrigor filter`. After ImageNet and CIFAR-10H the
  default became the classifier ranking.
- Food-101N was then used to test questions that were fixed in advance. It contradicted that choice for food
  photos. The result is the option `--order`. The default stayed.
- The normalized margin was left out because of its result on Food-101N.

So the defaults were chosen with knowledge of these numbers. For the final configuration, a fair test needs
a dataset that is not on this page. The model, the parts of the anomaly score, the classifier settings and the
limit of 0.90 were fixed earlier and not changed because of these results.

## Limitations

- The reference labels contain mistakes and matters of opinion, as the two ImageNet references show.
- DINOv2 may have seen many of these images or similar ones. Its training data was selected to resemble
  several datasets, including the training sets of ImageNet and Food-101
  ([paper](https://arxiv.org/abs/2304.07193), table 15). Results for unusual images can be worse.
- All three are well-known datasets with everyday subjects. There is no medical, industrial or satellite
  data, and no dataset with very few images per class. ImageNet has only 50 per class here.
- Only one embedding model was used. Cleanlab got the probabilities of VisionRigor's classifier.
  With other models, all numbers and their order can change.

## Reproducing the results

[benchmarks/README.md](../benchmarks/README.md) explains how, and what cannot be reproduced exactly.
This took the following on a computer with Apple silicon (embeddings included):

| | ImageNet | CIFAR-10H | Food-101N |
|---|---|---|---|
| `visionrigor filter` | 460 s | 36 s | 306 s |
| Peak memory | 4.7 GB | 1.2 GB | 2.1 GB |

## Sources

- ImageNet: [ILSVRC on Hugging Face](https://huggingface.co/datasets/ILSVRC/imagenet-1k)
- ReImageNet: [labels](https://huggingface.co/datasets/vrg-prague/ReImageNet), [paper](https://arxiv.org/abs/2608.13783)
- Biologists' labels: [data](https://github.com/RolnickLab/ImageNetBiodiversity), [paper](https://arxiv.org/abs/2208.11695)
- CIFAR-10: [data](https://www.cs.toronto.edu/~kriz/cifar.html). CIFAR-10H: [data](https://github.com/jcpeterson/cifar-10h)
- Food-101N: [project page](https://kuanghuei.github.io/Food-101N), [paper](https://arxiv.org/abs/1711.07131)
- DINOv2: [model](https://huggingface.co/facebook/dinov2-small), [paper](https://arxiv.org/abs/2304.07193)
- Cleanlab: [ranking methods](https://docs.cleanlab.ai/stable/cleanlab/rank.html), [paper on label errors in test sets](https://arxiv.org/abs/2103.14749)
