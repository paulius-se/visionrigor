# Changelog

Versions follow [Semantic Versioning](https://semver.org). Before 1.0, a minor version can change commands
and file formats.

## [0.1.0] - unreleased

First public version.

### Added

- `visionrigor audit`: ranks the images of a classification dataset by how unusual they look for their class, finds
  copies, and writes tables and a review page that works offline.
- `visionrigor review`: more review pages, including a blind review that shows whether the ranking is useful for a dataset.
- `visionrigor evaluate`: merges the exported annotations and compares them with the ranking.
- `visionrigor compare`: finds the same and nearly the same images in two splits.
- `visionrigor filter` (optional): sorts images into keep, possible mislabel and unsure with a linear classifier, and
  lists the most suspicious ones.
- `visionrigor demo`: draws a synthetic dataset with planted problems.
- `visionrigor vlm` (experimental): checks labels with local vision-language models.
- [Benchmarks](docs/benchmarks.md) on ImageNet, CIFAR-10H and Food-101N, with scripts to repeat them.

[0.1.0]: https://github.com/paulius-se/visionrigor
