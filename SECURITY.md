# Security

## Reporting a vulnerability

Please do not describe a vulnerability in a public issue. Use **Report a vulnerability** on the
[Security page](https://github.com/paulius-se/visionrigor/security) of the repository. If that button is
missing, open an issue that only asks for a private way to report, without any details.

Never include private images, reports or datasets. The synthetic demo is usually enough to show a problem.

One person maintains this project. Fixes go into the latest version, and there is no guaranteed response time.

## Your data

VisionRigor runs on your computer and sends nothing about your images anywhere.
[docs/dependencies.md](docs/dependencies.md) lists every network access. But its results contain your data:

| Result | Contains |
|---|---|
| Review pages (`*.html`) | the pictures themselves, and the location of the files on your computer |
| Tables (`*.csv`) and `summary.md` | file names, class names, content hashes, comments |
| `config.json` | the path of the dataset |
| `embedding_cache/` | embeddings and miniatures of 16 x 16 pixels, from which something about the images can be learned |

- Treat all of it like the dataset. Do not attach it to issues or publish it, and delete it when you delete the
  dataset. The cache is shared by all audits in the same result folder.
- Notes are also stored in the browser until you clear its data.
- Only open review pages and annotation files from people you trust.
- If your dataset is sensitive, keep results on an encrypted disk and out of folders that are synchronized to a
  cloud service.
- `.gitignore` and `scripts/check_privacy.py` help to keep results out of git. They cannot recognise everything.

Images are decoded by Pillow. For datasets from unknown sources, keep Pillow up to date.
