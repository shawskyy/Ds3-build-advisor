# Data

Everything in this folder except this file is ignored by Git.

The build data comes from the public [MugenMonkey](https://mugenmonkey.com/) API and is
**not redistributed** in this repository. Use the collection script (coming in step 2)
to download it locally.

| Folder       | Content                                                    |
|--------------|------------------------------------------------------------|
| `raw/`       | API responses exactly as received                          |
| `interim/`   | Parsed builds, author names and user IDs removed           |
| `processed/` | Cleaned datasets and train / validation / test splits      |
