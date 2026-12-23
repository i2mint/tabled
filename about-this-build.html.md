# About this build

This documentation was built on **2026-12-23 15:36 UTC** from commit 98d274b on branch master, for **tabled 0.1.37** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 98d274bb6fcc2cb6dc1b590a9b3f1dda60a7a8fd |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/tabled         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/tabled                                                                 |
| Run          | 51370133349                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 98d274bb6fcc2cb6dc1b590a9b3f1dda60a7a8fd (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.28  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #006292                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.1.37, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/tabled && cd tabled
git checkout 98d274bb6fcc2cb6dc1b590a9b3f1dda60a7a8fd
pip install "epythet==0.2.28"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
