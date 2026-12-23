# About this build

This documentation was built on **2026-12-23 15:41 UTC** from commit 7b54fca on branch master, for **tabled 0.1.38** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.38) is behind the latest release on PyPI (0.1.39): `pip install tabled` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 7b54fca812c1110e96d9f91ed1fc4dde5769b021 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/tabled         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/tabled                                                                 |
| Run          | 51371399427                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 7b54fca812c1110e96d9f91ed1fc4dde5769b021 (in the history of the built commit) |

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

Latest release: 0.1.39, newer than the documented version (0.1.38).

## Reproduce

```bash
git clone https://github.com/i2mint/tabled && cd tabled
git checkout 7b54fca812c1110e96d9f91ed1fc4dde5769b021
pip install "epythet==0.2.28"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
