# Contributing to quatint

quatint is plain Python that CI compiles with [mypyc](https://mypyc.readthedocs.io/), so every change has to work both ways: interpreted and compiled.

## Before you push

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs these checks:

```bash
python -m pip install sympy pytest pytest-xdist hurwitz ruff pylint
ruff check .
python -m pylint tests --disable=all --enable=C0115,C0116 --no-docstring-rgx="^(?!(test_|Test)).*"
python -m pytest -n auto tests
```

- The pylint line enforces a single rule: every test needs a docstring.
- Use `python -m pytest` from the repo root, not plain `pytest`. That puts the root on the import path, so the tests import your working tree.

## Testing the compiled build

CI builds the wheels with mypyc and tests them with `CI` set. That turns on a test that fails unless the compiled module is the one being tested.

Never build the extension inside your working tree. Python imports a compiled module (`.pyd` or `.so`) ahead of the `.py` beside it, so your tests silently stop seeing your edits. Since `.pyd` files are gitignored, `git status` won't warn you either. Build in a copy instead:

```bash
mkdir ../quatint-build
git archive HEAD quatint tests setup.py pyproject.toml README.md | tar -x -C ../quatint-build
cd ../quatint-build
python -m pip install "mypy[mypyc]>=2.5" setuptools "sympy<=1.12.1"   # the build needs sympy's py.typed
python setup.py build_ext --inplace
CI=1 python -m pytest -n auto tests
```

`git archive` only takes committed changes. On Windows the linker fails on very long paths, but `../quatint-build` beside a normal checkout is short enough.

## Writing code

- Where code looks odd because mypyc needs it, explain why with a comment.
- Keep it lean: add a helper function or class when it is reused or names a real idea, not just to wrap a few lines.
- Comments should explain math or reasoning, but not history.

## Changing the public API

Update README.md in the same change: the section that describes the feature, and the **Public API (high level)** list at the end.

## Releases

Every push to `main` builds wheels for every platform and publishes them to PyPI, unless that version is already there. Bumping `version` in pyproject.toml makes a new release.
