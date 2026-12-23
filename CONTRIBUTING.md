# Contributing to holocron

Everything you need to know to contribute efficiently to the project!

Whatever the way you wish to contribute to the project, please respect the [code of conduct](CODE_OF_CONDUCT.md).



## Codebase structure

- [`./holocron`](holocron) - The actual holocron library
- [`./tests`](tests) - Python unit tests
- [`./docs`](docs) - MkDocs documentation
- [`./scripts`](scripts) - Example and utilities scripts
- [`./references`](references) - Reference training scripts
- [`./synthetic`](synthetic) - Synthetic documents, annotations, font manifest and Rust renderer
- [`./apps/shared`](apps/shared) - Swift OCR inference, image processing and Core ML models
- [`./apps/ios`](apps/ios) - The iPhone camera and SwiftUI interface
- [`./api`](api) - A minimal FastAPI backend to run Holocron models
- [`./demo`](demo) - A minimal Gradio demo



## Continuous Integration

This project uses the following integrations to ensure proper codebase maintenance:

- [Github Worklow](https://help.github.com/en/actions/configuring-and-managing-workflows/configuring-a-workflow) - run jobs for package build and coverage
- [Codacy](https://www.codacy.com/) - analyzes commits for code quality
- [Codecov](https://codecov.io/) - reports back coverage results

As a contributor, you will only have to ensure coverage of your code by adding appropriate unit testing of your code.



## Feedback

### Feature requests & bug report

Whether you encountered a problem, or you have a feature suggestion, your input has value and can be used by contributors to reference it in their developments. For this purpose, we advise you to use Github [issues](https://github.com/frgfm/Holocron/issues).

First, check whether the topic wasn't already covered in an open / closed issue. If not, feel free to open a new one! When doing so, use issue templates whenever possible and provide enough information for other contributors to jump in.

### Questions

If you are wondering how to do something with Holocron, or a more general question, you should consider checking out Github [discussions](https://github.com/frgfm/Holocron/discussions). See it as a Q&A forum, or the Holocron-specific StackOverflow!



## Fixing the documentation

A typo or a wording change needs neither Rust nor the full development setup. For a small fix, open the file on GitHub
and click the pencil icon. To preview larger changes, [fork and clone the repository](#preparing-your-local-branch) (steps 1 to 3), then run:

```shell
make install-docs
make serve-docs
```

Open the address printed in the terminal. The CI build of your pull request fails on broken internal links.



## Submitting a Pull Request

### Preparing your local branch

1 - Fork this [repository](https://github.com/frgfm/Holocron) by clicking on the "Fork" button at the top right of the page. This will create a copy of the project under your GitHub account (cf. [Fork a repo](https://docs.github.com/en/get-started/quickstart/fork-a-repo)).

2 - [Clone your fork](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository) to your local disk and set the upstream to this repo
```shell
git clone git@github.com:<YOUR_GITHUB_ACCOUNT>/Holocron.git
cd Holocron
git remote add upstream https://github.com/frgfm/Holocron.git
```

3 - You should not work on the `main` branch, so let's create a new one
```shell
git checkout -b a-short-description
```

4 - For code changes, install stable Rust for the OCR tests and sync the development dependencies with [uv](https://docs.astral.sh/uv/getting-started/installation/):
```shell
uv sync --locked --group ocr --extra quality --extra test --extra training --extra docs
uv run --no-sync prek install
```

Holocron supports Python 3.11 and newer. To build the documentation, run `make install-docs`
then `make build-docs`. The first command selects Python 3.11.5 or newer because the
`llms.txt` plugin depends on Soup Sieve.

### Developing your feature

#### Disk space

Run `python3 scripts/cleanup.py` to preview ignored test, lint, documentation and Rust build caches
untouched for 24 hours. Use `--apply` to remove eligible caches. This requires Git and `lsof` on macOS or Linux.
The script skips tracked files, open caches and directories marked with `.keep`. It leaves the checkout's
`.venv`, checkpoints and bundled models alone.

Use `--scratch PATH` once per external temporary uv environment, dedicated Rust `target` or Xcode DerivedData
directory to include it in the scan. Keep shared Cargo targets out of this list. The script skips profiles
with unknown crates or unexpected files and leaves hidden environments such as `.venv` alone.
Before a large run, `python3 scripts/cleanup.py --check --reserve-gib 25`
exits with status 1 if the checkout has less than 25 GiB free. This check never removes files.

#### Commits

- **Code**: ensure to provide docstrings to your Python code. In doing so, please follow [Google-style](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html) so it can ease the process of documentation later.
- **Commit message**: please follow [Udacity guide](http://udacity.github.io/git-styleguide/)

#### Unit tests

In order to run the same unit tests as the CI workflows, you can run unittests locally:

```shell
make test
```

#### Sanity checks

The CI will also run some sanity checks (header format, dependency consistency, etc.), which you can run as follows:

```shell
make style
```

#### Code quality

To run all quality checks together

```shell
make quality
```

### Submit your modifications

Push your last modifications to your remote branch
```shell
git push -u origin a-short-description
```

Then [open a Pull Request](https://docs.github.com/en/github/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request) from your fork's branch. Follow the instructions of the Pull Request template and then click on "Create a pull request".
