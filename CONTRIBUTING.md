# Contributing to QuantumOX

Contributions to QuantumOX are welcome. You can help with engine work like search, move ordering, time management, evaluation, or SIMD optimizations. Bug reports, cross-platform testing, datagen, and documentation fixes are just as useful.

## Building

You need a C++ compiler and `make` to build the project. On Linux, install `g++` or `clang++` along with `make` using your package manager (for example, `sudo apt install build-essential` on Ubuntu or Debian). On macOS, running `xcode-select --install` gives you `clang++` and `make`. On Windows, you can install [MSYS2](https://www.msys2.org/) for its MinGW-w64 toolchain, or download a standalone build from [MinGW-w64](https://www.mingw-w64.org/).

Once your toolchain is ready, build from the `src` directory:

```sh
cd src
make -j build

```

If you want faster binaries, run `make -j profile-build` to do a profile-guided build using `bench`. You can pick a different compiler with `COMP=gcc`, `clang`, `mingw`, or `icx` (for example, `make -j build COMP=clang`). The Makefile defaults to `ARCH=native`, and `make help` lists the other supported targets. Passing `EMBED_NET=no` skips downloading the `.nn3u` file, which is handy for quick local testing. You can also use `debug=yes` or `sanitize=address` when tracking down crashes and memory bugs.

## Reporting an issue

Search existing issues first to make sure nobody has already reported the problem. If it is new, open an issue and include your OS and compiler along with the `make` command and `ARCH` you used. Mention the grid size (`3x3`, `4x4`, or `5x5`) and any U3P options you changed from their defaults. Add the UTTTN string or move sequence that reproduces the bug, then paste the exact output or crash log and note what you expected to happen instead.

## Submitting a pull request

For bug fixes or small cleanups, open a PR directly. If you are planning a larger change or a new feature, open an issue first to discuss it so you do not spend time on something that might not fit.

Fork the repo and create a new branch off `main`. Keep each PR focused on a single change, since mixing unrelated refactors with functional patches makes reviewing and testing harder. We do not have a `.clang-format` yet, so match the existing C++ style in `src/`. Avoid adding external dependencies, and make sure `4x4` and `5x5` keep working even when you only touch `3x3` code.

Make sure the code builds cleanly without new compiler warnings. Run `./quantumox bench` and paste the output in your PR description. For non-functional changes like cleanups or build fixes, the bench node count must stay the same. For functional changes to search, evaluation, move ordering, or time management, run engine-vs-engine matches against `main` and include your test settings and results. Strength patches should show a measurable gain, or simplify the code without losing strength. If you changed protocol code, verify that commands and output still follow `u3p.md`.

Write a clear commit message explaining what changed and why. Push your branch and open a pull request against `main` with a short summary and your test or bench results.

## License

By contributing to QuantumOX, you agree that your contributions are licensed under the [GNU General Public License version 3](https://github.com/official-quantumox/QuantumOX/blob/main/LICENSE) (GPLv3), the same as the rest of the project.
