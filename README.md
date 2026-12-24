<p align="center">
    <a href="https://github.com/official-quantumox/QuantumOX">
        <img src="https://raw.githubusercontent.com/official-quantumox/.github/refs/heads/master/banner.svg" alt="QuantumOX Banner" width="700">
    </a>
</p>

# QuantumOX

QuantumOX is a free, strong Ultimate Tic-Tac-Toe engine that supports 3x3, 4x4, and 5x5 boards.

It's a command-line engine using the Ultimate 3x3 Protocol (U3P) and does not come with a built-in graphical interface. If you want to play or analyze games visually, load it in a U3P-compatible GUI. You can use [Ultimate3x3GUI](https://github.com/official-quantumox/Ultimate3x3GUI) if you prefer.

## Compiling

QuantumOX is written in C++ and can be built from the `src` directory with `make`:

```sh
cd src
make -j build
```

For a faster profile-guided build, run `make -j profile-build`. You can also run `make help` to see all build targets and supported architectures.

## Contributing

See [CONTRIBUTING.md](https://github.com/official-quantumox/QuantumOX/blob/master/CONTRIBUTING.md).

## Terms of use

QuantumOX is free, and distributed under the [**GNU General Public License version 3**](https://github.com/official-quantumox/QuantumOX/blob/master/LICENSE) (GPLv3). Basically, you are free to do almost anything you want with the program, including sharing it with friends, hosting it on your website, selling it (by itself or as part of a larger package), or using it as the base for your own project.

The only real requirement is that whenever you distribute QuantumOX, you MUST include the license and the full source code (or a link to where the source code is) used to build the binary you are sharing. Any changes you make to the source code also have to be released under GPLv3.
