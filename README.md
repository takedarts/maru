# Maru

[English](./README.md) | [Japanese](./README_JP.md)

## Overview

Maru is a computer Go program developed through deep reinforcement learning from game records
of random moves. Its deep learning models use multi-head attention with a bottleneck structure,
and its reinforcement learning procedure draws on KataGo and Gumbel AlphaZero.

Maru is a sibling of the computer Shogi program [Gokaku](https://github.com/takedarts/gokaku).
They use the same methods for model architecture, search algorithms, and reinforcement learning.
Progress in playing strength is available on [this page](https://takeda-lab.jp/maru/).

A model file is required to run Maru.
Maru uses a model in the ExportedProgram format (`.ep`) or a PT2 package (`.pt2`) compiled from
an ExportedProgram with `src/compile.py`.
Download model files from the
[v8.3 release page](https://github.com/takedarts/maru/releases/tag/v8.3).

**Note:** Maru version 8.3 changes the model specification, including the output format,
so models from Maru version 8.2 or earlier cannot be used.
TorchScript models are no longer supported; use ExportedProgram models or PT2 packages.

## How to Run

- [Running from Source Files](#running-from-source-files)
- [Running with Docker](#running-with-docker)

Running from source requires building the native extension.
For TensorRT support, build from source in an environment with Torch-TensorRT installed.

## Running from Source Files

### Build Instructions

Most of this program is written in Cython and C++.
To run Maru, you need to build the program to create the module that performs search and
board evaluation.

First, install the modules required to build and run the program.

```
pip install numpy cython cmake
```

In addition to these modules, PyTorch is required to build and run the program.
Check the CUDA version installed in your environment and other requirements, then install
an appropriate PyTorch build. Maru should also run in a ROCm environment with a ROCm-compatible
PyTorch build (ROCm has not been tested, and TensorRT cannot be used with ROCm).

```
pip install torch
```

Compiling an ExportedProgram with AOTInductor also requires a C++ compiler
(for example, `g++` or `clang++`) when the model is loaded or compiled.

To run Maru with TensorRT, also install Torch-TensorRT.
If Torch-TensorRT is not installed, the module is built without TensorRT support.

```
pip install torch-tensorrt
```

Next, run `src/build.py` to build the Cython and C++ code.
Linux and macOS require `make`.
Windows requires `MSBuild`, which is included in Visual Studio.

```
python src/build.py
```

After successful compilation, the compiled Cython module is generated in `src/deepgo/native`.

Run `src/build.py` with the `--clean` option to remove the generated files.

```
python src/build.py --clean
```

### Running the Program

Run the startup script `src/run.py` to start Maru.
Pass a model in the ExportedProgram format (`.ep`) or a PT2 package (`.pt2`) created with
`src/compile.py` as its argument (ExportedProgram models can be downloaded from the
[v8.3 release page](https://github.com/takedarts/maru/releases/tag/v8.3)).

```
python src/run.py <model_file>
```

The model is loaded when Maru starts.
When an ExportedProgram is specified, Maru compiles it with AOTInductor on the first device
specified by `--gpus`, using the `--batch-size` and `--fp16` options.
This requires a C++ compiler and takes some time.
The compiled PT2 package is cached in `~/.cache/deepgo/compiled` (or under `$XDG_CACHE_HOME`)
and reused for the same model and conditions, so only the first startup takes extra time.
Set the environment variable `DEEPGO_COMPILE_CACHE` to change the cache directory,
or set it to an empty string to disable the cache.
To avoid compiling without the cache, compile the model in advance with `src/compile.py`
(see [Compiling PT2 Packages](#compiling-pt2-packages)).

Maru is controlled through GTP (Go Text Protocol).
The following is a simple example session.

```
% python src/run.py model.ep
boardsize 9
=

genmove b
= F6

genmove w
= D4

showboard
=
   A B C D E F G H J
 9 . . . . . . . . . 9
 8 . . . . . . . . . 8
 7 . . . . . . . . . 7
 6 . . . + . X . . . 6
 5 . . . . . . . . . 5
 4 . . . O . . . . . 4
 3 . . . . . . . . . 3
 2 . . . . . . . . . 2     WHITE (O) has captured 0 stones
 1 . . . . . . . . . 1     BLACK (X) has captured 0 stones
   A B C D E F G H J
```

Maru follows GTP, so you can also use GTP-compatible GUIs such as
[GoGui](https://github.com/Remi-Coulom/gogui) and [Lizzie](https://github.com/featurecat/lizzie).

Pass the `--help` option to the startup script to display the available options.

```
python src/run.py --help
```

### Compiling PT2 Packages

Run `src/compile.py` to compile an ExportedProgram into a PT2 package in advance.

```
python src/compile.py <ep-file> <pt2-file>
```

Specify an ExportedProgram as `<ep-file>`.
The command generates a PT2 package at `<pt2-file>` (an existing file is not overwritten).
Compilation requires a C++ compiler.
The following options are available.

| Option | Description | Default |
|---|---|---|
| `--backend <S>` | Compilation backend: `auto`, `aoti`, or `tensorrt`; `auto` selects AOTInductor (`aoti`) | `auto` |
| `--attention <S>` | Attention implementation: `auto`, `sdpa`, or `flex`; `auto` selects `flex` for AOTInductor on NVIDIA CUDA GPUs and `sdpa` otherwise | `auto` |
| `--batch-size <N>` | Fixed batch size of the PT2 package | 32 |
| `--gpu <N>` | GPU ID to compile for; use `-1` for CPU | CUDA/ROCm GPU 0, MPS GPU 0, then CPU |
| `--fp16` | Use FP16 instead of FP32 | False |
| `--no-require-full-compilation` | TensorRT only: allow operations unsupported by TensorRT to run in PyTorch | False |
| `--truncate-long-and-double` | TensorRT only: truncate long and double data types | False |
| `--verbose` | Print debug information | False |

The device type, GPU runtime, precision, and batch size are stored in the PT2 package, and
`src/run.py` uses them when loading the model, so `--batch-size` and `--fp16` do not need to be
specified at startup.
A PT2 package can only be used on the same device type and runtime it was compiled for
(on CUDA, the compute capability of the GPU must also match).

If the ExportedProgram was exported with a dynamic batch dimension, any precision (`--fp16`)
and batch size (`--batch-size`) can be specified at compilation.
If it was exported with a fixed batch size, match the precision and batch size stored in the
ExportedProgram.

If Maru was built in an environment with Torch-TensorRT installed, it can run with TensorRT
(Linux and NVIDIA CUDA GPUs only).
The following example compiles a TensorRT package with half precision (FP16) and a batch size
of 16, then starts Maru with that package (the package only needs to be compiled once).

```
python src/compile.py --backend tensorrt --fp16 --batch-size 16 model.ep model.trt.pt2
python src/run.py model.trt.pt2
```

## Running with Docker

### Running in CUDA-enabled Environments

Docker images are available to make it easy to run Maru (TensorRT is not supported).

To run Maru on a GPU with Docker, you need an NVIDIA driver supporting CUDA 13.2 or later
and NVIDIA Container Toolkit installed.

You need to download the Docker image before running it for the first time.
The CUDA image, `takedarts/maru:v8.3-cuda13.2`, is large, so it may take some time
to download. We recommend downloading it in advance with the following command.

```
docker pull takedarts/maru:v8.3-cuda13.2
```

Run the following command with the downloaded image to check that Docker can access the GPU.
If GPU information is displayed, you can run Maru on a GPU with Docker.

```
docker run --rm --gpus all takedarts/maru:v8.3-cuda13.2 nvidia-smi
```

In an environment that supports CUDA, run Maru's Docker image with the following command.

```
docker run -iq --rm --gpus all -v .:/workspace takedarts/maru:v8.3-cuda13.2 /opt/run.sh <model_file>
```

The `--gpus` option specifies which GPUs to use, and `-v .:/workspace` mounts the current
directory at `/workspace` inside the container.
Place the model file under the current directory and specify its path as `<model_file>`.

You can also append options to the execution command.
Specify `--help` to display the available options.

```
docker run -iq --rm --gpus all -v .:/workspace takedarts/maru:v8.3-cuda13.2 /opt/run.sh --help
```

### Running on CPU

The `takedarts/maru:v8.3-cpu` Docker image is also available for CPU execution on AMD64
and is smaller than the CUDA image.
To run on a CPU, use the following command.

```
docker run -iq --rm -v .:/workspace takedarts/maru:v8.3-cpu /opt/run.sh <model_file>
```

For execution on an ARM64 CPU, use the `takedarts/maru:v8.3-arm` Docker image.

```
docker run -iq --rm -v .:/workspace takedarts/maru:v8.3-arm /opt/run.sh <model_file>
```

### Compiling the Model with Docker

When a model in the ExportedProgram format (`.ep`) is specified, the model is compiled at every
startup (the compile cache is removed when the container exits).
To avoid compiling at every startup, compile the model into a PT2 package (`.pt2`) in advance
with `/opt/compile.sh`.

```
docker run -iq --rm --gpus all -v .:/workspace takedarts/maru:v8.3-cuda13.2 /opt/compile.sh <ep-file> <pt2-file>
```

Start Maru with the created PT2 package as its argument.

```
docker run -iq --rm --gpus all -v .:/workspace takedarts/maru:v8.3-cuda13.2 /opt/run.sh <pt2-file>
```

`/opt/compile.sh` can also be used with the CPU and ARM images (without `--gpus all`).
`/opt/compile.sh` runs `src/compile.py`, so options such as `--fp16` and `--batch-size` can
also be specified (see [Compiling PT2 Packages](#compiling-pt2-packages)).
However, the Docker images do not include Torch-TensorRT, so AOTInductor is always used.

A PT2 package can only be used on the same device type it was compiled for.
Use packages created with the CUDA image with the CUDA image, and packages created with the CPU
or ARM image in the same environment they were compiled in.
The created PT2 package is owned by the owner of the current directory.

## Execution Options

| Option | Description | Default |
|---|---|---|
| `--help` | Display available options |  |
| `--visits <N>` | Target search visits | 50 |
| `--extends <N>` | Maximum number of search extensions | 0 |
| `--max-visits <N>` | Maximum search visits | 1,000,000 |
| `--criterion <S>` | Candidate priority criterion: `value` or `visits` | `value` |
| `--temperature <R>` | Search temperature | 1.0 |
| `--randomness <R>` | Variation range in target visits | 0.0 |
| `--rule <R>` | Game rules: `ch`, `jp`, or `com` | `ch` |
| `--boardsize <N>` | Board size | 19 |
| `--komi <K>` | Komi | 6.5 |
| `--superko` | Enable superko | False |
| `--pucb-constant-init <R>` | Initial PUCB constant | 0.6 |
| `--pucb-constant-base <R>` | Base PUCB constant | 1600.0 |
| `--pucb-min-visits-rate <R>` | Minimum child visit ratio prioritized by PUCB | 0.0 |
| `--timelimit <N>` | Thinking time limit in seconds | 120 |
| `--ponder` | Continue searching during the opponent's turn | False |
| `--resign <R>` | Predicted win probability threshold for resignation | 0.02 |
| `--min-score <R>` | Minimum score difference for resignation | 0.0 |
| `--min-turn <N>` | Minimum turn before resignation | 100 |
| `--pass-threshold <R>` | Maximum win probability difference for passing after the opponent passes under Japanese rules | 0.05 |
| `--initial-turn <N>` | Opening turns with random moves | 4 |
| `--client-name <S>` | Displayed engine name | `Maru` |
| `--client-version <S>` | Displayed version | `8.3` |
| `--threads <N>` | Search threads | 16 |
| `--display <S>` | GTP board display command |  |
| `--sgf <S>` | SGF file to load as the initial position (see [Loading SGF Files](#loading-sgf-files)) |  |
| `--batch-size <N>` | Inference batch size used to compile an ExportedProgram | 32 |
| `--gpus <N,...>` | Comma-separated device IDs; use `-1` for CPU; `.ep` is compiled on the first device (see [Devices](#devices)) | All available GPUs, or CPU if none are available |
| `--fp16` | Compile an ExportedProgram for FP16 inference | False |
| `--threads-per-gpu <N>` | Inference threads per GPU | 2 |
| `--cache-size <N>` | Maximum inference cache entries | visits |
| `--verbose` | Write debug logs to standard error | False |

### Visits and Thinking Time

- Search ends when any of the following conditions is met:
  - The visit count reaches the target specified by `--visits`.
  - The visit count reaches the maximum specified by `--max-visits`.
  - The time limit specified by `--timelimit` is reached.
- Search ends early if the most visited child's visit count exceeds 60% of the target
  specified by `--visits`.
- With `--extends N`, search is extended up to N times when the selected move's win probability
  is greater than 5% and less than 95%, and another candidate has at least two thirds of the
  selected move's visit count. Each extension increases the target visit count by half of the
  initially specified value. No extension is performed when less than one second remains.
- The search tree is reused after moves.

### Temperature Parameter

The `--temperature` option specifies the temperature parameter used to adjust the probability
distribution output by the policy network.
Increasing the temperature widens exploration; decreasing it narrows exploration.

### Game Rules

The `--rule` option accepts `ch`, `jp`, or `com`.
With `ch`, Maru selects moves for Chinese rules; with `jp`, it selects moves for Japanese rules.
With `com`, Maru selects moves based on Chinese rules but continues playing until dead stones
are captured. This setting is intended for games between computer programs, such as those on CGOS.

### Devices

The `--gpus` option specifies the devices used for inference. When multiple GPUs are specified,
inference runs on each of them.
When an ExportedProgram (`.ep`) is specified, it is compiled on the first device, and the
resulting PT2 package is used on all specified devices.
A PT2 package (`.pt2`) can only be used on the same device type it was compiled for,
so all specified devices must be of that type.
For example, specify `--gpus -1` to use a CPU PT2 package in an environment with GPUs.
`--fp16` is disabled when the CPU (`-1`) is included.

### Board Display Command

To display the board, specify a board display program such as `gogui-display` with the
`--display` option.
At startup and when the board is cleared, handicap stones are set, a move is undone, or an SGF
file is loaded, GTP `boardsize` and `clear_board` commands are sent to the display program,
followed by `play` commands that reproduce the initial stones and the move history.
During a game, each move is sent with a `play` command.
If communication with the display program fails, the display is stopped and the game continues.

### Loading SGF Files

When an SGF file is specified with the `--sgf` option, Maru loads the game record at startup
and starts from the position after the last move.
The board size (`SZ`) and komi (`KM`) of the record are used, and setup stones (`AB`, `AW`, `AE`)
and the player to move (`PL`) are supported.
For records with variations, the first variation at each branch is loaded as the main line.
For handicap games (`HA`), the handicap stones must be given explicitly with `AB`
(their positions are not derived from the value of `HA`).
An error is reported if the syntax or a move of the record is invalid.

## Execution Examples

To start Maru with the model file `model.ep`, run the following command.

```
python src/run.py model.ep
```

To start Maru with a visit count of 1000 and a thinking time limit of 5 seconds, run the
following command.

```
python src/run.py model.ep --visits 1000 --timelimit 5
```

To start Maru for a game under Japanese rules, run the following command.

```
python src/run.py model.ep --rule jp
```

To play on the [CGOS server](http://yss-aya.com/cgos/), configure a client such as
[CGOS-Client](https://github.com/zakki/cgos) to use the following command.

```
python src/run.py model.ep --rule com
```

To use Maru with [Lizzie](https://github.com/featurecat/lizzie), configure the following command
as the GTP engine launched by Lizzie.
Setting the client name to `KataGo` enables Lizzie's evaluation display features.

```
python src/run.py model.ep --client-name KataGo
```

## Tests

After building, run the CPU board, inference, search, GTP, and SGF tests and type checks.

```
pip install mypy
PYTHONPATH=src python -m unittest discover -s src/tests -p '*_test.py' -v
MYPYPATH=src python -m mypy --explicit-package-bases src
```

The tests generate and compile small models, so no trained models or GPUs are required
(a C++ compiler is required).
See [src/tests/README.md](src/tests/README.md) for details.

## License

Maru is distributed under the MIT License.
Some CMake helper scripts are provided under the Apache License 2.0.
