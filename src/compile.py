import argparse
import errno
import importlib
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Tuple

import torch
import torch._inductor
from deepgo.config import (DEFAULT_BATCH_SIZE, MODEL_BOARD_SIZE, MODEL_INFO_OFFSET,
                           MODEL_INPUT_SIZE, MODEL_MASK_OFFSET)
from deepgo.flexattention import rewrite_sdpa_to_flex
from deepgo.log import start_logging
from torch.export import ExportedProgram
from torch.export.passes import move_to_device_pass
from torch.fx import GraphModule

LOGGER = logging.getLogger(__name__)

# Torch-TensorRT logger names whose logs below WARNING are suppressed
# The conversion context logger has a space in its name and is not a child of torch_tensorrt
TENSORRT_LOGGER_NAMES = ('torch_tensorrt', 'torch_tensorrt [TensorRT Conversion Context]')

# Schema version of the metadata embedded in PT2 packages
PACKAGE_SCHEMA_VERSION = '1'

# Tolerance per precision when comparing outputs before and after the attention rewrite
REWRITE_TOLERANCES = {torch.float32: 1e-3, torch.float16: 5e-2}

# Ratio of features flipped from the example input to check the attention rewrite
# Off-board mask features are also flipped, so each row is checked with a different mask
REWRITE_CHECK_FLIP_RATE = 0.02

# Size of the central square kept on the board for the check input with a wide off-board mask
REWRITE_CHECK_MASK_SIZE = 13


def parse_args() -> argparse.Namespace:
    '''Parses the input/output paths and the PT2 package conversion conditions.
    Returns:
        argparse.Namespace: Input/output paths and conversion conditions
    '''
    parser = argparse.ArgumentParser(
        description='Compile an ExportedProgram (.ep) to a PT2 package.')
    parser.add_argument('input', type=str, help='Path to the input ExportedProgram (.ep).')
    parser.add_argument('output', type=str, help='Path to the output PT2 package.')
    parser.add_argument(
        '--backend', choices=('auto', 'aoti', 'tensorrt'), default='auto',
        help='Compilation backend for an ExportedProgram; auto selects aoti (default: auto).')
    parser.add_argument(
        '--attention', choices=('auto', 'sdpa', 'flex'), default='auto',
        help='Attention implementation for an ExportedProgram; auto selects flex for aoti '
             'on NVIDIA CUDA GPUs, otherwise sdpa (default: auto).')
    parser.add_argument(
        '--batch-size', type=int, default=DEFAULT_BATCH_SIZE,
        help=f'Fixed batch size (default: {DEFAULT_BATCH_SIZE}).')
    parser.add_argument(
        '--gpu', type=int, default=None,
        help='GPU index. Use -1 for CPU. The default order is CUDA GPU 0, MPS GPU 0, then CPU.')
    parser.add_argument('--fp16', action='store_true', help='Use FP16 instead of FP32.')
    parser.add_argument(
        '--no-require-full-compilation', action='store_true',
        help='TensorRT option: allow operations unsupported by TensorRT to run in PyTorch.')
    parser.add_argument(
        '--truncate-long-and-double', action='store_true',
        help='TensorRT option: truncate long and double data types.')
    parser.add_argument('--verbose', action='store_true', help='Print debug information.')
    args = parser.parse_args()

    # Detect invalid device indices and fixed batch sizes before conversion
    if args.gpu is not None and args.gpu < -1:
        parser.error('--gpu must be -1 or a nonnegative GPU index')

    if args.batch_size < 1:
        parser.error('--batch-size must be positive')

    # An explicit AOTI backend cannot be combined with TensorRT-only options
    if (args.backend == 'aoti'
            and (args.no_require_full_compilation or args.truncate_long_and_double)):
        parser.error('TensorRT compilation options cannot be used with --backend aoti')

    return args


def resolve_device(gpu: int | None) -> torch.device:
    '''Selects an available device, trying CUDA, MPS and then the CPU if unspecified.
    Args:
        gpu (int | None): -1 for the CPU, a GPU index, or None for automatic selection
    Returns:
        torch.device: Available CPU, CUDA or MPS device
    Raises:
        ValueError: If the specified GPU index is invalid or unavailable
    '''
    # If unspecified, choose GPU 0 if available, otherwise the CPU
    if gpu is None:
        gpu_available = torch.cuda.is_available() or torch.backends.mps.is_available()
        gpu = 0 if gpu_available else -1

    if gpu == -1:
        return torch.device('cpu')

    if gpu < -1:
        raise ValueError('GPU index must be -1 or nonnegative')

    # CUDA and ROCm use the same PyTorch device name
    if torch.cuda.is_available():
        if gpu >= torch.cuda.device_count():
            raise ValueError(f'GPU index is not available: {gpu}')

        return torch.device('cuda', gpu)

    # Specify the MPS index explicitly so device checks in the graph match the tensors
    if gpu == 0 and torch.backends.mps.is_available():
        return torch.device('mps', 0)

    raise ValueError(f'GPU index is not available: {gpu}')


@contextmanager
def redirect_stdout_to_stderr() -> Generator[None, None, None]:
    '''Redirects standard output to standard error at the file descriptor level.
    Keeps warnings printed by TensorRT on import out of stdout, the GTP channel.
    Returns:
        Generator[None, None, None]: Context active while standard output is redirected
    '''
    # Flush Python's buffer before redirecting to keep the output order
    sys.stdout.flush()
    saved_fd = os.dup(1)

    try:
        # Point file descriptor 1 at stderr so output such as C++ std::cout also moves
        os.dup2(2, 1)
        yield
    finally:
        # Flush the buffer to stderr, then restore standard output
        sys.stdout.flush()
        os.dup2(saved_fd, 1)
        os.close(saved_fd)


def load_tensorrt() -> ModuleType:
    '''Imports Torch-TensorRT only when TensorRT is used.
    This module can be imported even if Torch-TensorRT is not installed.
    Returns:
        ModuleType: Imported torch_tensorrt module
    Raises:
        ImportError: If the module or a shared library is unavailable
    '''
    # Allow only WARNING and above before import to suppress lots of INFO logs
    for name in TENSORRT_LOGGER_NAMES:
        logging.getLogger(name).setLevel(logging.WARNING)

    # Also handle Torch-TensorRT wrapping library load failures in a plain Exception
    try:
        with redirect_stdout_to_stderr():
            return importlib.import_module('torch_tensorrt')
    except Exception as error:
        raise ImportError(f'torch_tensorrt is not available: {error}') from error


def resolve_backend(backend: str, device: torch.device) -> str:
    '''Determines the backend to use from the requested backend and the environment.
    Automatic selection chooses AOTI without checking for TensorRT.
    Args:
        backend (str): auto, aoti or tensorrt
        device (torch.device): Device used for conversion
    Returns:
        str: Backend actually used (aoti or tensorrt)
    Raises:
        ValueError: If the backend name is invalid or the device cannot use TensorRT
        ImportError: If TensorRT is requested but required features are unavailable
    '''
    # Do not import Torch-TensorRT for automatic selection or explicit AOTI
    if backend in ('auto', 'aoti'):
        return 'aoti'

    if backend != 'tensorrt':
        raise ValueError('Expected backend auto/aoti/tensorrt')

    # TensorRT can only be used on NVIDIA CUDA GPUs
    if device.type != 'cuda' or torch.version.hip is not None:
        raise ValueError('TensorRT requires an NVIDIA CUDA GPU')

    # Saving AOTInductor PT2 packages with Torch-TensorRT requires Linux
    if platform.system() != 'Linux':
        raise ValueError('TensorRT PT2 packaging requires Linux')

    # Import Torch-TensorRT and check that conversion and saving are available
    tensorrt = load_tensorrt()
    features = getattr(tensorrt, 'ENABLED_FEATURES', None)

    if not getattr(features, 'dynamo_frontend', False):
        raise ImportError('Torch-TensorRT Dynamo frontend is not available')

    if not getattr(features, 'torch_tensorrt_runtime', False):
        raise ImportError('Torch-TensorRT C++ runtime is not available')

    if (not callable(getattr(getattr(tensorrt, 'dynamo', None), 'compile', None))
            or not callable(getattr(tensorrt, 'save', None))):
        raise ImportError('Torch-TensorRT Dynamo compile/save APIs are not available')

    return 'tensorrt'


def resolve_attention(attention: str, backend: str, device: torch.device) -> str:
    '''Determines the attention implementation from the backend and the device.
    Args:
        attention (str): auto, sdpa or flex
        backend (str): Backend actually used (aoti or tensorrt)
        device (torch.device): Device used for conversion
    Returns:
        str: Implementation actually used (sdpa or flex)
    Raises:
        ValueError: If the name is invalid or flex is requested where it cannot be used
    '''
    if attention not in ('auto', 'sdpa', 'flex'):
        raise ValueError('Expected attention auto/sdpa/flex')

    # FlexAttention is used only with AOTI on NVIDIA CUDA
    # TensorRT cannot convert FlexAttention and splitting the graph is slow, so skip it
    flex_available = (
        backend == 'aoti' and device.type == 'cuda' and torch.version.hip is None)

    if attention == 'flex' and not flex_available:
        raise ValueError('FlexAttention requires the aoti backend on an NVIDIA CUDA GPU')

    if attention == 'auto':
        return 'flex' if flex_available else 'sdpa'

    return attention


def get_example_input(exported: ExportedProgram) -> torch.Tensor:
    '''Returns the single tensor input of the board model from an ExportedProgram.
    Args:
        exported (ExportedProgram): Model taking unpacked board inputs
    Returns:
        torch.Tensor: Input tensor with a batch dimension and MODEL_INPUT_SIZE features
    Raises:
        ValueError: If the input is not a single tensor or the shape/precision differs
    '''
    # Ensure the example inputs required for compilation are stored in the model
    if exported.example_inputs is None:
        raise ValueError('The ExportedProgram has no example inputs')

    # Limit the board model input to a single tensor without keyword arguments
    args, kwargs = exported.example_inputs

    if len(args) != 1 or kwargs or not isinstance(args[0], torch.Tensor):
        raise ValueError('Expected one positional tensor input and no keyword inputs')

    # Ensure the input is 2D with the expected feature count and FP32 or FP16 precision
    inputs = args[0]

    if inputs.ndim != 2 or inputs.shape[0] < 1 or inputs.shape[1] != MODEL_INPUT_SIZE:
        raise ValueError(f'Expected input shape (batch_size, {MODEL_INPUT_SIZE})')

    if inputs.dtype not in (torch.float32, torch.float16):
        raise ValueError('Only FP32 and FP16 inputs are supported')

    return inputs


def load_exported_model(path: str | Path) -> Tuple[ExportedProgram, Dict[str, Any]]:
    '''Loads an ExportedProgram and the metadata stored with it.
    Args:
        path (str | Path): Path of the input model
    Returns:
        Tuple[ExportedProgram, Dict[str, Any]]: Input model and its stored metadata
    Raises:
        ValueError: If the metadata is invalid or differs from the actual input conditions
    '''
    # Load through a file object so files with the .ep extension can be read
    extras = {'metadata.json': ''}

    with Path(path).open('rb') as stream:
        exported = torch.export.load(stream, extra_files=extras)

    metadata = json.loads(extras['metadata.json']) if extras['metadata.json'] else {}

    if not isinstance(metadata, dict):
        raise ValueError('metadata.json must contain a JSON object')

    # Check the metadata against the actual inputs so stale values are not carried over
    inputs = get_example_input(exported)
    conditions = {
        'device_type': inputs.device.type,
        'input_dtype': str(inputs.dtype).removeprefix('torch.'),
        'precision': 'fp16' if inputs.dtype == torch.float16 else 'fp32',
    }

    for key, value in conditions.items():
        if key in metadata and str(metadata[key]) != value:
            raise ValueError(f'Input metadata does not match the model: {key}')

    return exported, metadata


def has_dynamic_batch(exported: ExportedProgram) -> bool:
    '''Determines whether the batch dimension of the board input was exported as dynamic.
    Args:
        exported (ExportedProgram): Model with a single board input
    Returns:
        bool: True if the batch dimension is dynamic and the feature dimension is fixed
    Raises:
        ValueError: If the input shape is unavailable or the feature dimension is dynamic
    '''
    # Get the shape recorded at export time from the user input placeholder
    input_names = exported.graph_signature.user_inputs

    if len(input_names) != 1:
        raise ValueError('Expected one user input')

    nodes = [n for n in exported.graph.nodes if n.op == 'placeholder' and n.name == input_names[0]]
    value = nodes[0].meta.get('val') if nodes else None

    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise ValueError('The ExportedProgram has no input shape information')

    # Treat models with a dynamic feature dimension as unsupported
    if isinstance(value.shape[1], torch.SymInt):
        raise ValueError('Only the batch dimension can be dynamic')

    return isinstance(value.shape[0], torch.SymInt)


def convert_graph_dtype(
    module: GraphModule, source: torch.dtype, target: torch.dtype,
) -> GraphModule:
    '''Replaces the floating-point type fixed in the graph with the specified type.
    Args:
        module (GraphModule): Model obtained from ExportedProgram.module()
        source (torch.dtype): Input precision at export time
        target (torch.dtype): Input precision after conversion
    Returns:
        GraphModule: Model with rewritten type conversions and type checks
    '''
    for node in list(module.graph.nodes):
        # Remove nodes checking the export-time type since they always fail after conversion
        if node.target == torch.ops.aten._assert_tensor_metadata.default:
            module.graph.erase_node(node)

        # Replace conversions recorded to the input type with the target type
        elif node.target == torch.ops.aten.to.dtype and node.args[1] == source:
            node.args = (node.args[0], target, *node.args[2:])

        elif node.kwargs.get('dtype') == source:
            node.kwargs = {**node.kwargs, 'dtype': target}

    # Check the rewritten graph and regenerate its code
    module.graph.lint()
    module.recompile()

    return module


def remove_noop_slices(module: GraphModule) -> GraphModule:
    '''Removes no-op slices over a whole dimension left by dynamic-batch export.
    Args:
        module (GraphModule): Model obtained from ExportedProgram.module()
    Returns:
        GraphModule: Model without the unnecessary slices
    '''
    for node in list(module.graph.nodes):
        if node.target != torch.ops.aten.slice.Tensor:
            continue

        # A slice with start 0, end max and step 1 returns its input, so replace it
        args = list(node.args) + [None] * (5 - len(node.args))
        start, end, step = args[2:5]

        if start in (None, 0) and end in (None, sys.maxsize) and step in (None, 1):
            node.replace_all_uses_with(node.args[0])
            module.graph.erase_node(node)

    # Check the rewritten graph and regenerate its code
    module.graph.lint()
    module.recompile()

    return module


def prepare_exported_model(
    exported: ExportedProgram,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[ExportedProgram, torch.Tensor]:
    '''Prepares the compile input for the given precision, device and fixed batch.
    Args:
        exported (ExportedProgram): Original board model
        batch_size (int): Fixed batch size of 1 or more
        device (torch.device): Target device for compilation and execution
        dtype (torch.dtype): FP32 or FP16
    Returns:
        Tuple[ExportedProgram, torch.Tensor]: Model prepared for the fixed batch and example input
    Raises:
        ValueError: If a static-batch model changes precision or batch, or conditions are invalid
    '''
    # Check the fixed batch and the I/O precision
    if batch_size < 1 or dtype not in (torch.float32, torch.float16):
        raise ValueError('Expected a positive batch size and FP32 or FP16 dtype')

    example = get_example_input(exported)

    # Use a static-batch model (moved to the device) only if precision and batch match
    if not has_dynamic_batch(exported):
        if example.dtype != dtype or example.shape[0] != batch_size:
            raise ValueError(
                'A static-batch ExportedProgram cannot change its precision or batch size; '
                'recreate it with a dynamic batch dimension')

        prepared = move_to_device_pass(deepcopy(exported), device)
        return prepared, get_example_input(prepared)

    # Move it, including device settings in the graph, and get a runnable module
    module = move_to_device_pass(deepcopy(exported), device).module()

    # Remove slices that a fixed-batch export would not create, to get the same graph
    module = remove_noop_slices(module)

    # To change the precision, replace the fixed types in the graph, then convert weights
    if example.dtype != dtype:
        module = convert_graph_dtype(module, example.dtype, dtype)

    module.to(device=device, dtype=dtype)

    # Re-export without dynamic dimensions to hand a fixed-batch graph to the compiler
    inputs = example[:1].to(device=device, dtype=dtype).repeat(batch_size, 1).contiguous()
    prepared = torch.export.export(module, (inputs,), strict=False)

    return prepared, inputs


def create_check_inputs(inputs: torch.Tensor) -> torch.Tensor:
    '''Creates inputs to check the attention rewrite by flipping some example features.
    If the batch size is 2 or more, the second row has everything outside a central square
    marked as off-board.
    Args:
        inputs (torch.Tensor): Example input of the fixed batch
    Returns:
        torch.Tensor: Unpacked inputs with the same shape, precision and device as the example
    '''
    # Fix the random numbers so results are reproducible and the global RNG is not affected
    generator = torch.Generator().manual_seed(0)
    flips = torch.rand(inputs.shape, generator=generator) < REWRITE_CHECK_FLIP_RATE

    # Keep one row as the example input; other rows become different positions and masks
    flips[0] = False
    mask = flips.to(inputs.device)
    checks = torch.where(mask, 1.0 - inputs, inputs).to(inputs.dtype)

    # Mark everything outside the central square of row 2 as off-board, like a small board
    if inputs.shape[0] > 1:
        offset = (MODEL_BOARD_SIZE - REWRITE_CHECK_MASK_SIZE) // 2
        end = offset + REWRITE_CHECK_MASK_SIZE

        board_mask = torch.zeros(MODEL_BOARD_SIZE, MODEL_BOARD_SIZE, dtype=inputs.dtype)
        board_mask[offset:end, offset:end] = 1.0

        checks[1, MODEL_MASK_OFFSET:MODEL_INFO_OFFSET] = board_mask.flatten().to(inputs.device)

    return checks.contiguous()


def rewrite_attention(
    prepared: ExportedProgram, inputs: torch.Tensor,
) -> Tuple[ExportedProgram, int]:
    '''Rewrites attention to FlexAttention, checks the outputs match and re-exports.
    Args:
        prepared (ExportedProgram): Model prepared for the target conditions
        inputs (torch.Tensor): Example input of the fixed batch
    Returns:
        Tuple[ExportedProgram, int]: Rewritten model and the number of replaced nodes
    Raises:
        ValueError: If outputs before and after the rewrite differ beyond the tolerance
    '''
    # Rewrite only one of two separately obtained modules
    original = prepared.module()
    module = prepared.module()
    count = rewrite_sdpa_to_flex(module)

    # Return the original model if there is no attention to rewrite
    if count == 0:
        return prepared, 0

    # Compare outputs before and after the rewrite on inputs with masked edges
    check_inputs = create_check_inputs(inputs)

    with torch.no_grad():
        expected = original(check_inputs).float()
        actual = module(check_inputs).float()

    tolerance = REWRITE_TOLERANCES[inputs.dtype]
    difference = (actual - expected).abs().max().item()
    LOGGER.info('Attention rewrite check: max difference=%.6f', difference)

    if not difference <= tolerance:
        raise ValueError(
            f'FlexAttention output does not match SDPA output: {difference} > {tolerance}')

    # Re-export the rewritten module with the fixed batch for the compiler
    rewritten = torch.export.export(module, (inputs,), strict=False)

    return rewritten, count


def create_metadata(
    backend: str, attention: str, device: torch.device, dtype: torch.dtype,
    batch_size: int, source_metadata: Dict[str, Any],
) -> Dict[str, str]:
    '''Creates string metadata readable from C++ from the actual conversion conditions.
    Args:
        backend (str): aoti or tensorrt
        attention (str): sdpa or flex
        device (torch.device): Actual target device
        dtype (torch.dtype): Actual input precision
        batch_size (int): Actual fixed batch size
        source_metadata (Dict[str, Any]): Model name and other values stored in the input
    Returns:
        Dict[str, str]: Metadata to embed in the PT2 package
    '''
    # Set required entries from the compile target, not from the input metadata
    metadata = {
        'schema_version': PACKAGE_SCHEMA_VERSION,
        'backend': backend,
        'attention': attention,
        'device_type': device.type,
        'precision': 'fp16' if dtype == torch.float16 else 'fp32',
        'input_dtype': str(dtype).removeprefix('torch.'),
        'batch_size': str(batch_size),
    }

    # CUDA and ROCm share a device name, so distinguish the runtime by HIP
    # Generated kernels depend on the GPU, so also record the compute capability on CUDA
    if device.type == 'cuda':
        metadata['gpu_runtime'] = 'rocm' if torch.version.hip is not None else 'cuda'
        major, minor = torch.cuda.get_device_capability(device)
        metadata['compute_capability'] = f'{major}.{minor}'

    # Record Metal for MPS; do not add a GPU runtime entry for the CPU
    elif device.type == 'mps':
        metadata['gpu_runtime'] = 'metal'

    # Carry over the model name only if a valid one is stored
    model_name = source_metadata.get('model_name')

    if isinstance(model_name, str) and model_name:
        metadata['model_name'] = model_name

    return metadata


def save_aoti_model(path: Path, exported: ExportedProgram, metadata: Dict[str, str]) -> None:
    '''Compiles with AOTInductor and saves a PT2 package with metadata.
    Args:
        path (Path): Destination of the temporary PT2 file
        exported (ExportedProgram): Model prepared for the target conditions
        metadata (Dict[str, str]): Actual conversion conditions
    '''
    # Store the metadata where the native package loader can read it
    torch._inductor.aoti_compile_and_package(
        exported, package_path=str(path),
        inductor_configs={'aot_inductor.metadata': metadata.copy()})


def save_tensorrt_package(
    path: Path,
    exported: ExportedProgram,
    inputs: torch.Tensor,
    metadata: Dict[str, str],
    *,
    device: torch.device,
    require_full_compilation: bool,
    truncate_long_and_double: bool,
) -> None:
    '''Converts to TensorRT with Dynamo and saves it as an AOTInductor PT2 package.
    Args:
        path (Path): Destination of the temporary PT2 file
        exported (ExportedProgram): Model prepared for the target conditions
        inputs (torch.Tensor): Example input of the fixed batch
        metadata (Dict[str, str]): Actual conversion conditions
        device (torch.device): Target NVIDIA CUDA device
        require_full_compilation (bool): True to require TensorRT conversion of all ops
        truncate_long_and_double (bool): True to convert float64 to float32
    '''
    # Types come from the model and inputs; do not mix explicit typing and enabled_precisions
    tensorrt = load_tensorrt()
    trt_model = tensorrt.dynamo.compile(
        exported, arg_inputs=[inputs], device=tensorrt.Device(gpu_id=device.index),
        use_explicit_typing=True, use_python_runtime=False, workspace_size=1 << 30,
        require_full_compilation=require_full_compilation,
        truncate_double=truncate_long_and_double)

    # If a TensorRT engine module is returned directly, convert it to a savable program
    if isinstance(trt_model, tensorrt.runtime.TorchTensorRTModule):
        trt_exported = torch.export.export(trt_model, (inputs,), strict=False)
        save_aoti_model(path, trt_exported, metadata)
        return

    # Store the TensorRT engine and fallback ops in the same PT2 format
    tensorrt.save(
        trt_model, str(path), arg_inputs=[inputs],
        output_format='aot_inductor', retrace=True,
        inductor_configs={'aot_inductor.metadata': metadata.copy()})


def move_file(source: Path, destination: Path) -> None:
    '''Moves the created file to the destination without overwriting existing files.
    Across file systems, copy into the destination directory first and then rename.
    Args:
        source (Path): Source file
        destination (Path): Destination file
    Raises:
        FileExistsError: If the destination already exists
    '''
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)

    # On the same file system, move at once by renaming
    try:
        os.replace(source, destination)
        return
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise

    # Across file systems, copy to a hidden file next to the destination and replace
    descriptor, staging = tempfile.mkstemp(prefix=f'.{destination.name}.', dir=destination.parent)
    os.close(descriptor)

    try:
        shutil.copyfile(source, staging)
        os.replace(staging, destination)
    except BaseException:
        Path(staging).unlink(missing_ok=True)
        raise


def save_compiled_model(
    input_path: str | Path,
    output_path: str | Path,
    *,
    backend: str = 'auto',
    attention: str = 'auto',
    gpu: int | None = None,
    fp16: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    require_full_compilation: bool = True,
    truncate_long_and_double: bool = False,
) -> Dict[str, str]:
    '''Compiles the input EP into a PT2 package and saves it without overwriting files.
    Args:
        input_path (str | Path): Path of the input ExportedProgram (.ep)
        output_path (str | Path): Path of the output PT2 package
        backend (str): auto for automatic selection, aoti or tensorrt
        attention (str): auto for automatic selection, sdpa or flex
        gpu (int | None): -1 for the CPU, a GPU index, or None for automatic selection
        fp16 (bool): True to compile in FP16
        batch_size (int): Fixed batch size of 1 or more
        require_full_compilation (bool): True to require full conversion with TensorRT
        truncate_long_and_double (bool): True to convert float64 to float32 with TensorRT
    Returns:
        Dict[str, str]: Metadata embedded in the PT2 package
    Raises:
        ValueError: If the backend, device or conversion conditions are unsupported
        FileExistsError: If the output file already exists
        FileNotFoundError: If the input file or the output directory does not exist
    '''
    # Check files and arguments without changing the input or an existing output
    source_path = Path(input_path)
    destination_path = Path(output_path)

    if source_path.resolve() == destination_path.resolve():
        raise ValueError('Input and output paths must differ')
    elif destination_path.exists() or destination_path.is_symlink():
        raise FileExistsError(destination_path)
    elif not source_path.is_file():
        raise FileNotFoundError(source_path)
    elif not destination_path.parent.is_dir():
        raise FileNotFoundError(destination_path.parent)
    elif batch_size < 1:
        raise ValueError('Expected a positive batch size')

    # Fix the device first, then choose the backend and attention implementation
    device = resolve_device(gpu)
    resolved_backend = resolve_backend(backend, device)
    resolved_attention = resolve_attention(attention, resolved_backend, device)

    # Do not silently ignore TensorRT-only options when using AOTI
    if resolved_backend == 'aoti' and (not require_full_compilation or truncate_long_and_double):
        raise ValueError('TensorRT compilation options cannot be used with backend aoti')

    # Determine the data type for compilation and log the settings
    dtype = torch.float16 if fp16 else torch.float32
    LOGGER.info('Compile: backend=%s, attention=%s, device=%s, dtype=%s, batch=%d',
                resolved_backend, resolved_attention, device, dtype, batch_size)

    # Apply the GPU selection to input preparation, building and saving
    device_context: Any = (
        torch.cuda.device(device) if device.type == 'cuda' else nullcontext())

    with device_context, torch.no_grad():
        exported, source_metadata = load_exported_model(source_path)
        prepared, inputs = prepare_exported_model(
            exported, batch_size=batch_size, device=device, dtype=dtype)

        # When using FlexAttention, rewrite the attention before compiling
        if resolved_attention == 'flex':
            prepared, count = rewrite_attention(prepared, inputs)
            LOGGER.info('Attention: rewrote %d SDPA nodes to FlexAttention', count)

            # If nothing was rewritten, record the attention as SDPA
            if count == 0:
                resolved_attention = 'sdpa'

        metadata = create_metadata(
            resolved_backend, resolved_attention, device, dtype, batch_size, source_metadata)

        # Create the PT2 package in a temporary directory so no work files remain
        with tempfile.TemporaryDirectory(prefix='compile_') as directory:
            staged_path = Path(directory) / 'model.pt2'

            if resolved_backend == 'aoti':
                save_aoti_model(staged_path, prepared, metadata)
            else:
                save_tensorrt_package(
                    staged_path, prepared, inputs, metadata, device=device,
                    require_full_compilation=require_full_compilation,
                    truncate_long_and_double=truncate_long_and_double)

            # On failure discard only temporary files; publish only a finished package
            if not staged_path.is_file():
                raise RuntimeError('The compiler did not create a PT2 package')

            move_file(staged_path, destination_path)

    return metadata


def main() -> None:
    '''Converts the specified file, propagating exceptions raised during conversion.'''
    args = parse_args()

    # Set up log output
    start_logging(debug=args.verbose)

    # Convert the ExportedProgram into a PT2 package with the given conditions and save it
    save_compiled_model(
        args.input, args.output,
        backend=args.backend,
        attention=args.attention,
        gpu=args.gpu,
        fp16=args.fp16,
        batch_size=args.batch_size,
        require_full_compilation=not args.no_require_full_compilation,
        truncate_long_and_double=args.truncate_long_and_double)

    # Log the path of the saved file
    LOGGER.info('saved: %s', args.output)


if __name__ == '__main__':
    main()
