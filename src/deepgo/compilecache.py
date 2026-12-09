import hashlib
import json
import logging
import os
import platform
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any, Dict

import torch

from .gpu import read_model_metadata

LOGGER = logging.getLogger(__name__)

# Version of the cache key format (update it when the key composition changes)
CACHE_KEY_VERSION = 1

# Maximum number of PT2 packages kept in the cache
DEFAULT_CACHE_ENTRIES = 16

# Seconds before a working directory of an interrupted compilation is removed
STALE_STAGING_SECONDS = 24 * 60 * 60

# Environment variable for the cache directory (an empty string disables the cache)
CACHE_ENVIRONMENT_NAME = 'DEEPGO_COMPILE_CACHE'

# Source files that affect the compilation result
SRC_PATH = Path(__file__).resolve().parent.parent
COMPILER_SOURCES = (SRC_PATH / 'compile.py', SRC_PATH / 'deepgo' / 'flexattention.py')

# Backend used for compilation at run time
COMPILE_BACKEND = 'aoti'


def get_default_cache_path() -> Path | None:
    '''Returns the default cache directory.
    Uses DEEPGO_COMPILE_CACHE if set; an empty string disables the cache.
    Otherwise uses deepgo/compiled under XDG_CACHE_HOME (default ~/.cache).
    Returns:
        Path | None: Cache directory (None if disabled)
    '''
    # Prefer the environment variable
    value = os.environ.get(CACHE_ENVIRONMENT_NAME)

    if value is not None:
        return Path(value).expanduser() if value else None

    # Determine the cache directory following the XDG Base Directory specification
    base = os.environ.get('XDG_CACHE_HOME') or str(Path.home() / '.cache')

    return Path(base) / 'deepgo' / 'compiled'


def get_file_digest(path: Path) -> str:
    '''Computes the SHA-256 of a file's contents.
    Args:
        path (Path): Target file
    Returns:
        str: SHA-256 in hexadecimal
    '''
    digest = hashlib.sha256()

    # Read in chunks so large files do not use too much memory
    with path.open('rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)

    return digest.hexdigest()


def get_device_description(gpu: int) -> Dict[str, Any]:
    '''Returns device and runtime information that affects the compilation result.
    Args:
        gpu (int): GPU index to compile for (-1 for CPU)
    Returns:
        Dict[str, Any]: Device and runtime information
    '''
    # Record the versions of PyTorch and the GPU runtime
    description: Dict[str, Any] = {
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'hip': torch.version.hip,
        'machine': platform.machine(),
    }

    # For CUDA devices, record the GPU name and compute capability
    if gpu >= 0 and torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(gpu)
        description['device'] = 'cuda'
        description['name'] = properties.name
        description['capability'] = f'{properties.major}.{properties.minor}'
    # For MPS devices, record only the device type
    elif gpu >= 0 and torch.backends.mps.is_available():
        description['device'] = 'mps'
    # Otherwise use the CPU
    else:
        description['device'] = 'cpu'

    return description


def get_cache_key(
    path: Path, gpu: int, batch_size: int, fp16: bool, backend: str,
) -> str:
    '''Creates a cache key from the ExportedProgram and the compile conditions.
    Args:
        path (Path): Path of the ExportedProgram
        gpu (int): GPU index to compile for (-1 for CPU)
        batch_size (int): Fixed batch size
        fp16 (bool): True to compile in FP16
        backend (str): Backend actually used (aoti or tensorrt)
    Returns:
        str: Cache key in hexadecimal
    '''
    # Include the model, compile conditions, runtime and compiler sources in the key
    contents: Dict[str, Any] = {
        'version': CACHE_KEY_VERSION,
        'model': get_file_digest(path),
        'backend': backend,
        'batch_size': batch_size,
        'fp16': fp16,
        'environment': get_device_description(gpu),
        'sources': [get_file_digest(source) for source in COMPILER_SOURCES],
    }

    # Include the Torch-TensorRT version in the key when using TensorRT
    if backend == 'tensorrt':
        contents['torch_tensorrt'] = version('torch_tensorrt')

    text = json.dumps(contents, sort_keys=True)

    return hashlib.sha256(text.encode()).hexdigest()


def prune_cache(directory: Path, max_entries: int) -> None:
    '''Removes least recently used PT2 packages and leftovers of interrupted compilations.
    Args:
        directory (Path): Cache directory
        max_entries (int): Maximum number of PT2 packages to keep
    '''
    # Sort by last use (modification time), newest first, and remove those over the limit
    packages = sorted(
        directory.glob('*.pt2'), key=lambda p: p.stat().st_mtime, reverse=True)

    for package in packages[max_entries:]:
        package.unlink(missing_ok=True)
        LOGGER.debug('Removed a cached PT2 package: %s', package)

    # Remove old working directories as leftovers of interrupted compilations
    deadline = time.time() - STALE_STAGING_SECONDS

    for staging in directory.glob('.staging_*'):
        if staging.is_dir() and staging.stat().st_mtime < deadline:
            for child in staging.iterdir():
                child.unlink(missing_ok=True)

            staging.rmdir()


def get_compiled_model(
    path: Path,
    cache_directory: Path,
    *,
    gpu: int,
    batch_size: int,
    fp16: bool,
    max_entries: int = DEFAULT_CACHE_ENTRIES,
) -> Path:
    '''Gets or creates, in the cache, the PT2 package compiled from an ExportedProgram
    with the default backend.
    To choose a backend, create the PT2 package with compile.py.
    Args:
        path (Path): Path of the ExportedProgram
        cache_directory (Path): Cache directory (created if missing)
        gpu (int): GPU index to compile for (-1 for CPU)
        batch_size (int): Fixed batch size
        fp16 (bool): True to compile in FP16
        max_entries (int): Maximum number of PT2 packages kept in the cache
    Returns:
        Path: Path of the PT2 package in the cache
    Raises:
        ImportError: If the compiler (compile.py) cannot be imported
    '''
    # The compiler lives in src/compile.py, so import it only when needed
    try:
        import compile as compiler
    except ImportError as error:
        raise ImportError(
            'compile.py is required to load an ExportedProgram; '
            'run from the src directory or use a compiled PT2 package') from error

    # Compilation at run time always uses AOTI, and the backend is included in the key
    key = get_cache_key(path, gpu, batch_size, fp16, COMPILE_BACKEND)
    package = cache_directory / f'{key}.pt2'

    # If cached, validate the metadata and update the last use time
    if package.is_file():
        try:
            read_model_metadata(package)
        except ValueError as error:
            LOGGER.warning('Removed a broken cached PT2 package: %s: %s', package, error)
            package.unlink(missing_ok=True)
        else:
            os.utime(package)
            LOGGER.info('Use a cached PT2 package: %s', package)
            return package

    # Compile in a working directory and publish only the finished package by renaming
    cache_directory.mkdir(parents=True, exist_ok=True)
    LOGGER.info('Compiling an ExportedProgram: %s', path)

    with tempfile.TemporaryDirectory(prefix='.staging_', dir=cache_directory) as directory:
        staged = Path(directory) / 'model.pt2'
        compiler.save_compiled_model(
            path, staged, backend=COMPILE_BACKEND, gpu=gpu, fp16=fp16,
            batch_size=batch_size)

        # Replacing a package saved first by another process is fine; the content is the same
        os.replace(staged, package)

    LOGGER.info('Saved a cached PT2 package: %s', package)

    # Remove old packages over the limit (the package in use is new and stays)
    prune_cache(cache_directory, max_entries)

    return package
