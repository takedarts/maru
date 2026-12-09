import logging
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np

from .compilecache import get_compiled_model, get_default_cache_path
from .config import DEFAULT_BATCH_SIZE, DEFAULT_THREADS_PER_GPU
from .gpu import get_model_format, read_model_metadata
from .native import NativeInferenceModel, NativeInferenceProcessor
from .validation import normalize_int, validate_device_ids, validate_inference_sizes

LOGGER = logging.getLogger(__name__)


class Processor(object):
    '''Manage native model inference and result caching.
    '''
    def __init__(
        self,
        model: str | Path,
        gpus: List[int] = [-1],
        batch_size: int = DEFAULT_BATCH_SIZE,
        fp16: bool = False,
        deterministic: bool = False,
        threads_per_gpu: int = DEFAULT_THREADS_PER_GPU,
        cache_size: int = 0,
        compile_cache: bool | str | Path = True,
    ) -> None:
        '''Initializes the computation manager object.
        An ExportedProgram (.ep) is compiled on the first device with the default backend
        (AOTInductor) into a PT2 package before loading.
        To use TensorRT, specify a PT2 package created by compile.py --backend tensorrt.
        Compiled results are cached and reused for the same model and conditions.
        PT2 packages are loaded with their stored batch size and precision.
        Args:
            model (str | Path): Path of the ExportedProgram or the PT2 package
            gpus (List[int]): List of GPU indices to use (-1 for CPU)
            batch_size (int): Fixed batch size to compile an ExportedProgram (less than 1 becomes 1)
            fp16 (bool): True to compile an ExportedProgram in FP16
            deterministic (bool): True to make results reproducible
            threads_per_gpu (int): Number of threads per GPU (less than 1 becomes 1)
            cache_size (int): Cache size of inference results (negative becomes 0)
            compile_cache (bool | str | Path): Cache directory for compiled results
                (True for the default directory, False to disable the cache)
        '''
        path = Path(model)

        if not path.exists():
            raise FileNotFoundError(f'File not found: {model}')

        # Adjust and validate the configuration before creating threads or slow compilation
        batch_size = normalize_int('batch_size', batch_size, 1)
        threads_per_gpu = normalize_int('threads_per_gpu', threads_per_gpu, 1)
        cache_size = normalize_int('cache_size', cache_size)
        validate_device_ids(gpus, NativeInferenceModel.get_available_gpus())
        validate_inference_sizes(len(gpus), batch_size, threads_per_gpu)
        model_format = get_model_format(path)

        # Without the cache, delete the temporary PT2 package after loading it on all devices
        with tempfile.TemporaryDirectory(prefix='deepgo_model_') as directory:
            if model_format == 'ep':
                cache_directory = self._get_cache_directory(compile_cache)

                if cache_directory is not None:
                    path = get_compiled_model(
                        path, cache_directory, gpu=gpus[0], batch_size=batch_size,
                        fp16=fp16)
                else:
                    path = self._compile(path, Path(directory), gpus, batch_size, fp16)

            # Use the batch size and precision stored in the PT2 package
            metadata = read_model_metadata(path)
            package_batch_size = int(metadata['batch_size'])
            package_fp16 = metadata['precision'] == 'fp16'

            if model_format == 'pt2' and (package_batch_size, package_fp16) != (batch_size, fp16):
                LOGGER.info(
                    'Use the batch size (%d) and precision (%s) of the PT2 package: %s',
                    package_batch_size, metadata['precision'], path)

            validate_inference_sizes(len(gpus), package_batch_size, threads_per_gpu)
            self.native = NativeInferenceProcessor(
                str(path), gpus, package_fp16, deterministic, package_batch_size,
                threads_per_gpu, cache_size)

        self.metadata: Dict[str, str] = metadata
        self.batch_size = package_batch_size
        self.fp16 = package_fp16

    @staticmethod
    def _get_cache_directory(compile_cache: bool | str | Path) -> Path | None:
        '''Determines the cache directory for compiled results.
        Args:
            compile_cache (bool | str | Path): True for default, False to disable, else a directory
        Returns:
            Path | None: Cache directory (None if the cache is not used)
        '''
        # For a boolean, use the default directory or disable the cache
        if isinstance(compile_cache, bool):
            return get_default_cache_path() if compile_cache else None

        return Path(compile_cache)

    @staticmethod
    def _compile(
        path: Path, directory: Path, gpus: List[int], batch_size: int, fp16: bool,
    ) -> Path:
        '''Compiles an ExportedProgram into a temporary PT2 package on the first device
        with the default backend.
        Args:
            path (Path): Path of the ExportedProgram
            directory (Path): Directory in which to create the PT2 package
            gpus (List[int]): List of GPU indices to use (the first is the compile target)
            batch_size (int): Fixed batch size
            fp16 (bool): True to compile in FP16
        Returns:
            Path: Path of the created PT2 package
        Raises:
            ImportError: If the compiler (compile.py) cannot be imported
        '''
        # The compiler lives in src/compile.py, so import it only when needed
        try:
            from compile import save_compiled_model
        except ImportError as error:
            raise ImportError(
                'compile.py is required to load an ExportedProgram; '
                'run from the src directory or use a compiled PT2 package') from error

        package = directory / 'model.pt2'
        LOGGER.info('Compiling an ExportedProgram: %s', path)
        save_compiled_model(
            path, package, backend='aoti', gpu=gpus[0], fp16=fp16, batch_size=batch_size)

        return package

    def execute(self, inputs: np.ndarray) -> np.ndarray:
        '''Execute inference.
        Args:
            inputs (np.ndarray): Input data
        Returns:
            np.ndarray: Computed result.
        '''
        return self.native.execute(inputs)

    def get_batch_fill_rate(self) -> float:
        '''Get the ratio of inference requests included in the batch.
        Returns:
            float: Ratio of inference requests included in the batch
        '''
        return self.native.get_batch_fill_rate()

    def get_cache_hit_rate(self) -> float:
        '''Get the cache hit rate of inference.
        Returns:
            float: Cache hit rate of inference
        '''
        return self.native.get_cache_hit_rate()
