from typing import List

from libc.stdint cimport int32_t
from libcpp.vector cimport vector

import numpy
cimport numpy

from deepgo.config import MODEL_OUTPUT_SIZE
from pyx.inference cimport InferenceModel, InferenceProcessor


cdef class NativeInferenceModel:
    '''Expose LibTorch inference to Python.'''
    cdef InferenceModel *model

    @staticmethod
    def get_available_gpus() -> List[int]:
        '''Get the IDs of available GPUs.
        Returns:
            list[int]: List of available GPU IDs
        '''
        return InferenceModel.getAvailableGPUs()

    def __cinit__(
        self,
        model: str,
        gpu: int,
        fp16: bool,
        deterministic: bool,
        cuda_graph: bool = True,
    ) -> None:
        '''Loads a PT2 package and creates a model object.
        Args:
            model (str): Path of the PT2 package created by compile.py
            gpu (int): ID of the GPU to use (-1 for CPU)
            fp16 (bool): True if the model is FP16 (must match the PT2 package precision)
            deterministic (bool): True to make computation results reproducible
            cuda_graph (bool): True to use CUDA Graphs when running on CUDA
        '''
        self.model = new InferenceModel(
            model.encode('utf-8'), gpu, fp16, deterministic, cuda_graph)

    def __dealloc__(self) -> None:
        '''Release the native object; return None.'''
        del self.model

    def forward(self, inputs: numpy.ndarray) -> numpy.ndarray:
        '''Runs inference.
        Args:
            inputs (numpy.ndarray): Input data
        Returns:
            numpy.ndarray: Output data
        '''
        # Validate external arrays (not from the native search) before taking their pointer
        if (inputs.ndim != 2 or inputs.shape[1] != MODEL_INPUT_PACK_SIZE or
                inputs.dtype != numpy.int32):
            raise ValueError('inputs must be an int32 matrix of packed model inputs.')
        if inputs.shape[0] < 1 or inputs.shape[0] > 0x7fffffff // MODEL_OUTPUT_SIZE:
            raise ValueError('Input batch size is outside int32 range.')
        inputs = numpy.ascontiguousarray(inputs)
        cdef numpy.ndarray[numpy.float32_t, ndim=2, mode="c"] outputs = numpy.zeros(
            (inputs.shape[0], MODEL_OUTPUT_SIZE), dtype=numpy.float32)

        cdef int32_t size = <int32_t>inputs.shape[0]
        cdef int32_t* in_data = <int32_t*> inputs.data
        cdef float* out_data = <float*> outputs.data

        self.model.forward(in_data, out_data, size)

        return outputs

    def is_cuda(self) -> bool:
        '''Check whether CUDA is being used.
        Returns:
            bool: True if CUDA is being used
        '''
        return self.model.isCuda()

    def get_batch_size(self) -> int:
        '''Returns the fixed batch size stored in the PT2 package.
        Returns:
            int: Fixed batch size
        '''
        return self.model.getBatchSize()

    def uses_cuda_graph(self) -> bool:
        '''Returns whether inference runs with CUDA Graphs.
        Returns:
            bool: True if inference runs with CUDA Graphs
        '''
        return self.model.usesCudaGraph()


cdef class NativeInferenceProcessor:
    '''Expose batched inference and caching to Python.'''
    cdef InferenceProcessor *processor

    def __cinit__(
        self,
        model: str,
        gpus: List[int],
        fp16: bool,
        deterministic: bool,
        batch_size: int,
        threads_per_gpu: int,
        cache_size: int,
    ) -> None:
        '''Creates an inference processor object.
        Args:
            model (str): Path of the model file
            gpus (List[int]): List of GPU IDs to use
            fp16 (bool): True to compute in FP16
            deterministic (bool): True to make computation results reproducible
            batch_size (int): Batch size for inference (less than 1 becomes 1)
            threads_per_gpu (int): Number of threads per GPU (less than 1 becomes 1)
            cache_size (int): Cache size of inference results (negative becomes 0)
        '''
        # Adjust and validate settings for direct use before type conversion and worker creation
        batch_size = normalize_int('batch_size', batch_size, 1)
        threads_per_gpu = normalize_int('threads_per_gpu', threads_per_gpu, 1)
        cache_size = normalize_int('cache_size', cache_size)
        validate_device_ids(gpus, NativeInferenceModel.get_available_gpus())
        validate_inference_sizes(len(gpus), batch_size, threads_per_gpu)
        cdef vector[int32_t] gpu_vector

        for gpu in gpus:
            gpu_vector.push_back(gpu)

        self.processor = new InferenceProcessor(
            model.encode('utf-8'), gpu_vector, fp16, deterministic,
            batch_size, threads_per_gpu, cache_size)

    def __dealloc__(self) -> None:
        '''Release the native object; return None.'''
        del self.processor

    def predict(
        self,
        board: NativeBoard,  # type: ignore
        color: int,
        komi: float,
        rule: int,
        superko: bool,
    ) -> float:
        '''Runs inference on a board.
        Args:
            board (NativeBoard): Board object
            color (int): Color of the next stone to play
            komi (float): Komi value
            rule (int): Rule
            superko (bool): True to use the superko rule
        Returns:
            float: Evaluation value
        '''
        if board is None:
            raise ValueError('board must not be None.')
        return self.processor.predict(board.board, color, komi, rule, superko)

    def execute(self, inputs: numpy.ndarray) -> numpy.ndarray:
        '''Runs inference synchronously.
        Args:
            inputs (numpy.ndarray): Input data
        Returns:
            numpy.ndarray: Output data
        '''
        # Validate external arrays (not from the native search) before taking their pointer
        if (inputs.ndim != 2 or inputs.shape[1] != MODEL_INPUT_PACK_SIZE or
                inputs.dtype != numpy.int32):
            raise ValueError('inputs must be an int32 matrix of packed model inputs.')
        if inputs.shape[0] < 1 or inputs.shape[0] > 0x7fffffff // MODEL_OUTPUT_SIZE:
            raise ValueError('Input batch size is outside int32 range.')
        inputs = numpy.ascontiguousarray(inputs)
        cdef numpy.ndarray[numpy.float32_t, ndim=2, mode="c"] outputs = numpy.zeros(
            (inputs.shape[0], MODEL_OUTPUT_SIZE), dtype=numpy.float32)
        cdef int32_t size = <int32_t>inputs.shape[0]
        cdef int32_t* in_data = <int32_t*> inputs.data
        cdef float* out_data = <float*> outputs.data

        self.processor.execute(in_data, out_data, size)

        return outputs

    def get_batch_fill_rate(self) -> float:
        '''Get the ratio of inference requests included in the batch.
        Returns:
            float: Ratio of inference requests included in the batch
        '''
        return self.processor.getBatchFillRate()

    def get_cache_hit_rate(self) -> float:
        '''Get the cache hit rate of inference.
        Returns:
            float: Cache hit rate of inference
        '''
        return self.processor.getCacheHitRate()
