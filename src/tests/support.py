'''Small CPU models, PT2 packaging and independent input decoding for engine tests.'''

import json
from pathlib import Path

import numpy as np
import torch

from deepgo.config import (
    MODEL_BOARD_SIZE, MODEL_INPUT_SIZE, MODEL_OUTPUT_SIZE, MODEL_POLICY_SIZE,
    MODEL_TERRITORY_SIZE, MODEL_VALUE_SCALE,
)


def unpack(inputs: np.ndarray) -> np.ndarray:
    '''Decode packed inputs (ndarray) into model features (float32 ndarray).
    Returns:
        np.ndarray: Computed result.
    '''
    # Decode binary features independently of the C++ and training implementations.
    bits = (inputs[:, :-2, None].astype(np.uint32) >> np.arange(32)) & 1
    expanded = bits.reshape(len(inputs), -1)[:, :MODEL_INPUT_SIZE].astype(np.float32)
    expanded[:, 11917:11919] = inputs[:, -2:] / MODEL_VALUE_SCALE
    return expanded


class ProbeModel(torch.nn.Module):
    '''Expose a contiguous range of input features through the native output buffer.'''

    def __init__(self, offset: int) -> None:
        '''Select the input offset (int); return None.
        Returns:
            None: No return value.
        '''
        super().__init__()
        self.offset = offset

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        '''Map input features (Tensor) into an output-sized window (Tensor).
        Args:
            inputs (torch.Tensor): Inputs.
        Returns:
            torch.Tensor: Computed result.
        '''
        return inputs[:, self.offset:self.offset + MODEL_OUTPUT_SIZE].contiguous()


class SearchModel(torch.nn.Module):
    '''Return predictable policy, territory, and value outputs for CPU search tests.'''

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        '''Map inputs (Tensor) to deterministic engine predictions (Tensor).
        Returns:
            torch.Tensor: Computed result.
        '''
        # Prefer pass and give all on-board moves positive probability.
        base = inputs[:, :1] * 0
        policy = base.expand(-1, MODEL_POLICY_SIZE) + 0.001
        policy = policy.clone()
        policy[:, MODEL_BOARD_SIZE**2] = 0.99
        # Predict neutral territory and a fixed score from the side-to-move perspective.
        territories = base.expand(-1, MODEL_TERRITORY_SIZE).clone()
        territories[:, 361:722] = 1.0
        values = torch.cat((base + 0.75, base, base + 0.3), dim=1)
        return torch.cat((policy, territories, values), dim=1)


def save_exported_model(path: Path, model: torch.nn.Module) -> None:
    '''Export a test model as an ExportedProgram (.ep) with a dynamic batch dimension.
    Args:
        path (Path): Destination of the ExportedProgram
        model (torch.nn.Module): Model to export
    Returns:
        None: No return value.
    '''
    # Use a batch of 2 because export treats a dimension of size 1 as a constant.
    inputs = torch.zeros((2, MODEL_INPUT_SIZE))
    batch = torch.export.Dim('batch', min=1)
    exported = torch.export.export(
        model.eval(), (inputs,), dynamic_shapes=({0: batch},), strict=False)

    # Store the same metadata as DeepGo's exporter so compile.py can verify the inputs.
    metadata = json.dumps({
        'schema_version': 1, 'model_name': 'test', 'device_type': 'cpu',
        'input_dtype': 'float32', 'precision': 'fp32',
    })
    with path.open('xb') as stream:
        torch.export.save(exported, stream, extra_files={'metadata.json': metadata})


def save_test_package(path: Path, model: torch.nn.Module, batch_size: int = 4) -> Path:
    '''Compile a test model into a CPU PT2 package through an ExportedProgram.
    Args:
        path (Path): Destination of the PT2 package
        model (torch.nn.Module): Model to compile
        batch_size (int): Fixed batch size of the package
    Returns:
        Path: Path of the created PT2 package
    '''
    # Import the compiler lazily because it lives in src/compile.py.
    from compile import save_compiled_model

    # Export next to the package and compile with the default AOTInductor backend.
    ep_path = path.with_suffix('.ep')
    save_exported_model(ep_path, model)
    save_compiled_model(ep_path, path, gpu=-1, fp16=False, batch_size=batch_size)
    return path


def save_search_model(path: Path) -> Path:
    '''Save the search test model as a CPU PT2 package at path (Path).
    Returns:
        Path: Path of the created PT2 package
    '''
    # Keep model generation independent of training code and trained weights.
    return save_test_package(path, SearchModel())
