import logging
from pathlib import Path
from typing import Dict, List, Literal, Sequence, Tuple
from zipfile import BadZipFile, ZipFile

import torch
from torch.export.pt2_archive.constants import AOTINDUCTOR_DIR, MODELS_FILENAME_FORMAT

from .native import NativeInferenceModel

LOGGER = logging.getLogger(__name__)

# Supported metadata schema version of PT2 packages
PACKAGE_SCHEMA_VERSION = '1'


def get_model_format(path: str | Path) -> Literal['ep', 'pt2']:
    '''Determines the model file format from the file names inside the archive.
    Args:
        path (str | Path): Path of the model file
    Returns:
        Literal['ep', 'pt2']: ExportedProgram or compiled PT2 package
    Raises:
        ValueError: If the archive is broken or not a supported model format
    '''
    message = f'Expected an ExportedProgram or a compiled PT2 package: {path}'

    # Strip the archive root name added by PyTorch and match the inner file names
    try:
        with ZipFile(path) as archive:
            entries = {name.replace('\\', '/') for name in archive.namelist()}
    except BadZipFile as error:
        raise ValueError(message) from error

    records = {name.partition('/')[2] for name in entries}

    # Treat it as a PT2 package if it has compiled artifacts, even if a graph is bundled
    if any(name.startswith(AOTINDUCTOR_DIR) for name in records):
        return 'pt2'

    # Recognize ExportedPrograms in both the current and the legacy layouts
    if (MODELS_FILENAME_FORMAT.format('model') in records
            or 'serialized_exported_program.json' in entries):
        return 'ep'

    raise ValueError(message)


def read_model_metadata(path: str | Path) -> Dict[str, str]:
    '''Reads the metadata embedded in a PT2 package and validates the required entries.
    Args:
        path (str | Path): Path of the PT2 package created by compile.py
    Returns:
        Dict[str, str]: Metadata of the PT2 package
    Raises:
        ValueError: If the metadata cannot be read or the format, batch size or precision is invalid
    '''
    # Read the metadata without loading the model, the same way as the native loader
    read_metadata = getattr(torch._C._aoti.AOTIModelPackageLoader, 'load_metadata_from_package')

    try:
        metadata: Dict[str, str] = read_metadata(str(path), 'model')
    except Exception as error:
        raise ValueError(f'Failed to read PT2 metadata: {path}: {error}') from error

    # Check the schema version and the backend
    if (metadata.get('schema_version') != PACKAGE_SCHEMA_VERSION
            or metadata.get('backend') not in ('aoti', 'tensorrt')):
        raise ValueError(f'Unsupported PT2 package: {path}')

    # Check the fixed batch size and the precision
    batch_text = metadata.get('batch_size', '')

    if not batch_text.isascii() or not batch_text.isdigit() or int(batch_text) < 1:
        raise ValueError(f'Invalid PT2 batch_size: {batch_text!r}')

    if metadata.get('precision') not in ('fp32', 'fp16'):
        raise ValueError(f'Invalid PT2 precision: {metadata.get("precision")!r}')

    return metadata


def get_default_gpus(
    gpus: Sequence[int] | None,
    fp16: bool,
) -> Tuple[List[int], bool]:
    '''Return a list of appropriate GPU IDs and FP16 availability for the execution environment.
    If gpus is None, return a list of available GPU IDs.
    If gpus is specified, return that list.
    If -1 is included in gpus, FP16 usage is disabled.
    If invalid GPU IDs are included, a warning is displayed and they are ignored.
    Args:
        gpus (Sequence[int] | None): List of GPU IDs
        fp16 (bool): Whether to use FP16
    Returns:
        Tuple[List[int], bool]: List of GPU IDs and FP16 availability
    '''
    # Get list of available GPU IDs
    available_gpus = NativeInferenceModel.get_available_gpus()

    # If GPU ID list is not specified, set the list of available GPU IDs
    if gpus is None:
        # If GPU IDs are available, exclude CPU
        if max(available_gpus, default=-1) >= 0:
            new_gpus = [gpu for gpu in available_gpus if gpu >= 0]
        else:
            new_gpus = available_gpus
    # Otherwise, exclude unavailable GPU IDs
    else:
        new_gpus = [gpu for gpu in gpus if gpu in available_gpus]
        # If unavailable GPU IDs are included, display a warning
        if len(new_gpus) != len(gpus):
            LOGGER.warning(
                'Invalid GPU ID is ignored: %s',
                [gpu for gpu in gpus if gpu not in new_gpus])

    # If -1 is included in the GPU ID list, disable FP16 usage
    if -1 in new_gpus:
        new_fp16 = False
    # Otherwise, use the specified FP16 setting
    else:
        new_fp16 = fp16

    return new_gpus, new_fp16
