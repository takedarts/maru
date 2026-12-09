'''Check ExportedProgram compilation and TensorRT plumbing without a CUDA runtime.'''

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from deepgo.board import Board
from deepgo.config import COLOR_BLACK, RULE_CH
from deepgo.gpu import get_model_format, read_model_metadata
from deepgo.native import NativeInferenceModel
from tests.support import ProbeModel, save_exported_model, unpack

compiler = importlib.import_module('compile')


class CompileTest(unittest.TestCase):
    '''Verify backend selection, CPU packaging and TensorRT argument forwarding.'''

    def test_resolve_options(self) -> None:
        '''Select AOTI and SDPA on the CPU and reject unsupported options; return None.
        Returns:
            None: No return value.
        '''
        cpu = torch.device('cpu')
        self.assertEqual(compiler.resolve_device(-1), cpu)
        self.assertEqual(compiler.resolve_attention('auto', 'aoti', cpu), 'sdpa')
        # TensorRT and FlexAttention require an NVIDIA CUDA device.
        with self.assertRaises(ValueError):
            compiler.check_tensorrt(cpu)
        with self.assertRaises(ValueError):
            compiler.resolve_attention('flex', 'aoti', cpu)

        # TensorRT-only options require the TensorRT backend, including the default AOTI.
        backend_options: tuple[list[str], ...] = (['--backend', 'aoti'], [])
        for backend in backend_options:
            with self.subTest(backend=backend), patch.object(sys, 'argv', [
                'compile.py', 'model.ep', 'model.pt2', *backend,
                '--truncate-long-and-double',
            ]), patch.object(sys, 'stderr', Mock()), self.assertRaises(SystemExit):
                compiler.parse_args()

        # The automatic backend selection is no longer accepted on the command line.
        with patch.object(sys, 'argv', [
            'compile.py', 'model.ep', 'model.pt2', '--backend', 'auto',
        ]), patch.object(sys, 'stderr', Mock()), self.assertRaises(SystemExit):
            compiler.parse_args()

    def test_reject_invalid_backend(self) -> None:
        '''Reject invalid backends and TensorRT-only options before compiling; return None.
        Returns:
            None: No return value.
        '''
        with tempfile.TemporaryDirectory() as temporary:
            input_path = Path(temporary) / 'model.ep'
            output_path = Path(temporary) / 'model.pt2'
            input_path.write_bytes(b'')

            # Validation fails without importing Torch-TensorRT or writing the output.
            with patch.object(compiler, 'load_tensorrt') as load:
                for backend in ('auto', 'invalid'):
                    with self.subTest(backend=backend), self.assertRaises(ValueError):
                        compiler.save_compiled_model(
                            input_path, output_path, backend=backend, gpu=-1)

                # TensorRT-only options are rejected with the default AOTI backend.
                with self.assertRaises(ValueError):
                    compiler.save_compiled_model(
                        input_path, output_path, gpu=-1, require_full_compilation=False)
                with self.assertRaises(ValueError):
                    compiler.save_compiled_model(
                        input_path, output_path, gpu=-1, truncate_long_and_double=True)

                load.assert_not_called()

            self.assertFalse(output_path.exists())

    def test_compile_cpu_package(self) -> None:
        '''Compile an ExportedProgram on the CPU and run the package natively; return None.
        Returns:
            None: No return value.
        '''
        with tempfile.TemporaryDirectory() as temporary:
            ep_path = Path(temporary) / 'probe.ep'
            pt2_path = Path(temporary) / 'probe.pt2'
            save_exported_model(ep_path, ProbeModel(0))
            self.assertEqual(get_model_format(ep_path), 'ep')

            # The package records the actual conditions used for compilation.
            metadata = compiler.save_compiled_model(ep_path, pt2_path, gpu=-1, batch_size=3)
            self.assertEqual(get_model_format(pt2_path), 'pt2')
            # AOTInductor adds its own entries, so compare only the keys written by compile.py.
            stored = read_model_metadata(pt2_path)
            self.assertEqual({key: stored[key] for key in metadata}, metadata)
            self.assertEqual(metadata['backend'], 'aoti')
            self.assertEqual(metadata['attention'], 'sdpa')
            self.assertEqual(metadata['device_type'], 'cpu')
            self.assertEqual(metadata['precision'], 'fp32')
            self.assertEqual(metadata['batch_size'], '3')
            self.assertEqual(metadata['model_name'], 'test')

            # Native inference splits and pads inputs to the fixed batch size.
            packed = np.stack([Board(9, 9).get_inputs(COLOR_BLACK, 6.5, RULE_CH, False)] * 5)
            native = NativeInferenceModel(str(pt2_path), -1, False, True)
            self.assertEqual(native.get_batch_size(), 3)
            np.testing.assert_allclose(
                native.forward(packed), unpack(packed)[:, :1810], atol=1e-6)

            # Precision mismatches and existing outputs are rejected.
            with self.assertRaises(ValueError):
                NativeInferenceModel(str(pt2_path), -1, True, True)
            with self.assertRaises(FileExistsError):
                compiler.save_compiled_model(ep_path, pt2_path, gpu=-1, batch_size=3)

    def test_tensorrt_package(self) -> None:
        '''Forward the selected GPU and flags to Torch-TensorRT; return None.
        Returns:
            None: No return value.
        '''
        backend = Mock()
        backend.runtime = SimpleNamespace(TorchTensorRTModule=type('Module', (), {}))
        exported = Mock()
        inputs = Mock()
        metadata = {'backend': 'tensorrt'}
        device = torch.device('cuda', 2)
        # Mock the import so the test does not need TensorRT or a CUDA tensor.
        with patch.object(compiler, 'load_tensorrt', return_value=backend):
            compiler.save_tensorrt_package(
                Path('output.pt2'), exported, inputs, metadata, device=device,
                require_full_compilation=True, truncate_long_and_double=True)
        backend.Device.assert_called_once_with(gpu_id=2)
        kwargs = backend.dynamo.compile.call_args.kwargs
        self.assertEqual(kwargs['device'], backend.Device.return_value)
        self.assertEqual(kwargs['arg_inputs'], [inputs])
        self.assertTrue(kwargs['require_full_compilation'])
        self.assertTrue(kwargs['truncate_double'])
        save_kwargs = backend.save.call_args.kwargs
        self.assertEqual(save_kwargs['output_format'], 'aot_inductor')
        self.assertEqual(save_kwargs['inductor_configs'], {'aot_inductor.metadata': metadata})
