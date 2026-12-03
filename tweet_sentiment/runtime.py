"""Fail-fast CUDA checks and deterministic training setup."""

import os
import platform
import sys

import torch
from torch import nn

from .model import EMBEDDING_DIM, TweetRNN


def configure_determinism() -> None:
    # Set before the first CUDA operation for deterministic cuBLAS/cuDNN RNNs.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def verify_cuda() -> tuple[torch.device, dict]:
    """Exercise CUDA matmul, RNN gradients, and an optimizer update."""
    configure_determinism()
    if not torch.version.cuda:
        raise RuntimeError("PyTorch has no CUDA runtime. Install the CUDA build with uv sync --locked.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check nvidia-smi, the NVIDIA driver, and CUDA_VISIBLE_DEVICES."
        )
    device = torch.device("cuda", torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(device)
    architecture = f"sm_{properties.major}{properties.minor}"
    arch_list = torch.cuda.get_arch_list()
    try:
        matrix = torch.ones((256, 256), device=device)
        product = matrix @ matrix
        torch.testing.assert_close(product, torch.full_like(product, 256))

        weights = torch.zeros(3, EMBEDDING_DIM)
        weights[2] = 1
        model = TweetRNN(vocab_size=3, hidden_size=50, weights=weights).to(device)
        optimizer = torch.optim.Adam(model.parameters())
        ids = torch.tensor([[2, 2], [2, 0]], device=device)
        lengths = torch.tensor([2, 1], device=device)
        targets = torch.tensor([0, 1], device=device)
        before = model.rnn.weight_ih_l0.detach().clone()
        logits = model(ids, lengths)
        loss = nn.functional.cross_entropy(logits, targets)
        loss.backward()
        gradient = model.rnn.weight_ih_l0.grad
        if (
            gradient is None or not gradient.is_cuda
            or not torch.isfinite(gradient).all() or not torch.count_nonzero(gradient)
        ):
            raise RuntimeError("The GPU RNN probe did not produce finite, nonzero CUDA gradients")
        optimizer.step()
        torch.cuda.synchronize(device)
        if not logits.is_cuda or not torch.isfinite(loss) or torch.equal(before, model.rnn.weight_ih_l0):
            raise RuntimeError("The GPU RNN probe did not complete a CUDA weight update")
    except (RuntimeError, AssertionError) as error:
        raise RuntimeError(
            f"CUDA computation failed on {properties.name} ({architecture}) with PyTorch "
            f"{torch.__version__}, CUDA {torch.version.cuda}, and wheel architectures "
            f"{', '.join(arch_list)}: {error}"
        ) from error

    return device, {
        "device": str(device),
        "gpu": properties.name,
        "architecture": architecture,
        "wheel_architectures": arch_list,
        "total_memory_mib": properties.total_memory // (1024 * 1024),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "platform": sys.platform,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "checks": {"matrix_multiply": "passed", "rnn_backward_and_adam_step": "passed"},
    }
