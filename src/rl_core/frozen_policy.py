"""``FrozenPolicy`` — a trained value network that only chooses its greedy valid action.

The network is the project's own ``nn.Module`` mapping ``(B, D)`` to ``(B, A)``.
It is never trained here, so several threads may call ``act`` at once.
"""

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn


class FrozenPolicy:
    """Masked-greedy actions of a frozen network."""

    def __init__(self, network: nn.Module, device: torch.device) -> None:
        """Move ``network`` to ``device``, in eval mode and without gradients."""
        self._device = device
        self._network = network.to(device)
        self._network.requires_grad_(False)
        self._network.eval()

    @classmethod
    def load(cls, path: Path, network: nn.Module, device: torch.device, *,
             state_key: str = "q_online_state_dict",
             dims: dict[str, int] | None = None,
             sha256: str | None = None) -> "FrozenPolicy":
        """The policy of a stored snapshot.

        ``network`` has the snapshot's architecture. ``dims`` are entries the
        snapshot must hold with these values; ``sha256`` is the file's hash, so
        a replaced file is refused. Both raise ``ValueError`` on a mismatch.
        """
        raw = path.read_bytes()
        if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError(f"{path}: the file is not the one that was pinned")
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        for name, value in (dims or {}).items():
            if payload.get(name) != value:
                raise ValueError(f"{path}: {name} is {payload.get(name)}, expected {value}")
        network.load_state_dict(payload[state_key])
        return cls(network, device)

    @staticmethod
    def file_hash(path: Path) -> str:
        """The sha256 of a snapshot file, as ``load`` takes it."""
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def act(self, observations: np.ndarray, invalid: np.ndarray) -> np.ndarray:
        """``(N,)`` int64 — the valid action of the highest value per row.

        ``invalid`` ``(N, A)`` is True where masked. Raises ``ValueError`` for a
        row without a valid action.
        """
        if invalid.all(axis=1).any():
            raise ValueError("a row has no valid action")
        x = torch.as_tensor(observations, dtype=torch.float32, device=self._device)
        mask = torch.as_tensor(invalid, dtype=torch.bool, device=self._device)
        with torch.no_grad():
            values = self._network(x)
        return values.masked_fill(mask, float("-inf")).argmax(dim=1).cpu().numpy()
