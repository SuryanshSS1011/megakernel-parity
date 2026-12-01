import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "mpk"))


def test_strided_places_token_i_at_row_8i(monkeypatch):
    # kernel_parity_legacy imports kernel_parity, which needs no GPU at import time
    import kernel_parity_legacy as kl

    qkv = torch.arange(3 * 4, dtype=torch.float32).view(3, 4)
    buf = kl.strided(qkv)
    assert buf.shape == (24, 4)
    for i in range(3):
        assert torch.equal(buf[8 * i], qkv[i])
    assert buf[1:8].abs().sum() == 0
