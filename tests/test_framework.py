"""Sanity tests (no data, no pretrained weights needed):  python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
import torch  # noqa: E402

from segab.config import load_config  # noqa: E402
from segab.metrics import ConfusionMatrix, SegEvaluator  # noqa: E402
from segab.models import build_model  # noqa: E402
from segab.models.context import ContextModule, auto_dilations, receptive_field  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CELLS = ["baseline", "context", "skip", "combined"]


def test_auto_dilations_matches_paper():
    assert auto_dilations(64) == [1, 1, 2, 4, 8, 16, 1]        # Yu & Koltun Table 1
    assert receptive_field(auto_dilations(64)) == 67
    assert auto_dilations(48) == [1, 1, 2, 4, 8, 1]


def test_context_identity_init_is_identity():
    m = ContextModule(16, [1, 1, 2, 4, 1], init="identity")
    x = torch.rand(2, 16, 20, 20)  # non-negative, like post-ReLU projected features
    assert torch.allclose(m(x), x, atol=1e-6)


def test_residual_context_is_identity_at_init():
    m = ContextModule(16, [1, 1, 2, 4, 1], init="kaiming", norm="bn", residual=True).eval()
    x = torch.randn(2, 16, 20, 20)
    assert torch.allclose(m(x), x)


@pytest.mark.parametrize("cell", CELLS)
def test_cells_forward_shape(cell):
    cfg = load_config(ROOT / "configs" / f"{cell}.yaml", ["model.pretrained=none"])
    m = build_model(cfg).eval()
    assert (m.context is not None) == cfg.model.use_context
    assert (m.decoder is not None) == cfg.model.use_skip
    with torch.no_grad():
        y = m(torch.randn(1, 3, 97, 131))  # odd sizes must work for whole-image eval
    assert y.shape == (1, 21, 97, 131)


def test_cells_share_everything_but_the_switches():
    cfgs = [load_config(ROOT / "configs" / f"{c}.yaml").to_dict() for c in CELLS]
    for c in cfgs:
        c.pop("name")
        c["model"].pop("use_context")
        c["model"].pop("use_skip")
    assert all(c == cfgs[0] for c in cfgs)



def test_metrics_perfect_prediction():
    gt = torch.zeros(40, 40, dtype=torch.long)
    gt[10:30, 10:30] = 3
    gt[9, 10:30] = 255
    inst = torch.zeros_like(gt)
    inst[10:30, 10:30] = 1
    ev = SegEvaluator(21)
    pred = gt.clone()
    pred[pred == 255] = 0
    ev.update(pred, gt, inst)
    s = ev.summary()
    assert s["mIoU"] == pytest.approx(1.0)
    assert s["size_split"]["large"]["mean_iou"] == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in s["trimap_mIoU"].values())


def test_train_transform_keeps_palette_label_ids():
    """Regression: padding used to turn P-mode class ids into palette luminance (15 -> 147)."""
    import numpy as np
    from PIL import Image

    from segab.data import voc_palette
    from segab.data.transforms import TrainTransform
    arr = np.zeros((100, 120), np.uint8)
    arr[20:60, 30:90] = 15
    arr[60:62, :] = 255
    lbl = Image.fromarray(arr)
    lbl.putpalette(voc_palette().flatten().tolist())
    assert lbl.mode == "P"
    img = Image.fromarray(np.zeros((100, 120, 3), np.uint8))
    for _ in range(5):  # crop 256 > image => always padded
        _, y = TrainTransform(crop_size=256)(img, lbl)
        assert set(torch.unique(y).tolist()) <= {0, 15, 255}


def test_confusion_ignores_void():
    cm = ConfusionMatrix(3)
    cm.update(torch.tensor([0, 1, 2]), torch.tensor([0, 255, 2]))
    assert cm.mat.sum() == 2
