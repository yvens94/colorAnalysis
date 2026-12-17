from pathlib import Path

import pytest
import torch
from torch import nn

from armocromia.config import load_config
from armocromia.labels import SEASONS, SUBTYPES, display
from armocromia.metrics import compute_metrics
from armocromia.models import Classifier

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/baseline.yaml"


def cfg(**kw):
    c = load_config(CONFIG, **kw)
    c["data"]["root"] = str(ROOT / c["data"]["root"])
    return c


def test_config_overrides():
    c = load_config(CONFIG, task="subtype", **{"train.epochs": 1, "backbone": None})
    assert c["task"] == "subtype" and c["train"]["epochs"] == 1 and c["backbone"] == "farl64"


def test_labels():
    assert len(SEASONS) == 4 and len(SUBTYPES) == 12
    assert display("autunno/deep") == "Autumn Deep" and display("estate") == "Summer"


def test_head_trains_backbone_frozen():
    backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 16))
    model = Classifier(backbone, 16, 4).train()
    x, y = torch.randn(5, 3, 8, 8), torch.randint(0, 4, (5,))
    nn.functional.cross_entropy(model(x), y).backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert all(p.grad is not None for p in model.head.parameters())
    assert not model.backbone.training


def test_metrics_perfect():
    t = torch.tensor([0, 1, 2, 3])
    m = compute_metrics(torch.eye(4), t, 4, 2)
    assert m["accuracy"] == m["f1"] == m["top2"] == 1.0


data_present = (ROOT / "coloranalysisdata/data/release/annotations.csv").exists()


@pytest.mark.skipif(not data_present, reason="dataset not extracted")
@pytest.mark.parametrize("task,n", [("season", 4), ("subtype", 12)])
def test_dataset(task, n):
    from armocromia.data import ArmocromiaDataset
    from armocromia.transforms import eval_transform, train_transform

    c = cfg(task=task)
    train, test = ArmocromiaDataset(c, "train", train_transform(c)), ArmocromiaDataset(c, "test", eval_transform(c))
    assert (len(train), len(test)) == (4008, 912)
    assert set(train.targets) == set(range(n))
    x, _ = train[0]
    assert x.shape == (3, 224, 224)


def test_temperature_value_mapping():
    from armocromia.labels import TEMPERATURE, VALUE, season_from

    for s in SEASONS:
        assert season_from(TEMPERATURE[s], VALUE[s]) == s


def test_seasons_given_temperature():
    from armocromia.temperature import seasons_given_temperature

    warm = torch.tensor([True, False])
    # value model: both images predicted "deep" -> warm+deep = autumn, cool+deep = winter
    vp = torch.tensor([[0.9, 0.1], [0.8, 0.2]])
    assert seasons_given_temperature(vp, ["deep", "light"], "value", warm).tolist() == [
        SEASONS.index("autunno"), SEASONS.index("inverno")]
    # season model: top class is winter for both, but image 0 is warm -> best warm season
    sp = torch.tensor([[0.2, 0.1, 0.6, 0.1], [0.2, 0.1, 0.6, 0.1]])
    assert seasons_given_temperature(sp, SEASONS, "season", warm).tolist() == [
        SEASONS.index("autunno"), SEASONS.index("inverno")]


def test_srgb_to_lab_reference_colors():
    import numpy as np

    from armocromia.color_features import srgb_to_lab

    lab = srgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0]], dtype=np.uint8))
    assert np.allclose(lab[0], [100, 0, 0], atol=0.5)
    assert np.allclose(lab[1], [0, 0, 0], atol=0.5)
    assert np.allclose(lab[2], [53.24, 80.09, 67.20], atol=0.5)   # sRGB red, D65


def test_facer_input_is_resized_and_padded_to_parser_multiple():
    from PIL import Image

    from armocromia.preprocess import _resize_for_facer

    resized = _resize_for_facer(Image.new("RGB", (1400, 900), "white"))
    assert resized.size == (768, 576)
    assert all(size % 96 == 0 for size in resized.size)
