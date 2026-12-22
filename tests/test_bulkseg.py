from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from bulkseg.data import cap_frames, letterbox, semantic_mask, shared_videos, split_items, video_of
from bulkseg.metrics import class_iou, confusion, localize, summarize
from bulkseg.perturb import CONDITIONS, random_augment
from bulkseg.runtime import decode_yolo, nms


def fake_items():
    out = []
    for v, split in (("a", "train"), ("b", "train"), ("c", "valid"), ("d", "test")):
        out += [{"image": Path(f"{v}_mp4-{i:04d}_jpg.rf.x.jpg"), "video": v, "split": split} for i in range(40)]
    return out


def test_identifiant_video():
    assert video_of("abc-1-_mp4-0022_jpg.rf.99.jpg") == video_of("abc-1-_mp4-0107_jpg.rf.12.jpg") == "abc-1-"
    assert video_of("photo_jpg.rf.1.jpg") != video_of("autre_jpg.rf.1.jpg")


def test_decoupage_par_video_sans_fuite():
    items = fake_items()
    assert shared_videos(split_items(items, "video")) == 0
    mixed = split_items(items, "random")
    assert shared_videos(mixed) > 0
    assert Counter(i["split"] for i in mixed) == Counter(i["split"] for i in items)


def test_plafond_images_par_video():
    kept = cap_frames(fake_items(), 10)
    assert set(Counter(i["video"] for i in kept).values()) == {10}
    names = [i["image"].name for i in kept if i["video"] == "a"]
    assert "0000" in names[0] and "0039" in names[-1]


def test_masque_petite_zone_au_dessus():
    big = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    m = semantic_mask([(1, big * 0.2 + 0.4), (0, big)], 100, 100)
    assert m[50, 50] == 2 and m[5, 5] == 1


def test_letterbox_garde_les_proportions():
    out = letterbox(np.full((200, 100), 7, np.uint8), 320, 0, nearest=True)
    assert out.shape == (320, 320) and (out == 7).sum() == 320 * 160


def test_iou_a_la_main():
    truth, pred = np.zeros((10, 10), int), np.zeros((10, 10), int)
    truth[:, :4], pred[:, 2:6] = 1, 1
    assert class_iou(confusion(pred, truth))[1] == pytest.approx(20 / 60)
    s = summarize([{"video": "a", "matrix": confusion(pred, truth)}, {"video": "b", "matrix": confusion(truth, truth)}])
    assert s["iou_material_by_video"] == pytest.approx((1 / 3 + 1) / 2)
    assert s["iou_material_worst_video"] == pytest.approx(1 / 3)


def test_localisation_du_plus_grand_tas():
    m = np.zeros((100, 100), np.uint8)
    m[60:90, 20:60], m[5:10, 5:10] = 2, 1
    loc = localize(m)
    assert loc["box"] == (0.2, 0.6, 0.6, 0.9) and loc["top"][1] == 0.6
    assert localize(np.zeros((9, 9), np.uint8)) is None


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], float)
    assert nms(boxes, np.array([0.8, 0.9, 0.5])) == [1, 2]


def test_decodage_yolo():
    pred, protos = np.zeros((1, 38, 3), np.float32), np.zeros((1, 32, 80, 80), np.float32)
    protos[0, 0] = 1
    pred[0, :4, 0], pred[0, 5, 0], pred[0, 6, 0] = (160, 160, 100, 80), 0.9, 10  # sable, masque plein
    pred[0, :4, 1], pred[0, 4, 1], pred[0, 6, 1] = (40, 40, 40, 40), 0.1, 10  # sous le seuil
    m = decode_yolo(pred, protos, 0.25)
    assert m[160, 160] == 2 and m[40, 40] == 0 and (m > 0).sum() == 100 * 80


@pytest.mark.parametrize("name", CONDITIONS)
def test_conditions(name):
    img = np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)
    out = CONDITIONS[name](img, np.random.default_rng(1))
    assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img)


def test_boue_absente_de_l_entrainement():
    from bulkseg.perturb import TRAIN_CONDITIONS, mud
    assert mud not in TRAIN_CONDITIONS


def test_augmentation_alignee():
    img = np.zeros((128, 128, 3), np.uint8)
    mask = np.zeros((128, 128), np.uint8)
    img[40:90, 40:90], mask[40:90, 40:90] = 255, 1
    import bulkseg.perturb as p
    rng = np.random.default_rng(3)
    saved, p.TRAIN_CONDITIONS = p.TRAIN_CONDITIONS, (lambda i, r: i,)
    try:
        i2, m2 = random_augment(img, mask, rng)
    finally:
        p.TRAIN_CONDITIONS = saved
    bright = i2.min(axis=2) > 125
    assert np.logical_and(bright, m2 == 1).sum() / np.logical_or(bright, m2 == 1).sum() > 0.9


def test_unet_forme_et_taille():
    torch = pytest.importorskip("torch")
    from bulkseg.unet import LightUNet
    net = LightUNet().eval()
    assert net(torch.zeros(1, 3, 96, 96)).shape == (1, 3, 96, 96)
    assert sum(q.numel() for q in net.parameters()) < 600_000
