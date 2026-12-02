"""Batch identity, error isolation and cancellation contracts without GPU models."""

import tempfile
import unittest
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import numpy as np

from radarinstruct.data_construction.rqa import build_distance_candidates as builder


class Tensor:
    def __init__(self, data):
        self.data = np.array(data)

    def cpu(self):
        return self

    def numpy(self):
        return self.data


class Detector:
    def __init__(self):
        self.calls = []

    def predict(self, images, **kwargs):
        self.calls.append([int(i[0, 0, 0]) for i in images])
        out = []
        for image in images:
            marker = int(image[0, 0, 0])
            n = 0 if marker == 2 else 1
            out.append(
                SimpleNamespace(
                    boxes=SimpleNamespace(
                        xyxy=Tensor([[1, 1, 5, 5]] * n),
                        cls=Tensor([2] * n),
                        conf=Tensor([0.9] * n),
                    )
                )
            )
        return out


class SAM:
    def __init__(self):
        self.calls = []
        self.bad_marker = None

    def set_image_batch(self, images):
        self.images = images
        self.calls.append([int(i[0, 0, 0]) for i in images])

    def predict_batch(self, box_batch, **kwargs):
        masks = []
        scores = []
        for image, boxes in zip(self.images, box_batch):
            marker = int(image[0, 0, 0])
            if marker == self.bad_marker:
                raise RuntimeError("bad image")
            mm = np.zeros((len(boxes), 1, *image.shape[:2]), np.float32)
            for j in range(len(boxes)):
                mm[j, 0, marker, j] = 1
            masks.append(mm[0] if len(boxes) == 1 else mm)
            scores.append(np.full((len(boxes), 1), 0.9))
        return masks, scores, None

    def reset_predictor(self):
        self.images = []


def predictor():
    p = builder.ImageBatchPredictor.__new__(builder.ImageBatchPredictor)
    p.cfg = {"detection_confidence": 0.35}
    p.device = "cuda:0"
    p.detector = Detector()
    p.sam = SAM()
    p.torch = SimpleNamespace(
        inference_mode=nullcontext,
        autocast=lambda *a, **k: nullcontext(),
        bfloat16=None,
        cuda=SimpleNamespace(empty_cache=lambda: None),
    )
    p.seconds = builder.Counter()
    p.fallbacks = p.batches = p.images = 0
    return p


def item(marker, seeds=None):
    return {"bgr": np.full((8, 10, 3), marker, np.uint8), "seeds": seeds}


def seed(i):
    return {
        "box": [1, 1, 5, 5],
        "class_id": 4,
        "detection_score": 0.9,
        "old": {"instance_id": i},
    }


class BatchContracts(unittest.TestCase):
    def test_mixed_prior_detected_empty_and_single_mask_mapping(self):
        p = predictor()
        items = [
            item(1),
            item(2),
            item(3, [seed("person_07"), seed("person_09")]),
            item(4, []),
        ]
        p.predict(items)
        self.assertEqual(p.detector.calls, [[1, 2]])
        self.assertEqual(p.sam.calls, [[1, 3]])
        self.assertEqual(items[2]["seeds"][1]["old"]["instance_id"], "person_09")
        self.assertEqual(items[2]["masks"].shape, (2, 8, 10))
        for i in [0, 2]:
            for j, mask in enumerate(items[i]["masks"]):
                self.assertTrue(mask[int(items[i]["bgr"][0, 0, 0]), j])
                self.assertEqual(mask.sum(), 1)
        self.assertEqual(items[1]["masks"], [])
        self.assertEqual(items[3]["masks"], [])

    def test_failed_batch_isolates_only_the_bad_image(self):
        p = predictor()
        p.sam.bad_marker = 3
        items = [item(1), item(3), item(4)]
        p.predict_resilient(items)
        self.assertNotIn("error", items[0])
        self.assertNotIn("error", items[2])
        self.assertIn("bad image", items[1]["error"])
        self.assertGreater(p.fallbacks, 0)
        self.assertTrue(items[0]["masks"][0, 1, 0])
        self.assertTrue(items[2]["masks"][0, 4, 0])

    def test_prefetch_closes_reader_when_consumer_stops_early(self):
        closed = Event()
        stop = Event()

        def source():
            try:
                while True:
                    yield object()
            finally:
                closed.set()

        with builder.prefetch(source(), 1, stop) as batches:
            next(batches)
        self.assertTrue(closed.is_set())
        self.assertTrue(stop.is_set())

    def test_completed_manual_frame_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"output": tmp}
            uid = "a" * 20
            folder = builder.frame_dir(cfg, uid)
            folder.mkdir(parents=True)
            saved = folder / "frame.json"
            saved.write_text('{"mask_revision":5}')
            result = builder.finish_frame(
                cfg, {"frame": {"frame_uid": uid}}, None, None
            )
            self.assertTrue(result["skipped"])
            self.assertEqual(saved.read_text(), '{"mask_revision":5}')


if __name__ == "__main__":
    unittest.main()
