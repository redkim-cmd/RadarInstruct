"""Recheck localized exclusion evidence with full context and a native crop."""

import argparse
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .filter_indirect_observations import atomic_json, rows, sha
from .verify_indirect_observations import PROMPT, parse_reply

CHECK_PROMPT = (
    """Two images show the SAME frame. Image 1 is the full camera frame with an
orange rectangle marking a proposed target. Image 2 is an expanded native crop
around that rectangle, provided only to inspect optical boundaries and fine detail.
A prior detector proposed {label}, but its proposal may be WRONG.
Actively check whether the pane is actually BEHIND the person/vehicle, whether the
alleged reflection is only a building/tree, or whether a real physical target has
been mistaken for a photograph. Reject those false positives. Visible door/window
frames alone do not establish glass in front of a target. If no indirect target can
be established, return DIRECT; if genuinely ambiguous, return UNKNOWN.
Evaluate the CAMERA'S LOCATION using the full image, not the cropped target alone.
When the camera is inside a room looking OUT THROUGH a closed window at a vehicle
outside, that IS PANE_IN_FRONT, even though the vehicle is real and outdoors. The
vehicle does not need to be inside a display case. Clear transparent glass is still
a barrier. Do not assume a window is open without visible evidence that it is open.
You may identify a different qualifying target elsewhere in the FULL image. All
output box coordinates MUST use the full image 1 coordinate system, never crop
coordinates. The orange rectangle is an annotation, not part of the physical scene.
"""
    + PROMPT
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=4)
    a = p.parse_args()
    import torch
    import transformers
    from PIL import Image, ImageDraw, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(4)
    cfg = json.loads(Path(a.config).read_text())
    root = Path(cfg["output"])
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    context = {
        "stage": "localized_evidence_check",
        "prompt_sha256": sha(CHECK_PROMPT.encode()),
        "script_sha256": sha(Path(__file__).read_bytes()),
        "parser_sha256": sha(
            Path(__file__).with_name("verify_indirect_observations.py").read_bytes()
        ),
        "manifest_sha256": sha(Path(a.manifest).read_bytes()),
        "model": str(Path(a.model).resolve()),
        "model_config_sha256": sha((Path(a.model) / "config.json").read_bytes()),
        "model_index_sha256": sha(
            (Path(a.model) / "model.safetensors.index.json").read_bytes()
        ),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "full_max_side": 1280,
        "crop_max_side": 960,
    }
    context_id = sha(json.dumps(context, sort_keys=True).encode())
    atomic_json(
        out / f"check_context_{a.worker}.json", {**context, "context_id": context_id}
    )
    shard = out / f"check_worker_{a.worker}.jsonl"
    progress = out / f"check_worker_{a.worker}.json"
    done = {r["frame_uid"]: r for r in rows(shard)} if shard.exists() else {}
    if any(r["context_id"] != context_id for r in done.values()):
        raise ValueError("Check context changed")
    selected = [r for n, r in enumerate(rows(a.manifest)) if n % a.workers == a.worker]
    work = [r for r in selected if r["frame_uid"] not in done]
    start = time.time()

    def state(status):
        atomic_json(
            progress,
            {
                "status": status,
                "total": len(selected),
                "completed": len(done),
                "worker": a.worker,
                "pid": os.getpid(),
                "updated": time.time(),
                "elapsed_s": time.time() - start,
                "label_counts": {
                    k: sum(r["label"] == k for r in done.values())
                    for k in ["CLEAR", "GLASS", "DEPICTION", "REFLECTION", "UNCERTAIN"]
                },
            },
        )

    state("loading_model")
    if not work:
        state("complete")
        return
    processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        a.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()

    def load(f):
        raw = (
            root / "frames" / f["frame_uid"][:2] / f["frame_uid"] / "rgb.jpg"
        ).read_bytes()
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        w, h = im.size
        box = f.get("box")
        box = box if isinstance(box, list) and len(box) == 4 else [0, 0, 1000, 1000]
        x0, y0, x1, y1 = [v * s / 1000 for v, s in zip(box, [w, h, w, h])]
        dx = max(100, (x1 - x0) * 0.5)
        dy = max(100, (y1 - y0) * 0.5)
        crop = im.crop(
            (
                max(0, int(x0 - dx)),
                max(0, int(y0 - dy)),
                min(w, int(x1 + dx)),
                min(h, int(y1 + dy)),
            )
        )
        crop.thumbnail((960, 960), Image.Resampling.LANCZOS)
        ImageDraw.Draw(im).rectangle((x0, y0, x1, y1), outline=(255, 170, 0), width=3)
        im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        return f, im, crop, sha(raw)

    def infer(batch):
        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": CHECK_PROMPT.format(label=b[0]["label"]),
                        },
                    ],
                }
            ]
            for b in batch
        ]
        texts = [
            processor.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for m in messages
        ]
        inputs = processor(
            text=texts,
            images=[im for b in batch for im in b[1:3]],
            padding=True,
            return_tensors="pt",
        ).to("cuda:0")
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        return processor.batch_decode(
            result[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        shard.open("a", buffering=1) as sink,
    ):
        for offset in range(0, len(work), a.batch_size):
            fs = work[offset : offset + a.batch_size]
            batch = []
            results = []
            for f, future in zip(fs, [pool.submit(load, f) for f in fs]):
                try:
                    batch.append(future.result())
                except Exception as e:
                    results.append(
                        {
                            **f,
                            "label": "UNCERTAIN",
                            "parse_valid": False,
                            "error": str(e),
                            "rgb_sha256": None,
                        }
                    )
            if batch:
                try:
                    replies = infer(batch)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    replies = []
                    for b in batch:
                        replies.extend(infer([b]))
                for (f, full, crop, digest), reply in zip(batch, replies):
                    results.append(
                        {
                            **f,
                            "previous_label": f["label"],
                            **parse_reply(reply, "verify"),
                            "reply": reply,
                            "rgb_sha256": digest,
                        }
                    )
            for r in results:
                r.update(context_id=context_id, processed_at=time.time())
                sink.write(json.dumps(r, ensure_ascii=False) + "\n")
                done[r["frame_uid"]] = r
            state("running")
            print(a.worker, len(done), "/", len(selected), flush=True)
    state("complete")


if __name__ == "__main__":
    main()
