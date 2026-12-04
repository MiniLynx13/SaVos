import argparse
import hashlib
import importlib.metadata
import json
import math
import shutil
import sys
from configparser import ConfigParser
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from mot17_evaluation import evaluate_window
from mot17_occlusion import ROOT, enclosing_square, pedestrian_boxes, workspace_output
from reachability_gate import box_iou, center, reachability_gate
from run_mot17 import cap_box, load_model, predict


WEIGHTS_SHA256 = "27d58c742cfc92d44a458260d9a3393dc551d89bf80519f8ba72f1c97475fd6b"
PILOT = [
    ("09", 1, 7, 7, 8, False),
    ("04", 89, 425, 425, 429, False),
    ("04", 89, 425, 425, 439, False),
    ("13", 4, 201, 201, 215, False),
    ("10", 22, 35, 39, 43, True),
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_episode(model, dataset, output, case, render_clips=False):
    sequence, track, start, first, last, negative = case
    name = f"MOT17-{sequence}-FRCNN"
    seq = dataset / name
    config = ConfigParser()
    with (seq / "seqinfo.ini").open() as stream:
        config.read_file(stream)
    meta = config["Sequence"]
    gt = pedestrian_boxes(seq / "gt" / "gt.txt", track)
    if negative and any(frame in gt for frame in range(first, last + 1)):
        raise ValueError(f"Target still annotated in negative window {case}")
    stop = last if negative else last + 5
    history = range(start - 5, start)
    data = {
        "sequence": name, "track_id": track, "fps": meta.getfloat("frameRate"),
        "first_frame": start - 5, "first_occluded": start, "first_after_occlusion": stop,
        "images": {str(f): f"{f:06d}{meta['imExt']}" for f in history},
        "boxes_xywh": {str(f): gt[f][0] for f in history},
    }
    memory = {}

    def store_memory(frame, state):
        memory[f"h_{frame}"], memory[f"c_{frame}"] = (x.detach().cpu().numpy() for x in state)

    images = seq / meta["imDir"]
    if images.name != "img1":
        raise ValueError(f"Unexpected image directory: {images}")
    predictions = list(predict(model, seq, data, "cpu", 0.5, store_memory))
    cut = min(last, start + 1)
    prefix = list(predict(model, seq, {**data, "first_after_occlusion": cut}, "cpu", 0.5))
    if prefix != predictions[:len(prefix)]:
        raise RuntimeError(f"Prefix check failed for {case}")
    anchor = data["boxes_xywh"][str(start - 1)]
    rows = []
    for frame, box in predictions:
        baseline = cap_box(box, anchor, 1.25)
        accepted, distance, radius = (False, None, None) if box is None else reachability_gate(
            box, anchor, frame - start + 1, data["fps"])
        row = {"frame": frame, "baseline": baseline, "gated": baseline if accepted else None,
               "distance_px": distance, "radius_px": radius}
        for mode in ("baseline", "gated"):
            candidate = row[mode]
            row[f"{mode}_associated_id"] = (
                track if not negative and frame > last and frame in gt and candidate is not None
                and box_iou(candidate, gt[frame][0]) >= 0.3 else None
            )
        rows.append(row)
    square = None if negative else enclosing_square(
        [gt[f][0] for f in range(first, last + 1)], meta.getint("imWidth"), meta.getint("imHeight"), 12)
    directory = output / f"{sequence}_{track}_{last - first + 1}"
    directory.mkdir(exist_ok=True)
    if render_clips and not negative:
        clip = directory / "img1"
        clip.mkdir(exist_ok=True)
        for frame in range(start - 5, stop + 1):
            source = images / f"{frame:06d}{meta['imExt']}"
            if first <= frame <= last:
                with Image.open(source) as source_image:
                    image = source_image.convert("RGB")
                    x1, y1, x2, y2 = square
                    ImageDraw.Draw(image).rectangle((x1, y1, x2 - 1, y2 - 1), fill=(24, 24, 24))
                    image.save(clip / f"{frame:06d}.png")
            else:
                shutil.copyfile(source, clip / source.name)
    memory_path = directory / "memory.npz"
    np.savez_compressed(memory_path, **memory)
    summary = {
        "sequence": name, "track_id": track, "history": [start - 5, start - 1],
        "evaluation": [first, last], "forecast_started": start, "negative": negative,
        "fps": data["fps"], "square_xyxy": square, "mask_threshold": 0.5, "max_box_scale": 1.25,
        "read_frames": list(history), "prefix_equal_through": cut,
    }
    for mode in ("baseline", "gated"):
        outcome = evaluate_window(row[mode] for row in rows if first <= row["frame"] <= last)
        exit_box = None if negative else next(row[mode] for row in rows if row["frame"] == last + 1)
        exit_gt = None if negative else gt[last + 1][0]
        iou = box_iou(exit_box, exit_gt) if exit_box is not None else None
        error = math.dist(center(exit_box), center(exit_gt)) if exit_box is not None else None
        links = [row[f"{mode}_associated_id"] for row in rows if row["frame"] > last]
        summary[mode] = {
            "active": outcome["active"], "gap": outcome["longest_gap"], "held": outcome["retained"],
            "exit_iou": iou, "exit_error": error,
            "exit_ok": exit_box is not None and (iou >= 0.3 or error <= 0.5 * exit_gt[2]),
            "links": links,
        }
    save_json(directory / "episode.json", {**data, "evaluation": [first, last], "square_xyxy": square,
                                           "negative": negative})
    save_json(directory / "audit.json", {
        **summary, "visible_boxes_xywh": data["boxes_xywh"], "memory_sha256": digest(memory_path),
        "inputs": "Visible MOT17 GT boxes, GrabCut/box fallback and causal Farneback; zero RGB and mask with last flow after history.",
        "frames": rows,
    })
    return summary


def main(default_output=ROOT / "mot17_runs" / "article_pilot", default_manifest=None):
    parser = argparse.ArgumentParser(description="Reproduce SaVos MOT17 article experiments")
    parser.add_argument("--mot17", type=Path, default=ROOT.parent / "mot17" / "train")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "FISHBOWL_release_model.ckpt")
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--manifest", type=Path, default=default_manifest)
    args = parser.parse_args()
    if digest(args.checkpoint) != WEIGHTS_SHA256:
        parser.error("Unexpected FishBowl checkpoint SHA-256")
    output = workspace_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cases = PILOT if args.manifest is None else json.loads(args.manifest.read_text(encoding="utf-8"))["cases"]
    torch.set_num_threads(2)
    model = load_model(args.checkpoint, "cpu")
    results = [build_episode(model, args.mot17, output, case, render_clips=args.manifest is None)
               for case in cases]
    save_json(output / "summary.json", results)
    save_json(output / "environment.json", {
        "python": sys.version.split()[0], "checkpoint_sha256": WEIGHTS_SHA256,
        **{name: importlib.metadata.version(name) for name in ("torch", "numpy", "opencv-python", "Pillow")},
    })
    print(output / "summary.json")


if __name__ == "__main__":
    main()
