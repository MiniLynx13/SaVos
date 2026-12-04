import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from models.savos import SavosModel
from mot17_evaluation import evaluate_window
from mot17_occlusion import workspace_output
from reachability_gate import box_iou, center, reachability_gate


PATCH_WIDTH = 128
PATCH_HEIGHT = 64


def load_model(checkpoint, device):
    with checkpoint.open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    state = {key.removeprefix("module."): value for key, value in state.items()}
    rnn_dim = state["st_encoder.lstm.weight_hh_l0"].shape[1]
    settings = SimpleNamespace(dataset="FishBowl", patch_w=PATCH_WIDTH, patch_h=PATCH_HEIGHT,
                               training_method="bidirectional_consist_next_vm_label_1.5bbox_finalconsist")
    model = SavosModel(rnn_dim, rnn_dim, 6, mode="test", args=settings)
    model.load_state_dict(state)
    return model.to(device).eval()


def read_image(episode, data, frame):
    with Image.open(episode / "img1" / data["images"][str(frame)]) as image:
        return image.convert("RGB")


def patch_box(box, crop):
    x, y, width, height = box
    left, top, right, bottom = crop
    sx, sy = PATCH_WIDTH / (right - left), PATCH_HEIGHT / (bottom - top)
    return (max(0, math.floor((x - left) * sx)), max(0, math.floor((y - top) * sy)),
            min(PATCH_WIDTH, math.ceil((x + width - left) * sx)),
            min(PATCH_HEIGHT, math.ceil((y + height - top) * sy)))


def visible_mask(rgb, box, crop):
    x1, y1, x2, y2 = patch_box(box, crop)
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    if x2 <= x1 or y2 <= y1:
        return mask
    mask[y1:y2, x1:x2] = 1
    if mask.all():
        return mask
    labels = np.zeros_like(mask)
    bg = np.zeros((1, 65), dtype=np.float64)
    fg = np.zeros_like(bg)
    cv2.setRNGSeed(0)
    cv2.grabCut(rgb, labels, (x1, y1, x2 - x1, y2 - y1), bg, fg, 2, cv2.GC_INIT_WITH_RECT)
    segmented = labels % 2
    return segmented if segmented.any() else mask


def forecast_step(model, rgb, visible, flow, base_flow, memory, device):
    patch = np.concatenate((rgb, visible[..., None], flow), axis=-1)
    inputs = torch.as_tensor(patch, dtype=torch.float32, device=device)[None, None]
    encoded = model.st_encoder.encoder(inputs[0].permute(0, 3, 1, 2))
    embedding, memory = model.st_encoder.lstm(encoded[None], memory)
    probability = model.mask_decoder(embedding, inputs[..., 3])[0, 0, 0].cpu().numpy()
    residual = model.flow_decoder(embedding, inputs[..., 4:6])[0, 0].cpu().numpy()
    displacement = residual + base_flow[:, None, None]
    grid_x, grid_y = np.meshgrid(np.arange(PATCH_WIDTH, dtype=np.float32),
                                 np.arange(PATCH_HEIGHT, dtype=np.float32))
    prediction = cv2.remap(probability, grid_x - displacement[0], grid_y - displacement[1],
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return prediction, memory


def mask_box(mask, crop, threshold=0.5):
    ys, xs = np.nonzero(mask > threshold)
    if not len(xs):
        return None
    left, top, right, bottom = crop
    sx, sy = (right - left) / PATCH_WIDTH, (bottom - top) / PATCH_HEIGHT
    return [left + xs.min().item() * sx, top + ys.min().item() * sy,
            (xs.max().item() - xs.min().item() + 1) * sx,
            (ys.max().item() - ys.min().item() + 1) * sy]


def cap_box(box, anchor, scale):
    if box is None or scale is None:
        return box
    cx, cy = center(box)
    width = min(box[2], scale * anchor[2])
    height = min(box[3], scale * anchor[3])
    return [cx - width / 2, cy - height / 2, width, height]


@torch.inference_mode()
def predict(model, episode, data, device, mask_threshold, on_memory=None):
    start = data["first_occluded"]
    exit_frame = data["first_after_occlusion"]
    anchor = data["boxes_xywh"][str(start - 1)]
    cx, cy = center(anchor)
    half_width, half_height = anchor[2] * 1.5, anchor[3]
    crop = (math.floor(cx - half_width), math.floor(cy - half_height),
            math.ceil(cx + half_width), math.ceil(cy + half_height))
    memory = None
    last_gray = None
    flow = np.zeros((PATCH_HEIGHT, PATCH_WIDTH, 2), dtype=np.float32)
    for frame in range(data["first_frame"], start):
        image = read_image(episode, data, frame)
        patch = image.crop(crop).resize((PATCH_WIDTH, PATCH_HEIGHT), Image.Resampling.BILINEAR)
        rgb = np.asarray(patch)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if last_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(last_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        visible = visible_mask(rgb, data["boxes_xywh"][str(frame)], crop)
        base_flow = np.median(flow[visible > 0], axis=0) if visible.any() else np.zeros(2, np.float32)
        prediction, memory = forecast_step(model, rgb / 255.0, visible, flow, base_flow, memory, device)
        if on_memory is not None:
            on_memory(frame, memory)
        last_gray = gray
    for frame in range(start, exit_frame + 1):
        yield frame, mask_box(prediction, crop, mask_threshold)
        if frame < exit_frame:
            prediction, memory = forecast_step(
                model, np.zeros_like(rgb), np.zeros_like(visible), flow, base_flow, memory, device)
            if on_memory is not None:
                on_memory(frame, memory)


def run(args):
    output = workspace_output(args.output)
    data = json.loads((args.episode / "episode.json").read_text(encoding="utf-8"))
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    start, exit_frame = data["first_occluded"], data["first_after_occlusion"]
    anchor = data["boxes_xywh"][str(start - 1)]
    predictions = list(predict(model, args.episode, data, device, args.mask_threshold))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    results = []
    for frame, mask_bounds in predictions:
        raw = cap_box(mask_bounds, anchor, args.max_box_scale)
        accepted, distance, radius = (False, None, None) if raw is None else reachability_gate(
            mask_bounds, anchor, frame - start + 1, data["fps"], args.person_height)
        box = raw if accepted or not args.gate else None
        image = read_image(args.episode, data, frame)
        if box is not None:
            x, y, width, height = box
            ImageDraw.Draw(image).rectangle((x, y, x + width, y + height), outline="lime", width=3)
        image.save(output / f"{frame:06d}.png")
        score = max(0.0, 1 - distance / radius) if raw is not None else None
        results.append({
            "frame": frame, "mask_box_xywh": mask_bounds, "candidate_xywh": raw, "output_xywh": box,
            "distance_px": distance, "radius_px": radius, "reachability_score": score,
            "gate_rejected": args.gate and raw is not None and not accepted,
        })
    exit_box = results[-1]["output_xywh"]
    exit_gt = data["boxes_xywh"][str(exit_frame)]
    iou = box_iou(exit_box, exit_gt) if exit_box else None
    center_error = math.dist(center(exit_box), center(exit_gt)) if exit_box else None
    summary = {
        "gate": args.gate, "person_height_m": args.person_height, "sequence": data["sequence"],
        "mask_threshold": args.mask_threshold, "max_box_scale": args.max_box_scale,
        "track_id": data["track_id"], "occlusion_length": exit_frame - start,
        **evaluate_window(row["output_xywh"] for row in results if row["frame"] < exit_frame),
        "exit_iou": iou, "exit_center_error_px": center_error,
        "exit_position_ok": exit_box is not None and (iou >= 0.3 or center_error <= 0.5 * exit_gt[2]),
        "frames": results,
    }
    (output / "predictions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{output}: retained={summary['retained']}, longest_gap={summary['longest_gap']}, exit_iou={iou}")


def main():
    parser = argparse.ArgumentParser(description="Run causal SaVos forecasts on an artificial MOT17 episode")
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--person-height", type=float, default=1.7)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--max-box-scale", type=float, help="Cap width and height relative to the last visible box")
    args = parser.parse_args()
    if not math.isfinite(args.person_height) or args.person_height <= 0:
        parser.error("Person height must be finite and positive")
    if not 0 < args.mask_threshold < 1:
        parser.error("Mask threshold must be in (0, 1)")
    if args.max_box_scale is not None and (not math.isfinite(args.max_box_scale) or args.max_box_scale <= 0):
        parser.error("Maximum box scale must be finite and positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
