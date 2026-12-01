import argparse
import csv
import json
import math
import shutil
from configparser import ConfigParser
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent


def workspace_output(path):
    path = path.resolve()
    if ROOT not in path.parents:
        raise ValueError(f"Output must be inside {ROOT}")
    return path


def pedestrian_boxes(path, track_id):
    with path.open(newline="") as stream:
        return {
            int(frame): ([float(x) - 1, float(y) - 1, float(w), float(h)], float(visibility))
            for frame, track, x, y, w, h, marked, category, visibility in csv.reader(stream)
            if int(track) == track_id and float(marked) == 1 and int(category) == 1
        }


def enclosing_square(boxes, width, height, margin):
    left = max(0, math.floor(min(x for x, y, w, h in boxes) - margin))
    top = max(0, math.floor(min(y for x, y, w, h in boxes) - margin))
    right = min(width, math.ceil(max(x + w for x, y, w, h in boxes) + margin))
    bottom = min(height, math.ceil(max(y + h for x, y, w, h in boxes) + margin))
    side = max(right - left, bottom - top)
    if min(right - left, bottom - top) <= 0 or side > min(width, height):
        raise ValueError("Selected boxes cannot be covered by an in-frame square")
    x = min(max(0, (left + right - side) // 2), width - side)
    y = min(max(0, (top + bottom - side) // 2), height - side)
    return x, y, x + side, y + side


def create_clip(args):
    config = ConfigParser()
    with (args.sequence / "seqinfo.ini").open() as stream:
        config.read_file(stream)
    seq = config["Sequence"]
    first = args.start - args.history
    exit_frame = args.start + args.length
    if first < 1 or exit_frame > seq.getint("seqLength"):
        raise ValueError("The clip must contain the history and the first frame after occlusion")
    boxes = pedestrian_boxes(args.sequence / "gt" / "gt.txt", args.track_id)
    frames = range(first, exit_frame + 1)
    if any(frame not in boxes or boxes[frame][1] < args.min_visibility for frame in frames):
        raise ValueError("The selected pedestrian must have sufficient visibility throughout the source clip")
    width, height = seq.getint("imWidth"), seq.getint("imHeight")
    hidden = range(args.start, exit_frame)
    square = enclosing_square([boxes[frame][0] for frame in hidden], width, height, args.margin)
    sources = {
        frame: args.sequence / seq["imDir"] / f"{frame:06d}{seq['imExt']}"
        for frame in frames
    }
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output = workspace_output(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    images = output / "img1"
    images.mkdir()
    filenames = {}
    for frame, path in sources.items():
        filename = f"{frame:06d}.png" if frame in hidden else path.name
        filenames[frame] = filename
        destination = images / filename
        if frame in hidden:
            with Image.open(path) as source:
                if source.size != (width, height):
                    raise ValueError(f"Unexpected image size in {path}")
                image = source.convert("RGB")
                x1, y1, x2, y2 = square
                ImageDraw.Draw(image).rectangle((x1, y1, x2 - 1, y2 - 1), fill=(24, 24, 24))
                image.save(destination)
        else:
            shutil.copyfile(path, destination)
    manifest = {
        "sequence": seq["name"],
        "track_id": args.track_id,
        "fps": seq.getfloat("frameRate"),
        "first_frame": first,
        "first_occluded": args.start,
        "first_after_occlusion": exit_frame,
        "square_xyxy": square,
        "images": filenames,
        "boxes_xywh": {frame: boxes[frame][0] for frame in frames},
    }
    (output / "episode.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{output}: track {args.track_id}, occluded frames {args.start}-{exit_frame - 1}, square {square}")


def main():
    parser = argparse.ArgumentParser(description="Create a MOT17 clip with full pedestrian occlusion")
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--track-id", type=int, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--length", type=int, default=10, choices=range(1, 16), metavar="1-15")
    parser.add_argument("--history", type=int, default=5)
    parser.add_argument("--margin", type=int, default=12)
    parser.add_argument("--min-visibility", type=float, default=0.9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.history < 2 or args.margin < 0 or not 0 < args.min_visibility <= 1:
        parser.error("Use history >= 2, margin >= 0 and minimum visibility in (0, 1]")
    try:
        create_clip(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
