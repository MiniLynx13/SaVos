import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, median
from mot17_evaluation import evaluate_window

from reachability_gate import box_iou, center


REPORT_DIR = Path(__file__).resolve().parent / "mot17_runs"


def load_json(path, filename):
    if path.is_dir():
        path /= filename
    return json.loads(path.read_text(encoding="utf-8"))


def validate_pair(episode, baseline, gated):
    if baseline["gate"] or not gated["gate"]:
        raise ValueError("Pass the run without the gate first and the gated run second")
    start, exit_frame = episode["first_occluded"], episode["first_after_occlusion"]
    expected_frames = list(range(start, exit_frame + 1))
    for run in (baseline, gated):
        if (run["sequence"], run["track_id"], run["occlusion_length"]) != (
            episode["sequence"], episode["track_id"], exit_frame - start
        ) or [row["frame"] for row in run["frames"]] != expected_frames:
            raise ValueError("The episode and both runs must have the same sequence, track and frames")
    for key, default in (("person_height_m", 1.7), ("mask_threshold", 0.5), ("max_box_scale", None)):
        if baseline.get(key, default) != gated.get(key, default):
            raise ValueError(f"Both runs must use the same {key}")
    for base, gate in zip(baseline["frames"], gated["frames"]):
        candidate = base["candidate_xywh"]
        if gate["candidate_xywh"] != candidate or base["output_xywh"] != candidate:
            raise ValueError(f"Different source candidates at frame {base['frame']}")
        expected = None if gate["gate_rejected"] else candidate
        if gate["output_xywh"] != expected or (gate["gate_rejected"] and candidate is None):
            raise ValueError(f"Invalid gate output at frame {base['frame']}")


def summarize(run, boxes):
    occluded = run["frames"][:-1]
    samples = [(row["output_xywh"], boxes[str(row["frame"])]) for row in occluded]
    detected = [(box, gt) for box, gt in samples if box is not None]
    widths = [box[2] / gt[2] for box, gt in detected]
    heights = [box[3] / gt[3] for box, gt in detected]
    areas = [width * height for width, height in zip(widths, heights)]
    return {
        **evaluate_window(box for box, _ in samples),
        "coverage": len(detected) / len(samples),
        "iou": mean(box_iou(box, gt) if box is not None else 0 for box, gt in samples),
        "width_ratio": median(widths) if widths else None,
        "height_ratio": median(heights) if heights else None,
        "area_ratio": median(areas) if areas else None,
        "area_error": mean(abs(ratio - 1) for ratio in areas) if areas else None,
        "exit_position_ok": run["exit_position_ok"],
        "exit_iou": run["exit_iou"],
        "exit_center_error": run["exit_center_error_px"],
    }


def verdict(a, b, higher_is_better):
    if a is None or b is None:
        return "н/д"
    if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9):
        return "одинаково"
    return "baseline" if (a > b) == higher_is_better else "с гейтом"


def report(episode, baseline, gated):
    validate_pair(episode, baseline, gated)
    boxes = episode["boxes_xywh"]
    first, last = episode["first_occluded"], episode["first_after_occlusion"] - 1
    rejected = [str(row["frame"]) for row in gated["frames"] if row["gate_rejected"]]
    lines = [
        f"{episode['sequence']}, ID {episode['track_id']}, окклюзия {first}–{last}",
        f"Кадры, отсечённые гейтом (включая кадр выхода): {', '.join(rejected) or 'нет'}",
    ]
    a, b = summarize(baseline, boxes), summarize(gated, boxes)
    columns = [
        ("retained", "Удержание эпизода", True),
        ("coverage", "Доля кадров с боксом", True),
        ("longest_gap", "Максимальный пропуск, кадры", False),
        ("iou", "Средний IoU, пропуск = 0", True),
        ("width_ratio", "Медиана ширины / GT", None),
        ("height_ratio", "Медиана высоты / GT", None),
        ("area_ratio", "Медиана площади / GT", None),
        ("area_error", "Средняя относит. ошибка площади", False),
        ("exit_position_ok", "Критерий положения при выходе", True),
        ("exit_iou", "IoU при выходе", True),
        ("exit_center_error", "Ошибка центра при выходе, px", False),
    ]
    lines.append(f"{'Показатель':<37} {'baseline':>10} {'с гейтом':>10}  Лучше")
    for key, label, direction in columns:
        values = (a[key], b[key])
        cells = ["н/д" if value is None else ("да" if value else "нет") if isinstance(value, bool)
                 else f"{value:.3f}" if isinstance(value, float) else str(value) for value in values]
        winner = "—" if direction is None else verdict(*values, direction)
        lines.append(f"{label:<37} {cells[0]:>10} {cells[1]:>10}  {winner}")
    lines.append("Отношения размеров и ошибка площади рассчитаны по кадрам с боксом каждого режима.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Сравнить два прогона SaVos одного эпизода по разметке MOT17")
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gated", type=Path, required=True)
    args = parser.parse_args()
    try:
        episode = load_json(args.episode, "episode.json")
        comparison = report(episode, load_json(args.baseline, "predictions.json"),
                            load_json(args.gated, "predictions.json"))
        match = re.fullmatch(r"MOT17-(\d{2})-[A-Za-z0-9]+", episode["sequence"])
        if match is None:
            raise ValueError(f"Unexpected MOT17 sequence name: {episode['sequence']}")
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        destination = REPORT_DIR / f"mot{match[1]}_id{int(episode['track_id'])}_cmpare.txt"
        destination.write_text(comparison, encoding="utf-8")
        print(comparison, end="")
        print(f"Отчёт сохранён: {destination}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
