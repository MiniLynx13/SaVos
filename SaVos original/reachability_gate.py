from math import hypot


def center(box):
    x, y, width, height = box
    return x + width / 2, y + height / 2


def box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return overlap / (aw * ah + bw * bh - overlap)


def reachability_gate(candidate, anchor, elapsed_frames, fps, person_height=1.7):
    anchor_x, anchor_y = center(anchor)
    x, y = center(candidate)
    radius = 1.4 * (anchor[3] / person_height) * (elapsed_frames / fps)
    distance = hypot(x - anchor_x, y - anchor_y)
    return distance <= radius, distance, radius
