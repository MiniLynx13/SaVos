def evaluate_window(boxes):
    active = gap = longest_gap = 0
    for box in boxes:
        if box is None:
            gap += 1
            longest_gap = max(longest_gap, gap)
        else:
            active += 1
            gap = 0
    return {"active": active, "longest_gap": longest_gap,
            "retained": active > 0 and longest_gap <= 2}
