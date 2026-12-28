"""Draw synthetic floor plans with YOLO labels (door, window, stairs, toilet, table)."""
import random
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["door", "window", "stairs", "toilet", "table"]
SIZE = 640
BLACK, WHITE = (0, 0, 0), (255, 255, 255)


def door(img, x, y, rng):
    r = rng.randint(40, 60)
    cv2.rectangle(img, (x, y - 5), (x + r, y + 5), WHITE, -1)
    cv2.line(img, (x, y), (x, y + r), BLACK, 2)
    cv2.ellipse(img, (x, y), (r, r), 0, 0, 90, BLACK, 1)
    return x, y - 5, x + r, y + r


def window(img, x, y, rng):
    w = rng.randint(50, 100)
    cv2.rectangle(img, (x, y - 6), (x + w, y + 6), WHITE, -1)
    cv2.rectangle(img, (x, y - 6), (x + w, y + 6), BLACK, 1)
    cv2.line(img, (x, y), (x + w, y), BLACK, 1)
    return x, y - 6, x + w, y + 6


def stairs(img, x, y, rng):
    w, steps = rng.randint(50, 80), rng.randint(5, 8)
    for i in range(steps):
        cv2.rectangle(img, (x, y + i * 12), (x + w, y + (i + 1) * 12), BLACK, 1)
    return x, y, x + w, y + steps * 12


def toilet(img, x, y, rng):
    w = rng.randint(30, 40)
    cv2.rectangle(img, (x, y), (x + w, y + 14), BLACK, 2)
    cv2.ellipse(img, (x + w // 2, y + 34), (w // 2 - 3, 20), 0, 0, 360, BLACK, 2)
    return x, y, x + w, y + 55


def table(img, x, y, rng):
    w, h = rng.randint(60, 90), rng.randint(36, 50)
    cv2.rectangle(img, (x + 14, y + 14), (x + 14 + w, y + 14 + h), BLACK, 2)
    for cx in (x + 14 + w // 4, x + 14 + 3 * w // 4):
        for cy in (y + 6, y + h + 22):
            cv2.circle(img, (cx, cy), 6, BLACK, 1)
    return x + 8, y, x + 20 + w, y + h + 28


def make_plan(rng):
    """Return an image and a list of (class_id, x1, y1, x2, y2)."""
    img = np.full((SIZE, SIZE, 3), 255, np.uint8)
    mx, my = rng.randint(270, 370), rng.randint(270, 370)
    cv2.rectangle(img, (30, 30), (610, 610), BLACK, 8)
    cv2.line(img, (mx, 30), (mx, 610), BLACK, 6)
    cv2.line(img, (30, my), (610, my), BLACK, 6)
    boxes = []

    # Doors on the middle wall, windows on outer walls
    for x in (rng.randint(60, mx - 80), rng.randint(mx + 20, 520)):
        boxes.append((0, *door(img, x, my, rng)))
    for x, y in ((rng.randint(60, 200), 30), (rng.randint(390, 480), 30), (rng.randint(60, 480), 610)):
        boxes.append((1, *window(img, x, y, rng)))

    # One furniture item in each room
    rooms = [(45, 45), (mx + 20, 45), (45, my + 80), (mx + 20, my + 80)]
    rng.shuffle(rooms)
    for (x, y), (cls, draw) in zip(rooms, ((2, stairs), (3, toilet), (4, table))):
        boxes.append((cls, *draw(img, x + rng.randint(5, 60), y + rng.randint(15, 80), rng)))
    return img, boxes


def write_split(split, count, seed):
    rng = random.Random(seed)
    for folder in ("images", "labels"):
        Path("dataset", folder, split).mkdir(parents=True, exist_ok=True)
    for i in range(count):
        img, boxes = make_plan(rng)
        cv2.imwrite(f"dataset/images/{split}/{i:04d}.png", img)
        lines = [f"{c} {(x1 + x2) / 2 / SIZE:.6f} {(y1 + y2) / 2 / SIZE:.6f} "
                 f"{(x2 - x1) / SIZE:.6f} {(y2 - y1) / SIZE:.6f}" for c, x1, y1, x2, y2 in boxes]
        Path(f"dataset/labels/{split}/{i:04d}.txt").write_text("\n".join(lines))


if __name__ == "__main__":
    write_split("train", 400, seed=1)
    write_split("val", 80, seed=2)
    write_split("test", 80, seed=3)
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    Path("data.yaml").write_text(f"path: {Path('dataset').resolve()}\ntrain: images/train\n"
                                 f"val: images/val\ntest: images/test\nnames:\n{names}")
    Path("samples").mkdir(exist_ok=True)
    cv2.imwrite("samples/plan.png", make_plan(random.Random(99))[0])
    print("Dataset created. Sample drawing: samples/plan.png")
