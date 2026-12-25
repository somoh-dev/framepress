"""A procedurally generated test clip, so no footage has to be shipped."""

import cv2
import numpy as np


def frames(count=60, width=320, height=240, seed=7):
    """Yield a slow pan over a textured landscape with moving objects and noise."""
    rng = np.random.default_rng(seed)
    margin = 2 * count + 16
    scene = _landscape(rng, height, width + margin)
    for t in range(count):
        frame = scene[:, 2 * t : 2 * t + width].copy()
        ball = int(40 + 4 * t) % width, int(height * 0.72 - abs(np.sin(t / 7)) * height * 0.4)
        cv2.circle(frame, ball, height // 12, (40, 70, 225), -1, cv2.LINE_AA)
        cv2.circle(frame, (ball[0] - 6, ball[1] - 6), height // 40, (190, 200, 255), -1, cv2.LINE_AA)
        box = cv2.boxPoints(((width * 0.72, height * 0.3), (46, 46), 3.0 * t))
        cv2.fillPoly(frame, [np.intp(box)], (60, 190, 240), cv2.LINE_AA)
        noise = rng.normal(0, 1.5, frame.shape)
        yield np.clip(frame + noise, 0, 255).astype(np.uint8)


def _landscape(rng, height, width):
    texture = np.zeros((height, width), dtype=np.float32)
    for scale in (4, 8, 16, 32, 64):
        grid = rng.random((height // scale + 2, width // scale + 2)).astype(np.float32)
        texture += cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC) * scale
    texture = (texture - texture.min()) / np.ptp(texture)

    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.arange(width, dtype=np.float32)
    ridge = 0.5 + 0.08 * np.sin(x / 45) + 0.04 * np.sin(x / 17 + 1)
    ground = (y > ridge)[..., None]
    sky = np.stack([225 - 40 * y + 25 * texture, 170 + 40 * texture, 120 + 70 * texture], axis=2)
    land = np.stack([30 + 60 * texture, 60 + 130 * texture, 45 + 90 * texture], axis=2)
    return np.where(ground, land, sky).astype(np.float32).clip(0, 255).astype(np.uint8)
