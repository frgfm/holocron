# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Grayscale image geometry shared by the generators and OCR runtime."""

import io
import math

import holocron_print as native
import numpy as np
from PIL import Image


def rotation(size, angle):
    x, y = size[0] / 2, size[1] / 2
    a = math.cos(math.radians(angle))
    b = math.sin(math.radians(angle))
    return np.array([[a, b, (1 - a) * x - b * y], [-b, a, b * x + (1 - a) * y]])


def inverse(m):
    if len(m) == 3:
        return np.linalg.inv(m)
    (a, b, x), (c, d, y) = m.astype(float)
    scale = 1 / (a * d - b * c)
    a, b, c, d = d * scale, -b * scale, -c * scale, a * scale
    return np.array([[a, b, -a * x - b * y], [c, d, -c * x - d * y]])


def perspective(src, dest):
    # Four corner pairs determine the homography up to a common scale.
    points = np.column_stack((src, np.ones(4)))
    zeros = np.zeros_like(points)
    left = np.vstack((np.hstack((points, zeros)), np.hstack((zeros, points))))
    right = -(dest.T[:, :, None] * src).reshape(8, 2)
    params = np.linalg.solve(np.hstack((left, right)), dest.T.ravel())
    return np.append(params, 1).reshape(3, 3)


def project(points, matrix):
    points = np.asarray(points)
    if len(matrix) == 2:
        # Match the single-precision affine coordinates used to train the detector.
        a, b, offset = matrix.astype(np.float32).T
        x, y = points[..., 0, None], points[..., 1, None]
        return (x.astype(float) * a + y * b).astype(np.float32) + offset
    xy = points @ matrix[:2, :2].T + matrix[:2, 2]
    xy /= (points @ matrix[2, :2] + matrix[2, 2])[..., None]
    return xy.astype(points.dtype, copy=False)


def resize(image, size, *, area=True, threads=4):
    if image.shape[::-1] == size:
        return image
    data = native.resize(image.tobytes(), image.shape[::-1], size, area, threads)
    return np.frombuffer(data, np.uint8).reshape(size[::-1])


def warp(image, matrix, size, *, border=0, cubic=False, threads=4):
    data = native.warp(image.tobytes(), image.shape[::-1], size, matrix.ravel().tolist(), border, cubic, threads)
    return np.frombuffer(data, np.uint8).reshape(size[::-1])


def jpeg(image, quality):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=quality)
    with Image.open(buf) as source:
        return source.copy()
