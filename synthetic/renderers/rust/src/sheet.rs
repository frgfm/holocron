// Copyright (C) 2026, François-Guillaume Fernandez. Apache-2.0, see LICENSE.
// Find the outer edge of a photographed sheet on a small grayscale preview.
use crate::pixels::{check, Size};
use crate::regions::flood;
use pyo3::{exceptions::PyValueError, prelude::*};

type Point = (i32, i32);
fn cross(a: Point, b: Point, p: Point) -> i32 {
    (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0)
}
fn distance(a: Point, b: Point) -> i32 {
    (a.0 - b.0).pow(2) + (a.1 - b.1).pow(2)
}

// Follow the outside boundary. A large open L or a table with a broken
// border can span the whole page without actually enclosing the sheet.
fn quadrilateral(
    mask: &[u8],
    w: usize,
    start: usize,
    budget: usize,
    min_area: f64,
) -> Option<Vec<Point>> {
    let stride = w as isize;
    let offsets = [
        -1,
        stride - 1,
        stride,
        stride + 1,
        1,
        1 - stride,
        -stride,
        -1 - stride,
    ];
    let (mut current, mut direction) = (start, 0);
    let mut edge = Vec::new();
    let mut area = 0.;
    let mut perimeter = 0.;
    loop {
        if edge.len() > budget {
            return None;
        }
        let d = (direction..direction + 8)
            .find(|j| mask[current.wrapping_add_signed(offsets[j % 8])] == 2)?
            % 8;
        let next = current.wrapping_add_signed(offsets[d]);
        let point = |i: usize| ((i % w) as i32, (i / w) as i32);
        edge.push(point(current));
        area -= cross((0, 0), point(current), point(next)) as f64 * 0.5;
        perimeter += if d % 2 == 0 {
            1.
        } else {
            std::f64::consts::SQRT_2
        };
        if next == start {
            break;
        }
        direction = (d + 6) & 6;
        current = next;
    }
    if area < min_area {
        return None;
    }
    // Fit four sides using the two ends of the longest diagonal.
    let mut a = 0;
    let mut b = 0;
    for _ in 0..3 {
        a = b;
        for i in (a..edge.len()).chain(0..a) {
            if distance(edge[a], edge[i]) > distance(edge[a], edge[b]) {
                b = i;
            }
        }
    }
    let mut points = Vec::new();
    for (i, j) in [(a, b), (b, a)] {
        let (p, q) = (edge[i], edge[j]);
        let mut mid = i;
        for k in i..if j > i { j } else { edge.len() + j } {
            let k = k % edge.len();
            if cross(p, q, edge[k]) > cross(p, q, edge[mid]) {
                mid = k;
            }
        }
        points.extend([p, edge[mid]]);
        for (u, v) in [(i, mid), (mid, j)] {
            let eps = perimeter * 0.015 * (distance(edge[u], edge[v]) as f64).sqrt();
            if eps == 0.
                || (u..if v > u { v } else { edge.len() + v })
                    .any(|k| cross(edge[u], edge[v], edge[k % edge.len()]).abs() as f64 > eps)
            {
                return None;
            }
        }
    }
    Some(points)
}

#[pyfunction]
pub fn sheet(py: Python<'_>, src: &[u8], size: Size) -> PyResult<Option<Vec<Point>>> {
    check(size, src.len())?;
    let (w, h) = size;
    if w.max(h) > 2048 {
        return Err(PyValueError::new_err("sheet preview too large"));
    }
    if w.min(h) < 8 {
        return Ok(None);
    }
    Ok(py.detach(|| {
        let mut blurred = vec![0_i16; w * h];
        let mut grad = vec![(0_i16, 0_i16); w * h];
        let mut mag = vec![0_i16; w * h];
        // Three-tap Gaussian (sigma 0.65) followed by a Sobel gradient.
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let blur =
                    |j: usize| 49 * (src[j - 1] as i32 + src[j + 1] as i32) + 158 * src[j] as i32;
                blurred[i] =
                    ((49 * (blur(i - w) + blur(i + w)) + 158 * blur(i) + 32768) >> 16) as i16;
            }
        }
        let b = blurred;
        for i in 2 * w + 2..w * (h - 2) - 2 {
            let d1 = b[i + w + 1] - b[i - w - 1];
            let d2 = b[i + w - 1] - b[i - w + 1];
            let dx = d1 - d2 + 2 * (b[i + 1] - b[i - 1]);
            let dy = d1 + d2 + 2 * (b[i + w] - b[i - w]);
            grad[i] = (dx, dy);
            mag[i] = dx.abs() + dy.abs();
        }
        // Thin ridges in the gradient direction. Keep weak edges only
        // when they are connected to a strong response.
        let mut mask = vec![0u8; w * h];
        let mut seeds = Vec::new();
        for y in 2..h - 2 {
            for i in y * w + 2..(y + 1) * w - 2 {
                let m = mag[i];
                if m <= 25 {
                    continue;
                }
                let (dx, dy) = grad[i];
                // Split directions at 22.5 and 67.5 degrees in fixed point.
                let (u, v) = (dx.abs() as i32, dy.abs() as i32 * 32768);
                let d = if v < 13573 * u {
                    1
                } else if v > 79109 * u {
                    w
                } else if (dx ^ dy) < 0 {
                    w - 1
                } else {
                    w + 1
                };
                if m > mag[i - d] && (m > mag[i + d] || ((d == 1 || d == w) && m == mag[i + d])) {
                    mask[i] = 1;
                    if m > 90 {
                        seeds.push(i);
                    }
                }
            }
        }
        let min = 0.64 * (w * h) as f64;
        let mut stack = Vec::new();
        for i in seeds {
            if mask[i] != 1 {
                continue;
            }
            let mut start = i;
            let mut count = 0;
            let (mut x0, mut x1, mut y0, mut y1) = (w, 0, h, 0);
            flood(size, i, &mut stack, |p| {
                if mask[p] != 1 {
                    return false;
                }
                mask[p] = 2;
                let (x, y) = (p % w, p / w);
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
                start = start.min(p);
                count += 1;
                true
            });
            if ((x1 - x0) * (y1 - y0)) as f64 >= min {
                if let Some(q) = quadrilateral(&mask, w, start, 2 * count, min) {
                    return Some(q);
                }
            }
        }
        None
    }))
}
