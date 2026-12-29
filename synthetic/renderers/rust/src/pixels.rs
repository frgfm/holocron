// Copyright (C) 2026, François-Guillaume Fernandez. Apache-2.0, see LICENSE.
// Sampling conventions shared by page augmentation, alignment and the line reader.
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::sync::LazyLock;

// Fill the final Python bytes directly instead of copying a full Rust image.
pub fn plane(
    py: Python<'_>,
    len: usize,
    fill: impl FnOnce(&mut [u8]) + Send,
) -> PyResult<Py<PyBytes>> {
    PyBytes::new_with(py, len, |dst| {
        py.detach(|| fill(dst));
        Ok(())
    })
    .map(Bound::unbind)
}

pub type Size = (usize, usize);

pub fn check((w, h): Size, len: usize) -> PyResult<()> {
    if w == 0 || h == 0 || w.checked_mul(h) != Some(len) || len > i32::MAX as usize {
        return Err(PyValueError::new_err("invalid grayscale plane"));
    }
    Ok(())
}

// Split only large images. Work on disjoint complete rows, with no global thread pool.
pub fn rows<T: Send>(
    out: &mut [T],
    w: usize,
    threads: usize,
    run: impl Fn(usize, &mut [T]) + Sync,
) {
    let n = threads.clamp(1, 8).min((out.len() / 131072).max(1));
    if n == 1 {
        return run(0, out);
    }
    let band = (out.len() / w).div_ceil(n) * w;
    std::thread::scope(|s| {
        let run = &run;
        let (first, rest) = out.split_at_mut(band);
        for (i, chunk) in rest.chunks_mut(band).enumerate() {
            s.spawn(move || run((i + 1) * band / w, chunk));
        }
        run(0, first);
    });
}

// Keys cubic convolution, quantized to 32 subpixel phases per axis.
pub(crate) fn cubic(x: f32) -> [f32; 4] {
    let a = -0.75f32;
    let f = |t: f32| ((a + 2.).mul_add(t, -a - 3.) * t).mul_add(t, 1.);
    let y = x + 1.;
    let l = a.mul_add(y, -5. * a).mul_add(y, 8. * a).mul_add(y, -4. * a);
    [l, f(x), f(1. - x), 1. - l - f(x) - f(1. - x)]
}
static WEIGHTS: LazyLock<Vec<[i32; 16]>> = LazyLock::new(|| {
    (0..1024)
        .map(|phase| {
            let x = cubic((phase % 32) as f32 / 32.);
            let y = cubic((phase / 32) as f32 / 32.);
            let mut a =
                std::array::from_fn(|i| (x[i % 4] * y[i / 4] * 32768.).round_ties_even() as i32);
            let correction = 32768 - a.iter().sum::<i32>();
            // Balance quantization error in the lower-right taps (preserve constant color).
            let k = if correction >= 0 {
                10
            } else if a[11] <= a[14] {
                11
            } else {
                14
            };
            a[k] += correction;
            a
        })
        .collect()
});

#[inline]
fn sample(src: &[u8], (w, h): Size, x: i32, y: i32, border: Option<u8>, smooth: bool) -> u8 {
    let (u, v) = (x & 31, y & 31);
    let (x, y) = (x >> 5, y >> 5);
    let get = |a: i32, b: i32| -> i32 {
        if (a as usize) < w && (b as usize) < h {
            return src[b as usize * w + a as usize] as i32;
        }
        border.unwrap_or_else(|| {
            src[b.clamp(0, h as i32 - 1) as usize * w + a.clamp(0, w as i32 - 1) as usize]
        }) as i32
    };
    if !smooth {
        let mix = |j| get(x, j) * (32 - u) + get(x + 1, j) * u;
        return ((mix(y) * (32 - v) + mix(y + 1) * v + 512) >> 10) as u8;
    }
    let weights = &WEIGHTS[(v * 32 + u) as usize];
    let mut total = 1 << 14;
    if x >= 1 && y >= 1 && (x as usize + 2) < w && (y as usize + 2) < h {
        let p = (y as usize - 1) * w + x as usize - 1;
        for j in 0..4 {
            let row = &src[p + j * w..p + j * w + 4];
            for i in 0..4 {
                total += row[i] as i32 * weights[j * 4 + i];
            }
        }
    } else {
        for (i, &a) in weights.iter().enumerate() {
            total += a * get(x + (i % 4) as i32 - 1, y + (i / 4) as i32 - 1);
        }
    }
    (total >> 15).clamp(0, 255) as u8
}

// Matrices map destination pixels to source pixels. Affine maps round the
// two contributions separately at 10 bits before choosing a 5-bit phase.
#[pyfunction]
#[pyo3(signature=(src, size, output, matrix, border, smooth, threads, sensor=None))]
#[allow(clippy::too_many_arguments)]
pub fn warp(
    py: Python<'_>,
    src: &[u8],
    size: Size,
    output: Size,
    matrix: Vec<f64>,
    border: Option<u8>,
    smooth: bool,
    threads: usize,
    sensor: Option<(f32, f32, f32, f32)>,
) -> PyResult<Py<PyBytes>> {
    check(size, src.len())?;
    let (w, h) = output;
    if !matches!(matrix.len(), 6 | 9)
        || !matrix.iter().all(|v| v.is_finite())
        || w == 0
        || w > 65536
        || h == 0
        || w.saturating_mul(h) > 64 << 20
    {
        return Err(PyValueError::new_err("invalid warp"));
    }
    plane(py, w * h, |dst| {
        let m = &matrix;
        let fixed = |x: f64| (x * 1024.).round_ties_even() as i32;
        let delta: Vec<_> = (0..w)
            .map(|x| (fixed(m[0] * x as f64), fixed(m[3] * x as f64)))
            .collect();
        rows(dst, w, threads, |start, chunk| {
            for (j, row) in chunk.chunks_exact_mut(w).enumerate() {
                let y = (start + j) as f64;
                let (u, v) = (m[1] * y + m[2], m[4] * y + m[5]);
                if m.len() == 6 {
                    let (a, b) = (fixed(u).saturating_add(16), fixed(v).saturating_add(16));
                    for (to, &(dx, dy)) in row.iter_mut().zip(&delta) {
                        *to = sample(
                            src,
                            size,
                            a.saturating_add(dx) >> 5,
                            b.saturating_add(dy) >> 5,
                            border,
                            smooth,
                        );
                    }
                } else {
                    let c = m[7] * y + m[8];
                    let scan = sensor.map(|(pitch, strength, center, slope)| {
                        // Refresh bands follow camera rows. The emitter lattice below
                        // follows the display plane, so perspective changes its phase.
                        let band = if pitch > 0. {
                            (y as f32 * (0.04 + slope.abs())).sin() * 0.08
                        } else {
                            0.
                        };
                        (
                            pitch,
                            strength,
                            center + slope * (y as f32 / h as f32 - 0.5),
                            band,
                        )
                    });
                    for (i, to) in row.iter_mut().enumerate() {
                        let x = i as f64;
                        let scale = 32. / (m[6] * x + c);
                        let a = ((m[0] * x + u) * scale).round_ties_even() as i32;
                        let b = ((m[3] * x + v) * scale).round_ties_even() as i32;
                        *to = sample(src, size, a, b, border, smooth);
                        if let Some((pitch, strength, center, band)) = scan {
                            let d = (i as f32 / w as f32 - center) * 7.;
                            let glare = 0.42 / (1. + d * d);
                            let mut value = *to as f32;
                            if pitch > 0. {
                                // Approximate RGB stripe luminance and gaps between rows.
                                let u = (a as f32 * pitch).fract().abs();
                                let v = (b as f32 * pitch).fract().abs();
                                let stripe = [0.86, 1., 0.74][((u * 3.) as usize).min(2)];
                                value *= 1.
                                    + strength
                                        * (stripe - 0.85 + band - 0.28 * f32::from(v < 0.15));
                            }
                            *to = (value + (255. - value) * glare * strength) as u8;
                        }
                    }
                }
            }
        });
    })
}

// Bilinear resize uses pixel centers. Area enlargement instead uses the
// fraction of each destination cell extending into the next source cell.
fn taps(n: usize, d: usize, area: bool, coarse: bool) -> Vec<(usize, usize, i32)> {
    let inv = d as f64 / n as f64;
    let scale = 1. / inv;
    (0..d)
        .map(|j| {
            let x = if coarse {
                ((j as f32 + 0.5) * (n as f32 / d as f32) - 0.5) as f64
            } else if area {
                j as f64 * scale
            } else {
                (((j as f64 + 0.5) * scale - 0.5) as f32) as f64
            };
            let i = x.floor();
            let frac = if area {
                (((j + 1) as f64 - (i + 1.) * inv) as f32).max(0.).fract() as f64
            } else {
                x - i
            };
            let at = |k: f64| (k as usize).min(n - 1);
            (
                at(i),
                at(i + 1.),
                if coarse {
                    (frac * 128.).ceil() as i32
                } else {
                    (frac as f32 * 2048.).round_ties_even() as i32
                },
            )
        })
        .collect()
}

fn coverage(n: usize, d: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = 1. / (d as f64 / n as f64);
    (0..d)
        .map(|j| {
            let lo = j as f64 * scale;
            let hi = lo + scale;
            let width = (n as f64 - lo).min(scale);
            (lo as usize..(hi.ceil() as usize).min(n))
                .filter_map(|k| {
                    let overlap = hi.min((k + 1) as f64) - lo.max(k as f64);
                    (overlap > 1e-3).then_some((k, (overlap / width) as f32))
                })
                .collect()
        })
        .collect()
}

#[pyfunction]
pub fn resize(
    py: Python<'_>,
    src: &[u8],
    size: Size,
    output: Size,
    area: bool,
    threads: usize,
) -> PyResult<Py<PyBytes>> {
    check(size, src.len())?;
    let (sw, sh) = size;
    let (w, h) = output;
    if w == 0 || h == 0 || w.max(h) > 65536 || w * h > 64 << 20 {
        return Err(PyValueError::new_err("invalid resize"));
    }
    plane(py, w * h, |dst| {
        if area && sw >= w && sh >= h {
            let xs = coverage(sw, w);
            let ys = coverage(sh, h);
            rows(dst, w, threads, |start, chunk| {
                let mut sums = vec![0f32; w];
                for (out, weights) in chunk.chunks_exact_mut(w).zip(&ys[start..]) {
                    sums.fill(0.);
                    for &(y, wy) in weights {
                        let row = &src[y * sw..(y + 1) * sw];
                        for (s, col) in sums.iter_mut().zip(&xs) {
                            let mut value = 0f32;
                            for &(x, wx) in col {
                                value = wx.mul_add(row[x] as f32, value);
                            }
                            *s += value * wy;
                        }
                    }
                    for (pixel, &s) in out.iter_mut().zip(&sums) {
                        *pixel = s.round_ties_even() as u8;
                    }
                }
            });
        } else {
            // Keep the training pipeline's seven-bit vertical-first sampling
            // convention for large preview reductions.
            let coarse = !area && sw >= 2 * w && sh >= 2 * h;
            let xs = taps(sw, w, area, coarse);
            let ys = taps(sh, h, area, coarse);
            rows(dst, w, threads, |start, chunk| {
                for (out, &(a, b, f)) in chunk.chunks_exact_mut(w).zip(&ys[start..]) {
                    for (pixel, &(x, z, t)) in out.iter_mut().zip(&xs) {
                        if coarse {
                            let at = |i: usize| {
                                (src[a * sw + i] as i32 * (128 - f)
                                    + src[b * sw + i] as i32 * f
                                    + 64)
                                    >> 7
                            };
                            *pixel = ((at(x) * (128 - t) + at(z) * t + 64) >> 7) as u8;
                            continue;
                        }
                        let at = |y: usize| {
                            (src[y * sw + x] as i32 * (2048 - t) + src[y * sw + z] as i32 * t) >> 4
                        };
                        *pixel =
                            ((((at(a) * (2048 - f)) >> 16) + ((at(b) * f) >> 16) + 2) >> 2) as u8;
                    }
                }
            });
        }
    })
}

fn histogram(src: &[u8]) -> [usize; 256] {
    let mut hist = [0usize; 256];
    for &p in src {
        hist[p as usize] += 1;
    }
    for i in 1..256 {
        hist[i] += hist[i - 1];
    }
    hist
}

// Linear percentiles of a byte plane. Preserve fractional ranks on thin strokes.
#[pyfunction]
pub fn sign_ink(src: &[u8], size: Size, field: bool, minimum: f64) -> PyResult<Option<Vec<u8>>> {
    check(size, src.len())?;
    let (w, h) = size;
    if h < 2 {
        return Err(PyValueError::new_err("sign requires two rows"));
    }
    let hist = histogram(src);
    let at = |i: f64| hist.partition_point(|&n| n <= i as usize) as f64;
    let q = |fraction: f64| {
        let p = (src.len() - 1) as f64 * fraction;
        let x = at(p);
        let y = at(p.ceil());
        if p.fract() < 0.5 {
            x + (y - x) * p.fract()
        } else {
            y - (y - x) * (1. - p.fract())
        }
    };
    let ranks = if field {
        [0.02, 0.5, 0.98]
    } else {
        [0.07, 0.5, 0.93]
    };
    let [lo, mid, hi] = ranks.map(q);
    if hi - lo < minimum {
        return Ok(None);
    }
    let n = 2 * w;
    let edge = src[..n]
        .iter()
        .chain(&src[src.len() - n..])
        .map(|&v| v as u64)
        .sum::<u64>();
    let light = mid + 3. * (edge as f64 / (2 * n) as f64) < 2. * (lo + hi);
    let scale = 255. / (hi - lo).max(1.);
    let lut: [u8; 256] = std::array::from_fn(|p| {
        ((if light { p as f64 - lo } else { hi - p as f64 }) * scale) as u8
    });
    Ok(Some(src.iter().map(|&v| lut[v as usize]).collect()))
}

// Quantile normalization and tightly cropped coverage for a single text line.
#[pyfunction]
pub fn ink(src: &[u8], size: Size, scan: bool) -> PyResult<(Vec<u8>, usize)> {
    let (data, [left, _, right, _]) = ink_bounds(src, size, scan)?;
    Ok((data, right - left))
}

#[pyfunction]
pub fn ink_bounds(src: &[u8], size: Size, scan: bool) -> PyResult<(Vec<u8>, [usize; 4])> {
    check(size, src.len())?;
    let (w, h) = size;
    let hist = histogram(src);
    let q = |fraction: f64| hist.partition_point(|&n| (n as f64) < fraction * src.len() as f64);
    let (mut lo, mut mid, mut hi) = (q(0.02), q(0.5), q(0.98));
    if hi - lo < 6 {
        lo = 0;
        hi = 255;
    }
    let dark = hi - mid > 2 * (mid - lo);
    if dark {
        (lo, mid, hi) = (255 - hi, 255 - mid, 255 - lo);
    }
    if scan && h > 32 {
        hi = hi.min(mid + 2.max((mid - lo) / 16));
    }
    let scale = 255. / (hi - lo) as f32;
    let mut lut = [0; 256];
    for (i, p) in lut.iter_mut().enumerate() {
        let level = if dark { 255 - i } else { i };
        *p = ((hi as f32 - level as f32) * scale) as u8;
    }
    let (mut left, mut right, mut top, mut bottom) = (w, 0, h, 0);
    for (y, row) in src.chunks_exact(w).enumerate() {
        let active = |&p: &u8| lut[p as usize] > 85;
        if let Some(x) = row.iter().position(active) {
            left = left.min(x);
            right = right.max(row.iter().rposition(active).unwrap() + 1);
            top = top.min(y);
            bottom = y + 1;
        }
    }
    if bottom == 0 {
        (left, right, top, bottom) = (0, w, 0, h);
    }
    let mut out = Vec::with_capacity((right - left) * (bottom - top));
    for y in top..bottom {
        out.extend(
            src[y * w + left..y * w + right]
                .iter()
                .map(|&p| lut[p as usize]),
        );
    }
    Ok((out, [left, top, right, bottom]))
}
