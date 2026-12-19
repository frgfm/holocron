// Copyright (C) 2026, François-Guillaume Fernandez. Apache-2.0, see LICENSE.
use crate::pixels::{check, plane, rows, Size};
use pyo3::types::PyBytes;
use pyo3::{exceptions::PyValueError, prelude::*};

// Mix each pixel with the darkest (or lightest) of its four ink neighbours.
#[pyfunction]
pub fn spread(
    py: Python<'_>,
    src: &[u8],
    size: Size,
    ink: f32,
    threads: usize,
) -> PyResult<Py<PyBytes>> {
    check(size, src.len())?;
    let w = size.0;
    plane(py, src.len(), |out| {
        let k = ink.abs();
        rows(out, w, threads, |start, chunk| {
            let select = |a: u8, b: u8| if ink > 0. { a.min(b) } else { a.max(b) };
            for (j, dst) in chunk.chunks_exact_mut(w).enumerate() {
                let y = start + j;
                let row = &src[y * w..(y + 1) * w];
                let i = y.saturating_sub(1) * w;
                let prev = &src[i..i + w];
                let mut left = select(row[0], prev[0]);
                for x in 0..w {
                    let right = select(row[x], prev[x]);
                    let v = select(left, right);
                    dst[x] = ((1. - k) * row[x] as f32 + k * v as f32).round_ties_even() as u8;
                    left = right;
                }
            }
        });
    })
}

// Reflect at the pixel centres. Quantize symmetric Gaussian weights so a
// constant input stays exactly constant after both separable passes.
#[pyfunction]
pub fn blur(
    py: Python<'_>,
    src: &[u8],
    size: Size,
    sigma: f64,
    radius: usize,
    threads: usize,
) -> PyResult<Py<PyBytes>> {
    check(size, src.len())?;
    if radius != 1 && radius != 2 || sigma <= 0. || !sigma.is_finite() {
        return Err(PyValueError::new_err("invalid Gaussian kernel"));
    }
    let (w, h) = size;
    let a = (-0.5 / (sigma * sigma)).exp();
    let b = if radius == 2 { a.powi(4) } else { 0. };
    let scale = 256. / (1. + 2. * (a + b));
    let outer = (scale * b).round_ties_even() as u32;
    let inner = (scale * (a + b)).round_ties_even() as u32 - outer;
    let center = 256 - 2 * (inner + outer);
    let reflect = |i: usize, n: usize| {
        if n == 1 {
            0
        } else {
            (n - 1).abs_diff((i + 3 * (n - 1) - 2) % (2 * (n - 1)))
        }
    };
    plane(py, src.len(), |out| {
        rows(out, w, threads, |start, chunk| {
            let mut buffer = vec![0_u16; chunk.len().min(64 * w) + 4 * w];
            for (band, tile) in chunk.chunks_mut(64 * w).enumerate() {
                let work = &mut buffer[..tile.len() + 4 * w];
                for (i, row) in work.chunks_exact_mut(w).enumerate() {
                    let j = reflect(start + band * 64 + i, h) * w;
                    let s = &src[j..j + w];
                    for (x, p) in row.iter_mut().enumerate() {
                        let at = |k: usize| {
                            s[if x >= 2 && x + 2 < w {
                                x + k - 2
                            } else {
                                reflect(x + k, w)
                            }] as u32
                        };
                        *p = (center * at(2) + inner * (at(1) + at(3)) + outer * (at(0) + at(4)))
                            as u16;
                    }
                }
                for (i, p) in tile.iter_mut().enumerate() {
                    let v = |k: usize| work[i + k * w] as u32;
                    *p = ((center * v(2) + inner * (v(1) + v(3)) + outer * (v(0) + v(4)) + 32768)
                        >> 16) as u8;
                }
            }
        });
    })
}

// Interpolate a 3x3 light field with clamped edges. Only three scanlines
// of light are needed, regardless of the resolution of the destination.
fn interpolate(src: &[f32], n: usize) -> Vec<[f32; 3]> {
    (0..n)
        .map(|p| {
            let x = ((p as f64 + 0.5) * 3. / n as f64 - 0.5) as f32;
            let base = x.floor() as i32 - 1;
            let k = crate::pixels::cubic(x - x.floor());
            std::array::from_fn(|c| {
                let at = |i: usize| src[c * 3 + (base + i as i32).clamp(0, 2) as usize];
                k[3].mul_add(
                    at(3),
                    k[2].mul_add(at(2), k[1].mul_add(at(1), k[0] * at(0))),
                )
            })
        })
        .collect()
}

#[pyfunction]
pub fn shade(
    src: &[u8],
    size: Size,
    light: [f32; 9],
    gain: (f32, f32),
    noise: &[u8],
    start: usize,
) -> PyResult<Vec<u8>> {
    let (w, h) = size;
    if w == 0
        || !src.len().is_multiple_of(w)
        || start > h
        || src.len() / w > h - start
        || noise.len() != 4 * src.len()
    {
        return Err(PyValueError::new_err("noise plane size mismatch"));
    }
    check((w, src.len() / w), src.len())?;
    let xs = interpolate(&light, w);
    let mut out = vec![0; src.len()];
    for (j, row) in out.chunks_exact_mut(w).enumerate() {
        let y = start + j;
        let v = ((y as f64 + 0.5) * 3. / h as f64 - 0.5) as f32;
        let k = crate::pixels::cubic(v - v.floor());
        let b = v.floor() as i32 - 1;
        let idx = |j: i32| (b + j).clamp(0, 2) as usize;
        for (i, p) in row.iter_mut().enumerate() {
            let at = j * w + i;
            let x = xs[i];
            let field = k[0].mul_add(
                x[idx(0)],
                k[1].mul_add(x[idx(1)], k[2].mul_add(x[idx(2)], k[3] * x[idx(3)])),
            );
            let z = f32::from_ne_bytes(noise[4 * at..4 * at + 4].try_into().unwrap());
            *p = ((255. - (255. - src[at] as f32) * gain.0) * field + z * gain.1) as u8;
        }
    }
    Ok(out)
}
