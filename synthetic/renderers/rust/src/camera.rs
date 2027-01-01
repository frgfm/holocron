// Copyright (C) 2026, François-Guillaume Fernandez. Apache-2.0, see LICENSE.
// Project the object, light its surface and sample the sensor in a single pass.
use crate::pixels::{plane, rows, Size};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

#[inline]
fn sample<const N: usize>(data: &[u8], (w, h): Size, u: f32, v: f32) -> [f32; 3] {
    let x = (u - 0.5).clamp(0., (w - 1) as f32);
    let y = (v - 0.5).clamp(0., (h - 1) as f32);
    let (a, b) = (x as usize, y as usize);
    let base = (b * w + a) * N;
    let right = if a + 1 < w { N } else { 0 };
    let next = if b + 1 < h { w * N } else { 0 };
    let (dx, dy) = (x - a as f32, y - b as f32);
    let at = |i| {
        let lerp = |j| {
            let l = data[j] as f32;
            l + dx * (data[j + right] as f32 - l)
        };
        let top = lerp(base + i);
        top + dy * (lerp(base + i + next) - top)
    };
    if N == 1 {
        [at(0); 3]
    } else {
        [at(0), at(1), at(2)]
    }
}

#[pyfunction]
#[pyo3(signature = (src, size, output, m, surface, curl, light, balance, optics, seed, threads, motion=0))]
#[allow(clippy::too_many_arguments)]
pub fn photograph(
    py: Python<'_>,
    src: &[u8],
    size: Size,
    output: Size,
    m: [f32; 9],
    surface: (&[u8], Size),
    curl: [f32; 4],
    light: [f32; 6],
    balance: [f32; 3],
    optics: (f32, f32, Option<[f32; 9]>, bool, u8),
    seed: u32,
    threads: usize,
    motion: i8,
) -> PyResult<Py<PyBytes>> {
    let (w, h) = output;
    let (desk, texture) = surface;
    let (pitch, blur, display, device, paper) = optics;
    let valid = |(a, b): Size| a > 0 && b > 0 && a.saturating_mul(b) <= 64 << 20;
    if !valid(output)
        || !valid(size)
        || ![size.0 * size.1, size.0 * size.1 * 3].contains(&src.len())
        || (!desk.is_empty() && (!valid(texture) || desk.len() != texture.0 * texture.1 * 3))
        || (display.is_some() && desk.is_empty())
        || !(0.0..=3.0).contains(&blur)
        || motion.unsigned_abs() > 3
        || !m.iter().all(|v| v.is_finite())
    {
        return Err(PyValueError::new_err("invalid camera input"));
    }
    let gray = src.len() == size.0 * size.1;
    let (sw, sh) = (size.0 as f32, size.1 as f32);
    let [bow, fold, roll, crease] = curl;
    let [exposure, side, slope, shadow, noise, age] = light;
    let ridge = |x: f32| x / (1. + x * x);
    plane(py, w * h * 4, |out| {
        rows(out, w * 4, threads, |start, chunk| {
            for (j, row) in chunk.chunks_exact_mut(w * 4).enumerate() {
                let y = (start + j) as f32 + 0.5;
                let ny = y / h as f32;
                let band = if pitch > 0. {
                    0.037 * (y * (0.14 + slope.abs())).sin()
                } else {
                    0.
                };
                let mut state = seed
                    .wrapping_add((start + j) as u32)
                    .wrapping_mul(0x9e3779b9);
                for (i, pixel) in row.chunks_exact_mut(4).enumerate() {
                    let x = i as f32 + 0.5;
                    let nx = x / w as f32;
                    let z = 1. / (m[6] * x + m[7] * y + m[8]);
                    let mut u = (m[0] * x + m[1] * y + m[2]) * z;
                    let mut v = (m[3] * x + m[4] * y + m[5]) * z;
                    // Invert the two shears in reverse order. See capture.project_capture.
                    let across = u / sw;
                    v -= 4. * roll * across * (1. - across);
                    let along = v / sh;
                    u -= 4.
                        * (bow * along * (1. - along)
                            + fold * (along.min(crease) - along * crease));
                    let d = nx - side + slope * (ny - 0.5);
                    let vignette = (nx - 0.5).powi(2) + (ny - 0.5).powi(2);
                    let mut gain = exposure * (1. - 0.24 * vignette);
                    let mut veil = 0.;
                    let dx = u.min(sw - u);
                    let dy = v.min(sh - v);
                    let mut edge = dx.min(dy);
                    if device || age > 0. {
                        if device {
                            let radius = sw.min(sh) * 0.041;
                            if dx < radius && dy < radius {
                                edge =
                                    radius - ((radius - dx).powi(2) + (radius - dy).powi(2)).sqrt();
                            }
                        } else {
                            // Minor tears at the cut ends of the roll, outside the printed area.
                            if dy < 4. {
                                edge -= age * (0.6 + (1.4 * u).sin() * (u * 0.058).cos());
                            }
                        }
                    }
                    if pitch > 0. && edge >= 0. {
                        // Display lattice follows the screen. Refresh bands follow camera rows.
                        let lattice = (u * pitch).fract().abs();
                        gain *= 1. + band + 0.065 * (lattice - 0.5)
                            - 0.07 * f32::from((v * pitch).fract().abs() < 0.15);
                        veil = shadow * 0.46 / (1. + 32. * d * d);
                    } else {
                        gain *= 1. - shadow * (0.5 - 0.5 * d / (0.004 + d * d).sqrt());
                    }
                    let color = if let Some(g) = &display {
                        // Reflected light on the glass adds to the emitted image.
                        let s = 1. / (g[6] * x + g[7] * y + g[8]);
                        let glass = sample::<3>(
                            desk,
                            texture,
                            (g[0] * x + g[1] * y + g[2]) * s,
                            (g[3] * x + g[4] * y + g[5]) * s,
                        );
                        if edge < 0. {
                            glass
                        } else {
                            let rgb = if gray {
                                sample::<1>(src, size, u, v)
                            } else {
                                sample::<3>(src, size, u, v)
                            };
                            std::array::from_fn(|c| {
                                glass[c] + rgb[c] * (1. - glass[c] / 255.) * 0.92
                            })
                        }
                    } else if device
                        && edge < 0.
                        && edge > -(sw * 0.01 + if v > sh { sh * 0.018 } else { 0. })
                    {
                        // Rounded bezel, polished rim and a thicker near wall on a physical device.
                        let rim = if edge < -sw * 0.01 {
                            45.
                        } else if edge < -sw * 0.008 {
                            144.
                        } else {
                            21.
                        };
                        [rim, rim * 1.04, rim * 1.08]
                    } else if edge < 0. && !desk.is_empty() {
                        // Contact shadow with a longer penumbra on the side away from the light.
                        let offset = if device {
                            0.052
                        } else if u > sw || v > sh {
                            0.028
                        } else {
                            0.006
                        };
                        gain *= 1. - 0.52 / (1. + (edge / (offset * sw)).powi(2));
                        sample::<3>(desk, texture, nx * texture.0 as f32, ny * texture.1 as f32)
                    } else if gray {
                        let mut p = sample::<1>(src, size, u, v)[0];
                        if paper > 0 {
                            // Gaps between heater dots affect printed ink, not unprinted paper.
                            let gap = u.fract() < 0.18 || v.fract() < 0.22;
                            p += (paper as f32 - p) * 0.22 * f32::from(gap);
                        }
                        let ink = 1. - p / 255.;
                        if age > 0. {
                            let t = along - crease;
                            let s = across - (side * 0.45 + 0.35) + slope * t;
                            // Paired highlights and shadow on a paper fold and shallow diagonal creases.
                            gain *= 1.
                                + age
                                    * (0.33 * ridge(t * 180.)
                                        + 0.14 * ridge(s * 95.)
                                        + 0.13 * ridge((s + (1.7 + slope) * t + side) * 72.)
                                        - 0.10 * ridge((s - 1.6 * t - 0.25) * 117.));
                            gain *= 1. - 0.14 / (1. + (edge / (0.018 * sw)).powi(2));
                        }
                        let fade = age * (0.07 + 0.21 * (across - along * slope).powi(2)).min(0.38);
                        let stock = p + ink * 255. * fade;
                        [
                            stock + ink * 12.,
                            stock * (1. - 0.043 * age) + ink * 16.,
                            stock * (1. - 0.15 * age) + ink * 22.,
                        ]
                    } else {
                        sample::<3>(src, size, u, v)
                    };
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let grain = ((state & 255) + ((state >> 8) & 255) + ((state >> 16) & 255))
                        as f32
                        - 382.5;
                    let bias = noise * grain / 128. + veil * 245.;
                    for c in 0..3 {
                        pixel[c] = (color[c] * balance[c] * gain * (1. - veil) + bias + 0.5) as u8;
                    }
                }
            }
        });
        // A symmetric pair of taps at distance d contributes 2*a*d² to variance.
        let mut variance = blur * blur;
        for d in 1..=4 {
            if variance < 0.028 {
                break;
            }
            let step = 2. * (d * d) as f32;
            let a = (variance / step).min(0.25);
            soften(out, 4 * w, d, (256. * a).round() as u16, 0);
            variance -= step * a;
        }
        if motion != 0 {
            soften(out, 4 * w, motion.unsigned_abs() as usize, 64, motion);
        }
    })
}

// A few scanlines hold the previous samples while filtering both axes in place.
fn soften(pixels: &mut [u8], stride: usize, d: usize, a: u16, motion: i8) {
    let n = stride * d;
    let dx = 4 * d;
    if stride <= 2 * dx || pixels.len() <= 2 * n {
        return;
    }
    let mix = |l: u8, c: u8, r: u8| {
        ((a * (l as u16 + r as u16) + (256 - 2 * a) * (c as u16) + 128) >> 8) as u8
    };
    let mut prev = vec![0; n];
    if motion >= 0 {
        for row in pixels.chunks_exact_mut(stride) {
            prev[..stride].copy_from_slice(row);
            for i in dx..stride - dx {
                row[i] = mix(prev[i - dx], prev[i], prev[i + dx]);
            }
        }
    }
    if motion > 0 {
        return;
    }
    prev.copy_from_slice(&pixels[..n]);
    for offset in (n..pixels.len() - n).step_by(n) {
        let (row, rest) = pixels[offset..].split_at_mut(n);
        for i in 0..n.min(rest.len()) {
            let p = row[i];
            row[i] = mix(prev[i], p, rest[i]);
            prev[i] = p;
        }
    }
}
