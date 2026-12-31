// Copyright (C) 2026, François-Guillaume Fernandez. Apache-2.0, see LICENSE.
#![forbid(unsafe_code)]
mod camera;
mod capture;
mod pixels;
mod regions;
mod sheet;

#[pyo3::pymodule]
mod holocron_print {
    #[pymodule_export]
    use super::camera::photograph;
    #[pymodule_export]
    use super::capture::{blur, shade, spread};
    #[pymodule_export]
    use super::pixels::{ink, ink_bounds, resize, sign_ink, warp};
    #[pymodule_export]
    use super::regions::{components, regions};
    #[pymodule_export]
    use super::sheet::sheet;

    use pyo3::{exceptions::PyValueError, prelude::*};
    use std::collections::HashMap;
    use swash::{
        scale::{Render, ScaleContext, Source},
        shape::ShapeContext,
        text::Script,
        zeno::Vector,
        FontRef,
    };

    type Strip = ((usize, usize), Vec<u8>, Vec<f32>);

    fn typeface(data: &[u8], size: u16) -> PyResult<FontRef<'_>> {
        if !(1..=256).contains(&size) {
            return Err(PyValueError::new_err("invalid type size"));
        }
        FontRef::from_index(data, 0).ok_or_else(|| PyValueError::new_err("invalid font"))
    }

    // A mapped code point can still have an empty outline.
    #[pyfunction]
    fn glyphs(data: &[u8], text: &str, size: u16) -> PyResult<Vec<bool>> {
        let font = typeface(data, size)?;
        let cmap = font.charmap();
        let mut context = ScaleContext::new();
        let mut scaler = context.builder(font).size(size as f32).build();
        let render = Render::new(&[Source::Outline]);
        Ok(text
            .chars()
            .map(|c| {
                let id = cmap.map(c);
                id != 0
                    && render
                        .render(&mut scaler, id)
                        .is_some_and(|glyph| glyph.data.iter().any(|&v| v > 0))
            })
            .collect())
    }

    /// Shape a page's lines of one typeface, size, weight and tracking.
    /// Each result contains an alpha bitmap and one advance interval per Unicode scalar.
    #[pyfunction(signature = (data, size, weight, tracking, lines, small_caps=false, word_space=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn strips(
        py: Python<'_>,
        data: &[u8],
        size: u16,
        weight: u16,
        tracking: f32,
        lines: Vec<String>,
        small_caps: bool,
        word_space: f32,
    ) -> PyResult<Vec<Strip>> {
        let font = typeface(data, size)?;
        if !(-0.08 * size as f32..=32.0).contains(&tracking) || !(0.0..=64.0).contains(&word_space)
        {
            return Err(PyValueError::new_err("invalid spacing"));
        }
        py.detach(|| {
            let axes = [("wght", weight as f32)];
            let mut shaping = ShapeContext::new();
            let mut scaling = ScaleContext::new();
            let mut scaler = scaling
                .builder(font)
                .size(size as f32)
                .variations(&axes)
                .build();
            // The font and variation are fixed for this batch. The remaining
            // key is the shaped glyph plus its horizontal quarter-pixel phase.
            let mut cache = HashMap::new();
            let mut results = Vec::with_capacity(lines.len());
            for text in lines {
                let mut shaper = shaping
                    .builder(font)
                    .script(Script::Latin)
                    .size(size as f32)
                    .features(&[("smcp", u16::from(small_caps))])
                    .variations(&axes)
                    .build();
                shaper.add_str(&text);
                let mut pen = 0.0;
                let mut edges = vec![0.0];
                let mut placed = Vec::new();
                shaper.shape_with(|cluster| {
                    let start = pen;
                    for g in cluster.glyphs {
                        let x = ((pen + g.x) * 4.0).round() as i32;
                        let key = (g.id, x.rem_euclid(4));
                        cache.entry(key).or_insert_with(|| {
                            let mut image = Render::new(&[Source::Outline])
                                .offset(Vector::new(key.1 as f32 / 4.0, 0.0))
                                .render(&mut scaler, g.id)
                                .unwrap_or_default();
                            // Swash returns linear coverage. Lift partial coverage
                            // towards browser contrast without inflating the outline.
                            for alpha in &mut image.data {
                                let a = *alpha as u32;
                                *alpha += ((3 * a * (255 - a) + 510) / 1020) as u8;
                            }
                            image
                        });
                        placed.push((key, x.div_euclid(4), -g.y.round() as i32));
                        pen += g.advance;
                    }
                    let source = &text[cluster.source.to_range()];
                    let n = source.chars().count();
                    if source == " " {
                        pen += word_space;
                    }
                    // Extreme kerning can erase a narrow glyph's whole advance.
                    let mut end = pen + tracking * n as f32;
                    if end <= start {
                        let metrics = font.glyph_metrics(&[]).scale(size as f32);
                        let width: f32 = cluster
                            .glyphs
                            .iter()
                            .map(|g| metrics.advance_width(g.id))
                            .sum();
                        pen = start + width.max(1.0);
                        end = pen;
                    }
                    // Positive tracking follows the ligature's estimated internal edges.
                    let span = pen.min(end) - start;
                    edges.extend((1..n).map(|i| start + span * i as f32 / n as f32));
                    edges.push(end);
                    pen = end;
                });
                let (mut l, mut t, mut r, mut b) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
                for (key, x, y) in &mut placed {
                    if key.0 == 0 {
                        return Err(PyValueError::new_err("missing glyph"));
                    }
                    let p = cache[key].placement;
                    *x += p.left;
                    *y -= p.top;
                    l = l.min(*x);
                    t = t.min(*y);
                    r = r.max(*x + p.width as i32);
                    b = b.max(*y + p.height as i32);
                }
                if r <= l || b <= t || edges.len() != text.chars().count() + 1 {
                    return Err(PyValueError::new_err("empty or incomplete text strip"));
                }
                let (w, h) = ((r - l) as usize, (b - t) as usize);
                let mut pixels = vec![0u8; w * h];
                for (key, x, y) in placed {
                    let glyph = &cache[&key];
                    let width = glyph.placement.width as usize;
                    if width == 0 {
                        continue;
                    }
                    for (dy, src) in glyph.data.chunks_exact(width).enumerate() {
                        let at = ((y - t) as usize + dy) * w + (x - l) as usize;
                        for (dst, &a) in pixels[at..at + width].iter_mut().zip(src) {
                            *dst += (((255 - *dst) as u16 * a as u16 + 127) / 255) as u8;
                        }
                    }
                }
                for edge in &mut edges {
                    *edge -= l as f32;
                }
                results.push(((w, h), pixels, edges));
            }
            Ok(results)
        })
    }
}
