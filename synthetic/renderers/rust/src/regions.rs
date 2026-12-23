// Copyright (C) 2026, François-Guillaume Fernandez. Apache-2.0, see LICENSE.
use crate::pixels::{check, Size};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};

fn median(x: &mut [f64]) -> f64 {
    let n = x.len();
    let (a, b, _) = x.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        *b
    } else {
        (*b + a.iter().copied().fold(f64::NEG_INFINITY, f64::max)) * 0.5
    }
}

type Region = (usize, usize, f64, f64);

// Both the sheet outline and the detector use eight-connected pixels.
// Mark pixels when queued so each position enters the stack at most once.
pub fn flood(
    (w, h): Size,
    start: usize,
    stack: &mut Vec<usize>,
    mut visit: impl FnMut(usize) -> bool,
) {
    if visit(start) {
        stack.push(start);
    }
    while let Some(p) = stack.pop() {
        let (x, y) = (p % w, p / w);
        for row in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for j in row * w + x.saturating_sub(1)..=row * w + (x + 1).min(w - 1) {
                if visit(j) {
                    stack.push(j);
                }
            }
        }
    }
}

fn mask(py: Python<'_>, indices: PyBuffer<i32>, (w, h): Size) -> PyResult<(Vec<i32>, Vec<u32>)> {
    check((w, h), w.saturating_mul(h))?;
    if w * h > 1 << 24 || indices.item_count() > w * h {
        return Err(PyValueError::new_err("invalid detector planes"));
    }
    let indices = indices.to_vec(py)?;
    let mut mask = vec![0u32; w * h];
    for (j, &i) in indices.iter().enumerate() {
        let p = mask
            .get_mut(i as usize)
            .ok_or_else(|| PyValueError::new_err("invalid pixel index"))?;
        *p = j as u32 + 1;
    }
    Ok((indices, mask))
}

// Keep the full set of center pixels for fitting rotated lines.
#[pyfunction]
pub fn components(py: Python<'_>, indices: PyBuffer<i32>, size: Size) -> PyResult<Vec<Vec<usize>>> {
    let (indices, mut mask) = mask(py, indices, size)?;
    let (mut stack, mut groups) = (Vec::new(), Vec::new());
    for i in indices {
        let start = i as usize;
        if mask[start] != 0 {
            let mut group = Vec::new();
            flood(size, start, &mut stack, |p| {
                if std::mem::take(&mut mask[p]) == 0 {
                    return false;
                }
                group.push(p);
                true
            });
            groups.push(group);
        }
    }
    Ok(groups)
}

#[pyfunction]
#[pyo3(signature = (indices, scores, offsets, size, receipt=false))]
pub fn regions(
    py: Python<'_>,
    indices: PyBuffer<i32>,
    scores: PyBuffer<f32>,
    offsets: PyBuffer<f32>,
    size: Size,
    receipt: bool,
) -> PyResult<Vec<Region>> {
    let (w, _) = size;
    let (peak, minimum) = if receipt { (1.35, 5) } else { (2.2, 9) };
    let n = indices.item_count();
    if scores.item_count() != n || offsets.item_count() != 2 * n {
        return Err(PyValueError::new_err("invalid detector planes"));
    }
    let (indices, mut mask) = mask(py, indices, size)?;
    let scores = scores.to_vec(py)?;
    let offsets = offsets.to_vec(py)?;
    let vote = |i: usize| {
        let x = offsets[i];
        8. * (x.max(0.) + (-x.abs()).exp().ln_1p()) as f64
    };
    let mut out = Vec::new();
    let (mut stack, mut top, mut bottom) = (Vec::new(), Vec::new(), Vec::new());
    for i in indices {
        let start = i as usize;
        if mask[start] == 0 {
            continue;
        }
        top.clear();
        bottom.clear();
        let (mut left, mut right, mut strong, mut first) = (w, 0, false, usize::MAX);
        flood(size, start, &mut stack, |p| {
            let v = std::mem::take(&mut mask[p]);
            if v == 0 {
                return false;
            }
            let k = v as usize - 1;
            let (x, y) = (p % w, p / w);
            left = left.min(x);
            right = right.max(x + 1);
            // Preserve the detector's 2x2 raster order for tied lines.
            first = first.min((y / 2) * w + x / 2);
            strong |= scores[k] >= peak;
            top.push(y as f64 + 0.5 - vote(k));
            bottom.push(y as f64 + 0.5 + vote(n + k));
            true
        });
        if strong && top.len() >= minimum {
            out.push((first, (left, right, median(&mut top), median(&mut bottom))));
        }
    }
    out.sort_unstable_by_key(|r| r.0);
    Ok(out.into_iter().map(|(_, region)| region).collect())
}
