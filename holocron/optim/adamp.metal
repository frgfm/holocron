// Copyright (C) 2019-2026, François-Guillaume Fernandez.
//
// This program is licensed under the Apache License 2.0.
// See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

#include <metal_stdlib>
using namespace metal;
inline float2 reduce(threadgroup float2* shared, uint t, float2 value) {
    shared[t] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) shared[t] += shared[t + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return shared[0];
}
kernel void moments(device float* update, device const float* param,
                    device const float* grad, device float* avg,
                    device float* square, device float2* partials,
                    constant float4& betas, constant float2& bias,
                    constant float& eps, constant uint& n,
                    uint i [[thread_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]],
                    uint group [[threadgroup_position_in_grid]]) {
    float2 values = 0;
    if (i < n) {
        float g = grad[i], p = param[i];
        avg[i] = avg[i] * betas.x + g * betas.z;
        square[i] = square[i] * betas.y + (g * g) * betas.w;
        float u = (avg[i] / bias.x) / (sqrt(square[i]) / bias.y + eps);
        update[i] = u;
        values = float2(p * p, g * g);
    }
    threadgroup float2 shared[256];
    float2 totals = reduce(shared, t, values);
    if (t == 0) partials[group] = totals;
}
kernel void statistics(device float* factor, device const float* param,
                       device const float* grad, device const float* update,
                       device const float2* partials,
                       constant uint& groups, constant uint& n,
                       constant float& eps, constant float& delta,
                       constant uint& width, device atomic_uint* rejected,
                       uint row [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]]) {
    // Row zero is the whole layer. Remaining groups evaluate one channel each.
    ulong start = row ? ulong(row - 1) * width : 0;
    uint count = row ? width : n;
    float2 values = 0;
    if (row) {
        for (ulong i = start + t; i < start + count; i += 256) {
            float p = param[i], g = grad[i];
            values += float2(p * p, g * g);
        }
    } else {
        for (uint i = t; i < groups; i += 256) values += partials[i];
    }
    threadgroup float2 shared[256];
    float2 sums = reduce(shared, t, values);
    float pn = sqrt(sums.x), gn = sqrt(sums.y), norm = pn + eps;
    // All lanes must read the norms before the next reduction overwrites shared memory.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    values = 0;
    float floor_eps = width ? eps : 1e-8f;
    for (ulong i = start + t; i < start + count; i += 256) {
        float p = param[i], g = grad[i];
        values += float2((p / max(pn, floor_eps)) * (g / max(gn, floor_eps)), (p / norm) * update[i]);
    }
    float2 dots = reduce(shared, t, values);
    if (t == 0) {
        bool project = (width ? abs(dots.x) : dots.x) < delta / sqrt(float(count));
        if (row && !project) atomic_store_explicit(rejected, 1u, memory_order_relaxed);
        factor[3 * row] = dots.y;
        factor[3 * row + 1] = project;
        factor[3 * row + 2] = norm;
    }
}
kernel void apply_update(device float* param, device const float* update,
                         device const float* factor, constant float& lr,
                         constant uint& n,
                         constant uint& width, device const uint* rejected,
                         uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    if (width && !rejected[0]) factor += 3 * (1 + i / width);
    float value = update[i];
    if (factor[1] != 0) value -= factor[0] * (param[i] / factor[2]);
    param[i] -= lr * value;
}
