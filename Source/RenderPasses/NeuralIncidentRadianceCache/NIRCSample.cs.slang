/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
 #
 # SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************/
// vMF direction sampler used by the cache-based importance sampling path.
// Validates the polar-angle distribution on the GPU via a w = cos(theta) histogram.

RWStructuredBuffer<uint> gHistogram;

cbuffer Params
{
    float3 gMu;
    float gKappa;
    uint gNumSamples;
    uint gSeed;
    uint gNumBins;
};

float uniform01(uint i, uint salt)
{
    uint h = (i + gSeed) * 747796405u + salt * 2891336453u;
    h = ((h >> ((h >> 28) + 4)) ^ h) * 277803737u;
    h = (h >> 22) ^ h;
    return float(h) / 4294967296.0f;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i >= gNumSamples)
        return;

    const float u1 = max(uniform01(i, 1), 1e-7f);
    const float kappa = max(gKappa, 1e-3f);
    const float tmp = 1.f - ((u1 - 1.f) / u1) * exp(-2.f * kappa);
    float w = 1.f + (log(u1) + log(tmp)) / kappa;
    w = clamp(w, -1.f, 1.f);

    const uint bin = min(uint((w + 1.f) * 0.5f * float(gNumBins)), gNumBins - 1);
    InterlockedAdd(gHistogram[bin], 1u);
}
