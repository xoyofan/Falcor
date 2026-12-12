/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
 #
 # SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************/
// First real NIRC stage: evaluate the level-1 neural cache and combine it with
// a residual estimate. The residual here is (analytic radiance - cache), which
// stands in for the path traced residual until the ray tracing stage is wired.

RWTexture2D<float4> gOutput;
RWTexture2D<float4> gCacheOut;
RWTexture2D<float4> gResidualOut;

StructuredBuffer<float> gWeights;

cbuffer Params
{
    uint2 gResolution;
    uint gHiddenSize;
};

static const uint kHidden = 8;

float3 evalCache(float3 x)
{
    // W1: kHidden x 3, b1: kHidden, W2: 3 x kHidden, b2: 3
    uint o = 0;
    float h[kHidden];
    for (uint j = 0; j < kHidden; ++j)
    {
        float v = gWeights[kHidden * 3 + j];
        for (uint i = 0; i < 3; ++i)
            v += gWeights[j * 3 + i] * x[i];
        h[j] = max(v, 0.f);
    }
    o = kHidden * 3 + kHidden;
    float3 y = float3(0.f);
    for (uint j2 = 0; j2 < kHidden; ++j2)
    {
        y.x += gWeights[o + 0 * kHidden + j2] * h[j2];
        y.y += gWeights[o + 1 * kHidden + j2] * h[j2];
        y.z += gWeights[o + 2 * kHidden + j2] * h[j2];
    }
    uint b2 = o + 3 * kHidden;
    y += float3(gWeights[b2], gWeights[b2 + 1], gWeights[b2 + 2]);
    return max(y, 0.f);
}

float3 analyticRadiance(float2 uv)
{
    float x = uv.x * 6.2831853f;
    float y = uv.y * 6.2831853f;
    return float3(
        0.5f + 0.5f * sin(x * 2.f + 0.3f),
        0.5f + 0.5f * cos(y * 3.f + 1.1f),
        0.4f + 0.3f * sin((x + y) * 1.5f)
    );
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= gResolution))
        return;

    float2 uv = (float2(tid.xy) + 0.5f) / float2(gResolution);
    float3 x = float3(uv, 0.5f);

    float3 cache = evalCache(x);
    float3 truth = analyticRadiance(uv);
    float3 residual = truth - cache;

    gCacheOut[tid.xy] = float4(cache, 1.f);
    gResidualOut[tid.xy] = float4(residual, 1.f);
    // Two-Level Monte Carlo: cache estimate + residual estimate.
    gOutput[tid.xy] = float4(cache + residual, 1.f);
}
