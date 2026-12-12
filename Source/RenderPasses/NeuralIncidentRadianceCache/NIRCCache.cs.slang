/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
 #
 # SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************/
// NIRC stage 2: level-1 cache evaluation, path-traced residual combination and
// online training of the output layer (W2, b2) with double-buffered weights and
// an atomic-free shared-memory gradient reduction.

Texture2D<float4> gTruth;
RWTexture2D<float4> gOutput;
RWTexture2D<float4> gCacheOut;
RWTexture2D<float4> gResidualOut;

StructuredBuffer<float> gWeightsIn;
RWStructuredBuffer<float> gWeightsOut;
RWStructuredBuffer<float> gGroupGradients;

cbuffer Params
{
    uint2 gResolution;
    uint gHiddenSize;
    float gLearningRate;
    uint gTrain;
    uint gHasTruth;
    uint gNumPixels;
    uint gNumGroups;
};

static const uint kHidden = 8;
static const uint kHeadParams = 3 * kHidden + 3;

groupshared float sGrad[kHeadParams * 64];

void evalHidden(float3 x, out float h[kHidden])
{
    for (uint j = 0; j < kHidden; ++j)
    {
        float v = gWeightsIn[kHidden * 3 + j];
        for (uint i = 0; i < 3; ++i)
            v += gWeightsIn[j * 3 + i] * x[i];
        h[j] = max(v, 0.f);
    }
}

float3 evalHead(float h[kHidden])
{
    uint o = kHidden * 3 + kHidden;
    float3 y = float3(0.f);
    for (uint j = 0; j < kHidden; ++j)
    {
        y.x += gWeightsIn[o + 0 * kHidden + j] * h[j];
        y.y += gWeightsIn[o + 1 * kHidden + j] * h[j];
        y.z += gWeightsIn[o + 2 * kHidden + j] * h[j];
    }
    uint b2 = o + 3 * kHidden;
    y += float3(gWeightsIn[b2], gWeightsIn[b2 + 1], gWeightsIn[b2 + 2]);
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
void main(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint t = gtid.y * 8 + gtid.x;

    for (uint i = t; i < kHeadParams * 64; i += 64)
        sGrad[i] = 0.f;
    GroupMemoryBarrierWithGroupSync();

    if (all(tid.xy < gResolution))
    {
        float2 uv = (float2(tid.xy) + 0.5f) / float2(gResolution);
        float3 x = float3(uv, 0.5f);

        float h[kHidden];
        evalHidden(x, h);
        float3 cache = evalHead(h);
        float3 truth = gHasTruth != 0 ? gTruth[tid.xy].rgb : analyticRadiance(uv);
        float3 residual = truth - cache;

        gCacheOut[tid.xy] = float4(cache, 1.f);
        gResidualOut[tid.xy] = float4(residual, 1.f);
        // Two-Level Monte Carlo: cache estimate + residual estimate.
        gOutput[tid.xy] = float4(cache + residual, 1.f);

        if (gTrain != 0)
        {
            // dL/dy for L = mean((cache - truth)^2); only the output head is trained.
            float3 delta = 2.f * (cache - truth) / float(gNumPixels);
            for (uint j = 0; j < kHidden; ++j)
            {
                sGrad[(0 * kHidden + j) * 64 + t] = delta.x * h[j];
                sGrad[(1 * kHidden + j) * 64 + t] = delta.y * h[j];
                sGrad[(2 * kHidden + j) * 64 + t] = delta.z * h[j];
            }
            sGrad[(3 * kHidden + 0) * 64 + t] = delta.x;
            sGrad[(3 * kHidden + 1) * 64 + t] = delta.y;
            sGrad[(3 * kHidden + 2) * 64 + t] = delta.z;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Reduce 64 lanes per parameter in shared memory.
    for (uint stride = 32; stride > 0; stride >>= 1)
    {
        for (uint k = t; k < kHeadParams * stride; k += 64)
        {
            uint param = k / stride;
            uint lane = k % stride;
            sGrad[param * 64 + lane] += sGrad[param * 64 + lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    const uint groupsX = (gResolution.x + 7) / 8;
    if (t < kHeadParams)
        gGroupGradients[(gid.y * groupsX + gid.x) * kHeadParams + t] = sGrad[t * 64];
}

groupshared float sSum[kHeadParams * 9];

[shader("compute")]
[numthreads(256, 1, 1)]
void update(uint3 gtid : SV_GroupThreadID)
{
    const uint t = gtid.x;

    for (uint i = t; i < kHeadParams * 9; i += 256)
        sSum[i] = 0.f;
    GroupMemoryBarrierWithGroupSync();

    // 9 lanes per head parameter, each reduces a strided subset of groups.
    const uint param = t % kHeadParams;
    const uint lane = t / kHeadParams;
    if (t < kHeadParams * 9)
    {
        float acc = 0.f;
        for (uint gr = lane; gr < gNumGroups; gr += 9)
            acc += gGroupGradients[gr * kHeadParams + param];
        sSum[param * 9 + lane] = acc;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint headStart = kHidden * 3 + kHidden;
    if (t < kHeadParams)
    {
        float sum = 0.f;
        for (uint l = 0; l < 9; ++l)
            sum += sSum[t * 9 + l];
        gWeightsOut[headStart + t] = gWeightsIn[headStart + t] - gLearningRate * sum;
    }
    if (t < headStart)
        gWeightsOut[t] = gWeightsIn[t];
}
