/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
 #
 # SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************/
// NIRC stage 3: level-1 cache evaluation, path-traced residual combination and
// online training of all MLP layers with double-buffered weights and an
// atomic-free shared-memory gradient reduction.

import Scene.HitInfo;
import Scene.RaytracingInline;

Texture2D<float4> gTruth;
Texture2D<float4> gRoughness;
Texture2D<float4> gNormal;
Texture2D<float4> gViewDir;
Texture2D<float4> gPosW;
RWTexture2D<float4> gVisOut;
RWTexture2D<float4> gGuideOut;      ///< guiding distribution: mu.xyz, kappa.
Texture2D<uint4> gVBuffer;
RWStructuredBuffer<float> gMeshFeatures;
RWStructuredBuffer<int> gFeatureGradients;
RWTexture2D<float4> gResidualAccum; ///< rgb = accumulated truth, a = sample count.
RWTexture2D<float4> gCountOut;      ///< debug: r = previous count, g = new count.
RWTexture2D<float4> gCacheVis;      ///< debug: tone-mapped cache estimate.
RWTexture2D<float4> gTruthVis;      ///< debug: tone-mapped accumulated truth.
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
    uint gResidualBudget;
    uint gRelativeLoss;
    uint gHasRoughness;
    uint gHasSpec;
    uint gHasPos;
    uint gFrameSeed;
    float gSampleKappa;
    uint gHasVBuffer;
    uint gFeatureCount;
    float gFeatureLearningRate;
};

static const uint kHidden = 8;
static const uint kInputDim = 9; // uv.xy, roughness, reflection dir.xy, mesh features
static const float kPi = 3.14159265358979323846f;
static const uint kNumParams = kHidden * kInputDim + kHidden + 3 * kHidden + 3;

groupshared float sGrad[kNumParams * 64];

void evalNetwork(float x[kInputDim], out float z[kHidden], out float h[kHidden], out float3 y)
{
    for (uint j = 0; j < kHidden; ++j)
    {
        float v = gWeightsIn[kHidden * kInputDim + j];
        for (uint i = 0; i < kInputDim; ++i)
            v += gWeightsIn[j * kInputDim + i] * x[i];
        z[j] = v;
        h[j] = max(v, 0.f);
    }
    uint o = kHidden * 3 + kHidden;
    y = float3(0.f);
    for (uint j2 = 0; j2 < kHidden; ++j2)
    {
        y.x += gWeightsIn[o + 0 * kHidden + j2] * h[j2];
        y.y += gWeightsIn[o + 1 * kHidden + j2] * h[j2];
        y.z += gWeightsIn[o + 2 * kHidden + j2] * h[j2];
    }
    uint b2 = o + 3 * kHidden;
    y += float3(gWeightsIn[b2], gWeightsIn[b2 + 1], gWeightsIn[b2 + 2]);
    y = max(y, 0.f);
}

float uniform01(uint i, uint salt)
{
    uint h = (i + gFrameSeed * 9781u) * 747796405u + salt * 2891336453u;
    h = ((h >> ((h >> 28) + 4)) ^ h) * 277803737u;
    h = (h >> 22) ^ h;
    return float(h) / 4294967296.0f;
}

float pdfVmf(float3 mu, float kappa, float3 x)
{
    if (kappa == 0.f)
        return 0.25f / kPi;
    return kappa / ((2.f * kPi) * (1.f - exp(-2.f * kappa))) * exp(kappa * (dot(mu, x) - 1.f));
}

float3 sampleVmf(float3 mu, float kappa, float2 u, out float pdf)
{
    const float u1 = max(u.x, 1e-7f);
    const float tmp = 1.f - ((u1 - 1.f) / u1) * exp(-2.f * kappa);
    const float w = clamp(1.f + (log(u1) + log(tmp)) / kappa, -1.f, 1.f);
    const float2 circ = float2(cos(2.f * kPi * u.y), sin(2.f * kPi * u.y)) * sqrt(max(0.f, 1.f - w * w));
    const float3 up = abs(mu.z) < 0.999f ? float3(0.f, 0.f, 1.f) : float3(1.f, 0.f, 0.f);
    const float3 t = normalize(cross(up, mu));
    const float3 b = cross(mu, t);
    const float3 dir = normalize(circ.x * t + circ.y * b + w * mu);
    pdf = pdfVmf(mu, kappa, dir);
    return dir;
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

    for (uint i = t; i < kNumParams * 64; i += 64)
        sGrad[i] = 0.f;
    GroupMemoryBarrierWithGroupSync();

    if (all(tid.xy < gResolution))
    {
        float2 uv = (float2(tid.xy) + 0.5f) / float2(gResolution);
        float x[kInputDim];
        x[0] = uv.x;
        x[1] = uv.y;
        x[2] = gHasRoughness != 0 ? gRoughness[tid.xy].x : 0.5f;
        float3 refl = reflect(normalize(gViewDir[tid.xy].xyz), normalize(gNormal[tid.xy].xyz));
        x[3] = gHasSpec != 0 ? refl.x : 0.f;
        x[4] = gHasSpec != 0 ? refl.y : 0.f;
        // The cache-derived visibility sample is traced after the cache estimate.
        uint hitPrim = 0;
        if (gHasVBuffer != 0)
        {
            HitInfo hit = HitInfo(gVBuffer[tid.xy]);
            hitPrim = hit.getPrimitiveIndex();
            for (uint k = 0; k < 4; ++k)
                x[5 + k] = gMeshFeatures[(hitPrim * 4 + k) % gFeatureCount];
        }
        else
        {
            for (uint k2 = 0; k2 < 4; ++k2)
                x[5 + k2] = 0.f;
        }

        float z[kHidden];
        float h[kHidden];
        float3 cache;
        evalNetwork(x, z, h, cache);
        float3 truth = gHasTruth != 0 ? gTruth[tid.xy].rgb : analyticRadiance(uv);
        if (gHasTruth != 0)
        {
            // Path-traced sample budget: accumulate truth over frames (rgb sum, alpha count).
            float4 prev = gResidualAccum[tid.xy];
            if (prev.a >= float(gResidualBudget))
                prev = float4(0.f, 0.f, 0.f, 0.f);
            float4 cur = float4(prev.rgb + truth, prev.a + 1.f);
            gResidualAccum[tid.xy] = cur;
            gCountOut[tid.xy] = float4(prev.a / 64.f, cur.a / 64.f, 0.f, 1.f);
            truth = cur.rgb / cur.a;
        }
        float3 residual = truth - cache;

        gCacheOut[tid.xy] = float4(cache, 1.f);
        gResidualOut[tid.xy] = float4(residual, 1.f);
        gCacheVis[tid.xy] = float4(cache / (1.f + cache), 1.f);
        gTruthVis[tid.xy] = float4(truth / (1.f + truth), 1.f);
        // Two-Level Monte Carlo: cache estimate + residual estimate.
        gOutput[tid.xy] = float4(cache + residual, 1.f);

        // Guiding distribution exported for the path tracer (mu.xyz, kappa).
        const float lum = dot(cache, float3(0.2126f, 0.7152f, 0.0722f));
        const float3 mu = normalize(cache * 2.f - 1.f + 1e-3f);
        const float kappa = max(10.f * clamp(lum, 0.05f, 1.f), 1e-3f);
        gGuideOut[tid.xy] = float4(mu, kappa);

        if (gHasPos != 0 && gHasSpec != 0)
        {
            const uint idx = tid.x + tid.y * gResolution.x;
            const float3 origin = gPosW[tid.xy].xyz + normalize(gNormal[tid.xy].xyz) * 1e-3f;
            float pdf;
            const float3 dir = sampleVmf(mu, kappa, float2(uniform01(idx, 1), uniform01(idx, 2)), pdf);
            Ray ray = Ray(origin, dir, 0.f, 1e27f);
            SceneRayQuery<0> rayQuery;
            const bool visible = rayQuery.traceVisibilityRay(ray);
            gVisOut[tid.xy] = float4(visible ? 1.f : 0.f, clamp(pdf * 0.1f, 0.f, 1.f), 0.f, 1.f);
        }

        if (gTrain != 0)
        {
            // dL/dy for L = mean((cache - truth)^2).
            float3 err = cache - truth;
            float3 delta = (gRelativeLoss != 0)
                ? 2.f * err / (cache * cache + 1e-3f) / float(gNumPixels)
                : 2.f * err / float(gNumPixels);
            const uint o = kHidden * 3 + kHidden;

            float df0 = 0.f, df1 = 0.f, df2 = 0.f, df3 = 0.f;
            for (uint j = 0; j < kHidden; ++j)
            {
                float dh = gWeightsIn[o + 0 * kHidden + j] * delta.x
                         + gWeightsIn[o + 1 * kHidden + j] * delta.y
                         + gWeightsIn[o + 2 * kHidden + j] * delta.z;
                float dz = (z[j] > 0.f) ? dh : 0.f;
                df0 += dz * gWeightsIn[j * kInputDim + 5];
                df1 += dz * gWeightsIn[j * kInputDim + 6];
                df2 += dz * gWeightsIn[j * kInputDim + 7];
                df3 += dz * gWeightsIn[j * kInputDim + 8];
                for (uint k = 0; k < kInputDim; ++k)
                    sGrad[(j * kInputDim + k) * 64 + t] = dz * x[k];
                sGrad[(kHidden * kInputDim + j) * 64 + t] = dz;
                sGrad[(o + 0 * kHidden + j) * 64 + t] = delta.x * h[j];
                sGrad[(o + 1 * kHidden + j) * 64 + t] = delta.y * h[j];
                sGrad[(o + 2 * kHidden + j) * 64 + t] = delta.z * h[j];
            }
            const uint b2 = o + 3 * kHidden;
            sGrad[(b2 + 0) * 64 + t] = delta.x;
            sGrad[(b2 + 1) * 64 + t] = delta.y;
            sGrad[(b2 + 2) * 64 + t] = delta.z;

            if (gHasVBuffer != 0)
            {
                const int scale = 10000000;
                uint fi = (hitPrim * 4) % gFeatureCount;
                InterlockedAdd(gFeatureGradients[fi + 0], int(df0 * scale));
                InterlockedAdd(gFeatureGradients[fi + 1], int(df1 * scale));
                InterlockedAdd(gFeatureGradients[fi + 2], int(df2 * scale));
                InterlockedAdd(gFeatureGradients[fi + 3], int(df3 * scale));
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Reduce 64 lanes per parameter in shared memory.
    for (uint stride = 32; stride > 0; stride >>= 1)
    {
        for (uint k = t; k < kNumParams * stride; k += 64)
        {
            uint param = k / stride;
            uint lane = k % stride;
            sGrad[param * 64 + lane] += sGrad[param * 64 + lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    const uint groupsX = (gResolution.x + 7) / 8;
    if (t < kNumParams)
        gGroupGradients[(gid.y * groupsX + gid.x) * kNumParams + t] = sGrad[t * 64];
}

groupshared float sSum[kNumParams * 4];

[shader("compute")]
[numthreads(256, 1, 1)]
void update(uint3 gtid : SV_GroupThreadID)
{
    const uint t = gtid.x;

    for (uint i = t; i < kNumParams * 4; i += 256)
        sSum[i] = 0.f;
    GroupMemoryBarrierWithGroupSync();

    // 4 lanes per parameter, each reduces a strided subset of groups.
    const uint param = t % kNumParams;
    const uint lane = t / kNumParams;
    if (t < kNumParams * 4)
    {
        float acc = 0.f;
        for (uint gr = lane; gr < gNumGroups; gr += 4)
            acc += gGroupGradients[gr * kNumParams + param];
        sSum[param * 4 + lane] = acc;
    }
    GroupMemoryBarrierWithGroupSync();

    if (t < kNumParams)
    {
        float sum = 0.f;
        for (uint l = 0; l < 4; ++l)
            sum += sSum[t * 4 + l];
        gWeightsOut[t] = gWeightsIn[t] - gLearningRate * sum;
    }

    for (uint fi = t; fi < gFeatureCount; fi += 256)
    {
        int gi = gFeatureGradients[fi];
        if (gi != 0)
        {
            gMeshFeatures[fi] = max(0.f, gMeshFeatures[fi] - gFeatureLearningRate * float(gi) / 10000000.f);
            gFeatureGradients[fi] = 0;
        }
    }
}
