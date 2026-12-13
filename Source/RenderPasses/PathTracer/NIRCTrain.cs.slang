struct NIRCSample { float3 posW; float3 wo; float3 thp; float3 normal; };
StructuredBuffer<NIRCSample> gSamples;
StructuredBuffer<uint> gSampleCount;
RWStructuredBuffer<float> gWeights;
RWStructuredBuffer<int> gGradFixed;
cbuffer Params { float3 gBbMin; float gLr; float3 gBbMax; };
[shader("compute")][numthreads(128,1,1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= gSampleCount[0]) return;
    NIRCSample s = gSamples[idx];
    float3 nrm = normalize(s.normal);
    float3 p = (s.posW - gBbMin) / max(gBbMax - gBbMin, 1e-6f) * 2.f - 1.f;
    float x[6] = {p.x, p.y, p.z, nrm.x, nrm.y, nrm.z};
    float muRaw[3] = {0.f,0.f,0.f}; float kr = 0.f; float ar = 0.f;
    for (uint k = 0; k < 3; ++k) {
        for (uint i = 0; i < 6; ++i) muRaw[k] += gWeights[k*6+i]*x[i];
        muRaw[k] += gWeights[30+k];
    }
    for (uint i2 = 0; i2 < 6; ++i2) { kr += gWeights[18+i2]*x[i2]; ar += gWeights[24+i2]*x[i2]; }
    kr += gWeights[33]; ar += gWeights[34];
    float3 mu = normalize(float3(muRaw[0], muRaw[1], muRaw[2]) + 1e-6f);
    float kappa = max(kr,0.f)*max(kr,0.f) + 0.1f;
    float A = max(ar,0.f)*max(ar,0.f);
    float3 wo = normalize(s.wo);
    float w = max(dot(s.thp, float3(0.3333f)), 1e-4f);
    float dotv = dot(mu, wo);
    float dlc = 1.f/kappa - 2.f/(exp(2.f*kappa)-1.f);
    float3 dMu = -w*kappa*wo;
    float dK = -w*(dlc + dotv - 1.f);
    float dA = 2.f*(A - w);
    float3 dRaw = (dMu - mu*dot(mu,dMu)) / max(length(float3(muRaw[0],muRaw[1],muRaw[2])),1e-6f);
    float dKr = dK*2.f*max(kr,0.f);
    float dAr = dA*2.f*max(ar,0.f);
    float d[5] = {dRaw.x, dRaw.y, dRaw.z, dKr, dAr};
    const int sc = 1000000;
    for (uint o = 0; o < 5; ++o) {
        for (uint j = 0; j < 6; ++j) InterlockedAdd(gGradFixed[o*6+j], int(d[o]*x[j]*sc));
        InterlockedAdd(gGradFixed[30+o], int(d[o]*sc));
    }
}
[shader("compute")][numthreads(35,1,1)]
void update(uint3 tid: SV_DispatchThreadID)
{
    uint i = tid.x;
    gWeights[i] -= gLr * float(gGradFixed[i]) / 1000000.f;
    gGradFixed[i] = 0;
}
