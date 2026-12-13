/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/
#include "NeuralIncidentRadianceCache.h"

#include <vector>

namespace
{
const char kInputVBuffer[] = "vbuffer";
const char kInputTruth[] = "truth";
const char kInputRoughness[] = "roughness";
const char kInputNormal[] = "normalW";
const char kInputView[] = "viewW";
const char kInputPosW[] = "posW";
const char kOutputVis[] = "visOut";
const char kOutputGuide[] = "guideParams";
const char kOutputColor[] = "color";
const char kOutputCache[] = "cache";
const char kOutputResidual[] = "residual";
const char kOutputCount[] = "debugCount";
const char kOutputCacheVis[] = "cacheVis";
const char kOutputTruthVis[] = "truthVis";

const char kEnabled[] = "enabled";
const char kCacheSamples[] = "cacheSamples";
const char kResidualSamples[] = "residualSamples";
const char kTrainInterval[] = "trainInterval";
const char kTrainBatchSize[] = "trainBatchSize";
const char kLearningRate[] = "learningRate";
const char kRelativeLoss[] = "relativeLoss";

constexpr uint32_t kHiddenSize = 8;
constexpr uint32_t kWeightCount = kHiddenSize * 9 + kHiddenSize + 3 * kHiddenSize + 3;
constexpr uint32_t kMeshFeatureCount = 4096;

void regNIRCPass(pybind11::module& m)
{
    pybind11::class_<NeuralIncidentRadianceCache, RenderPass, ref<NeuralIncidentRadianceCache>> pass(
        m,
        "NeuralIncidentRadianceCache"
    );
    pass.def_property(
        "enabled",
        [](const NeuralIncidentRadianceCache& self) { return self.getSettings().enabled; },
        [](NeuralIncidentRadianceCache& self, bool value) {
            auto s = self.getSettings();
            s.enabled = value;
            self.setSettings(s);
        }
    );
}
} // namespace

extern "C" FALCOR_API_EXPORT void registerPlugin(Falcor::PluginRegistry& registry)
{
    registry.registerClass<RenderPass, NeuralIncidentRadianceCache>();
    ScriptBindings::registerBinding(regNIRCPass);
}

NeuralIncidentRadianceCache::NeuralIncidentRadianceCache(ref<Device> pDevice, const Properties& props) : RenderPass(pDevice)
{
    parseProperties(props);
    if (const char* s = std::getenv("FALCOR_RELATIVE_LOSS"))
        mSettings.relativeLoss = std::atoi(s) != 0;
    if (const char* s = std::getenv("FALCOR_LR_DECAY"))
        mLrDecay = (float)std::atof(s);
    createWeights();
}

void NeuralIncidentRadianceCache::createWeights()
{
    // Deterministic small weights: W1 (8x3), b1 (8), W2 (3x8), b2 (3).
    std::vector<float> weights(kWeightCount);
    uint32_t seed = 12345u;
    for (auto& w : weights)
    {
        seed = seed * 1664525u + 1013904223u;
        w = (float(seed >> 8) / float(1u << 24) - 0.5f) * 0.5f;
    }
    mWeights[0] = mpDevice->createStructuredBuffer(
        sizeof(float), kWeightCount,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
        MemoryType::DeviceLocal, weights.data());
    mWeights[1] = mpDevice->createStructuredBuffer(
        sizeof(float), kWeightCount,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
        MemoryType::DeviceLocal, weights.data());

    // Fixed mesh-surface features (GATE-style encoding; the features are not trained yet).
    std::vector<float> features(kMeshFeatureCount * 4);
    uint32_t s = 777u;
    for (auto& v : features)
    {
        s = s * 1664525u + 1013904223u;
        v = float(s >> 8) / float(1u << 24);
    }
    mMeshFeatures = mpDevice->createStructuredBuffer(
        sizeof(float), kMeshFeatureCount * 4,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
        MemoryType::DeviceLocal, features.data());
    std::vector<int> zeroGradients(kMeshFeatureCount * 4, 0);
    mFeatureGradients = mpDevice->createStructuredBuffer(
        sizeof(int), kMeshFeatureCount * 4,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
        MemoryType::DeviceLocal, zeroGradients.data());
}

void NeuralIncidentRadianceCache::runVmfGpuTest(RenderContext* pRenderContext)
{
    constexpr uint32_t kBins = 64;
    constexpr uint32_t kSamples = 65536;
    if (!mpVmfTestPass)
        mpVmfTestPass = ComputePass::create(
            mpDevice, "RenderPasses/NeuralIncidentRadianceCache/NIRCSample.cs.slang", "main");
    std::vector<uint32_t> zeros(kBins, 0);
    mVmfHistogram = mpDevice->createStructuredBuffer(
        sizeof(uint32_t), kBins,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
        MemoryType::DeviceLocal, zeros.data());
    mVmfReadback = mpDevice->createStructuredBuffer(
        sizeof(uint32_t), kBins, ResourceBindFlags::None, MemoryType::ReadBack, nullptr);
    float kappa = 5.f;
    if (const char* s = std::getenv("FALCOR_VMF_KAPPA"))
        kappa = (float)std::atof(s);

    auto var = mpVmfTestPass->getRootVar();
    var["gHistogram"] = mVmfHistogram;
    var["Params"]["gMu"] = float3(0.379f, -0.506f, 0.632f);
    var["Params"]["gKappa"] = kappa;
    var["Params"]["gNumSamples"] = kSamples;
    var["Params"]["gSeed"] = 1234u;
    var["Params"]["gNumBins"] = kBins;
    mpVmfTestPass->execute(pRenderContext, uint3(kSamples, 1, 1));

    pRenderContext->copyResource(mVmfReadback.get(), mVmfHistogram.get());
    pRenderContext->submit(true);
    const uint32_t* hist = (const uint32_t*)mVmfReadback->map();
    const double eK = std::exp(double(kappa));
    const double eNegK = std::exp(-double(kappa));
    auto cdf = [&](double w) { return (std::exp(kappa * w) - eNegK) / (eK - eNegK); };
    double chi2 = 0.0;
    uint32_t total = 0;
    for (uint32_t b = 0; b < kBins; ++b)
    {
        const double w0 = -1.0 + 2.0 * b / kBins;
        const double w1 = -1.0 + 2.0 * (b + 1) / kBins;
        const double expected = double(kSamples) * (cdf(w1) - cdf(w0));
        const double diff = double(hist[b]) - expected;
        chi2 += diff * diff / expected;
        total += hist[b];
    }
    mVmfReadback->unmap();
    logInfo("vMF GPU test: kappa={} samples={} chi2={} dof={}", kappa, total, chi2, kBins - 1);
}

void NeuralIncidentRadianceCache::parseProperties(const Properties& props)
{
    for (const auto& [key, value] : props)
    {
        if (key == kEnabled)
            mSettings.enabled = value;
        else if (key == kCacheSamples)
            mSettings.cacheSamples = value;
        else if (key == kResidualSamples)
            mSettings.residualSamples = value;
        else if (key == kTrainInterval)
            mSettings.trainInterval = value;
        else if (key == kTrainBatchSize)
            mSettings.trainBatchSize = value;
        else if (key == kLearningRate)
            mSettings.learningRate = value;
        else if (key == kRelativeLoss)
            mSettings.relativeLoss = value;
        else
            logWarning("Unknown property '{}' in a NeuralIncidentRadianceCache properties.", key);
    }
}

Properties NeuralIncidentRadianceCache::getProperties() const
{
    Properties props;
    props[kEnabled] = mSettings.enabled;
    props[kCacheSamples] = mSettings.cacheSamples;
    props[kResidualSamples] = mSettings.residualSamples;
    props[kTrainInterval] = mSettings.trainInterval;
    props[kTrainBatchSize] = mSettings.trainBatchSize;
    props[kLearningRate] = mSettings.learningRate;
    props[kRelativeLoss] = mSettings.relativeLoss;
    return props;
}

RenderPassReflection NeuralIncidentRadianceCache::reflect(const CompileData& compileData)
{
    RenderPassReflection r;
    // V-buffer is optional so the pass can run standalone while the cache stages are being ported.
    r.addInput(kInputVBuffer, "V-buffer from a GBuffer/VBuffer pass (optional)")
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addInput(kInputTruth, "Path-traced radiance used as the ground truth for the residual (optional)")
        .format(ResourceFormat::RGBA32Float)
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addInput(kInputRoughness, "Roughness (x) used as an extra cache input (optional)")
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addInput(kInputNormal, "World-space normal used for the reflection direction (optional)")
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addInput(kInputView, "View direction used for the reflection direction (optional)")
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addInput(kInputPosW, "World position used to trace cache-sampled visibility rays (optional)")
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addOutput(kOutputVis, "Debug: cache-sampled visibility (r) and pdf (g)")
        .format(ResourceFormat::RGBA8Unorm)
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addOutput(kOutputGuide, "Guiding distribution (mu.xyz, kappa) for the path tracer")
        .format(ResourceFormat::RGBA32Float)
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addOutput(kOutputColor, "Two-Level MC estimate (cache + residual)").format(ResourceFormat::RGBA32Float);
    r.addOutput(kOutputCache, "Level 1 neural cache estimate g_theta(x)")
        .format(ResourceFormat::RGBA32Float)
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addOutput(kOutputResidual, "Level 2 residual estimate f(y) - g_theta(y)")
        .format(ResourceFormat::RGBA32Float)
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addOutput(kOutputCount, "Debug: residual accumulation count (r = prev, g = new)")
        .format(ResourceFormat::RGBA8Unorm)
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addOutput(kOutputCacheVis, "Debug: tone-mapped cache estimate")
        .format(ResourceFormat::RGBA8Unorm)
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addOutput(kOutputTruthVis, "Debug: tone-mapped accumulated truth")
        .format(ResourceFormat::RGBA8Unorm)
        .flags(RenderPassReflection::Field::Flags::Optional);
    return r;
}

void NeuralIncidentRadianceCache::setScene(RenderContext* pRenderContext, const ref<Scene>& pScene)
{
    mpScene = pScene;
    // Hit-info packing depends on the scene, so the programs are rebuilt lazily.
    mpCachePass = nullptr;
    mpUpdatePass = nullptr;
}

void NeuralIncidentRadianceCache::compile(RenderContext* pRenderContext, const CompileData& compileData)
{
    // Programs are created lazily in execute() once the scene (hit-info defines) is known.
}

void NeuralIncidentRadianceCache::execute(RenderContext* pRenderContext, const RenderData& renderData)
{
    static uint32_t sVmfTestFrame = 0;
    if (std::getenv("FALCOR_VMF_GPU_TEST") && sVmfTestFrame++ == 1)
    {
        runVmfGpuTest(pRenderContext);
        return;
    }
    const auto& pColor = renderData.getTexture(kOutputColor);
    if (!pColor)
        return;

    if (!mpCachePass)
    {
        DefineList defines;
        if (mpScene)
            defines.add(mpScene->getSceneDefines());
        mpCachePass = ComputePass::create(
            mpDevice, "RenderPasses/NeuralIncidentRadianceCache/NIRCCache.cs.slang", "main", defines);
        mpUpdatePass = ComputePass::create(
            mpDevice, "RenderPasses/NeuralIncidentRadianceCache/NIRCCache.cs.slang", "update", defines);
    }

    const uint32_t width = pColor->getWidth();
    const uint32_t height = pColor->getHeight();

    ref<Texture> pCache = renderData.getTexture(kOutputCache);
    if (!pCache)
    {
        if (!mInternalCache || mInternalCache->getWidth() != width || mInternalCache->getHeight() != height)
            mInternalCache = mpDevice->createTexture2D(
                width, height, ResourceFormat::RGBA32Float, 1, 1, nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        pCache = mInternalCache;
    }
    ref<Texture> pResidual = renderData.getTexture(kOutputResidual);
    if (!pResidual)
    {
        if (!mInternalResidual || mInternalResidual->getWidth() != width || mInternalResidual->getHeight() != height)
            mInternalResidual = mpDevice->createTexture2D(
                width, height, ResourceFormat::RGBA32Float, 1, 1, nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        pResidual = mInternalResidual;
    }
    if (!mResidualAccum || mResidualAccum->getWidth() != width || mResidualAccum->getHeight() != height)
    {
        mResidualAccum = mpDevice->createTexture2D(
            width, height, ResourceFormat::RGBA32Float, 1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        mResetResidual = true;
    }
    if (mResetResidual)
    {
        pRenderContext->clearTexture(mResidualAccum.get());
        mResetResidual = false;
    }
    ref<Texture> pCount = renderData.getTexture(kOutputCount);
    if (!pCount)
    {
        if (!mInternalCount || mInternalCount->getWidth() != width || mInternalCount->getHeight() != height)
            mInternalCount = mpDevice->createTexture2D(
                width, height, ResourceFormat::RGBA8Unorm, 1, 1, nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        pCount = mInternalCount;
    }
    ref<Texture> pCacheVis = renderData.getTexture(kOutputCacheVis);
    if (!pCacheVis)
    {
        if (!mInternalCacheVis || mInternalCacheVis->getWidth() != width || mInternalCacheVis->getHeight() != height)
            mInternalCacheVis = mpDevice->createTexture2D(
                width, height, ResourceFormat::RGBA8Unorm, 1, 1, nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        pCacheVis = mInternalCacheVis;
    }
    ref<Texture> pTruthVis = renderData.getTexture(kOutputTruthVis);
    if (!pTruthVis)
    {
        if (!mInternalTruthVis || mInternalTruthVis->getWidth() != width || mInternalTruthVis->getHeight() != height)
            mInternalTruthVis = mpDevice->createTexture2D(
                width, height, ResourceFormat::RGBA8Unorm, 1, 1, nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        pTruthVis = mInternalTruthVis;
    }

    ref<Texture> pVBuffer = renderData.getTexture(kInputVBuffer);
    if (!pVBuffer)
    {
        if (!mInternalVBuffer)
            mInternalVBuffer = mpDevice->createTexture2D(1, 1, ResourceFormat::RGBA32Uint);
        pVBuffer = mInternalVBuffer;
    }
    ref<Texture> pPosW = renderData.getTexture(kInputPosW);
    if (!pPosW)
    {
        if (!mInternalPosW)
            mInternalPosW = mpDevice->createTexture2D(1, 1, ResourceFormat::RGBA32Float);
        pPosW = mInternalPosW;
    }
    ref<Texture> pVisOut = renderData.getTexture(kOutputVis);
    if (!pVisOut)
    {
        if (!mInternalVisOut)
            mInternalVisOut = mpDevice->createTexture2D(
                1, 1, ResourceFormat::RGBA8Unorm, 1, 1, nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        pVisOut = mInternalVisOut;
    }
    ref<Texture> pGuide = renderData.getTexture(kOutputGuide);
    if (!pGuide)
    {
        if (!mInternalGuide || mInternalGuide->getWidth() != width || mInternalGuide->getHeight() != height)
            mInternalGuide = mpDevice->createTexture2D(
                width, height, ResourceFormat::RGBA32Float, 1, 1, nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        pGuide = mInternalGuide;
    }
    ref<Texture> pTruth = renderData.getTexture(kInputTruth);
    if (!pTruth)
    {
        if (!mInternalTruth)
            mInternalTruth = mpDevice->createTexture2D(1, 1, ResourceFormat::RGBA32Float);
        pTruth = mInternalTruth;
    }
    ref<Texture> pRoughness = renderData.getTexture(kInputRoughness);
    if (!pRoughness)
    {
        if (!mInternalRoughness)
            mInternalRoughness = mpDevice->createTexture2D(1, 1, ResourceFormat::RGBA32Float);
        pRoughness = mInternalRoughness;
    }
    ref<Texture> pNormal = renderData.getTexture(kInputNormal);
    if (!pNormal)
    {
        if (!mInternalNormal)
            mInternalNormal = mpDevice->createTexture2D(1, 1, ResourceFormat::RGBA32Float);
        pNormal = mInternalNormal;
    }
    ref<Texture> pView = renderData.getTexture(kInputView);
    if (!pView)
    {
        if (!mInternalView)
            mInternalView = mpDevice->createTexture2D(1, 1, ResourceFormat::RGBA32Float);
        pView = mInternalView;
    }

    const bool training = mSettings.enabled && (mTrainFrameCounter % mSettings.trainInterval) == 0;
    const float lr = mSettings.learningRate * std::pow(mLrDecay, float(mTrainFrameCounter));
    const uint32_t nextWeights = 1 - mCurrentWeights;

    const uint32_t groupsX = (width + 7) / 8;
    const uint32_t groupsY = (height + 7) / 8;
    const uint32_t groupCount = groupsX * groupsY;
    if (!mGroupGradients || mGroupCount != groupCount)
    {
        mGroupCount = groupCount;
        mGroupGradients = mpDevice->createStructuredBuffer(
            sizeof(float), kWeightCount * groupCount,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
            MemoryType::DeviceLocal, nullptr);
    }

    auto var = mpCachePass->getRootVar();
    var["gOutput"] = pColor;
    var["gCacheOut"] = pCache;
    var["gResidualOut"] = pResidual;
    var["gTruth"] = pTruth;
    var["gRoughness"] = pRoughness;
    var["gNormal"] = pNormal;
    var["gViewDir"] = pView;
    var["gVBuffer"] = pVBuffer;
    var["gMeshFeatures"] = mMeshFeatures;
    var["gFeatureGradients"] = mFeatureGradients;
    var["gPosW"] = pPosW;
    var["gVisOut"] = pVisOut;
    var["gGuideOut"] = pGuide;
    var["gResidualAccum"] = mResidualAccum;
    var["gCountOut"] = pCount;
    var["gCacheVis"] = pCacheVis;
    var["gTruthVis"] = pTruthVis;
    var["gWeightsIn"] = mWeights[mCurrentWeights];
    var["gWeightsOut"] = mWeights[nextWeights];
    var["gGroupGradients"] = mGroupGradients;
    var["Params"]["gResolution"] = uint2(width, height);
    var["Params"]["gHiddenSize"] = kHiddenSize;
    var["Params"]["gLearningRate"] = lr;
    var["Params"]["gTrain"] = training ? 1u : 0u;
    var["Params"]["gHasTruth"] = renderData.getTexture(kInputTruth) ? 1u : 0u;
    var["Params"]["gNumPixels"] = width * height;
    var["Params"]["gNumGroups"] = groupCount;
    var["Params"]["gResidualBudget"] = std::max(1u, mSettings.residualSamples);
    var["Params"]["gRelativeLoss"] = mSettings.relativeLoss ? 1u : 0u;
    var["Params"]["gHasRoughness"] = renderData.getTexture(kInputRoughness) ? 1u : 0u;
    var["Params"]["gHasSpec"] = (renderData.getTexture(kInputNormal) && renderData.getTexture(kInputView)) ? 1u : 0u;
    var["Params"]["gHasVBuffer"] = renderData.getTexture(kInputVBuffer) ? 1u : 0u;
    var["Params"]["gFeatureCount"] = kMeshFeatureCount * 4;
    var["Params"]["gFeatureLearningRate"] = lr;
    var["Params"]["gHasPos"] = renderData.getTexture(kInputPosW) ? 1u : 0u;
    var["Params"]["gFrameSeed"] = mTrainFrameCounter;
    var["Params"]["gSampleKappa"] = 10.f;
    if (mpScene)
        mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
    mpCachePass->execute(pRenderContext, uint3(width, height, 1));

    if (training)
    {
        auto up = mpUpdatePass->getRootVar();
        up["gWeightsIn"] = mWeights[mCurrentWeights];
        up["gWeightsOut"] = mWeights[nextWeights];
        up["gGroupGradients"] = mGroupGradients;
        up["Params"]["gLearningRate"] = lr;
        up["Params"]["gNumGroups"] = groupCount;
        up["gMeshFeatures"] = mMeshFeatures;
        up["gFeatureGradients"] = mFeatureGradients;
        up["Params"]["gFeatureCount"] = kMeshFeatureCount * 4;
        up["Params"]["gFeatureLearningRate"] = lr;
        mpUpdatePass->execute(pRenderContext, uint3(1, 1, 1));
        mCurrentWeights = nextWeights;
    }
    mTrainFrameCounter++;
}

void NeuralIncidentRadianceCache::renderUI(Gui::Widgets& widget)
{
    widget.checkbox("Enabled", mSettings.enabled);
    widget.checkbox("Train", mSettings.enabled); // TODO: separate training toggle once the cache exists.
    if (mSettings.enabled)
    {
        widget.slider("Cache samples", mSettings.cacheSamples, 1u, 64u);
        widget.slider("Residual samples", mSettings.residualSamples, 1u, 64u);
        if (widget.button("Reset residual accumulation"))
            mResetResidual = true;
        widget.slider("Train interval", mSettings.trainInterval, 1u, 8u);
        widget.slider("Train batch size", mSettings.trainBatchSize, 1024u, 65536u);
        widget.slider("Learning rate", mSettings.learningRate, 1e-5f, 1e-1f);
        widget.checkbox("Relative loss", mSettings.relativeLoss);
    }
    widget.text("Frames seen: " + std::to_string(mTrainFrameCounter));
}
