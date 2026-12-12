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

namespace
{
const char kInputVBuffer[] = "vbuffer";
const char kOutputColor[] = "color";

const char kEnabled[] = "enabled";
const char kCacheSamples[] = "cacheSamples";
const char kResidualSamples[] = "residualSamples";
const char kTrainInterval[] = "trainInterval";
const char kTrainBatchSize[] = "trainBatchSize";
const char kLearningRate[] = "learningRate";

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
    return props;
}

RenderPassReflection NeuralIncidentRadianceCache::reflect(const CompileData& compileData)
{
    RenderPassReflection r;
    // V-buffer is optional so the pass can run standalone while the cache stages are being ported.
    r.addInput(kInputVBuffer, "V-buffer from a GBuffer/VBuffer pass (optional)")
        .flags(RenderPassReflection::Field::Flags::Optional);
    r.addOutput(kOutputColor, "Two-Level MC estimate (cache + residual)").format(ResourceFormat::RGBA32Float);
    return r;
}

void NeuralIncidentRadianceCache::compile(RenderContext* pRenderContext, const CompileData& compileData)
{
    // TODO(Phase 4): create the cache inference, training and residual compute/raytracing programs here.
    //   - level 1: neural cache evaluation g_theta(x)
    //   - level 2: residual path tracing f(y) - g_theta(y)
    //   - training sample collection and model double buffering
}

void NeuralIncidentRadianceCache::execute(RenderContext* pRenderContext, const RenderData& renderData)
{
    const auto& pColor = renderData.getTexture(kOutputColor);
    if (!pColor)
        return;

    // TODO(Phase 4): replace the clear with the Two-Level MC estimator:
    //   1. gather cache samples and evaluate g_theta(x)
    //   2. trace residual paths and evaluate f(y) - g_theta(y)
    //   3. combine into the output and push training samples
    if (const auto& pVBuffer = renderData.getTexture(kInputVBuffer))
    {
        mTrainFrameCounter++;
    }

    pRenderContext->clearTexture(pColor.get(), float4(0.f, 0.f, 0.f, 1.f));
}

void NeuralIncidentRadianceCache::renderUI(Gui::Widgets& widget)
{
    widget.checkbox("Enabled", mSettings.enabled);
    widget.checkbox("Train", mSettings.enabled); // TODO: separate training toggle once the cache exists.
    if (mSettings.enabled)
    {
        widget.slider("Cache samples", mSettings.cacheSamples, 1u, 64u);
        widget.slider("Residual samples", mSettings.residualSamples, 1u, 64u);
        widget.slider("Train interval", mSettings.trainInterval, 1u, 8u);
        widget.slider("Train batch size", mSettings.trainBatchSize, 1024u, 65536u);
        widget.slider("Learning rate", mSettings.learningRate, 1e-5f, 1e-1f);
    }
    widget.text("Frames seen: " + std::to_string(mTrainFrameCounter));
}
