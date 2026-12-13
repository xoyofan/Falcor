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
#pragma once

#include "Falcor.h"
#include "RenderGraph/RenderPass.h"

using namespace Falcor;

/**
 * Neural Incident Radiance Cache (NIRC) pass.
 *
 * This is the Falcor 9 skeleton of the Two-Level Monte Carlo estimator ported
 * from the Falcor 4.4 research implementation (IVD_NIRC):
 *
 *   Level 1 (cache estimate):    neural network g_theta(x) integrates incident radiance
 *   Level 2 (residual estimate): path tracing samples f(y) - g_theta(y) to remove the bias
 *   Final estimate:              cache + residual
 *
 * Data-flow mapping from Falcor 4.4 to Falcor 9:
 *
 *   4.4 (DummyNeuralNetwork)                9.0 (this pass)
 *   ------------------------------------------------------------------
 *   Texture::SharedPtr / Buffer::SharedPtr  -> ref<Texture> / ref<Buffer>
 *   RtProgram + RtProgramVars              -> RaytracingProgram/ComputePass + pVars (planned)
 *   DummyNeuralNetwork.dll plugin          -> NeuralIncidentRadianceCache.dll plugin
 *   tiny-cuda-nn NNLaplacian (CUDA)         -> NEURAL_CACHE backend (planned)
 *   GpuFence / cuda events                 -> GpuFence (planned)
 *   mTrainFrameCounter / intervals         -> NIRCSettings::trainInterval
 *
 * The skeleton compiles and runs a clear pass; the cache, training and residual
 * stages are marked TODO and will be filled in incrementally.
 */
class NeuralIncidentRadianceCache : public RenderPass
{
public:
    FALCOR_PLUGIN_CLASS(
        NeuralIncidentRadianceCache,
        "NeuralIncidentRadianceCache",
        "Neural Incident Radiance Cache with a Two-Level Monte Carlo estimator."
    );

    static ref<NeuralIncidentRadianceCache> create(ref<Device> pDevice, const Properties& props)
    {
        return make_ref<NeuralIncidentRadianceCache>(pDevice, props);
    }

    NeuralIncidentRadianceCache(ref<Device> pDevice, const Properties& props);

    virtual Properties getProperties() const override;
    virtual RenderPassReflection reflect(const CompileData& compileData) override;
    virtual void setScene(RenderContext* pRenderContext, const ref<Scene>& pScene) override;
    virtual void compile(RenderContext* pRenderContext, const CompileData& compileData) override;
    virtual void execute(RenderContext* pRenderContext, const RenderData& renderData) override;
    virtual void renderUI(Gui::Widgets& widget) override;

    /** Settings of the Two-Level MC estimator. */
    struct Settings
    {
        bool enabled = true;          ///< Enable the neural cache (disable for plain path tracing).
        uint32_t cacheSamples = 1;     ///< Samples used for the cache integral (level 1).
        uint32_t residualSamples = 1;  ///< Samples used for the residual integral (level 2).
        uint32_t trainInterval = 2;    ///< Train the cache every N frames.
        uint32_t trainBatchSize = 16384;
        float learningRate = 1e-3f;
        bool relativeLoss = false; ///< Use a relative (normalized) training loss.
    };

    Settings getSettings() const { return mSettings; }
    void setSettings(const Settings& settings) { mSettings = settings; }

private:
    void parseProperties(const Properties& props);
    void createWeights();
    void runVmfGpuTest(RenderContext* pRenderContext);

    Settings mSettings;

    ref<ComputePass> mpCachePass;
    ref<ComputePass> mpUpdatePass;
    ref<Buffer> mWeights[2]; ///< Double-buffered cache weights.
    uint32_t mCurrentWeights = 0;
    ref<Buffer> mGroupGradients;
    uint32_t mGroupCount = 0;
    ref<Texture> mInternalCache;
    ref<Texture> mInternalResidual;
    ref<Texture> mInternalTruth;
    ref<Texture> mInternalRoughness;
    ref<Texture> mInternalNormal;
    ref<Texture> mInternalView;
    ref<Texture> mInternalPosW;
    ref<Texture> mInternalVisOut;
    ref<Texture> mInternalGuide;
    ref<Texture> mInternalVBuffer;
    ref<Buffer> mMeshFeatures;
    ref<Buffer> mFeatureGradients;
    ref<ComputePass> mpVmfTestPass;
    ref<Buffer> mVmfHistogram;
    ref<Buffer> mVmfReadback;
    ref<Scene> mpScene;
    ref<Texture> mInternalCount;
    ref<Texture> mInternalCacheVis;
    ref<Texture> mInternalTruthVis;
    ref<Texture> mResidualAccum; ///< rgb = accumulated path-traced truth, a = sample count.
    bool mResetResidual = false;
    float mLrDecay = 1.f; ///< Per-frame learning-rate decay (from FALCOR_LR_DECAY).

    // Two-Level MC resources (populated once the shaders are added).
    ref<Texture> mCacheEstimate;    ///< Level 1 output g_theta(x).
    ref<Texture> mResidualEstimate; ///< Level 2 output f(y) - g_theta(y).
    ref<Buffer> mTrainingSamples;   ///< Packed (position, direction, radiance, normal).
    ref<Buffer> mTrainingCounter;   ///< Atomic sample count written by the path tracer.
    uint32_t mTrainFrameCounter = 0;
};
