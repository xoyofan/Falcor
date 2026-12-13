add_plugin(PathTracer)

# Core library so other plugins (e.g. NeuralIncidentRadianceCache) can subclass PathTracer.
add_library(PathTracerCore STATIC
    PathTracer.cpp
    PathTracer.h
)
target_link_libraries(PathTracerCore
    PUBLIC
        Falcor
    PRIVATE
        ReSTIRPathTracing
        LightTileResampling
)
target_include_directories(PathTracerCore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_sources(PathTracer PRIVATE
    PathTracerPlugin.cpp
    ColorType.slang
    GeneratePaths.cs.slang
    GuideData.slang
    LoadShadingData.slang
    NRDHelpers.slang
    Params.slang
    PathState.slang
    PathTracer.slang
    PathTracerNRD.slang
    PathTracerUtils.slang
    ReflectTypes.cs.slang
    ResolvePass.cs.slang
    ResolveReSTIRPTPass.cs.slang
    ReSTIRPTData.slang
    LightTileRISHelper.slang
    StaticParams.slang
    TracePass.rt.slang
    TracePassMinimalPayload.rt.slang
    NIRCCache.cs.slang
    NIRCTrain.cs.slang
)

target_copy_shaders(PathTracer RenderPasses/PathTracer)

target_source_group(PathTracer "RenderPasses")

target_link_libraries(PathTracer
    PRIVATE
        PathTracerCore
        ReSTIRPathTracing
        LightTileResampling
)
