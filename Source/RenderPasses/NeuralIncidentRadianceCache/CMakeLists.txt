add_plugin(NeuralIncidentRadianceCache)

target_sources(NeuralIncidentRadianceCache PRIVATE
    NeuralIncidentRadianceCache.cpp
    NeuralIncidentRadianceCache.h
    NIRCCache.cs.slang
    NIRCSample.cs.slang
)

target_copy_shaders(NeuralIncidentRadianceCache RenderPasses/NeuralIncidentRadianceCache)

target_source_group(NeuralIncidentRadianceCache "RenderPasses")
