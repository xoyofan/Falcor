add_plugin(NeuralIncidentRadianceCache)

target_sources(NeuralIncidentRadianceCache PRIVATE
    NeuralIncidentRadianceCache.cpp
    NeuralIncidentRadianceCache.h
)

target_source_group(NeuralIncidentRadianceCache "RenderPasses")
