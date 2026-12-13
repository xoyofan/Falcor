#include "PathTracer.h"

extern "C" FALCOR_API_EXPORT void registerPlugin(Falcor::PluginRegistry& registry)
{
    registry.registerClass<RenderPass, PathTracer>();
    ScriptBindings::registerBinding(PathTracer::registerBindings);
    ScriptBindings::registerBinding(ReSTIRPathTracing::scriptBindings);
}
