#pragma once
#include <cstdint>
#include <vector>

#include "gpu/shaders.h"

namespace gpu::manifest {

struct PrebuildStatus {
    uint32_t done = 0;
    uint32_t total = 0;
    bool active = false;
};

void Record(ShaderStage stage, const std::vector<uint32_t>& code, uint64_t code_hash, const ShaderOptions& opt);
void StartPrebuild(ShaderTarget target);
int PrebuildSync(ShaderTarget target);
PrebuildStatus Status();
size_t Count();

}  // namespace gpu::manifest
