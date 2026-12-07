#pragma once
#include <cstdint>
#include <vector>

#include "gpu/shaders.h"

namespace gpu {

bool EmitDxbc(ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& opt, ShaderInfo& info,
              ShaderTarget target, std::vector<uint8_t>& out);

}  // namespace gpu
