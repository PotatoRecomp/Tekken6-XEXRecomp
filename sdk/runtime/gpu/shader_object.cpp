#include "gpu/shader_object.h"

#include <cstring>
#include <mutex>
#include <unordered_map>

#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/compiler.h"
#include "gpu/prof.h"

namespace gpu {
namespace {

std::mutex g_shaders_lock;
std::vector<std::unique_ptr<Shader>> g_shaders;
std::unordered_map<uint64_t, std::vector<Shader*>> g_shader_index;

}  // namespace

Shader* NewShader(ShaderStage stage, const uint32_t* code, size_t dwords, std::string& hlsl) {
    uint64_t hash = Hash64(code, dwords * 4);
    uint64_t key = hash ^ (uint64_t(stage) << 63);
    char stg = stage == ShaderStage::Vertex ? 'V' : 'P';
    {
        std::lock_guard lock(g_shaders_lock);
        auto it = g_shader_index.find(key);
        if (it != g_shader_index.end()) {
            for (Shader* existing : it->second) {
                if (existing->stage == stage && existing->code.size() == dwords &&
                    (dwords == 0 || std::memcmp(existing->code.data(), code, dwords * 4) == 0)) {
                    prof::OnShaderCreate(stg, hash, dwords, true);
                    hlsl.clear();
                    return existing;
                }
            }
        }
    }
    auto s = std::make_unique<Shader>();
    s->stage = stage;
    s->code.assign(code, code + dwords);
    s->hash = hash;
    int64_t tr0 = prof::Enabled() ? prof::NowNs() : 0;
    hlsl = TranslateShader(stage, code, dwords, ShaderOptions{}, s->info);
    if (tr0) prof::OnTranslateMs(double(prof::NowNs() - tr0) / 1e6);
    if (s->info.unknown) LOGR("shader: %u instructions not understood", s->info.unknown);
    if (s->info.memexport) LOGR("shader: memory export left out");
    std::lock_guard lock(g_shaders_lock);
    auto& bucket = g_shader_index[key];
    for (Shader* existing : bucket) {
        if (existing->stage == stage && existing->code.size() == dwords &&
            (dwords == 0 || std::memcmp(existing->code.data(), code, dwords * 4) == 0)) {
            prof::OnShaderCreate(stg, hash, dwords, true);
            return existing;
        }
    }
    Shader* raw = s.get();
    g_shaders.push_back(std::move(s));
    bucket.push_back(raw);
    prof::OnShaderCreate(stg, hash, dwords, false);
    return raw;
}

void ForEachShader(const std::function<void(Shader&, const std::string& hlsl)>& f) {
    std::vector<Shader*> snapshot;
    {
        std::lock_guard lock(g_shaders_lock);
        snapshot.reserve(g_shaders.size());
        for (const std::unique_ptr<Shader>& s : g_shaders) snapshot.push_back(s.get());
    }
    for (Shader* s : snapshot) {
        ShaderInfo info;
        f(*s, TranslateShader(s->stage, s->code.data(), s->code.size(), ShaderOptions{}, info));
    }
}

Shader* Backend::CreateShader(ShaderStage stage, const uint32_t* code, size_t dwords) {
    std::string hlsl;
    Shader* s = NewShader(stage, code, dwords, hlsl);
    Adopt(*s, hlsl);
    return s;
}

}  // namespace gpu
