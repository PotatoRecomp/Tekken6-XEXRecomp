#pragma once
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace gpu::prof {

inline int Level() {
    static const int level = [] {
        const char* v = std::getenv("XEX_PROF");
        if (!v || !v[0]) return 0;
        int n = std::atoi(v);
        return n > 0 ? n : 1;
    }();
    return level;
}

inline bool Enabled() { return Level() > 0; }
inline bool Trace() { return Level() >= 2; }

inline const char* DumpDir() {
    static const std::string dir = [] {
        const char* v = std::getenv("XEX_PROF_DUMP");
        return v && v[0] ? std::string(v) : std::string();
    }();
    return dir.empty() ? nullptr : dir.c_str();
}

inline bool DumpEnabled() { return DumpDir() != nullptr; }

inline int64_t NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void DumpHlsl(char stage, uint64_t hash, const std::string& hlsl);

void OnPresent();
void OnDraw();
void OnSkipShader();
void OnSkipPipeline();
void OnHybridWait(double ms);
void OnRenderIdleNs(int64_t ns);

void OnShaderCreate(char stage, uint64_t hash, size_t dwords, bool dedup);
void OnVariantCreate(char stage, uint64_t hash, bool alpha_test, bool cached);
void OnTranslateMs(double ms);
void OnCompileQueueWaitMs(double ms);
void OnCompileMs(double ms, bool dedup_wait);
void OnCompileCacheHit();
void OnVariantBuilt(char stage, uint64_t hash, double queue_ms, double compile_ms);
void OnPipelineBuild(double wait_ms, double create_ms);
void OnTakeBuiltMs(double ms);

void OnVariantMiss(uint64_t variant_id, char stage, uint64_t shader_hash, bool is_pipeline);
void OnVariantVisible(uint64_t variant_id);

void OnShaderPreload(char stage, uint64_t shader_hash);

void OnGuestWaitNs(uint32_t thread_id, int64_t ns, bool is_delay);

void LogRunSummary();

}  // namespace gpu::prof
