#include "gpu/prof.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/log.h"

namespace gpu::prof {

namespace {

double Percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p * double(v.size() - 1);
    size_t lo = size_t(idx);
    size_t hi = std::min(lo + 1, v.size() - 1);
    double frac = idx - double(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

struct GuestWait {
    int64_t wait_ns = 0;
    int64_t delay_ns = 0;
};

struct State {
    std::mutex lock;
    bool exit_registered = false;
    int64_t run_start_ns = 0;
    int64_t sec_start_ns = 0;
    int64_t last_present_ns = 0;

    uint32_t frames = 0;
    uint32_t hitches25 = 0;
    double max_frame_ms = 0.0;
    uint32_t draws = 0;
    uint32_t skip_shader = 0;
    uint32_t skip_pipe = 0;
    uint32_t hybrid_waits = 0;
    double hybrid_wait_ms = 0.0;
    double hybrid_max_ms = 0.0;
    int64_t render_idle_ns = 0;

    uint32_t translates = 0;
    double translate_max_ms = 0.0;
    uint32_t cache_hits = 0;
    uint32_t compiles = 0;
    uint32_t dedup_waits = 0;
    double compile_sum_ms = 0.0;
    double compile_max_ms = 0.0;
    uint32_t queue_waits = 0;
    double queue_wait_sum_ms = 0.0;
    double queue_wait_max_ms = 0.0;

    uint32_t pipe_builds = 0;
    double pipe_wait_max_ms = 0.0;
    double pipe_create_max_ms = 0.0;
    double take_built_max_ms = 0.0;

    std::vector<double> sec_ttv_ms;
    std::unordered_map<uint32_t, GuestWait> guest_waits;

    uint64_t run_frames = 0;
    uint64_t run_hitches25 = 0;
    double run_max_frame_ms = 0.0;
    uint64_t run_draws = 0;
    uint64_t run_skip_shader = 0;
    uint64_t run_skip_pipe = 0;
    uint64_t run_hybrid_waits = 0;
    double run_hybrid_wait_ms = 0.0;
    double run_hybrid_max_ms = 0.0;
    uint64_t run_shaders_created = 0;
    uint64_t run_shaders_dedup = 0;
    uint64_t run_compiles = 0;
    uint64_t run_dedup_waits = 0;
    double run_compile_sum_ms = 0.0;
    double run_compile_max_ms = 0.0;
    std::vector<double> run_fps_samples;
    std::vector<double> run_ttv_ms;

    std::unordered_map<uint64_t, int64_t> pending_ttv;
    std::unordered_set<uint64_t> seen_ttv;

    std::unordered_map<uint64_t, int64_t> preloaded_ns;
    std::vector<double> preload_lead_ms;
    uint64_t run_preloads = 0;
};

State& S() {
    static State* s = new State;
    return *s;
}

std::atomic<uint32_t> g_pending_ttv{0};

void EnsureExitHook(State& s) {
    if (!s.exit_registered) {
        s.exit_registered = true;
        std::atexit([] { LogRunSummary(); });
    }
}

}  // namespace

void DumpHlsl(char stage, uint64_t hash, const std::string& hlsl) {
    const char* dir = DumpDir();
    if (!dir) return;
    static std::mutex lock;
    static std::unordered_set<uint64_t> dumped;
    static bool made_dir = false;
    uint64_t key = hash ^ (uint64_t(uint8_t(stage)) << 56);
    {
        std::lock_guard g(lock);
        if (!dumped.insert(key).second) return;
        if (!made_dir) {
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            made_dir = true;
        }
    }
    char name[64];
    std::snprintf(name, sizeof(name), "%cs_%016llx.hlsl", stage == 'V' ? 'v' : 'p',
                  static_cast<unsigned long long>(hash));
    std::ofstream f(std::filesystem::path(dir) / name, std::ios::binary);
    if (f) f.write(hlsl.data(), std::streamsize(hlsl.size()));
}

void OnPresent() {
    if (!Enabled()) return;
    int64_t now = NowNs();
    State& s = S();
    std::lock_guard g(s.lock);
    EnsureExitHook(s);
    if (!s.run_start_ns) {
        s.run_start_ns = now;
        s.sec_start_ns = now;
        s.last_present_ns = now;
        return;
    }
    double frame_ms = double(now - s.last_present_ns) / 1e6;
    s.last_present_ns = now;
    s.frames++;
    s.run_frames++;
    if (frame_ms > 25.0) {
        s.hitches25++;
        s.run_hitches25++;
    }
    if (frame_ms > s.max_frame_ms) s.max_frame_ms = frame_ms;
    if (frame_ms > s.run_max_frame_ms) s.run_max_frame_ms = frame_ms;

    double secs = double(now - s.sec_start_ns) / 1e9;
    if (secs < 1.0) return;

    double fps = double(s.frames) / secs;
    s.run_fps_samples.push_back(fps);
    double idle_pct = std::min(100.0, (double(s.render_idle_ns) / 1e9) / secs * 100.0);
    double cmp_avg = s.compiles ? s.compile_sum_ms / s.compiles : 0.0;
    double qw_avg = s.queue_waits ? s.queue_wait_sum_ms / s.queue_waits : 0.0;

    std::string ttv_str;
    if (!s.sec_ttv_ms.empty()) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), " | ttv(n=%zu) p50=%.0f p90=%.0f max=%.0fms", s.sec_ttv_ms.size(),
                      Percentile(s.sec_ttv_ms, 0.50), Percentile(s.sec_ttv_ms, 0.90),
                      *std::max_element(s.sec_ttv_ms.begin(), s.sec_ttv_ms.end()));
        ttv_str = buf;
    }

    std::string gw_str;
    if (!s.guest_waits.empty()) {
        std::vector<std::pair<uint32_t, GuestWait>> top(s.guest_waits.begin(), s.guest_waits.end());
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
            return (a.second.wait_ns + a.second.delay_ns) > (b.second.wait_ns + b.second.delay_ns);
        });
        gw_str = " | gwait";
        for (size_t i = 0; i < std::min<size_t>(top.size(), 3); i++) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), " t%X=%.0f+%.0fms", top[i].first, double(top[i].second.wait_ns) / 1e6,
                          double(top[i].second.delay_ns) / 1e6);
            gw_str += buf;
        }
    }

    LOGR("prof: %.1f fps max=%.1fms h25=%u idle=%.0f%% | draw=%u skip=%u+%u hwait=%u(%.0fms max=%.0f) | "
         "cmp=%u(avg=%.0f max=%.0fms hit=%u dup=%u qw=%.0f/%.0fms) tr=%.1f pipe=%u(%.0f/%.0fms tb=%.1f)%s%s",
         fps, s.max_frame_ms, s.hitches25, idle_pct, s.draws, s.skip_shader, s.skip_pipe, s.hybrid_waits,
         s.hybrid_wait_ms, s.hybrid_max_ms, s.compiles, cmp_avg, s.compile_max_ms, s.cache_hits, s.dedup_waits,
         qw_avg, s.queue_wait_max_ms, s.translate_max_ms, s.pipe_builds, s.pipe_wait_max_ms, s.pipe_create_max_ms,
         s.take_built_max_ms, ttv_str.c_str(), gw_str.c_str());

    s.sec_start_ns = now;
    s.frames = 0;
    s.hitches25 = 0;
    s.max_frame_ms = 0.0;
    s.draws = 0;
    s.skip_shader = 0;
    s.skip_pipe = 0;
    s.hybrid_waits = 0;
    s.hybrid_wait_ms = 0.0;
    s.hybrid_max_ms = 0.0;
    s.render_idle_ns = 0;
    s.translates = 0;
    s.translate_max_ms = 0.0;
    s.cache_hits = 0;
    s.compiles = 0;
    s.dedup_waits = 0;
    s.compile_sum_ms = 0.0;
    s.compile_max_ms = 0.0;
    s.queue_waits = 0;
    s.queue_wait_sum_ms = 0.0;
    s.queue_wait_max_ms = 0.0;
    s.pipe_builds = 0;
    s.pipe_wait_max_ms = 0.0;
    s.pipe_create_max_ms = 0.0;
    s.take_built_max_ms = 0.0;
    s.sec_ttv_ms.clear();
    s.guest_waits.clear();
}

void OnDraw() {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    s.draws++;
    s.run_draws++;
}

void OnSkipShader() {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    s.skip_shader++;
    s.run_skip_shader++;
}

void OnSkipPipeline() {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    s.skip_pipe++;
    s.run_skip_pipe++;
}

void OnHybridWait(double ms) {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    s.hybrid_waits++;
    s.hybrid_wait_ms += ms;
    if (ms > s.hybrid_max_ms) s.hybrid_max_ms = ms;
    s.run_hybrid_waits++;
    s.run_hybrid_wait_ms += ms;
    if (ms > s.run_hybrid_max_ms) s.run_hybrid_max_ms = ms;
}

void OnRenderIdleNs(int64_t ns) {
    if (!Enabled() || ns <= 0) return;
    State& s = S();
    std::lock_guard g(s.lock);
    s.render_idle_ns += ns;
}

void OnShaderCreate(char stage, uint64_t hash, size_t dwords, bool dedup) {
    if (!Enabled()) return;
    {
        State& s = S();
        std::lock_guard g(s.lock);
        EnsureExitHook(s);
        if (dedup) s.run_shaders_dedup++;
        else s.run_shaders_created++;
    }
    if (Trace()) {
        LOGR("prof trace: create %c hash=%016llx dwords=%zu dedup=%d", stage, static_cast<unsigned long long>(hash),
             dwords, dedup ? 1 : 0);
    }
}

void OnShaderPreload(char stage, uint64_t shader_hash) {
    if (!Enabled()) return;
    int64_t now = NowNs();
    uint64_t key = shader_hash ^ (uint64_t(uint8_t(stage)) << 56);
    {
        State& s = S();
        std::lock_guard g(s.lock);
        EnsureExitHook(s);
        s.run_preloads++;
        s.preloaded_ns.emplace(key, now);
    }
    if (Trace()) {
        LOGR("prof trace: preload %c hash=%016llx", stage, static_cast<unsigned long long>(shader_hash));
    }
}

void OnVariantCreate(char stage, uint64_t hash, bool alpha_test, bool cached) {
    if (Enabled()) {
        uint64_t key = hash ^ (uint64_t(uint8_t(stage)) << 56);
        int64_t now = NowNs();
        State& s = S();
        std::lock_guard g(s.lock);
        auto it = s.preloaded_ns.find(key);
        if (it != s.preloaded_ns.end()) {
            double lead_ms = double(now - it->second) / 1e6;
            s.preload_lead_ms.push_back(lead_ms);
            s.preloaded_ns.erase(it);
        }
    }
    if (!Trace()) return;
    LOGR("prof trace: variant %c hash=%016llx alpha=%d cached=%d", stage, static_cast<unsigned long long>(hash),
         alpha_test ? 1 : 0, cached ? 1 : 0);
}

void OnTranslateMs(double ms) {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    s.translates++;
    if (ms > s.translate_max_ms) s.translate_max_ms = ms;
}

void OnCompileQueueWaitMs(double ms) {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    s.queue_waits++;
    s.queue_wait_sum_ms += ms;
    if (ms > s.queue_wait_max_ms) s.queue_wait_max_ms = ms;
}

void OnCompileMs(double ms, bool dedup_wait) {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    if (dedup_wait) {
        s.dedup_waits++;
        s.run_dedup_waits++;
        return;
    }
    s.compiles++;
    s.compile_sum_ms += ms;
    if (ms > s.compile_max_ms) s.compile_max_ms = ms;
    s.run_compiles++;
    s.run_compile_sum_ms += ms;
    if (ms > s.run_compile_max_ms) s.run_compile_max_ms = ms;
}

void OnCompileCacheHit() {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    s.cache_hits++;
}

void OnVariantBuilt(char stage, uint64_t hash, double queue_ms, double compile_ms) {
    if (!Trace()) return;
    LOGR("prof trace: built %c hash=%016llx queue_ms=%.1f compile_ms=%.1f", stage,
         static_cast<unsigned long long>(hash), queue_ms, compile_ms);
}

void OnPipelineBuild(double wait_ms, double create_ms) {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    s.pipe_builds++;
    if (wait_ms > s.pipe_wait_max_ms) s.pipe_wait_max_ms = wait_ms;
    if (create_ms > s.pipe_create_max_ms) s.pipe_create_max_ms = create_ms;
}

void OnTakeBuiltMs(double ms) {
    if (!Enabled()) return;
    State& s = S();
    std::lock_guard g(s.lock);
    if (ms > s.take_built_max_ms) s.take_built_max_ms = ms;
}

void OnVariantMiss(uint64_t variant_id, char stage, uint64_t shader_hash, bool is_pipeline) {
    if (!Enabled()) return;
    int64_t now = NowNs();
    bool first = false;
    {
        State& s = S();
        std::lock_guard g(s.lock);
        if (!s.seen_ttv.count(variant_id) && s.pending_ttv.emplace(variant_id, now).second) {
            g_pending_ttv.fetch_add(1, std::memory_order_relaxed);
            first = true;
        }
    }
    if (first && Trace()) {
        LOGR("prof trace: miss %c hash=%016llx reason=%s", stage, static_cast<unsigned long long>(shader_hash),
             is_pipeline ? "pipeline" : "shader");
    }
}

void OnVariantVisible(uint64_t variant_id) {
    if (!Enabled()) return;
    if (g_pending_ttv.load(std::memory_order_relaxed) == 0) return;
    int64_t now = NowNs();
    State& s = S();
    std::lock_guard g(s.lock);
    auto it = s.pending_ttv.find(variant_id);
    if (it == s.pending_ttv.end()) return;
    double ttv_ms = double(now - it->second) / 1e6;
    s.pending_ttv.erase(it);
    s.seen_ttv.insert(variant_id);
    g_pending_ttv.fetch_sub(1, std::memory_order_relaxed);
    s.sec_ttv_ms.push_back(ttv_ms);
    s.run_ttv_ms.push_back(ttv_ms);
}

void OnGuestWaitNs(uint32_t thread_id, int64_t ns, bool is_delay) {
    if (!Enabled() || ns <= 0) return;
    State& s = S();
    std::lock_guard g(s.lock);
    GuestWait& gw = s.guest_waits[thread_id];
    if (is_delay) gw.delay_ns += ns;
    else gw.wait_ns += ns;
}

void LogRunSummary() {
    if (!Enabled()) return;
    static std::atomic<bool> logged{false};
    if (logged.exchange(true)) return;
    State& s = S();
    std::lock_guard g(s.lock);
    if (!s.run_frames && !s.run_compiles && !s.run_shaders_created) return;
    double fps_p5 = Percentile(s.run_fps_samples, 0.05);
    double ttv_p50 = Percentile(s.run_ttv_ms, 0.50);
    double ttv_p90 = Percentile(s.run_ttv_ms, 0.90);
    double ttv_max = s.run_ttv_ms.empty() ? 0.0 : *std::max_element(s.run_ttv_ms.begin(), s.run_ttv_ms.end());
    double cmp_avg = s.run_compiles ? s.run_compile_sum_ms / s.run_compiles : 0.0;
    std::string pl_str;
    if (s.run_preloads || !s.preload_lead_ms.empty()) {
        double p50 = Percentile(s.preload_lead_ms, 0.50);
        double p90 = Percentile(s.preload_lead_ms, 0.90);
        double mx = s.preload_lead_ms.empty()
                        ? 0.0
                        : *std::max_element(s.preload_lead_ms.begin(), s.preload_lead_ms.end());
        char buf[160];
        std::snprintf(buf, sizeof(buf), " | preload=%llu drawn=%zu lead p50=%.0f p90=%.0f max=%.0fms",
                      static_cast<unsigned long long>(s.run_preloads), s.preload_lead_ms.size(), p50, p90, mx);
        pl_str = buf;
    }
    LOGR("prof summary: frames=%llu fps_p5=%.1f max_frame=%.1fms h25=%llu | draws=%llu skip=%llu+%llu "
         "hwait=%llu(%.0fms max=%.0fms) | shaders=%llu(dedup=%llu) cmp=%llu(avg=%.0f max=%.0fms dup=%llu) | "
         "ttv(n=%zu pending=%zu) p50=%.0f p90=%.0f max=%.0fms%s",
         static_cast<unsigned long long>(s.run_frames), fps_p5, s.run_max_frame_ms,
         static_cast<unsigned long long>(s.run_hitches25), static_cast<unsigned long long>(s.run_draws),
         static_cast<unsigned long long>(s.run_skip_shader), static_cast<unsigned long long>(s.run_skip_pipe),
         static_cast<unsigned long long>(s.run_hybrid_waits), s.run_hybrid_wait_ms, s.run_hybrid_max_ms,
         static_cast<unsigned long long>(s.run_shaders_created),
         static_cast<unsigned long long>(s.run_shaders_dedup), static_cast<unsigned long long>(s.run_compiles),
         cmp_avg, s.run_compile_max_ms, static_cast<unsigned long long>(s.run_dedup_waits), s.run_ttv_ms.size(),
         s.pending_ttv.size(), ttv_p50, ttv_p90, ttv_max, pl_str.c_str());
    logx::Flush();
}

}  // namespace gpu::prof
