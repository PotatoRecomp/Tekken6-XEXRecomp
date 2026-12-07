#include "gpu/manifest.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "gpu/compiler.h"
#include "gpu/dxbc_emit.h"

namespace gpu::manifest {

namespace {

constexpr uint32_t kManifestMagic = 0x4E4D4853;
constexpr uint32_t kManifestVersion = 1;
constexpr uint64_t kMaxManifestFile = 256ull << 20;

struct FileHeader {
    uint32_t magic;
    uint32_t version;
};

struct RecordHeader {
    uint8_t stage;
    uint8_t pad[3];
    uint32_t dwords;
    uint32_t opt_size;
    uint32_t sum;
};

struct Entry {
    ShaderStage stage;
    ShaderOptions opt;
    std::vector<uint32_t> code;
    uint64_t code_hash = 0;
};

struct Store {
    std::mutex lock;
    bool opened = false;
    HANDLE file = INVALID_HANDLE_VALUE;
    std::vector<Entry> entries;
    std::unordered_map<uint64_t, std::vector<size_t>> index;
    bool prebuilding = false;
    ShaderTarget prebuild_target = ShaderTarget::Dxil;
};

Store& M() {
    static Store* m = new Store;
    return *m;
}

std::atomic<uint32_t> g_done{0};
std::atomic<uint32_t> g_total{0};
std::atomic<bool> g_active{false};

ShaderOptions NormalizeOptions(ShaderOptions opt) {
    opt.sampler_heap = false;
    return opt;
}

uint64_t EntryKey(ShaderStage stage, uint64_t code_hash, const ShaderOptions& norm_opt) {
    uint64_t seed = code_hash ^ (uint64_t(stage) << 63);
    return Hash64(&norm_opt, sizeof(norm_opt), seed);
}

bool SameEntry(const Entry& e, ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& norm_opt) {
    return e.stage == stage && e.code.size() == dwords &&
           std::memcmp(&e.opt, &norm_opt, sizeof(norm_opt)) == 0 &&
           (dwords == 0 || std::memcmp(e.code.data(), code, dwords * 4) == 0);
}

void AppendFile(HANDLE h, const void* p, size_t n) {
    if (h == INVALID_HANDLE_VALUE) return;
    OVERLAPPED at{};
    at.Offset = at.OffsetHigh = 0xFFFFFFFF;
    DWORD done = 0;
    WriteFile(h, p, DWORD(n), &done, &at);
}

void OpenLocked(Store& m) {
    if (m.opened) return;
    m.opened = true;
    std::filesystem::path path = app::ExeDir() / "cache" / "shader_manifest.bin";
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    m.file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                         OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (m.file == INVALID_HANDLE_VALUE) {
        LOGE("shader manifest: %s cannot be opened (%lu)", path.string().c_str(), GetLastError());
        return;
    }

    LARGE_INTEGER fsize{};
    std::vector<uint8_t> data;
    bool read_ok = GetFileSizeEx(m.file, &fsize) && uint64_t(fsize.QuadPart) <= kMaxManifestFile;
    if (read_ok && fsize.QuadPart > 0) {
        data.resize(size_t(fsize.QuadPart));
        DWORD got = 0;
        read_ok = ReadFile(m.file, data.data(), DWORD(data.size()), &got, nullptr) && got == data.size();
    }

    FileHeader want{kManifestMagic, kManifestVersion};
    size_t good = 0;
    if (read_ok && data.size() >= sizeof(want) && std::memcmp(data.data(), &want, sizeof(want)) == 0) {
        good = sizeof(want);
        while (data.size() - good >= sizeof(RecordHeader)) {
            RecordHeader rh{};
            std::memcpy(&rh, data.data() + good, sizeof(rh));
            uint64_t payload = uint64_t(rh.opt_size) + uint64_t(rh.dwords) * 4;
            if (payload > data.size() - (good + sizeof(rh))) break;
            const uint8_t* p = data.data() + good + sizeof(rh);
            if (uint32_t(Hash64(p, size_t(payload))) != rh.sum) break;
            if (rh.opt_size == sizeof(ShaderOptions) && rh.stage <= 1) {
                ShaderStage stage = ShaderStage(rh.stage);
                ShaderOptions opt{};
                std::memcpy(&opt, p, sizeof(opt));
                opt = NormalizeOptions(opt);
                std::vector<uint32_t> code(rh.dwords);
                if (rh.dwords) std::memcpy(code.data(), p + rh.opt_size, rh.dwords * 4);
                uint64_t chash = Hash64(code.data(), code.size() * 4);
                uint64_t key = EntryKey(stage, chash, opt);
                auto& bucket = m.index[key];
                bool dup = false;
                for (size_t idx : bucket) {
                    if (SameEntry(m.entries[idx], stage, code.data(), code.size(), opt)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    size_t idx = m.entries.size();
                    m.entries.push_back({stage, opt, std::move(code), chash});
                    bucket.push_back(idx);
                }
            }
            good += sizeof(rh) + size_t(payload);
        }
    }

    if (good < data.size() || !good) {
        LARGE_INTEGER end{};
        end.QuadPart = LONGLONG(good);
        SetFilePointerEx(m.file, end, nullptr, FILE_BEGIN);
        SetEndOfFile(m.file);
    }
    if (!good) {
        FileHeader fh{kManifestMagic, kManifestVersion};
        AppendFile(m.file, &fh, sizeof(fh));
    }
    LOGR("shader manifest: %zu variants loaded", m.entries.size());
}

const wchar_t* ProfileFor(ShaderStage stage, ShaderTarget target) {
    if (target == ShaderTarget::Dxbc) return stage == ShaderStage::Vertex ? L"vs_5_0" : L"ps_5_0";
    return stage == ShaderStage::Vertex ? L"vs_6_0" : L"ps_6_0";
}

}  // namespace

void Record(ShaderStage stage, const std::vector<uint32_t>& code, uint64_t code_hash, const ShaderOptions& opt) {
    ShaderOptions norm = NormalizeOptions(opt);
    uint64_t key = EntryKey(stage, code_hash, norm);
    Store& m = M();
    std::lock_guard lock(m.lock);
    OpenLocked(m);
    auto& bucket = m.index[key];
    for (size_t idx : bucket) {
        if (SameEntry(m.entries[idx], stage, code.data(), code.size(), norm)) return;
    }
    size_t idx = m.entries.size();
    m.entries.push_back({stage, norm, code, code_hash});
    bucket.push_back(idx);

    if (m.file != INVALID_HANDLE_VALUE) {
        size_t payload = sizeof(norm) + code.size() * 4;
        std::vector<uint8_t> buf(sizeof(RecordHeader) + payload);
        std::memcpy(buf.data() + sizeof(RecordHeader), &norm, sizeof(norm));
        if (!code.empty()) std::memcpy(buf.data() + sizeof(RecordHeader) + sizeof(norm), code.data(), code.size() * 4);
        RecordHeader rh{};
        rh.stage = uint8_t(stage);
        rh.dwords = uint32_t(code.size());
        rh.opt_size = uint32_t(sizeof(norm));
        rh.sum = uint32_t(Hash64(buf.data() + sizeof(RecordHeader), payload));
        std::memcpy(buf.data(), &rh, sizeof(rh));
        AppendFile(m.file, buf.data(), buf.size());
    }
}

void StartPrebuild(ShaderTarget target) {
    std::vector<Entry> snapshot;
    {
        Store& m = M();
        std::lock_guard lock(m.lock);
        OpenLocked(m);
        if (m.prebuilding && m.prebuild_target == target) return;
        if (m.entries.empty()) return;
        m.prebuilding = true;
        m.prebuild_target = target;
        snapshot = m.entries;
    }

    std::thread([entries = std::move(snapshot), target]() mutable {
        SetThreadDescription(GetCurrentThread(), L"shader prebuild");
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
        auto start = std::chrono::steady_clock::now();

        struct Pending {
            std::string hlsl;
            const wchar_t* profile;
        };
        std::vector<Pending> missing;
        missing.reserve(entries.size());
        std::vector<uint8_t> tmp;
        for (const Entry& e : entries) {
            ShaderOptions opt = e.opt;
            opt.sampler_heap = (target == ShaderTarget::Dxil);
            ShaderInfo info;
            if (EmitDxbc(e.stage, e.code.data(), e.code.size(), opt, info, target, tmp)) continue;
            std::string hlsl = TranslateShader(e.stage, e.code.data(), e.code.size(), opt, info, target);
            const wchar_t* profile = ProfileFor(e.stage, target);
            if (!FindHlsl(hlsl, profile, tmp, target)) {
                missing.push_back({std::move(hlsl), profile});
            }
        }

        if (missing.empty()) {
            Store& m = M();
            std::lock_guard lock(m.lock);
            m.prebuilding = false;
            return;
        }

        LOGR("shader prebuild: %zu of %zu manifest variants need compiling", missing.size(), entries.size());
        g_done.store(0, std::memory_order_relaxed);
        g_total.store(uint32_t(missing.size()), std::memory_order_relaxed);
        g_active.store(true, std::memory_order_release);

        std::vector<uint8_t> out;
        for (Pending& p : missing) {
            while (HasActiveShaderWork()) Sleep(50);
            CompileHlsl(p.hlsl, p.profile, out, target);
            g_done.fetch_add(1, std::memory_order_relaxed);
        }

        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        LOGR("shader prebuild: finished %zu shaders in %lld ms", missing.size(), static_cast<long long>(ms));
        g_active.store(false, std::memory_order_release);
        Store& m = M();
        std::lock_guard lock(m.lock);
        m.prebuilding = false;
    }).detach();
}

int PrebuildSync(ShaderTarget target) {
    std::vector<Entry> entries;
    {
        Store& m = M();
        std::lock_guard lock(m.lock);
        OpenLocked(m);
        entries = m.entries;
    }
    auto start = std::chrono::steady_clock::now();
    if (entries.empty()) {
        LOGR("shader prebuild: manifest is empty, nothing to build");
        return 0;
    }

    struct Pending {
        std::string hlsl;
        const wchar_t* profile;
    };
    std::vector<Pending> missing;
    std::vector<uint8_t> tmp;
    uint32_t cached = 0;
    for (const Entry& e : entries) {
        ShaderOptions opt = e.opt;
        opt.sampler_heap = (target == ShaderTarget::Dxil);
        ShaderInfo info;
        if (EmitDxbc(e.stage, e.code.data(), e.code.size(), opt, info, target, tmp)) {
            cached++;
            continue;
        }
        std::string hlsl = TranslateShader(e.stage, e.code.data(), e.code.size(), opt, info, target);
        const wchar_t* profile = ProfileFor(e.stage, target);
        if (FindHlsl(hlsl, profile, tmp, target)) {
            cached++;
        } else {
            missing.push_back({std::move(hlsl), profile});
        }
    }

    uint32_t built = 0;
    if (!missing.empty()) {
        LOGR("shader prebuild: compiling %zu missing variants (%u cached, %zu total)...", missing.size(), cached,
             entries.size());
        std::mutex lk;
        std::condition_variable cv;
        size_t remaining = missing.size();
        std::atomic<uint32_t> ok_count{0};
        Wanted wanted{1};
        for (Pending& p : missing) {
            PostShaderPriority(
                [&, hlsl = std::move(p.hlsl), profile = p.profile]() mutable {
                    std::vector<uint8_t> out;
                    if (CompileHlsl(hlsl, profile, out, target)) ok_count.fetch_add(1, std::memory_order_relaxed);
                    {
                        std::lock_guard g(lk);
                        remaining--;
                    }
                    cv.notify_one();
                },
                wanted, ShaderPriority::Normal);
        }
        std::unique_lock g(lk);
        cv.wait(g, [&] { return remaining == 0; });
        built = ok_count.load();
    }

    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    LOGR("shader prebuild: %u built, %u cached (%zu total) in %lld ms", built, cached, entries.size(),
         static_cast<long long>(ms));
    return 0;
}

PrebuildStatus Status() {
    return {g_done.load(std::memory_order_relaxed), g_total.load(std::memory_order_relaxed),
            g_active.load(std::memory_order_acquire)};
}

size_t Count() {
    Store& m = M();
    std::lock_guard lock(m.lock);
    OpenLocked(m);
    return m.entries.size();
}

}  // namespace gpu::manifest
