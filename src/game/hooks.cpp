#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "app/app.h"
#include "audio/xaudio2.h"
#include "common/menu.h"
#include "core/log.h"
#include "cpu/dispatch.h"
#include "gpu/backend.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace t6 {

namespace {

using kernel::R32;
using kernel::W32;

constexpr uint32_t kMenuMgrVa = 0x827BF0D0u;
constexpr uint32_t kOrigNodesBase = 0x827B36C0u;
constexpr uint32_t kOrigStringsBase = 0x827AE938u;
constexpr uint32_t kOrigNodeCount = 496u;
constexpr uint32_t kNodeStride = 0x60u;
constexpr uint32_t kRowStride = 0x28u;

constexpr uint32_t kNodeMain = 2u;
constexpr uint32_t kNodeOptions = 40u;
constexpr uint32_t kNodeGameOption = 41u;
constexpr uint32_t kNodeSystem = 123u;
constexpr uint32_t kNodeRecomp = 124u;
constexpr uint32_t kNodeDefault = 125u;
constexpr uint32_t kNodeMotionBlur = 126u;
constexpr uint32_t kNodeOrigDefault = 133u;

constexpr uint32_t kVtableBase = 0x82089924u;
constexpr uint32_t kVtableConcrete = 0x8208A3BCu;
constexpr uint32_t kNode125ActivateSlot = 1548u;
constexpr uint32_t kDefaultActivateFn = 0x82437350u;

constexpr uint32_t kPlayMenuSfxFn = 0x8235CE40u;
constexpr uint32_t kSfxConfirm = 2332u;

constexpr uint32_t kFontMgrPtrVa = 0x8296C694u;
constexpr uint32_t kFontIconMgrPtrVa = 0x8296C688u;
constexpr uint32_t kFontDrawVtableSlotVa = 0x8207ADECu;
constexpr uint32_t kOrigFontDrawFn = 0x823634F0u;
constexpr uint32_t kFontPrintfFn = 0x823612D0u;
constexpr uint32_t kGetFontIdFn = 0x82228870u;
constexpr uint32_t kFmtFontSetupVa = 0x82011BD4u;
constexpr uint32_t kFmtFontDrawVa = 0x8207B2B4u;
constexpr uint32_t kFpsTextX = 18u;
constexpr uint32_t kFpsTextY = 24u;
constexpr uint32_t kFpsTextScale = 80u;
constexpr uint32_t kFpsTextColor = 0xFFFFFFFFu;

constexpr uint32_t kParticleCollectorVtableSlotVa = 0x82010EFCu;
constexpr uint32_t kOrigParticleCollectorFn = 0x822E2B88u;
constexpr uint32_t kParticleWorkerVtableSlotVa = 0x82010F0Cu;
constexpr uint32_t kOrigParticleWorkerFn = 0x822E2BD0u;
constexpr uint32_t kParticleWorkerBodyFn = 0x822E05C0u;
constexpr uint32_t kParticleDoneCountVa = 0x82931280u;
constexpr uint32_t kParticleBarrierEventVa = 0x82935CB8u;

constexpr uint32_t kFpsCaps[] = {30, 60, 75, 90, 120, 144, 165, 240, app::kFpsCapRefresh, 0};
constexpr const char* kFpsCapLabels[] = {"30 FPS",  "60 FPS",  "75 FPS",  "90 FPS",  "120 FPS",
                                         "144 FPS", "165 FPS", "240 FPS", "REFRESH", "UNLIMITED"};
constexpr uint32_t kAaValues[] = {0, 1, 2, 3, 4};
constexpr const char* kAaLabels[] = {"OFF", "FXAA 2X", "FXAA 4X", "CAS SHARPEN", "FXAA + CAS"};
constexpr uint32_t kMsaaValues[] = {0, 2, 4, 8};
constexpr const char* kMsaaLabels[] = {"OFF", "2X", "4X", "8X"};
constexpr uint32_t kAnisoValues[] = {0, 2, 4, 8, 16};
constexpr const char* kAnisoLabels[] = {"DEFAULT", "2X", "4X", "8X", "16X"};
constexpr uint32_t kAudioOutputs[] = {audio::kOutputAuto, audio::kOutputStereo, audio::kOutputSurround,
                                      audio::kOutputMono};
constexpr const char* kAudioLabels[] = {"AUTOMATIC", "2.0 STEREO", "5.1 SURROUND", "MONO"};

enum SelectorKind : size_t {
    kSelDisplayMode = 0,
    kSelResolution,
    kSelRenderScale,
    kSelVsync,
    kSelMaxFps,
    kSelFpsCounter,
    kSelRenderer,
    kSelAntiAliasing,
    kSelAsyncShaders,
    kSelMsaa,
    kSelAniso,
    kSelAudioOutput,
    kSelCustomTextures,
    kSelCount,
};

bool g_image_verified = false;
bool g_expanded = false;
uint32_t g_nodes_va = 0;
uint32_t g_strings_va = 0;
std::atomic<int> g_fps_rounded{0};
uint32_t g_fps_str_va = 0;

uint32_t g_sel_node_id[kSelCount] = {};
uint32_t g_sel_count[kSelCount] = {};
uint32_t g_sel_last[kSelCount] = {};

std::vector<app::Mode> g_modes;
std::vector<app::Renderer> g_renderers;

bool g_display_dirty = false;
uint64_t g_display_dirty_ms = 0;
constexpr uint64_t kDisplayApplyDelayMs = 450;

uint32_t g_str_pool_cur = 0;
uint32_t g_str_pool_end = 0;

uint32_t AllocGuestString(const char* s) {
    uint32_t len = uint32_t(std::strlen(s)) + 1u;
    uint32_t aligned = (len + 3u) & ~3u;
    if (!g_str_pool_cur || g_str_pool_cur + aligned > g_str_pool_end) {
        constexpr uint32_t kChunk = 8192u;
        g_str_pool_cur = mem::AllocSystem(kChunk, 16);
        if (!g_str_pool_cur) return 0;
        g_str_pool_end = g_str_pool_cur + kChunk;
    }
    uint32_t va = g_str_pool_cur;
    std::memcpy(kernel::g_base + va, s, len);
    g_str_pool_cur += aligned;
    return va;
}

uint32_t NodeVa(uint32_t base, uint32_t id) { return base + id * kNodeStride; }
uint32_t RowVa(uint32_t base, uint32_t id) { return base + id * kRowStride; }

template <size_t N>
uint32_t NearestTableIndex(const uint32_t (&table)[N], uint32_t value) {
    uint32_t best = 0;
    uint32_t best_d = UINT32_MAX;
    for (size_t i = 0; i < N; i++) {
        uint32_t d = table[i] > value ? table[i] - value : value - table[i];
        if (d < best_d) {
            best_d = d;
            best = uint32_t(i);
        }
    }
    return best;
}

uint32_t SettingsToIndex(SelectorKind kind) {
    const app::Settings& s = app::Get();
    switch (kind) {
        case kSelDisplayMode:
            return uint32_t(std::clamp(int(s.display_mode), 0, 2));
        case kSelResolution:
            if (!s.width || !s.height) return 0;
            for (size_t i = 0; i < g_modes.size(); i++) {
                if (g_modes[i].width == s.width && g_modes[i].height == s.height) return uint32_t(i + 1);
            }
            return 0;
        case kSelRenderScale:
            return uint32_t((std::clamp(int(s.render_percent), 20, 200) - 20) / 10);
        case kSelVsync:
            return s.vsync ? 1u : 0u;
        case kSelMaxFps:
            for (size_t i = 0; i < std::size(kFpsCaps); i++) {
                if (kFpsCaps[i] == s.fps_cap) return uint32_t(i);
            }
            return 1u;
        case kSelFpsCounter:
            return *t6::menu::FpsCounterFlag() ? 1u : 0u;
        case kSelRenderer: {
            app::Renderer eff = gpu::Renderer(s.renderer);
            for (size_t i = 0; i < g_renderers.size(); i++) {
                if (g_renderers[i] == eff) return uint32_t(i);
            }
            return 0;
        }
        case kSelAntiAliasing:
            return NearestTableIndex(kAaValues, s.anti_aliasing);
        case kSelAsyncShaders:
            return s.async_shaders ? 1u : 0u;
        case kSelMsaa:
            return NearestTableIndex(kMsaaValues, s.msaa);
        case kSelAniso:
            return NearestTableIndex(kAnisoValues, s.aniso);
        case kSelAudioOutput:
            return NearestTableIndex(kAudioOutputs, s.audio_output);
        case kSelCustomTextures:
            return s.custom_textures ? 1u : 0u;
        default:
            return 0;
    }
}

void ApplyIndexToSettings(SelectorKind kind, uint32_t idx) {
    app::Settings& s = app::Get();
    switch (kind) {
        case kSelDisplayMode:
            s.display_mode = app::DisplayMode(std::clamp(int(idx), 0, 2));
            g_display_dirty = true;
            g_display_dirty_ms = GetTickCount64();
            break;
        case kSelResolution:
            if (idx == 0 || idx > g_modes.size()) {
                s.width = 0;
                s.height = 0;
            } else {
                s.width = g_modes[idx - 1].width;
                s.height = g_modes[idx - 1].height;
            }
            g_display_dirty = true;
            g_display_dirty_ms = GetTickCount64();
            break;
        case kSelRenderScale:
            s.render_percent = 20u + std::min(idx, 18u) * 10u;
            app::Save();
            break;
        case kSelVsync:
            s.vsync = (idx != 0);
            app::Save();
            break;
        case kSelMaxFps:
            if (idx < std::size(kFpsCaps)) s.fps_cap = kFpsCaps[idx];
            app::Save();
            break;
        case kSelFpsCounter:
            *t6::menu::FpsCounterFlag() = (idx != 0);
            app::Save();
            break;
        case kSelRenderer:
            if (idx < g_renderers.size()) s.renderer = g_renderers[idx];
            app::Save();
            break;
        case kSelAntiAliasing:
            if (idx < std::size(kAaValues)) s.anti_aliasing = kAaValues[idx];
            app::Save();
            break;
        case kSelAsyncShaders:
            s.async_shaders = (idx != 0);
            app::Save();
            break;
        case kSelMsaa:
            if (idx < std::size(kMsaaValues)) s.msaa = kMsaaValues[idx];
            app::Save();
            break;
        case kSelAniso:
            if (idx < std::size(kAnisoValues)) s.aniso = kAnisoValues[idx];
            app::Save();
            break;
        case kSelAudioOutput:
            if (idx < std::size(kAudioOutputs)) {
                s.audio_output = kAudioOutputs[idx];
                audio::SetOutputMode(s.audio_output);
            }
            app::Save();
            break;
        case kSelCustomTextures:
            s.custom_textures = (idx != 0);
            app::Save();
            break;
        default:
            break;
    }
}

void DrawNativeFps(PPCContext& __restrict ctx) {
    if (!*t6::menu::FpsCounterFlag()) return;

    const uint32_t font_mgr = R32(kFontMgrPtrVa);
    if (!font_mgr || !R32(kFontIconMgrPtrVa)) return;

    const uint32_t pref = 1u;
    const uint32_t font_id = uint32_t(kernel::CallGuest(ctx, kGetFontIdFn, &pref, 1)) & 0xFFu;
    if (font_id >= 6u || R32(font_mgr + 16u + font_id * 256u) == 0u) return;

    if (!g_fps_str_va) {
        g_fps_str_va = mem::AllocSystem(32u, 16u);
        if (!g_fps_str_va) return;
    }

    const int fps = std::max(0, g_fps_rounded.load(std::memory_order_relaxed));
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "FPS %d", fps);
    if (n <= 0) return;
    std::memcpy(kernel::g_base + g_fps_str_va, buf, size_t(n) + 1u);

    const uint32_t setup_args[7] = {1u, kFmtFontSetupVa, font_id, 0u, kFpsTextColor, kFpsTextScale, 0u};
    kernel::CallGuest(ctx, kFontPrintfFn, setup_args, 7);

    const uint32_t text_args[6] = {1u, kFmtFontDrawVa, kFpsTextX, kFpsTextY, kFpsTextColor, g_fps_str_va};
    kernel::CallGuest(ctx, kFontPrintfFn, text_args, 6);
}

void OnFontDraw(PPCContext& __restrict ctx, uint8_t* base) {
    const uint32_t node_va = uint32_t(ctx.r[3]);
    if (node_va && R32(node_va + 84u) == 1u) {
        DrawNativeFps(ctx);
    }
    ppc_icall(ctx, base, kOrigFontDrawFn);
}

void OnParticleCollectorTask(PPCContext& __restrict ctx, uint8_t* base) {
    if (auto ev = kernel::FromHandle(R32(kParticleBarrierEventVa))) {
        std::lock_guard lock(kernel::DispatchLock());
        ev->notification = false;
    }
    ppc_icall(ctx, base, kOrigParticleCollectorFn);
}

void OnParticleWorkerTask(PPCContext& __restrict ctx, uint8_t* /*base*/) {
    const uint32_t task = uint32_t(ctx.r[3]);
    if (!task || R32(task + 20u) == 1u) return;
    const uint32_t arg = R32(task + 16u);
    if (R32(arg + 156u) == 1u) {
        kernel::CallGuest(ctx, kParticleWorkerBodyFn, {arg});
    }
    const uint32_t new_count = kernel::AtomicAdd32(kParticleDoneCountVa, 1);
    const uint32_t total = R32(arg + 100u);
    if (new_count == total) {
        if (auto ev = kernel::FromHandle(R32(kParticleBarrierEventVa))) {
            {
                std::lock_guard lock(kernel::DispatchLock());
                ev->notification = false;
            }
            kernel::SetEvent(*ev);
        }
    }
    W32(task + 20u, 1u);
}

void OnRestoreDefaults(PPCContext& __restrict ctx, uint8_t* /*base*/) {
    const uint32_t state_va = uint32_t(ctx.r[4]);
    const uint32_t st = R32(state_va);

    if (st == 1u) {
        const uint32_t args[3] = {kSfxConfirm, 0u, 0u};
        kernel::CallGuest(ctx, kPlayMenuSfxFn, args, 3);
        g_display_dirty = false;
        t6::menu::RestoreDefaults();
        if (g_expanded && g_nodes_va) {
            for (size_t i = 0; i < kSelCount; i++) {
                uint32_t idx = SettingsToIndex(SelectorKind(i));
                W32(NodeVa(g_nodes_va, g_sel_node_id[i]) + 0x50, idx);
                g_sel_last[i] = idx;
            }
        }
    }

    W32(state_va, 0x80000002u);
    ctx.r[3] = 2;
}

void WriteStringRow(uint32_t strings_va, uint32_t id, uint32_t debug_name, uint32_t title_id, uint32_t caption_id,
                    uint32_t warn_excel, uint32_t warn_id) {
    uint32_t r = RowVa(strings_va, id);
    W32(r + 0x00, debug_name);
    W32(r + 0x04, title_id);
    W32(r + 0x08, title_id);
    W32(r + 0x0C, caption_id);
    W32(r + 0x10, caption_id);
    W32(r + 0x14, warn_excel);
    W32(r + 0x18, warn_id);
    W32(r + 0x1C, warn_excel);
    W32(r + 0x20, warn_id);
    W32(r + 0x24, 0u);
}

void InitNode(uint32_t nodes_va, uint32_t id, uint32_t parent, uint32_t nchild, uint32_t type, uint32_t first,
              uint32_t prev, uint32_t next, uint32_t f8, uint32_t f9, uint32_t f10, uint32_t depth,
              uint32_t selected = 0u) {
    uint32_t n = NodeVa(nodes_va, id);
    std::memset(kernel::g_base + n, 0, kNodeStride);
    W32(n + 0x00, id);
    W32(n + 0x04, parent);
    W32(n + 0x08, nchild);
    W32(n + 0x0C, type);
    W32(n + 0x10, first);
    W32(n + 0x14, prev);
    W32(n + 0x18, next);
    W32(n + 0x1C, id * 10u);
    W32(n + 0x20, f8);
    W32(n + 0x24, f9);
    W32(n + 0x28, f10);
    W32(n + 0x50, selected);
    W32(n + 0x54, depth);
}

struct SelectorSpec {
    SelectorKind kind;
    const char* label;
    uint32_t caption_va;
    std::vector<std::string> choices;
};

void BuildExpandedMenu() {
    g_modes = t6::menu::DisplayModes();
    if (g_modes.size() > 64) g_modes.resize(64);
    g_renderers = t6::menu::SupportedRenderers();

    const uint32_t str_neg1 = R32(RowVa(kOrigStringsBase, kNodeOptions) + 0x18);
    const uint32_t str_warn_excel = R32(RowVa(kOrigStringsBase, kNodeOptions) + 0x14);
    const uint32_t str_warn_id = R32(RowVa(kOrigStringsBase, kNodeMain) + 0x20);
    const uint32_t str_opt_caption = R32(RowVa(kOrigStringsBase, kNodeOptions) + 0x10);
    const uint32_t str_def_title = R32(RowVa(kOrigStringsBase, kNodeOrigDefault) + 0x08);
    const uint32_t str_def_cap = R32(RowVa(kOrigStringsBase, kNodeOrigDefault) + 0x10);
    const uint32_t str_audio_cap = R32(RowVa(kOrigStringsBase, 72u) + 0x10);
    const uint32_t str_disp_cap = R32(RowVa(kOrigStringsBase, 129u) + 0x10);
    const uint32_t str_empty_cap = AllocGuestString("99999");
    const uint32_t str_recomp = AllocGuestString("RECOMP SETTINGS");

    if (!str_empty_cap || !str_recomp) return;

    std::vector<SelectorSpec> specs;
    specs.reserve(kSelCount);

    specs.push_back({kSelDisplayMode, "DISPLAY MODE", str_disp_cap, {"FULLSCREEN", "BORDERLESS", "WINDOWED"}});

    {
        std::vector<std::string> res_choices;
        res_choices.push_back("DESKTOP");
        for (const auto& m : g_modes) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%ux%u", m.width, m.height);
            res_choices.push_back(buf);
        }
        specs.push_back({kSelResolution, "RESOLUTION", str_disp_cap, std::move(res_choices)});
    }
    {
        std::vector<std::string> scales;
        for (int p = 20; p <= 200; p += 10) scales.push_back(std::to_string(p) + "%");
        specs.push_back({kSelRenderScale, "RENDER SCALE", 0, std::move(scales)});
    }
    specs.push_back({kSelVsync, "VERTICAL SYNC", 0, {"OFF", "ON"}});
    {
        std::vector<std::string> caps(std::begin(kFpsCapLabels), std::end(kFpsCapLabels));
        specs.push_back({kSelMaxFps, "MAX FRAME RATE", 0, std::move(caps)});
    }
    specs.push_back({kSelFpsCounter, "FPS COUNTER", 0, {"OFF", "ON"}});
    {
        std::vector<std::string> rlabels;
        for (app::Renderer r : g_renderers) rlabels.push_back(t6::menu::RendererLabel(r));
        specs.push_back({kSelRenderer, "RENDERER", 0, std::move(rlabels)});
    }
    {
        std::vector<std::string> aalabels(std::begin(kAaLabels), std::end(kAaLabels));
        specs.push_back({kSelAntiAliasing, "ANTI-ALIASING", 0, std::move(aalabels)});
    }
    specs.push_back({kSelAsyncShaders, "ASYNC SHADERS", 0, {"OFF", "ON"}});
    {
        std::vector<std::string> mlabels(std::begin(kMsaaLabels), std::end(kMsaaLabels));
        specs.push_back({kSelMsaa, "MSAA", 0, std::move(mlabels)});
    }
    {
        std::vector<std::string> anlabels(std::begin(kAnisoLabels), std::end(kAnisoLabels));
        specs.push_back({kSelAniso, "ANISOTROPIC", 0, std::move(anlabels)});
    }
    {
        std::vector<std::string> aulabels(std::begin(kAudioLabels), std::end(kAudioLabels));
        specs.push_back({kSelAudioOutput, "AUDIO OUTPUT", str_audio_cap, std::move(aulabels)});
    }
    specs.push_back({kSelCustomTextures, "CUSTOM TEXTURES", 0, {"OFF", "ON"}});

    uint32_t extra = 0;
    for (const auto& sp : specs) extra += 1u + uint32_t(sp.choices.size());
    const uint32_t total_nodes = kOrigNodeCount + extra;

    const uint32_t new_nodes_va = mem::AllocSystem(total_nodes * kNodeStride, 16);
    const uint32_t new_strings_va = mem::AllocSystem(total_nodes * kRowStride, 16);
    if (!new_nodes_va || !new_strings_va) {
        LOGR("t6: failed to allocate expanded menu tables (%u nodes)", total_nodes);
        return;
    }

    std::memcpy(kernel::g_base + new_nodes_va, kernel::g_base + kOrigNodesBase, kOrigNodeCount * kNodeStride);
    std::memcpy(kernel::g_base + new_strings_va, kernel::g_base + kOrigStringsBase, kOrigNodeCount * kRowStride);

    const uint32_t n_opt = NodeVa(new_nodes_va, kNodeOptions);
    const uint32_t n_sys = NodeVa(new_nodes_va, kNodeSystem);
    const uint32_t n_mb = NodeVa(new_nodes_va, kNodeMotionBlur);
    W32(n_sys + 0x08, 3u);
    W32(n_sys + 0x10, kNodeMotionBlur);
    W32(n_mb + 0x14, 0u);

    const uint32_t first_sel_id = kOrigNodeCount;
    W32(n_opt + 0x08, 5u);
    W32(n_sys + 0x18, kNodeRecomp);

    InitNode(new_nodes_va, kNodeRecomp,
             kNodeOptions,
             uint32_t(specs.size() + 1u),
             2u,
             first_sel_id,
             kNodeSystem,
             0u,
             1u, 1u, 1u,
             3u);
    WriteStringRow(new_strings_va, kNodeRecomp, str_recomp, str_neg1, str_opt_caption, str_warn_excel, str_neg1);

    uint32_t next_id = first_sel_id;
    std::vector<uint32_t> sel_ids(specs.size());
    for (size_t i = 0; i < specs.size(); i++) {
        sel_ids[i] = next_id;
        next_id += 1u + uint32_t(specs[i].choices.size());
    }

    for (size_t i = 0; i < specs.size(); i++) {
        const auto& sp = specs[i];
        const uint32_t sid = sel_ids[i];
        const uint32_t prev_id = (i == 0) ? 0u : sel_ids[i - 1];
        const uint32_t next_sib = (i + 1 < specs.size()) ? sel_ids[i + 1] : kNodeDefault;
        const uint32_t first_choice = sid + 1u;
        const uint32_t nchoices = uint32_t(sp.choices.size());
        const uint32_t init_idx = std::min(SettingsToIndex(sp.kind), nchoices > 0 ? nchoices - 1u : 0u);

        g_sel_node_id[sp.kind] = sid;
        g_sel_count[sp.kind] = nchoices;
        g_sel_last[sp.kind] = init_idx;

        InitNode(new_nodes_va, sid,
                 kNodeRecomp,
                 nchoices,
                 4u,
                 first_choice,
                 prev_id,
                 next_sib,
                 1u, 1u, 1u,
                 4u,
                 init_idx);

        const uint32_t label_va = AllocGuestString(sp.label);
        const uint32_t cap_va = sp.caption_va ? sp.caption_va : str_empty_cap;
        WriteStringRow(new_strings_va, sid, label_va, str_neg1, cap_va, str_warn_excel, str_neg1);

        for (uint32_t c = 0; c < nchoices; c++) {
            const uint32_t cid = first_choice + c;
            const uint32_t cprev = (c == 0) ? 0u : cid - 1u;
            const uint32_t cnext = (c + 1u < nchoices) ? cid + 1u : 0u;
            InitNode(new_nodes_va, cid,
                     sid,
                     0u,
                     2u,
                     0u,
                     cprev,
                     cnext,
                     1u, 1u, 1u,
                     5u);
            const uint32_t choice_va = AllocGuestString(sp.choices[c].c_str());
            WriteStringRow(new_strings_va, cid, choice_va, str_neg1, cap_va, str_warn_excel, str_neg1);
        }
    }

    InitNode(new_nodes_va, kNodeDefault,
             kNodeRecomp,
             0u,
             3u,
             0u,
             sel_ids.back(),
             0u,
             1u, 1u, 3u,
             4u);
    WriteStringRow(new_strings_va, kNodeDefault, AllocGuestString("DEFAULT"), str_def_title, str_def_cap,
                   str_warn_excel, str_warn_id);

    g_nodes_va = new_nodes_va;
    g_strings_va = new_strings_va;
    W32(kMenuMgrVa + 0x08, g_strings_va);
    std::atomic_thread_fence(std::memory_order_release);
    W32(kMenuMgrVa + 0x04, g_nodes_va);
    g_expanded = true;

    LOGR("t6: installed native RECOMP SETTINGS submenu (%u total nodes, %zu selectors + DEFAULT)", total_nodes,
         specs.size());
}

}  // namespace

void PatchRecompMenu() {
    const uint32_t n_opt = NodeVa(kOrigNodesBase, kNodeOptions);
    const uint32_t n_sys = NodeVa(kOrigNodesBase, kNodeSystem);
    const uint32_t n_rec = NodeVa(kOrigNodesBase, kNodeRecomp);
    const uint32_t n_def = NodeVa(kOrigNodesBase, kNodeDefault);

    if (R32(n_opt + 0x00) != kNodeOptions || R32(n_opt + 0x08) != 4u || R32(n_opt + 0x10) != kNodeGameOption ||
        R32(n_sys + 0x00) != kNodeSystem || R32(n_sys + 0x04) != kNodeOptions || R32(n_sys + 0x08) != 5u ||
        R32(n_sys + 0x10) != kNodeRecomp || R32(n_sys + 0x18) != 0u ||
        R32(n_rec + 0x00) != kNodeRecomp || R32(n_rec + 0x04) != kNodeSystem || R32(n_rec + 0x18) != kNodeDefault ||
        R32(n_rec + 0x24) != 8u ||
        R32(n_def + 0x00) != kNodeDefault || R32(n_def + 0x14) != kNodeRecomp ||
        R32(kVtableConcrete + kNode125ActivateSlot) != kDefaultActivateFn) {
        LOGR("t6: menu layout mismatch, skipping native RECOMP SETTINGS patch");
        return;
    }

    const uint32_t thunk = dispatch::HostThunk(&OnRestoreDefaults);
    W32(kVtableConcrete + kNode125ActivateSlot, thunk);
    if (R32(kVtableBase + kNode125ActivateSlot) == kDefaultActivateFn) {
        W32(kVtableBase + kNode125ActivateSlot, thunk);
    }

    g_image_verified = true;

    if (R32(kFontDrawVtableSlotVa) == kOrigFontDrawFn &&
        std::strcmp(reinterpret_cast<const char*>(kernel::g_base + kFmtFontSetupVa), "%F%A%C%S%o") == 0 &&
        std::strcmp(reinterpret_cast<const char*>(kernel::g_base + kFmtFontDrawVa), "%h%v%C%s\n") == 0) {
        W32(kFontDrawVtableSlotVa, dispatch::HostThunk(&OnFontDraw));
        LOGR("t6: hooked native FontManager draw pass for in-game FPS counter");
    } else {
        LOGR("t6: font draw vtable mismatch, skipping native FPS counter hook");
    }

    if (R32(kParticleCollectorVtableSlotVa) == kOrigParticleCollectorFn &&
        R32(kParticleWorkerVtableSlotVa) == kOrigParticleWorkerFn) {
        W32(kParticleCollectorVtableSlotVa, dispatch::HostThunk(&OnParticleCollectorTask));
        W32(kParticleWorkerVtableSlotVa, dispatch::HostThunk(&OnParticleWorkerTask));
        LOGR("t6: patched particle barrier worker/collector vtables (PulseEvent race fix)");
    } else {
        LOGR("t6: particle barrier vtable mismatch, skipping PulseEvent race fix");
    }
}

void SetCurrentFps(double fps) {
    const double clamped = std::clamp(fps, 0.0, 9999.0);
    g_fps_rounded.store(int(std::lround(clamped)), std::memory_order_relaxed);
}

void SyncNativeMenu() {
    if (!g_image_verified) return;

    if (!g_expanded) {
        if (R32(kMenuMgrVa + 0x04) == kOrigNodesBase && R32(kMenuMgrVa + 0x08) == kOrigStringsBase) {
            BuildExpandedMenu();
        }
        return;
    }

    for (size_t i = 0; i < kSelCount; i++) {
        const auto kind = SelectorKind(i);
        const uint32_t nid = g_sel_node_id[i];
        const uint32_t count = g_sel_count[i];
        if (!nid || !count) continue;

        const uint32_t sel_va = NodeVa(g_nodes_va, nid) + 0x50;
        const uint32_t cur_node = R32(sel_va);
        const uint32_t cur_setting = std::min(SettingsToIndex(kind), count - 1u);

        if (cur_node != g_sel_last[i] && cur_node < count) {
            g_sel_last[i] = cur_node;
            ApplyIndexToSettings(kind, cur_node);
        } else if (cur_setting != g_sel_last[i]) {
            W32(sel_va, cur_setting);
            g_sel_last[i] = cur_setting;
        }
    }

    if (g_display_dirty && GetTickCount64() - g_display_dirty_ms >= kDisplayApplyDelayMs) {
        g_display_dirty = false;
        app::ApplyDisplay();
        app::Save();
    }
}

}  // namespace t6
