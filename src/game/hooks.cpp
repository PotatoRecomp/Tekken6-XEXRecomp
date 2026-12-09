#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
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
#include "common/keys.h"
#include "common/menu.h"
#include "core/input.h"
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
constexpr uint32_t kNodeDemoSkip = 67u;
constexpr uint32_t kNodeGameDefault = 70u;
constexpr uint32_t kNodeSystem = 123u;
constexpr uint32_t kNodeRecomp = 124u;
constexpr uint32_t kNodeDefault = 125u;
constexpr uint32_t kNodeMotionBlur = 126u;
constexpr uint32_t kNodeOrigDefault = 133u;
constexpr uint32_t kNodeKeyboardDefault = 136u;

constexpr uint32_t kVtableBase = 0x82089924u;
constexpr uint32_t kVtableConcrete = 0x8208A3BCu;
constexpr uint32_t kNode125ActivateSlot = 1548u;
constexpr uint32_t kNode136ActivateSlot = 1556u;
constexpr uint32_t kDefaultActivateFn = 0x82437350u;

constexpr uint32_t kPlayMenuSfxFn = 0x8235CE40u;
constexpr uint32_t kSfxCancel = 2331u;
constexpr uint32_t kSfxConfirm = 2332u;

constexpr uint32_t kFontMgrPtrVa = 0x8296C694u;
constexpr uint32_t kFontIconMgrPtrVa = 0x8296C688u;
constexpr uint32_t kFontDrawVtableSlotVa = 0x8207ADECu;
constexpr uint32_t kOrigFontDrawFn = 0x823634F0u;
constexpr uint32_t kScrollTextFadeInSlotVa = 0x8207B8ACu;
constexpr uint32_t kOrigScrollTextFadeInFn = 0x8236C1D8u;
constexpr uint32_t kTextWidgetLayoutFn = 0x82368808u;
constexpr uint32_t kFontPrintfFn = 0x823612D0u;
constexpr uint32_t kGetFontIdFn = 0x82228870u;
constexpr uint32_t kFmtFontSetupVa = 0x82011BD4u;
constexpr uint32_t kFmtFontDrawVa = 0x8207B2B4u;
constexpr uint32_t kFpsTextX = 18u;
constexpr uint32_t kFpsTextY = 24u;
constexpr uint32_t kFpsTextScale = 70u;
constexpr uint32_t kFpsTextColor = 0xFFFFFFFFu;

constexpr uint32_t kParticleCollectorVtableSlotVa = 0x82010EFCu;
constexpr uint32_t kOrigParticleCollectorFn = 0x822E2B88u;
constexpr uint32_t kParticleWorkerVtableSlotVa = 0x82010F0Cu;
constexpr uint32_t kOrigParticleWorkerFn = 0x822E2BD0u;
constexpr uint32_t kParticleWorkerBodyFn = 0x822E05C0u;
constexpr uint32_t kParticleDoneCountVa = 0x82931280u;
constexpr uint32_t kParticleBarrierEventVa = 0x82935CB8u;
constexpr uint32_t kMotionBlurModeVa = 0x8297E3D4u;  // 0 = ON (576p + trails/blur), 1 = OFF (768p + no blur)
constexpr uint32_t kRdataStartVa = 0x82000000u;
constexpr uint32_t kRdataEndVa = 0x82170000u;
constexpr uint32_t kOrigPostProcessFn = 0x8221DD08u;
constexpr uint32_t kActiveScenePtrVa = 0x82829E2Cu;
constexpr uint32_t kSceneDofSlotOffset = 500u;
constexpr uint32_t kDofCheckReturnLr = 0x8241E43Cu;
constexpr uint32_t kGameMgrHandleVa = 0x82735C70u;
constexpr uint32_t kEdgeBlurAaShaderId = 0x1F0800A0u;
constexpr uint32_t kEdgeBlurAaDisabledId = 0xFFFFFFFFu;
constexpr uint32_t kInitRenderTargetsFn = 0x8221A878u;
constexpr uint32_t kHighResColorTargetVa = 0x82730BD4u;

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
constexpr uint32_t kLanguageValues[] = {0,
                                        app::kEnglish,
                                        app::kJapanese,
                                        app::kFrench,
                                        app::kGerman,
                                        app::kSpanish,
                                        app::kItalian,
                                        app::kKorean,
                                        app::kRussian};
constexpr const char* kLanguageLabels[] = {"AUTOMATIC", "ENGLISH", "JAPANESE", "FRENCH", "GERMAN",
                                           "SPANISH",   "ITALIAN", "KOREAN",   "RUSSIAN"};

enum SelectorKind : size_t {
    kSelDisplayMode = 0,
    kSelResolution,
    kSelRenderScale,
    kSelVsync,
    kSelHdrOutput,
    kSelMaxFps,
    kSelFpsCounter,
    kSelRenderer,
    kSelAntiAliasing,
    kSelAsyncShaders,
    kSelMsaa,
    kSelAniso,
    kSelAudioOutput,
    kSelCustomTextures,
    kSelLanguage,
    kSelCount,
};

constexpr t6::keys::Action kBasicActions[] = {
    t6::keys::kUp,    t6::keys::kDown,  t6::keys::kLeft, t6::keys::kRight, t6::keys::kLp,
    t6::keys::kRp,    t6::keys::kLk,    t6::keys::kRk,   t6::keys::kLb,    t6::keys::kRb,
    t6::keys::kLt,    t6::keys::kRt,    t6::keys::kStart, t6::keys::kBack,
};
constexpr t6::keys::Action kComboActions[] = {
    t6::keys::kLpRp,   t6::keys::kLkRk,   t6::keys::kLpLk,   t6::keys::kRpRk,
    t6::keys::kLpRk,   t6::keys::kRpLk,   t6::keys::kLpRpLk, t6::keys::kLpRpRk,
    t6::keys::kLpLkRk, t6::keys::kRpLkRk, t6::keys::kAll4,
};

bool g_image_verified = false;
bool g_expanded = false;
uint32_t g_nodes_va = 0;
uint32_t g_strings_va = 0;
std::atomic<int> g_fps_rounded{0};
uint32_t g_fps_str_va = 0;
uint32_t g_kb_hint_va = 0;

uint32_t g_sel_node_id[kSelCount] = {};
uint32_t g_sel_count[kSelCount] = {};
uint32_t g_sel_last[kSelCount] = {};
uint32_t g_hdr_choice_va[2] = {};
int g_hdr_display_last = -1;

void RefreshHdrChoices(bool force = false) {
    if (!g_hdr_choice_va[0] || !g_hdr_choice_va[1]) return;
    const int hdr_on = app::HdrDisplay().load(std::memory_order_relaxed) ? 1 : 0;
    if (!force && hdr_on == g_hdr_display_last) return;
    g_hdr_display_last = hdr_on;
    const char* c0 = hdr_on ? "OFF" : "NOT SUPPORTED";
    const char* c1 = hdr_on ? "ON" : "NOT SUPPORTED";
    std::memset(kernel::g_base + g_hdr_choice_va[0], 0, 24u);
    std::memset(kernel::g_base + g_hdr_choice_va[1], 0, 24u);
    std::memcpy(kernel::g_base + g_hdr_choice_va[0], c0, std::strlen(c0) + 1u);
    std::memcpy(kernel::g_base + g_hdr_choice_va[1], c1, std::strlen(c1) + 1u);
}

uint32_t g_kb_menu_id = 0;
uint32_t g_kb_basic_id = 0;
uint32_t g_kb_combo_id = 0;
uint32_t g_exit_id = 0;
bool g_exiting = false;
bool g_mb_sys_open = false;
uint32_t g_mb_node_last = 1u;
uint32_t g_kb_row_id[t6::keys::kActionCount] = {};
uint32_t g_kb_choice_va[t6::keys::kActionCount][2] = {};
uint32_t g_kb_last_rev = 0;

std::atomic<bool> g_kb_capture{false};
std::atomic<int> g_kb_capture_act{-1};
std::atomic<bool> g_kb_capture_alt{false};
std::atomic<uint64_t> g_kb_capture_start_ms{0};
std::atomic<uint64_t> g_kb_capture_done_ms{0};
std::atomic<bool> g_kb_wait_release{false};
std::atomic<uint64_t> g_kb_sub_entered_ms{0};
std::atomic<bool> g_kb_in_sub{false};
std::atomic<uint32_t> g_pending_sfx{0};
std::atomic<bool> g_prev_raw_a{false};

std::vector<app::Mode> g_modes;
std::vector<app::Renderer> g_renderers;

bool g_display_dirty = false;
uint64_t g_display_dirty_ms = 0;
constexpr uint64_t kDisplayApplyDelayMs = 450;

uint32_t g_str_pool_cur = 0;
uint32_t g_str_pool_end = 0;

uint8_t R8(uint32_t va) { return kernel::g_base[va]; }

uint32_t AllocGuestBuffer(uint32_t bytes) {
    uint32_t aligned = (bytes + 3u) & ~3u;
    if (!g_str_pool_cur || g_str_pool_cur + aligned > g_str_pool_end) {
        constexpr uint32_t kChunk = 8192u;
        g_str_pool_cur = mem::AllocSystem(kChunk, 16);
        if (!g_str_pool_cur) return 0;
        g_str_pool_end = g_str_pool_cur + kChunk;
    }
    uint32_t va = g_str_pool_cur;
    std::memset(kernel::g_base + va, 0, aligned);
    g_str_pool_cur += aligned;
    return va;
}

uint32_t AllocGuestString(const char* s) {
    uint32_t len = uint32_t(std::strlen(s)) + 1u;
    uint32_t va = AllocGuestBuffer(len);
    if (!va) return 0;
    std::memcpy(kernel::g_base + va, s, len);
    return va;
}

uint32_t NodeVa(uint32_t base, uint32_t id) { return base + id * kNodeStride; }
uint32_t RowVa(uint32_t base, uint32_t id) { return base + id * kRowStride; }

void WriteKbChoiceText(t6::keys::Action act, bool is_alt, const char* text) {
    uint32_t va = g_kb_choice_va[size_t(act)][is_alt ? 1 : 0];
    if (!va) return;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%s", text);
    std::memcpy(kernel::g_base + va, buf, sizeof(buf));
}

void RefreshKbRow(t6::keys::Action act) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "KEY: %s", t6::keys::VkName(t6::keys::Primary(act)));
    WriteKbChoiceText(act, false, buf);
    std::snprintf(buf, sizeof(buf), "ALT: %s", t6::keys::VkName(t6::keys::Alt(act)));
    WriteKbChoiceText(act, true, buf);
}

void RefreshAllKbRows() {
    for (size_t i = 0; i < t6::keys::kActionCount; i++) RefreshKbRow(t6::keys::Action(i));
    g_kb_last_rev = t6::keys::Revision();
}

bool ActiveNativeKbAction(t6::keys::Action& out_act, bool& out_alt, uint32_t* out_idx = nullptr) {
    if (!g_expanded || !g_nodes_va || !g_kb_menu_id || !g_kb_basic_id || !g_kb_combo_id) return false;
    if (R8(NodeVa(g_nodes_va, kNodeOptions) + 0x58) != 1u ||
        R8(NodeVa(g_nodes_va, g_kb_menu_id) + 0x58) != 1u) {
        return false;
    }
    uint32_t idx = 0;
    if (R8(NodeVa(g_nodes_va, g_kb_basic_id) + 0x58) == 1u) {
        idx = R32(NodeVa(g_nodes_va, g_kb_basic_id) + 0x50);
        if (idx >= std::size(kBasicActions)) return false;
        out_act = kBasicActions[idx];
    } else if (R8(NodeVa(g_nodes_va, g_kb_combo_id) + 0x58) == 1u) {
        idx = R32(NodeVa(g_nodes_va, g_kb_combo_id) + 0x50);
        if (idx >= std::size(kComboActions)) return false;
        out_act = kComboActions[idx];
    } else {
        return false;
    }
    if (out_idx) *out_idx = idx;
    out_alt = (R32(NodeVa(g_nodes_va, g_kb_row_id[size_t(out_act)]) + 0x50) == 1u);
    return true;
}

void StartNativeCapture(t6::keys::Action act, bool is_alt) {
    t6::keys::ClearState();
    g_kb_capture_act.store(int(act), std::memory_order_relaxed);
    g_kb_capture_alt.store(is_alt, std::memory_order_relaxed);
    g_kb_capture_start_ms.store(GetTickCount64(), std::memory_order_relaxed);
    WriteKbChoiceText(act, is_alt, is_alt ? "PRESS ALT..." : "PRESS KEY...");
    g_kb_capture.store(true, std::memory_order_release);
    g_pending_sfx.store(kSfxConfirm, std::memory_order_release);
}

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
        case kSelHdrOutput:
            return (app::HdrDisplay().load(std::memory_order_relaxed) && s.hdr_output) ? 1u : 0u;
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
        case kSelLanguage:
            for (size_t i = 0; i < std::size(kLanguageValues); i++) {
                if (kLanguageValues[i] == s.language) return uint32_t(i);
            }
            return 0u;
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
        case kSelHdrOutput:
            if (app::HdrDisplay().load(std::memory_order_relaxed)) {
                s.hdr_output = (idx != 0);
                app::Save();
            }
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
        case kSelLanguage:
            if (idx < std::size(kLanguageValues)) s.language = kLanguageValues[idx];
            app::Save();
            break;
        default:
            break;
    }
}

void DrawNativeText(PPCContext& __restrict ctx, uint32_t x, uint32_t y, uint32_t scale, uint32_t color,
                    uint32_t& str_va, uint32_t cap, const char* text, uint32_t pref = 1u) {
    const uint32_t font_mgr = R32(kFontMgrPtrVa);
    if (!font_mgr || !R32(kFontIconMgrPtrVa)) return;

    uint32_t font_pref = pref;
    uint32_t font_id = uint32_t(kernel::CallGuest(ctx, kGetFontIdFn, &font_pref, 1)) & 0xFFu;
    if ((font_id >= 6u || R32(font_mgr + 16u + font_id * 256u) == 0u) && font_pref != 1u) {
        font_pref = 1u;
        font_id = uint32_t(kernel::CallGuest(ctx, kGetFontIdFn, &font_pref, 1)) & 0xFFu;
    }
    if (font_id >= 6u || R32(font_mgr + 16u + font_id * 256u) == 0u) return;

    if (!str_va) {
        str_va = mem::AllocSystem(cap, 16u);
        if (!str_va) return;
    }

    size_t len = std::min(std::strlen(text), size_t(cap - 1u));
    std::memcpy(kernel::g_base + str_va, text, len);
    kernel::g_base[str_va + len] = 0;

    const uint32_t setup_args[7] = {1u, kFmtFontSetupVa, font_id, 0u, color, scale, 0u};
    kernel::CallGuest(ctx, kFontPrintfFn, setup_args, 7);

    const uint32_t text_args[6] = {1u, kFmtFontDrawVa, x, y, color, str_va};
    kernel::CallGuest(ctx, kFontPrintfFn, text_args, 6);
}

void DrawNativeFps(PPCContext& __restrict ctx) {
    if (!*t6::menu::FpsCounterFlag()) return;
    const int fps = std::max(0, g_fps_rounded.load(std::memory_order_relaxed));
    char buf[32];
    if (std::snprintf(buf, sizeof(buf), "FPS %d", fps) <= 0) return;
    DrawNativeText(ctx, kFpsTextX, kFpsTextY, kFpsTextScale, kFpsTextColor, g_fps_str_va, 32u, buf, 2u);
}

struct SceneDofSlot {
    uint32_t vtable_va;
    uint32_t orig_fn;
};
constexpr size_t kMaxSceneDofSlots = 32;
SceneDofSlot g_scene_dof_slots[kMaxSceneDofSlots]{};
std::atomic<size_t> g_scene_dof_count{0};
uint32_t g_scene_dof_thunk = 0;

void OnSceneDofCheck(PPCContext& __restrict ctx, uint8_t* base) {
    if (uint32_t(ctx.lr) == kDofCheckReturnLr) {
        ctx.r[3] = 1;
        return;
    }
    const uint32_t obj = uint32_t(ctx.r[3]);
    const uint32_t vt = obj ? R32(obj) : 0u;
    const size_t n = g_scene_dof_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; i++) {
        if (g_scene_dof_slots[i].vtable_va == vt) {
            ppc_icall(ctx, base, g_scene_dof_slots[i].orig_fn);
            return;
        }
    }
    ctx.r[3] = 0;
}

void EnsureSceneDofHook() {
    if (!g_scene_dof_thunk) return;
    const uint32_t scene = R32(kActiveScenePtrVa);
    if (!scene || !mem::IsCommitted(scene)) return;
    const uint32_t vt = R32(scene);
    if (vt < kRdataStartVa || vt + kSceneDofSlotOffset + 4u > kRdataEndVa || (vt & 3u) != 0u) return;
    const uint32_t slot_va = vt + kSceneDofSlotOffset;
    const uint32_t cur = R32(slot_va);
    if (cur == g_scene_dof_thunk) return;
    if (!dispatch::InCode(cur)) return;
    static std::mutex lock;
    std::lock_guard guard(lock);
    if (R32(slot_va) == g_scene_dof_thunk) return;
    const size_t n = g_scene_dof_count.load(std::memory_order_relaxed);
    for (size_t i = 0; i < n; i++) {
        if (g_scene_dof_slots[i].vtable_va == vt) {
            W32(slot_va, g_scene_dof_thunk);
            return;
        }
    }
    if (n >= kMaxSceneDofSlots) return;
    g_scene_dof_slots[n] = {vt, cur};
    g_scene_dof_count.store(n + 1, std::memory_order_release);
    W32(slot_va, g_scene_dof_thunk);
    LOGR("t6: hooked scene vtable %08X+%u (orig %08X) to disable Depth of Field", vt, kSceneDofSlotOffset, cur);
}

uint32_t g_edge_aa_slot_va = 0;

uint32_t FindEdgeBlurAaSlot() {
    if (g_edge_aa_slot_va && mem::IsCommitted(g_edge_aa_slot_va) &&
        R32(g_edge_aa_slot_va) == kEdgeBlurAaShaderId) {
        return g_edge_aa_slot_va;
    }
    g_edge_aa_slot_va = 0;
    const uint32_t gm = R32(kGameMgrHandleVa + 16u);
    if (!gm || !mem::IsCommitted(gm + 892u)) return 0;
    if (R32(gm + 12u) != R32(kGameMgrHandleVa + 20u)) return 0;
    const uint32_t mgr = R32(gm + 888u);
    if (!mgr || !mem::IsCommitted(mgr + 536u)) return 0;
    for (uint32_t i = 0; i < 2u; i++) {
        const uint32_t entry = R32(mgr + 488u + i * 24u);
        if (!entry || !mem::IsCommitted(entry + 100u)) continue;
        if (R32(entry + 12u) != R32(mgr + 492u + i * 24u)) continue;
        const uint32_t vec = R32(entry + 96u);
        const uint32_t count = R32(entry + 88u);
        if (!vec || !count || count > 4096u || !mem::IsCommitted(vec + 8u)) continue;
        const uint32_t arr = R32(vec + 4u);
        if (!arr || !mem::IsCommitted(arr)) continue;
        for (uint32_t k = 0; k < count; k++) {
            const uint32_t slot = arr + k * 4u;
            if (R32(slot) == kEdgeBlurAaShaderId) {
                g_edge_aa_slot_va = slot;
                LOGR("t6: located Edge Blur AA shader 0x%08X at slot %08X", kEdgeBlurAaShaderId, slot);
                return slot;
            }
        }
    }
    return 0;
}

PPCFunc* g_orig_init_rt = nullptr;

void OnInitRenderTargets(PPCContext& __restrict ctx, uint8_t* base) {
    const uint32_t app_va = uint32_t(ctx.r[3]);
    if (app_va && mem::IsCommitted(app_va + 184u) &&
        R32(app_va + 176u) == 1024u && R32(app_va + 180u) == 576u) {
        W32(app_va + 176u, 1280u);
        W32(app_va + 180u, 720u);
        LOGR("t6: upgraded internal render target from 1024x576 to native 1280x720");
    }
    if (g_orig_init_rt) g_orig_init_rt(ctx, base);
}

void OnPostProcessPass(PPCContext& __restrict ctx, uint8_t* base) {
    EnsureSceneDofHook();
    const uint32_t masked_slot = FindEdgeBlurAaSlot();
    if (masked_slot) W32(masked_slot, kEdgeBlurAaDisabledId);
    const uint32_t saved_ssaa = mem::IsCommitted(kHighResColorTargetVa + 4u) ? R32(kHighResColorTargetVa) : 0xFFFFFFFFu;
    if (saved_ssaa != 0xFFFFFFFFu) W32(kHighResColorTargetVa, 0xFFFFFFFFu);
    ppc_icall(ctx, base, kOrigPostProcessFn);
    if (saved_ssaa != 0xFFFFFFFFu) W32(kHighResColorTargetVa, saved_ssaa);
    if (masked_slot) W32(masked_slot, kEdgeBlurAaShaderId);
}

void OnFontDraw(PPCContext& __restrict ctx, uint8_t* base) {
    if (g_image_verified) {
        W32(kMotionBlurModeVa, *t6::menu::MotionBlurFlag() ? 0u : 1u);
        EnsureSceneDofHook();
    }
    const uint32_t node_va = uint32_t(ctx.r[3]);
    if (node_va && R32(node_va + 84u) == 1u) {
        if (uint32_t sfx = g_pending_sfx.exchange(0u, std::memory_order_acq_rel)) {
            const uint32_t args[3] = {sfx, 0u, 0u};
            kernel::CallGuest(ctx, kPlayMenuSfxFn, args, 3);
        }
        DrawNativeFps(ctx);
        constexpr uint32_t kCaptionX = 194u;
        constexpr uint32_t kCaptionBaseY = 140u;
        constexpr uint32_t kCaptionRowStep = 31u;
        constexpr uint32_t kCaptionScale = 90u;

        t6::keys::Action kb_act{};
        bool kb_alt = false;
        uint32_t kb_idx = 0;
        if (g_kb_in_sub.load(std::memory_order_relaxed) && !t6::menu::Open() &&
            ActiveNativeKbAction(kb_act, kb_alt, &kb_idx)) {
            const bool cap = g_kb_capture.load(std::memory_order_relaxed);
            const char* hint = cap ? "Press any key to bind. Press Del to clear or Esc to cancel."
                                   : "Left/Right: Select Key or Alt. Press Enter/A to rebind or Del to clear.";
            DrawNativeText(ctx, kCaptionX, kCaptionBaseY + kb_idx * kCaptionRowStep, kCaptionScale, kFpsTextColor,
                           g_kb_hint_va, 96u, hint, 0u);
        } else if (g_expanded && g_nodes_va && !t6::menu::Open() &&
                   R8(NodeVa(g_nodes_va, kNodeGameOption) + 0x58) == 1u &&
                   R32(NodeVa(g_nodes_va, kNodeGameOption) + 0x50) == 6u) {
            const bool restart_needed = app::ResolveLanguage(app::Get().language) != app::BootLanguage();
            const char* cap_text = restart_needed ? "Language changed. Restart the game to apply changes."
                                                  : "Select display language. Restart the game to apply changes.";
            DrawNativeText(ctx, kCaptionX, kCaptionBaseY + 6u * kCaptionRowStep, kCaptionScale, kFpsTextColor,
                           g_kb_hint_va, 96u, cap_text, 0u);
        }
    }
    ppc_icall(ctx, base, kOrigFontDrawFn);
}

void OnScrollTextFadeIn(PPCContext& __restrict ctx, uint8_t* base) {
    const uint32_t widget_va = uint32_t(ctx.r[3]);
    if (widget_va && g_exit_id && std::strcmp(reinterpret_cast<const char*>(base + widget_va + 92u), "EXIT") == 0) {
        constexpr char kExitHint[] = "Exit the game.";
        std::memcpy(base + widget_va + 92u, kExitHint, sizeof(kExitHint));
        kernel::CallGuest(ctx, kTextWidgetLayoutFn, {widget_va});
    }
    ppc_icall(ctx, base, kOrigScrollTextFadeInFn);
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

void OnResetKeyboardDefaults(PPCContext& __restrict ctx, uint8_t* /*base*/) {
    const uint32_t state_va = uint32_t(ctx.r[4]);
    const uint32_t st = R32(state_va);

    if (st == 1u) {
        const uint32_t args[3] = {kSfxConfirm, 0u, 0u};
        kernel::CallGuest(ctx, kPlayMenuSfxFn, args, 3);
        g_kb_capture.store(false, std::memory_order_release);
        t6::keys::ResetDefaults();
        app::Save();
        RefreshAllKbRows();
    }

    W32(state_va, 0x80000002u);
    ctx.r[3] = 2;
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
            RefreshHdrChoices();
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
    const uint32_t str_keyboard = AllocGuestString("KEYBOARD SETUP");
    const uint32_t str_kb_basic = AllocGuestString("BASIC CONTROLS");
    const uint32_t str_kb_combo = AllocGuestString("COMBO SHORTCUTS");

    if (!str_empty_cap || !str_recomp || !str_keyboard || !str_kb_basic || !str_kb_combo) return;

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
    specs.push_back({kSelHdrOutput, "HDR OUTPUT", 0, {"OFF", "ON"}});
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

    SelectorSpec lang_spec{
        kSelLanguage, "LANGUAGE", 0, {std::begin(kLanguageLabels), std::end(kLanguageLabels)}};

    uint32_t extra = 0u;
    for (const auto& sp : specs) extra += 1u + uint32_t(sp.choices.size());
    extra += 1u + uint32_t(lang_spec.choices.size());
    extra += 3u + uint32_t(t6::keys::kActionCount) * 3u;
    extra += 2u;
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
    uint32_t next_id = first_sel_id;
    std::vector<uint32_t> sel_ids(specs.size());
    for (size_t i = 0; i < specs.size(); i++) {
        sel_ids[i] = next_id;
        next_id += 1u + uint32_t(specs[i].choices.size());
    }
    const uint32_t lang_sid = next_id;
    next_id += 1u + uint32_t(lang_spec.choices.size());
    const uint32_t kb_menu_id = next_id++;
    const uint32_t kb_basic_id = next_id++;
    const uint32_t kb_combo_id = next_id++;
    const uint32_t kb_basic_first = next_id;
    const uint32_t kb_combo_first = kb_basic_first + uint32_t(std::size(kBasicActions)) * 3u;
    next_id += uint32_t(t6::keys::kActionCount) * 3u;
    const uint32_t exit_id = next_id;

    W32(n_opt + 0x08, 6u);
    W32(n_sys + 0x18, kNodeRecomp);

    InitNode(new_nodes_va, kNodeRecomp,
             kNodeOptions,
             uint32_t(specs.size() + 1u),
             2u,
             first_sel_id,
             kNodeSystem,
             kb_menu_id,
             1u, 1u, 1u,
             3u);
    WriteStringRow(new_strings_va, kNodeRecomp, str_recomp, str_neg1, str_opt_caption, str_warn_excel, str_neg1);

    InitNode(new_nodes_va, kb_menu_id,
             kNodeOptions,
             3u,
             2u,
             kb_basic_id,
             kNodeRecomp,
             0u,
             1u, 1u, 1u,
             3u);
    WriteStringRow(new_strings_va, kb_menu_id, str_keyboard, str_neg1, str_opt_caption, str_warn_excel, str_neg1);

    InitNode(new_nodes_va, kb_basic_id,
             kb_menu_id,
             uint32_t(std::size(kBasicActions)),
             2u,
             kb_basic_first,
             0u,
             kb_combo_id,
             1u, 1u, 1u,
             4u);
    WriteStringRow(new_strings_va, kb_basic_id, str_kb_basic, str_neg1, str_empty_cap, str_warn_excel, str_neg1);

    InitNode(new_nodes_va, kb_combo_id,
             kb_menu_id,
             uint32_t(std::size(kComboActions)),
             2u,
             kb_combo_first,
             kb_basic_id,
             kNodeKeyboardDefault,
             1u, 1u, 1u,
             4u);
    WriteStringRow(new_strings_va, kb_combo_id, str_kb_combo, str_neg1, str_empty_cap, str_warn_excel, str_neg1);

    InitNode(new_nodes_va, kNodeKeyboardDefault,
             kb_menu_id,
             0u,
             3u,
             0u,
             kb_combo_id,
             0u,
             1u, 1u, 3u,
             4u);
    WriteStringRow(new_strings_va, kNodeKeyboardDefault, AllocGuestString("DEFAULT"), str_def_title, str_def_cap,
                   str_warn_excel, str_warn_id);

    auto emit_kb_group = [&](const t6::keys::Action* actions, size_t count, uint32_t parent_id, uint32_t base_id) {
        for (size_t i = 0; i < count; i++) {
            const t6::keys::Action act = actions[i];
            const uint32_t sid = base_id + uint32_t(i) * 3u;
            const uint32_t prev_id = (i == 0) ? 0u : sid - 3u;
            const uint32_t next_sib = (i + 1 < count) ? sid + 3u : 0u;
            g_kb_row_id[size_t(act)] = sid;
            g_kb_choice_va[size_t(act)][0] = AllocGuestBuffer(32u);
            g_kb_choice_va[size_t(act)][1] = AllocGuestBuffer(32u);

            InitNode(new_nodes_va, sid,
                     parent_id,
                     2u,
                     4u,
                     sid + 1u,
                     prev_id,
                     next_sib,
                     1u, 1u, 1u,
                     5u,
                     0u);
            WriteStringRow(new_strings_va, sid, AllocGuestString(t6::keys::Info(act).label), str_neg1, str_empty_cap,
                           str_warn_excel, str_neg1);

            for (uint32_t c = 0; c < 2u; c++) {
                const uint32_t cid = sid + 1u + c;
                InitNode(new_nodes_va, cid,
                         sid,
                         0u,
                         2u,
                         0u,
                         c == 0u ? 0u : cid - 1u,
                         c == 0u ? cid + 1u : 0u,
                         1u, 1u, 1u,
                         6u);
                WriteStringRow(new_strings_va, cid, g_kb_choice_va[size_t(act)][c], str_neg1, str_empty_cap,
                               str_warn_excel, str_neg1);
            }
        }
    };

    emit_kb_group(kBasicActions, std::size(kBasicActions), kb_basic_id, kb_basic_first);
    emit_kb_group(kComboActions, std::size(kComboActions), kb_combo_id, kb_combo_first);
    RefreshAllKbRows();

    const uint32_t main_id = R32(n_opt + 0x04);
    const uint32_t after = R32(n_opt + 0x18);
    if (main_id < kOrigNodeCount && after < kOrigNodeCount) {
        const uint32_t depth = R32(n_opt + 0x54);
        W32(NodeVa(new_nodes_va, main_id) + 0x08, R32(NodeVa(new_nodes_va, main_id) + 0x08) + 1u);
        W32(n_opt + 0x18, exit_id);
        if (after) W32(NodeVa(new_nodes_va, after) + 0x14, exit_id);
        InitNode(new_nodes_va, exit_id,
                 main_id,
                 1u,
                 2u,
                 exit_id + 1u,
                 kNodeOptions,
                 after,
                 R32(n_opt + 0x20), R32(n_opt + 0x24), R32(n_opt + 0x28),
                 depth);
        const uint32_t str_exit = AllocGuestString("EXIT");
        WriteStringRow(new_strings_va, exit_id, str_exit, str_neg1, str_neg1, str_warn_excel, str_neg1);
        InitNode(new_nodes_va, exit_id + 1u,
                 exit_id,
                 0u,
                 2u,
                 0u,
                 0u,
                 0u,
                 1u, 1u, 1u,
                 depth + 1u);
        WriteStringRow(new_strings_va, exit_id + 1u, str_exit, str_neg1, str_empty_cap, str_warn_excel, str_neg1);
        g_exit_id = exit_id;
    } else {
        LOGR("t6: main menu layout mismatch, no EXIT");
    }

    g_kb_menu_id = kb_menu_id;
    g_kb_basic_id = kb_basic_id;
    g_kb_combo_id = kb_combo_id;

    auto emit_selector = [&](const SelectorSpec& sp, uint32_t sid, uint32_t parent, uint32_t prev_id,
                             uint32_t next_sib) {
        const uint32_t first_choice = sid + 1u;
        const uint32_t nchoices = uint32_t(sp.choices.size());
        const uint32_t init_idx = std::min(SettingsToIndex(sp.kind), nchoices > 0 ? nchoices - 1u : 0u);

        g_sel_node_id[sp.kind] = sid;
        g_sel_count[sp.kind] = nchoices;
        g_sel_last[sp.kind] = init_idx;

        InitNode(new_nodes_va, sid,
                 parent,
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
            uint32_t choice_va = 0;
            if (sp.kind == kSelHdrOutput && c < 2u) {
                choice_va = AllocGuestBuffer(24u);
                g_hdr_choice_va[c] = choice_va;
            } else {
                choice_va = AllocGuestString(sp.choices[c].c_str());
            }
            WriteStringRow(new_strings_va, cid, choice_va, str_neg1, cap_va, str_warn_excel, str_neg1);
        }
    };

    for (size_t i = 0; i < specs.size(); i++) {
        const uint32_t prev_id = (i == 0) ? 0u : sel_ids[i - 1];
        const uint32_t next_sib = (i + 1 < specs.size()) ? sel_ids[i + 1] : kNodeDefault;
        emit_selector(specs[i], sel_ids[i], kNodeRecomp, prev_id, next_sib);
    }
    RefreshHdrChoices(true);

    const uint32_t n_game = NodeVa(new_nodes_va, kNodeGameOption);
    const uint32_t n_demo = NodeVa(new_nodes_va, kNodeDemoSkip);
    const uint32_t n_gdef = NodeVa(new_nodes_va, kNodeGameDefault);
    W32(n_game + 0x08, 8u);
    W32(n_demo + 0x18, lang_sid);
    W32(n_gdef + 0x14, lang_sid);
    emit_selector(lang_spec, lang_sid, kNodeGameOption, kNodeDemoSkip, kNodeGameDefault);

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

    LOGR("t6: installed native RECOMP SETTINGS, KEYBOARD SETUP, and GAME OPTIONS LANGUAGE (%u total nodes)",
         total_nodes);
}

}  // namespace

void PatchRecompMenu() {
    const uint32_t n_opt = NodeVa(kOrigNodesBase, kNodeOptions);
    const uint32_t n_game = NodeVa(kOrigNodesBase, kNodeGameOption);
    const uint32_t n_demo = NodeVa(kOrigNodesBase, kNodeDemoSkip);
    const uint32_t n_gdef = NodeVa(kOrigNodesBase, kNodeGameDefault);
    const uint32_t n_sys = NodeVa(kOrigNodesBase, kNodeSystem);
    const uint32_t n_rec = NodeVa(kOrigNodesBase, kNodeRecomp);
    const uint32_t n_def = NodeVa(kOrigNodesBase, kNodeDefault);

    if (R32(n_opt + 0x00) != kNodeOptions || R32(n_opt + 0x08) != 4u || R32(n_opt + 0x10) != kNodeGameOption ||
        R32(n_game + 0x00) != kNodeGameOption || R32(n_game + 0x08) != 7u ||
        R32(n_demo + 0x18) != kNodeGameDefault || R32(n_gdef + 0x14) != kNodeDemoSkip ||
        R32(n_sys + 0x00) != kNodeSystem || R32(n_sys + 0x04) != kNodeOptions || R32(n_sys + 0x08) != 5u ||
        R32(n_sys + 0x10) != kNodeRecomp || R32(n_sys + 0x18) != 0u ||
        R32(n_rec + 0x00) != kNodeRecomp || R32(n_rec + 0x04) != kNodeSystem || R32(n_rec + 0x18) != kNodeDefault ||
        R32(n_rec + 0x24) != 8u ||
        R32(n_def + 0x00) != kNodeDefault || R32(n_def + 0x14) != kNodeRecomp ||
        R32(kVtableConcrete + kNode125ActivateSlot) != kDefaultActivateFn ||
        R32(kVtableConcrete + kNode136ActivateSlot) != kDefaultActivateFn) {
        LOGR("t6: menu layout mismatch, skipping native menu patch");
        return;
    }

    const uint32_t kb_thunk = dispatch::HostThunk(&OnResetKeyboardDefaults);
    W32(kVtableConcrete + kNode136ActivateSlot, kb_thunk);
    if (R32(kVtableBase + kNode136ActivateSlot) == kDefaultActivateFn) {
        W32(kVtableBase + kNode136ActivateSlot, kb_thunk);
    }

    const uint32_t def_thunk = dispatch::HostThunk(&OnRestoreDefaults);
    W32(kVtableConcrete + kNode125ActivateSlot, def_thunk);
    if (R32(kVtableBase + kNode125ActivateSlot) == kDefaultActivateFn) {
        W32(kVtableBase + kNode125ActivateSlot, def_thunk);
    }

    g_image_verified = true;
    W32(kMotionBlurModeVa, *t6::menu::MotionBlurFlag() ? 0u : 1u);

    if (R32(kFontDrawVtableSlotVa) == kOrigFontDrawFn &&
        std::strcmp(reinterpret_cast<const char*>(kernel::g_base + kFmtFontSetupVa), "%F%A%C%S%o") == 0 &&
        std::strcmp(reinterpret_cast<const char*>(kernel::g_base + kFmtFontDrawVa), "%h%v%C%s\n") == 0) {
        W32(kFontDrawVtableSlotVa, dispatch::HostThunk(&OnFontDraw));
        LOGR("t6: hooked native FontManager draw pass for in-game FPS counter");
    } else {
        LOGR("t6: font draw vtable mismatch, skipping native FPS counter hook");
    }

    if (R32(kScrollTextFadeInSlotVa) == kOrigScrollTextFadeInFn) {
        W32(kScrollTextFadeInSlotVa, dispatch::HostThunk(&OnScrollTextFadeIn));
    }

    if (R32(kParticleCollectorVtableSlotVa) == kOrigParticleCollectorFn &&
        R32(kParticleWorkerVtableSlotVa) == kOrigParticleWorkerFn) {
        W32(kParticleCollectorVtableSlotVa, dispatch::HostThunk(&OnParticleCollectorTask));
        W32(kParticleWorkerVtableSlotVa, dispatch::HostThunk(&OnParticleWorkerTask));
        LOGR("t6: patched particle barrier worker/collector vtables (PulseEvent race fix)");
    } else {
        LOGR("t6: particle barrier vtable mismatch, skipping PulseEvent race fix");
    }

    g_scene_dof_thunk = dispatch::HostThunk(&OnSceneDofCheck);
    const uint32_t post_thunk = dispatch::HostThunk(&OnPostProcessPass);
    uint32_t post_slots = 0;
    for (uint32_t va = kRdataStartVa; va < kRdataEndVa; va += 4u) {
        if (R32(va) == kOrigPostProcessFn) {
            W32(va, post_thunk);
            post_slots++;
            LOGR("t6: hooked post-process vtable slot %08X (sub_%08X)", va, kOrigPostProcessFn);
        }
    }
    if (post_slots == 0) {
        LOGR("t6: post-process vtable slot not found in .rdata, using FontDraw fallback for DoF hook");
    }
    dispatch::Override(kInitRenderTargetsFn, &OnInitRenderTargets, &g_orig_init_rt);
}

void SetCurrentFps(double fps) {
    const double clamped = std::clamp(fps, 0.0, 9999.0);
    g_fps_rounded.store(int(std::lround(clamped)), std::memory_order_relaxed);
}

void SyncNativeMenu() {
    if (!g_image_verified) return;

    W32(kMotionBlurModeVa, *t6::menu::MotionBlurFlag() ? 0u : 1u);

    if (!g_expanded) {
        if (R32(kMenuMgrVa + 0x04) == kOrigNodesBase && R32(kMenuMgrVa + 0x08) == kOrigStringsBase) {
            BuildExpandedMenu();
        }
        return;
    }

    {
        const uint32_t mb_sel_va = NodeVa(g_nodes_va, kNodeMotionBlur) + 0x50;
        const uint32_t want_mb = *t6::menu::MotionBlurFlag() ? 0u : 1u;
        const bool sys_open = R8(NodeVa(g_nodes_va, kNodeSystem) + 0x58) == 1u;
        if (sys_open) {
            const uint32_t cur_mb = R32(mb_sel_va);
            if (!g_mb_sys_open) {
                W32(mb_sel_va, want_mb);
                g_mb_node_last = want_mb;
                g_mb_sys_open = true;
            } else if (cur_mb != g_mb_node_last && cur_mb <= 1u) {
                g_mb_node_last = cur_mb;
                *t6::menu::MotionBlurFlag() = (cur_mb == 0u);
                W32(kMotionBlurModeVa, cur_mb);
                app::Save();
            } else if (want_mb != g_mb_node_last) {
                W32(mb_sel_va, want_mb);
                g_mb_node_last = want_mb;
            }
        } else {
            g_mb_sys_open = false;
            if (R32(mb_sel_va) != want_mb) W32(mb_sel_va, want_mb);
            g_mb_node_last = want_mb;
        }
    }

    RefreshHdrChoices();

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

    if (g_exit_id && !g_exiting && R8(NodeVa(g_nodes_va, g_exit_id) + 0x58) == 1u) {
        g_exiting = true;
        PostMessageW(static_cast<HWND>(app::Window()), WM_CLOSE, 0, 0);
    }

    t6::keys::Action active_act{};
    bool active_alt = false;
    bool in_sub = ActiveNativeKbAction(active_act, active_alt);
    bool was_in_sub = g_kb_in_sub.exchange(in_sub, std::memory_order_relaxed);
    if (in_sub && !was_in_sub) {
        g_kb_sub_entered_ms.store(GetTickCount64(), std::memory_order_relaxed);
    } else if (!in_sub && was_in_sub && g_kb_capture.exchange(false, std::memory_order_acq_rel)) {
        RefreshAllKbRows();
    }

    if (!g_kb_capture.load(std::memory_order_acquire) && t6::keys::Revision() != g_kb_last_rev) {
        RefreshAllKbRows();
    }
}

bool OnNativeKeyDown(uintptr_t wp, intptr_t lp) {
    int vk = t6::keys::ResolveMessageVk(wp, lp);
    if (g_kb_capture.load(std::memory_order_acquire)) {
        if (vk == VK_F10) {
            int act_idx = g_kb_capture_act.load(std::memory_order_relaxed);
            g_kb_capture.store(false, std::memory_order_release);
            if (act_idx >= 0 && act_idx < int(t6::keys::kActionCount)) RefreshKbRow(t6::keys::Action(act_idx));
            return false;
        }
        if (vk == VK_F3) return true;
        if (GetTickCount64() - g_kb_capture_start_ms.load(std::memory_order_relaxed) < 60) return true;
        int act_idx = g_kb_capture_act.load(std::memory_order_relaxed);
        bool is_alt = g_kb_capture_alt.load(std::memory_order_relaxed);
        g_kb_capture.store(false, std::memory_order_release);
        t6::keys::ClearState();
        g_kb_capture_done_ms.store(GetTickCount64(), std::memory_order_relaxed);
        g_kb_wait_release.store(true, std::memory_order_relaxed);
        if (act_idx >= 0 && act_idx < int(t6::keys::kActionCount)) {
            auto act = t6::keys::Action(act_idx);
            if (vk == VK_ESCAPE) {
                RefreshKbRow(act);
                g_pending_sfx.store(kSfxCancel, std::memory_order_release);
            } else {
                int new_vk = (vk == VK_DELETE) ? 0 : vk;
                if (is_alt) t6::keys::SetAlt(act, new_vk);
                else t6::keys::SetPrimary(act, new_vk);
                app::Save();
                RefreshKbRow(act);
                g_kb_last_rev = t6::keys::Revision();
                g_pending_sfx.store(new_vk ? kSfxConfirm : kSfxCancel, std::memory_order_release);
            }
        }
        return true;
    }

    t6::keys::Action act{};
    bool is_alt = false;
    if (!ActiveNativeKbAction(act, is_alt) || !g_kb_in_sub.load(std::memory_order_relaxed)) return false;
    uint64_t now = GetTickCount64();
    if (now - g_kb_sub_entered_ms.load(std::memory_order_relaxed) < 220 ||
        now - g_kb_capture_done_ms.load(std::memory_order_relaxed) < 220) {
        return false;
    }

    if (vk == VK_DELETE) {
        if (is_alt) t6::keys::SetAlt(act, 0);
        else t6::keys::SetPrimary(act, 0);
        app::Save();
        RefreshKbRow(act);
        g_kb_last_rev = t6::keys::Revision();
        g_pending_sfx.store(kSfxCancel, std::memory_order_release);
        return true;
    }

    if (vk == VK_RETURN || vk == VK_SPACE || vk == t6::keys::Primary(t6::keys::kLk) ||
        vk == t6::keys::Alt(t6::keys::kLk)) {
        StartNativeCapture(act, is_alt);
        return true;
    }

    return false;
}

bool OnNativePad(const input::Pad& raw_pad, const input::Pad& combined) {
    bool raw_a = (raw_pad.buttons & input::kA) != 0;
    if (g_kb_capture.load(std::memory_order_acquire)) {
        g_prev_raw_a.store(raw_a, std::memory_order_relaxed);
        return true;
    }
    if (g_kb_wait_release.load(std::memory_order_relaxed)) {
        g_prev_raw_a.store(raw_a, std::memory_order_relaxed);
        uint64_t elapsed = GetTickCount64() - g_kb_capture_done_ms.load(std::memory_order_relaxed);
        if (elapsed < 180 || combined.buttons != 0) return true;
        g_kb_wait_release.store(false, std::memory_order_relaxed);
        return false;
    }
    bool prev_a = g_prev_raw_a.exchange(raw_a, std::memory_order_relaxed);
    if (raw_a && !prev_a) {
        t6::keys::Action act{};
        bool is_alt = false;
        if (ActiveNativeKbAction(act, is_alt) && g_kb_in_sub.load(std::memory_order_relaxed)) {
            uint64_t now = GetTickCount64();
            if (now - g_kb_sub_entered_ms.load(std::memory_order_relaxed) >= 220 &&
                now - g_kb_capture_done_ms.load(std::memory_order_relaxed) >= 220) {
                StartNativeCapture(act, is_alt);
                return true;
            }
        }
    }
    return false;
}

}  // namespace t6
