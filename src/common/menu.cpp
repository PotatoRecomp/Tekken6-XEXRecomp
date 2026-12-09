#include "common/menu.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <imgui.h>

#include "app/app.h"
#include "audio/xaudio2.h"
#include "common/keys.h"
#include "core/input.h"
#include "gpu/backend.h"
#include "gpu/manifest.h"

namespace t6::menu {

namespace {

std::atomic<bool> g_open{false};
std::atomic<bool> g_kb_open{false};
bool g_kb_return_to_main = false;
std::atomic<bool> g_capture_active{false};
std::atomic<int> g_capture_action{-1};
std::atomic<bool> g_capture_alt{false};
std::atomic<uint64_t> g_capture_done_ms{0};
std::atomic<uint64_t> g_close_ms{0};
std::atomic<bool> g_wait_release{false};
bool g_fps_counter = false;
bool g_motion_blur = false;

bool g_display_held = false;
app::Settings g_display{};

constexpr ImVec4 kPanelBg{0.045f, 0.035f, 0.040f, 0.94f};
constexpr ImVec4 kBorder{0.78f, 0.16f, 0.18f, 0.90f};
constexpr ImVec4 kText{0.93f, 0.91f, 0.89f, 1.0f};
constexpr ImVec4 kHighlight{0.42f, 0.10f, 0.12f, 1.0f};
constexpr ImVec4 kHeading{0.92f, 0.72f, 0.28f, 1.0f};
constexpr ImVec4 kDim{0.65f, 0.62f, 0.60f, 1.0f};
constexpr ImVec4 kFrame{0.12f, 0.07f, 0.08f, 1.0f};
constexpr ImVec4 kFrameHovered{0.22f, 0.10f, 0.11f, 1.0f};
constexpr ImVec4 kButton{0.18f, 0.08f, 0.09f, 1.0f};
constexpr ImVec4 kButtonHovered{0.56f, 0.14f, 0.16f, 1.0f};
constexpr ImVec4 kLine{0.92f, 0.72f, 0.28f, 0.35f};

constexpr std::pair<ImGuiCol, ImVec4> kPanelColors[] = {
    {ImGuiCol_WindowBg, kPanelBg},
    {ImGuiCol_Border, kBorder},
    {ImGuiCol_Text, kText},
    {ImGuiCol_Header, kHighlight},
    {ImGuiCol_HeaderHovered, kHighlight},
    {ImGuiCol_HeaderActive, kHighlight},
    {ImGuiCol_Button, kButton},
    {ImGuiCol_ButtonHovered, kButtonHovered},
    {ImGuiCol_ButtonActive, kButtonHovered},
    {ImGuiCol_FrameBg, kFrame},
    {ImGuiCol_FrameBgHovered, kFrameHovered},
    {ImGuiCol_FrameBgActive, kHighlight},
    {ImGuiCol_ScrollbarGrab, kHighlight},
    {ImGuiCol_ScrollbarGrabHovered, kButtonHovered},
    {ImGuiCol_ScrollbarGrabActive, kHeading},
    {ImGuiCol_Separator, kLine},
    {ImGuiCol_NavHighlight, kHeading},
};

constexpr const char* kDisplayModeNames[] = {"FULLSCREEN", "BORDERLESS", "WINDOWED"};
constexpr uint32_t kFpsCaps[] = {30, 60, 75, 90, 120, 144, 165, 240, app::kFpsCapRefresh, 0};
constexpr uint32_t kMsaaValues[] = {0, 2, 4, 8};
constexpr const char* kMsaaNames[] = {"OFF", "2x", "4x", "8x"};
constexpr uint32_t kAaValues[] = {0, 1, 2, 3, 4};
constexpr const char* kAaNames[] = {"OFF", "FXAA 2x", "FXAA 4x", "CAS SHARPEN", "FXAA + CAS"};
constexpr uint32_t kAnisoValues[] = {0, 2, 4, 8, 16};
constexpr const char* kAnisoNames[] = {"GAME DEFAULT", "2x", "4x", "8x", "16x"};
constexpr uint32_t kAudioOutputs[] = {audio::kOutputAuto, audio::kOutputStereo, audio::kOutputSurround,
                                      audio::kOutputMono};
constexpr const char* kAudioOutputNames[] = {"AUTOMATIC", "2.0 STEREO", "5.1 SURROUND", "MONO"};
constexpr uint32_t kDumpFormats[] = {0, 1};
constexpr const char* kDumpFormatNames[] = {"PNG", "DDS"};
constexpr uint32_t kLanguageValues[] = {0,
                                        app::kEnglish,
                                        app::kJapanese,
                                        app::kFrench,
                                        app::kGerman,
                                        app::kSpanish,
                                        app::kItalian,
                                        app::kKorean,
                                        app::kRussian};
constexpr const char* kLanguageNames[] = {"AUTOMATIC", "ENGLISH", "JAPANESE", "FRENCH", "GERMAN",
                                          "SPANISH",   "ITALIAN", "KOREAN",   "RUSSIAN"};

int StepIndex(int index, int step, int count) {
    if (count <= 0) return 0;
    index = (index + step) % count;
    return index < 0 ? index + count : index;
}

int NearestIndex(const uint32_t* values, int count, uint32_t value) {
    int best = 0;
    uint32_t best_d = UINT32_MAX;
    for (int i = 0; i < count; i++) {
        uint32_t d = values[i] > value ? values[i] - value : value - values[i];
        if (d < best_d) {
            best_d = d;
            best = i;
        }
    }
    return best;
}

template <size_t N>
int StepTable(const uint32_t (&values)[N], uint32_t& value, int step) {
    int i = NearestIndex(values, int(N), value);
    if (step) {
        i = StepIndex(i, step, int(N));
        value = values[i];
    }
    return i;
}

int StepRange(int value, int lo, int hi, int inc, int step) {
    int count = (hi - lo) / inc + 1;
    return lo + inc * StepIndex((std::clamp(value, lo, hi) - lo) / inc, step, count);
}

void Section(const char* title) {
    float em = ImGui::GetFontSize();
    ImGui::Dummy(ImVec2(0, em * 0.45f));
    ImGui::PushStyleColor(ImGuiCol_Text, kHeading);
    ImGui::TextUnformatted(title);
    ImGui::PopStyleColor();
    ImGui::Separator();
    ImGui::Dummy(ImVec2(0, em * 0.18f));
}

constexpr float kValueEms = 13.0f;

struct RowBox {
    float em;
    float row_w;
    float row_h;
    float value_w;
    float block_w;
    float row_x;
    float row_y;
};

RowBox MeasureRow() {
    const ImGuiStyle& style = ImGui::GetStyle();
    RowBox box;
    box.em = ImGui::GetFontSize();
    box.row_w = ImGui::GetContentRegionAvail().x;
    box.row_h = ImGui::GetFrameHeight();
    box.value_w = box.em * kValueEms;
    box.block_w = box.row_h * 2 + box.value_w + style.ItemSpacing.x * 2;
    box.row_x = ImGui::GetCursorPosX();
    box.row_y = ImGui::GetCursorPosY();
    return box;
}

int OptionRow(const char* label, const char* value, bool disabled = false) {
    const ImGuiStyle& style = ImGui::GetStyle();
    RowBox box = MeasureRow();
    ImGui::BeginDisabled(disabled);
    ImGui::PushID(label);
    int step = 0;
    ImGui::Selectable("##row", false, ImGuiSelectableFlags_AllowOverlap, ImVec2(box.row_w, box.row_h));
    if (ImGui::IsItemFocused() && !disabled) {
        ImGui::GetWindowDrawList()->AddRectFilled(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                                                  ImGui::GetColorU32(ImGuiCol_Header));
        if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow) || ImGui::IsKeyPressed(ImGuiKey_GamepadDpadLeft)) step = -1;
        if (ImGui::IsKeyPressed(ImGuiKey_RightArrow) || ImGui::IsKeyPressed(ImGuiKey_GamepadDpadRight)) step = 1;
    }
    ImGui::SetCursorPos(ImVec2(box.row_x + style.ItemInnerSpacing.x, box.row_y));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::PushItemFlag(ImGuiItemFlags_NoNav | ImGuiItemFlags_ButtonRepeat, true);
    float block_x = box.row_x + box.row_w - box.block_w;
    ImGui::SetCursorPos(ImVec2(block_x, box.row_y));
    if (ImGui::ArrowButton("##dec", ImGuiDir_Left)) step = -1;
    float value_x = block_x + box.row_h + style.ItemSpacing.x;
    float pad = (box.value_w - ImGui::CalcTextSize(value).x) * 0.5f;
    ImGui::SetCursorPos(ImVec2(value_x + std::max(pad, 0.0f), box.row_y));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(value);
    ImGui::SetCursorPos(ImVec2(value_x + box.value_w + style.ItemSpacing.x, box.row_y));
    if (ImGui::ArrowButton("##inc", ImGuiDir_Right)) step = 1;
    ImGui::PopItemFlag();
    ImGui::PopID();
    ImGui::SetCursorPos(ImVec2(box.row_x, box.row_y));
    ImGui::Dummy(ImVec2(box.row_w, box.row_h));
    ImGui::EndDisabled();
    return disabled ? 0 : step;
}

bool ActionRow(const char* label, const char* button_label) {
    const ImGuiStyle& style = ImGui::GetStyle();
    RowBox box = MeasureRow();
    ImGui::PushID(label);
    ImGui::SetCursorPos(ImVec2(box.row_x + style.ItemInnerSpacing.x, box.row_y));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::SetCursorPos(ImVec2(box.row_x + box.row_w - box.block_w, box.row_y));
    bool clicked = ImGui::Button(button_label, ImVec2(box.block_w, box.row_h));
    ImGui::PopID();
    ImGui::SetCursorPos(ImVec2(box.row_x, box.row_y));
    ImGui::Dummy(ImVec2(box.row_w, box.row_h));
    return clicked;
}

const char* OnOff(bool on) { return on ? "ON" : "OFF"; }

void SaveNow() { app::Save(); }

void HoldDisplay() {
    if (!g_display_held) {
        g_display = app::Get();
        g_display_held = true;
    }
}

void ApplyDisplayPending() {
    if (!g_display_held) return;
    app::Settings& s = app::Get();
    s.display_mode = g_display.display_mode;
    s.width = g_display.width;
    s.height = g_display.height;
    g_display_held = false;
    app::ApplyDisplay();
    app::Save();
}

std::string FormatResolution(const app::Settings& s) {
    char buf[48];
    if (!s.width || !s.height) {
        app::Mode d = app::Desktop();
        std::snprintf(buf, sizeof(buf), "DESKTOP (%ux%u)", d.width, d.height);
        return buf;
    }
    std::snprintf(buf, sizeof(buf), "%u x %u", s.width, s.height);
    return buf;
}

std::string FormatFpsCap(uint32_t cap) {
    if (cap == 0) return "UNLIMITED";
    if (cap == app::kFpsCapRefresh) return "REFRESH";
    return std::to_string(cap) + " FPS";
}

void DrawRows() {
    app::Settings& s = app::Get();
    app::Settings& disp = g_display_held ? g_display : s;

    Section("DISPLAY");
    {
        int mode = std::clamp(int(disp.display_mode), 0, 2);
        if (int step = OptionRow("DISPLAY MODE", kDisplayModeNames[mode])) {
            HoldDisplay();
            g_display.display_mode = app::DisplayMode(StepIndex(mode, step, 3));
        }
    }
    {
        bool borderless = disp.display_mode == app::DisplayMode::Borderless;
        std::string res_text = FormatResolution(disp);
        if (int step = OptionRow("RESOLUTION", res_text.c_str(), borderless)) {
            HoldDisplay();
            std::vector<app::Mode> modes = DisplayModes();
            int cur = 0;
            if (g_display.width && g_display.height) {
                for (size_t i = 0; i < modes.size(); i++) {
                    if (modes[i].width == g_display.width && modes[i].height == g_display.height) {
                        cur = int(i) + 1;
                        break;
                    }
                }
            }
            int next = StepIndex(cur, step, int(modes.size()) + 1);
            if (next == 0) {
                g_display.width = 0;
                g_display.height = 0;
            } else {
                g_display.width = modes[size_t(next - 1)].width;
                g_display.height = modes[size_t(next - 1)].height;
            }
        }
    }
    {
        std::string pct = std::to_string(s.render_percent) + "%";
        if (int step = OptionRow("RENDER RESOLUTION", pct.c_str())) {
            s.render_percent = uint32_t(StepRange(int(s.render_percent), 20, 200, 10, step));
            SaveNow();
        }
    }
    if (OptionRow("VERTICAL SYNC", OnOff(s.vsync))) {
        s.vsync = !s.vsync;
        SaveNow();
    }
    {
        bool hdr_supported = app::HdrDisplay().load(std::memory_order_relaxed);
        const char* val = hdr_supported ? OnOff(s.hdr_output) : "NOT SUPPORTED";
        if (OptionRow("HDR OUTPUT", val, !hdr_supported)) {
            s.hdr_output = !s.hdr_output;
            SaveNow();
        }
    }
    {
        std::string cap_text = FormatFpsCap(s.fps_cap);
        if (int step = OptionRow("MAX FRAME RATE", cap_text.c_str())) {
            int cur = 0;
            for (int i = 0; i < int(std::size(kFpsCaps)); i++) {
                if (kFpsCaps[i] == s.fps_cap) {
                    cur = i;
                    break;
                }
            }
            s.fps_cap = kFpsCaps[StepIndex(cur, step, int(std::size(kFpsCaps)))];
            SaveNow();
        }
    }
    if (OptionRow("FPS COUNTER", OnOff(g_fps_counter))) {
        g_fps_counter = !g_fps_counter;
        SaveNow();
    }

    Section("GRAPHICS");
    {
        std::vector<app::Renderer> renderers = SupportedRenderers();
        app::Renderer effective = gpu::Renderer(s.renderer);
        bool locked = renderers.size() <= 1;
        if (int step = OptionRow("RENDERER", RendererLabel(effective), locked)) {
            int cur = 0;
            for (int i = 0; i < int(renderers.size()); i++) {
                if (renderers[size_t(i)] == effective) {
                    cur = i;
                    break;
                }
            }
            s.renderer = renderers[size_t(StepIndex(cur, step, int(renderers.size())))];
            SaveNow();
        }
    }
    if (OptionRow("ASYNC SHADERS", OnOff(s.async_shaders))) {
        s.async_shaders = !s.async_shaders;
        SaveNow();
    }
    {
        int i = StepTable(kAaValues, s.anti_aliasing, 0);
        if (int step = OptionRow("ANTI-ALIASING", kAaNames[i])) {
            StepTable(kAaValues, s.anti_aliasing, step);
            SaveNow();
        }
    }
    {
        int i = StepTable(kMsaaValues, s.msaa, 0);
        if (int step = OptionRow("MSAA", kMsaaNames[i])) {
            StepTable(kMsaaValues, s.msaa, step);
            SaveNow();
        }
    }
    {
        int i = StepTable(kAnisoValues, s.aniso, 0);
        if (int step = OptionRow("ANISOTROPIC FILTERING", kAnisoNames[i])) {
            StepTable(kAnisoValues, s.aniso, step);
            SaveNow();
        }
    }

    Section("GENERAL");
    {
        int i = StepTable(kAudioOutputs, s.audio_output, 0);
        if (int step = OptionRow("AUDIO OUTPUT", kAudioOutputNames[i])) {
            StepTable(kAudioOutputs, s.audio_output, step);
            audio::SetOutputMode(s.audio_output);
            SaveNow();
        }
    }
    if (OptionRow("PAUSE ON FOCUS LOSS", OnOff(s.pause_on_focus_loss))) {
        s.pause_on_focus_loss = !s.pause_on_focus_loss;
        SaveNow();
    }
    {
        int i = 0;
        for (int k = 0; k < int(std::size(kLanguageValues)); k++) {
            if (kLanguageValues[k] == s.language) {
                i = k;
                break;
            }
        }
        bool pending_restart = app::ResolveLanguage(s.language) != app::BootLanguage();
        std::string label = pending_restart ? std::string(kLanguageNames[i]) + " *" : std::string(kLanguageNames[i]);
        if (int step = OptionRow("LANGUAGE", label.c_str())) {
            i = StepIndex(i, step, int(std::size(kLanguageValues)));
            s.language = kLanguageValues[i];
            SaveNow();
        }
    }

    Section("INPUT");
    if (ActionRow("KEYBOARD SETUP", "CONFIGURE")) {
        OpenKeyboard(true);
    }

    Section("TEXTURES");
    if (OptionRow("TEXTURE REPLACEMENT", OnOff(s.custom_textures))) {
        s.custom_textures = !s.custom_textures;
        SaveNow();
    }
    if (OptionRow("TEXTURE DUMPING", OnOff(s.dump_textures))) {
        s.dump_textures = !s.dump_textures;
        SaveNow();
    }
    {
        int i = StepTable(kDumpFormats, s.texture_dump_format, 0);
        if (int step = OptionRow("DUMP FORMAT", kDumpFormatNames[i], !s.dump_textures)) {
            StepTable(kDumpFormats, s.texture_dump_format, step);
            SaveNow();
        }
    }
}

void DrawPanel() {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    float em = ImGui::GetFontSize();
    ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(std::min(em * 48.0f, vp->Size.x * 0.92f),
                                    std::min(em * 32.0f, vp->Size.y * 0.90f)),
                             ImGuiCond_Always);
    for (const auto& [col, color] : kPanelColors) ImGui::PushStyleColor(col, color);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 2.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(em * 1.5f, em * 1.1f));
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                                        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoTitleBar;
    if (ImGui::Begin("##settings", nullptr, kFlags)) {
        const char* title = "RECOMP SETTINGS";
        float title_pad = (ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(title).x) * 0.5f;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(title_pad, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, kHeading);
        ImGui::TextUnformatted(title);
        ImGui::PopStyleColor();

        float footer = ImGui::GetTextLineHeightWithSpacing() + ImGui::GetFrameHeightWithSpacing() + em * 0.8f;
        ImGui::BeginChild("##rows", ImVec2(0, -footer), ImGuiChildFlags_NavFlattened);
        DrawRows();
        ImGui::EndChild();

        ImGui::Separator();
        ImGui::PushStyleColor(ImGuiCol_Text, kDim);
        bool lang_pending = app::ResolveLanguage(app::Get().language) != app::BootLanguage();
        const char* hint = g_display_held
                               ? "Display changes apply when you press Apply"
                               : (lang_pending ? "* Language change takes effect after restarting the game"
                                               : "B / Esc / F10 closes  |  Left/Right changes values");
        ImGui::TextUnformatted(hint);
        ImGui::PopStyleColor();

        float bw = em * 7.5f;
        float buttons_pad = ImGui::GetContentRegionAvail().x - bw * 3.0f - ImGui::GetStyle().ItemSpacing.x * 2.0f;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(buttons_pad, 0.0f));
        if (ImGui::Button("Back", ImVec2(bw, 0))) Toggle();
        ImGui::SameLine();
        if (ImGui::Button("Defaults", ImVec2(bw, 0))) RestoreDefaults();
        ImGui::SameLine();
        ImGui::BeginDisabled(!g_display_held);
        if (ImGui::Button("Apply", ImVec2(bw, 0))) ApplyDisplayPending();
        ImGui::EndDisabled();
    }
    ImGui::End();
    ImGui::PopStyleVar(4);
    ImGui::PopStyleColor(int(std::size(kPanelColors)));
}

void DrawKeyboardPanel() {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    float em = ImGui::GetFontSize();
    ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(std::min(em * 46.0f, vp->Size.x * 0.92f),
                                    std::min(em * 34.0f, vp->Size.y * 0.90f)),
                             ImGuiCond_Always);
    for (const auto& [col, color] : kPanelColors) ImGui::PushStyleColor(col, color);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 2.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(em * 1.5f, em * 1.1f));
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                                        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoTitleBar;
    if (ImGui::Begin("##kb_setup", nullptr, kFlags)) {
        const char* title = "KEYBOARD SETUP";
        float title_pad = (ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(title).x) * 0.5f;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(title_pad, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, kHeading);
        ImGui::TextUnformatted(title);
        ImGui::PopStyleColor();

        ImGui::Spacing();
        float avail_w = ImGui::GetContentRegionAvail().x;
        float key_w = avail_w * 0.27f;
        float act_w = avail_w * 0.42f;
        float alt_w = avail_w * 0.27f;

        ImGui::PushStyleColor(ImGuiCol_Text, kHeading);
        float c0 = ImGui::GetCursorPosX();
        ImGui::SetCursorPosX(c0 + (key_w - ImGui::CalcTextSize("KEY").x) * 0.5f);
        ImGui::TextUnformatted("KEY");
        ImGui::SameLine();
        ImGui::SetCursorPosX(c0 + key_w + avail_w * 0.02f + (act_w - ImGui::CalcTextSize("ACTION").x) * 0.5f);
        ImGui::TextUnformatted("ACTION");
        ImGui::SameLine();
        ImGui::SetCursorPosX(c0 + key_w + act_w + avail_w * 0.04f + (alt_w - ImGui::CalcTextSize("ALT KEY").x) * 0.5f);
        ImGui::TextUnformatted("ALT KEY");
        ImGui::PopStyleColor();
        ImGui::Separator();

        float footer = ImGui::GetTextLineHeightWithSpacing() + ImGui::GetFrameHeightWithSpacing() + em * 0.8f;
        ImGui::BeginChild("##kb_rows", ImVec2(0, -footer), ImGuiChildFlags_NavFlattened);
        float inner_w = ImGui::GetContentRegionAvail().x;
        float col_key = inner_w * 0.27f;
        float col_act = inner_w * 0.42f;
        float col_alt = inner_w - col_key - col_act - ImGui::GetStyle().ItemSpacing.x * 2.0f;
        float row_h = ImGui::GetFrameHeight() + 4.0f;

        bool capturing = g_capture_active.load(std::memory_order_relaxed);
        int cap_act = g_capture_action.load(std::memory_order_relaxed);
        bool cap_alt = g_capture_alt.load(std::memory_order_relaxed);

        for (size_t i = 0; i < t6::keys::kActionCount; i++) {
            auto act = t6::keys::Action(i);
            const auto& info = t6::keys::Info(act);
            ImGui::PushID(int(i));

            auto draw_slot = [&](bool is_alt, float w) {
                bool active = capturing && cap_act == int(i) && cap_alt == is_alt;
                int vk = is_alt ? t6::keys::Alt(act) : t6::keys::Primary(act);
                const char* text = active ? "PRESS KEY..." : t6::keys::VkName(vk);
                if (active) {
                    ImGui::PushStyleColor(ImGuiCol_Button, kHighlight);
                    ImGui::PushStyleColor(ImGuiCol_Text, kHeading);
                } else if (vk == 0) {
                    ImGui::PushStyleColor(ImGuiCol_Button, kFrame);
                    ImGui::PushStyleColor(ImGuiCol_Text, kDim);
                } else {
                    ImGui::PushStyleColor(ImGuiCol_Button, kButton);
                    ImGui::PushStyleColor(ImGuiCol_Text, kText);
                }
                char bid[32];
                std::snprintf(bid, sizeof(bid), "%s##%c", text, is_alt ? 'a' : 'p');
                if (ImGui::Button(bid, ImVec2(w, row_h)) &&
                    GetTickCount64() - g_capture_done_ms.load(std::memory_order_relaxed) >= 180) {
                    g_capture_action.store(int(i), std::memory_order_relaxed);
                    g_capture_alt.store(is_alt, std::memory_order_relaxed);
                    g_capture_active.store(true, std::memory_order_release);
                }
                if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                    g_capture_active.store(false, std::memory_order_release);
                    if (is_alt) t6::keys::SetAlt(act, 0);
                    else t6::keys::SetPrimary(act, 0);
                    app::Save();
                }
                ImGui::PopStyleColor(2);
            };

            draw_slot(false, col_key);
            ImGui::SameLine();

            ImVec2 p0 = ImGui::GetCursorScreenPos();
            ImVec2 p1(p0.x + col_act, p0.y + row_h);
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->AddRectFilled(p0, p1, IM_COL32(28, 22, 24, 240));
            dl->AddRect(p0, p1, IM_COL32(190, 180, 175, 160), 0.0f, 0, 1.0f);
            ImVec2 tsz = ImGui::CalcTextSize(info.label);
            dl->AddText(ImVec2(p0.x + (col_act - tsz.x) * 0.5f, p0.y + (row_h - tsz.y) * 0.5f),
                        ImGui::ColorConvertFloat4ToU32(kText), info.label);
            ImGui::Dummy(ImVec2(col_act, row_h));
            ImGui::SameLine();

            draw_slot(true, col_alt);
            ImGui::PopID();
        }
        ImGui::EndChild();

        ImGui::Separator();
        ImGui::PushStyleColor(ImGuiCol_Text, kDim);
        const char* hint = capturing ? "Press any key to bind  |  Del clears  |  Esc cancels"
                                     : "Click / Enter to rebind  |  Right-Click clears  |  Esc closes";
        ImGui::TextUnformatted(hint);
        ImGui::PopStyleColor();

        float bw = em * 7.5f;
        float buttons_pad = ImGui::GetContentRegionAvail().x - bw * 2.0f - ImGui::GetStyle().ItemSpacing.x;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(buttons_pad, 0.0f));
        if (ImGui::Button("Back", ImVec2(bw, 0))) {
            g_capture_active.store(false, std::memory_order_release);
            g_kb_open.store(false, std::memory_order_relaxed);
            if (g_kb_return_to_main) {
                g_kb_return_to_main = false;
                g_open.store(true, std::memory_order_relaxed);
            } else {
                g_close_ms.store(GetTickCount64(), std::memory_order_relaxed);
                g_wait_release.store(true, std::memory_order_relaxed);
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Defaults", ImVec2(bw, 0))) {
            g_capture_active.store(false, std::memory_order_release);
            t6::keys::ResetDefaults();
            app::Save();
        }
    }
    ImGui::End();
    ImGui::PopStyleVar(4);
    ImGui::PopStyleColor(int(std::size(kPanelColors)));
}

}  // namespace

std::vector<app::Mode> DisplayModes() {
    std::vector<app::Mode> modes;
    const wchar_t* device = nullptr;
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    HWND hwnd = static_cast<HWND>(app::Window());
    if (hwnd && GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &mi)) {
        device = mi.szDevice;
    }
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    for (DWORD i = 0; EnumDisplaySettingsW(device, i, &dm); i++) {
        if (dm.dmBitsPerPel < 32 || dm.dmPelsWidth < 640) continue;
        app::Mode m{dm.dmPelsWidth, dm.dmPelsHeight};
        auto same = [&](const app::Mode& o) { return o.width == m.width && o.height == m.height; };
        if (std::none_of(modes.begin(), modes.end(), same)) modes.push_back(m);
    }
    std::sort(modes.begin(), modes.end(), [](const app::Mode& a, const app::Mode& b) {
        return a.width != b.width ? a.width < b.width : a.height < b.height;
    });
    return modes;
}

std::vector<app::Renderer> SupportedRenderers() {
    static const std::vector<app::Renderer> list = [] {
        std::vector<app::Renderer> out;
        for (app::Renderer r : {app::Renderer::D3D12, app::Renderer::D3D11, app::Renderer::Vulkan}) {
            if (gpu::Supported(r)) out.push_back(r);
        }
        if (out.empty()) out.push_back(app::Get().renderer);
        return out;
    }();
    return list;
}

const char* RendererLabel(app::Renderer r) {
    if (r == app::Renderer::D3D11) return "DIRECT3D 11";
    return r == app::Renderer::Vulkan ? "VULKAN" : "DIRECT3D 12";
}

void RestoreDefaults() {
    app::Settings def{};
    app::Settings& s = app::Get();
    bool display_changed =
        s.display_mode != def.display_mode || s.width != def.width || s.height != def.height || g_display_held;
    s.display_mode = def.display_mode;
    s.width = def.width;
    s.height = def.height;
    s.render_percent = def.render_percent;
    s.vsync = def.vsync;
    s.hdr_output = def.hdr_output;
    s.fps_cap = def.fps_cap;
    s.renderer = def.renderer;
    s.async_shaders = def.async_shaders;
    s.anti_aliasing = def.anti_aliasing;
    s.msaa = def.msaa;
    s.aniso = def.aniso;
    s.audio_output = def.audio_output;
    s.pause_on_focus_loss = def.pause_on_focus_loss;
    s.custom_textures = def.custom_textures;
    s.dump_textures = def.dump_textures;
    s.texture_dump_format = def.texture_dump_format;
    g_fps_counter = false;
    g_motion_blur = false;
    g_display_held = false;
    audio::SetOutputMode(s.audio_output);
    if (display_changed) app::ApplyDisplay();
    app::Save();
}

bool Open() { return g_open.load(std::memory_order_relaxed) || g_kb_open.load(std::memory_order_relaxed); }

void SetOpen(bool open) {
    bool prev = Open();
    t6::keys::ClearState();
    if (!open) {
        g_capture_active.store(false, std::memory_order_release);
        g_kb_open.store(false, std::memory_order_relaxed);
        g_kb_return_to_main = false;
        g_open.store(false, std::memory_order_relaxed);
    } else {
        g_kb_open.store(false, std::memory_order_relaxed);
        g_kb_return_to_main = false;
        g_open.store(true, std::memory_order_relaxed);
    }
    if (prev && !open) {
        g_close_ms.store(GetTickCount64(), std::memory_order_relaxed);
        g_wait_release.store(true, std::memory_order_relaxed);
    }
}

void Toggle() { SetOpen(!Open()); }

void OpenKeyboard(bool return_to_main) {
    t6::keys::ClearState();
    g_capture_active.store(false, std::memory_order_release);
    g_capture_done_ms.store(GetTickCount64(), std::memory_order_relaxed);
    g_kb_return_to_main = return_to_main;
    g_open.store(false, std::memory_order_relaxed);
    g_kb_open.store(true, std::memory_order_relaxed);
}

bool CapturingKey() { return g_capture_active.load(std::memory_order_acquire); }

bool OnKeyDown(uintptr_t wp, intptr_t lp) {
    if (!g_capture_active.load(std::memory_order_acquire)) return false;
    int vk = t6::keys::ResolveMessageVk(wp, lp);
    if (vk == VK_F10 || vk == VK_F3) return true;
    int act_idx = g_capture_action.load(std::memory_order_relaxed);
    bool is_alt = g_capture_alt.load(std::memory_order_relaxed);
    g_capture_done_ms.store(GetTickCount64(), std::memory_order_relaxed);
    g_capture_active.store(false, std::memory_order_release);
    if (vk == VK_ESCAPE) return true;
    if (act_idx >= 0 && act_idx < int(t6::keys::kActionCount)) {
        auto act = t6::keys::Action(act_idx);
        int new_vk = (vk == VK_DELETE) ? 0 : vk;
        if (is_alt) t6::keys::SetAlt(act, new_vk);
        else t6::keys::SetPrimary(act, new_vk);
        app::Save();
    }
    return true;
}

bool SuppressPad(const input::Pad& pad) {
    if (Open()) return true;
    if (!g_wait_release.load(std::memory_order_relaxed)) return false;
    constexpr uint16_t kCloseMask = input::kA | input::kB | input::kStart | input::kBack;
    uint64_t elapsed = GetTickCount64() - g_close_ms.load(std::memory_order_relaxed);
    if (elapsed < 180 || (pad.buttons & kCloseMask) != 0) return true;
    g_wait_release.store(false, std::memory_order_relaxed);
    return false;
}

bool* FpsCounterFlag() { return &g_fps_counter; }
bool* MotionBlurFlag() { return &g_motion_blur; }

void DrawUi(double fps) {
    t6::SetCurrentFps(fps);
    t6::SyncNativeMenu();
    static bool was_open = false;
    ImGuiIO& io = ImGui::GetIO();
    bool open = Open();
    if (!open && was_open) g_display_held = false;
    was_open = open;
    if (open) io.ConfigFlags &= ~ImGuiConfigFlags_NoMouseCursorChange;
    else io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
    io.KeyRepeatRate = 0.1f;
    io.FontGlobalScale = std::max(1.0f, io.DisplaySize.y / 720.0f);
    if (gpu::manifest::PrebuildStatus ps = gpu::manifest::Status(); ps.active && ps.total > 0) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        float em = ImGui::GetFontSize();
        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + em, vp->Pos.y + vp->Size.y - em), ImGuiCond_Always, ImVec2(0.0f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, kPanelBg);
        ImGui::PushStyleColor(ImGuiCol_Border, kBorder);
        ImGui::PushStyleColor(ImGuiCol_Text, kHeading);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(em * 0.7f, em * 0.4f));
        constexpr ImGuiWindowFlags kOverlayFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                                   ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs;
        if (ImGui::Begin("##shader_prebuild", nullptr, kOverlayFlags)) {
            ImGui::Text("Building shaders: %u / %u", ps.done, ps.total);
        }
        ImGui::End();
        ImGui::PopStyleVar(3);
        ImGui::PopStyleColor(3);
    }
    if (open) {
        if (!CapturingKey() && ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false)) {
            if (g_kb_open.load(std::memory_order_relaxed) && g_kb_return_to_main) {
                g_kb_open.store(false, std::memory_order_relaxed);
                g_kb_return_to_main = false;
                g_open.store(true, std::memory_order_relaxed);
            } else {
                SetOpen(false);
                g_display_held = false;
                was_open = false;
            }
            return;
        }
        if (g_kb_open.load(std::memory_order_relaxed)) DrawKeyboardPanel();
        else DrawPanel();
    }
}

}  // namespace t6::menu
