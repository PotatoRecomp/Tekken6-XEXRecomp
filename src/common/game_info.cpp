#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "app/app.h"
#include "common/keys.h"
#include "common/menu.h"
#include "core/input.h"

namespace {

constexpr intptr_t kKeyWasDown = 1 << 30;

bool Message(void* /*hwnd*/, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result) {
    switch (msg) {
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN:
            if (msg == WM_SYSKEYDOWN && wp == VK_F4) break;
            if (!(lp & kKeyWasDown) && t6::menu::OnKeyDown(wp, lp)) {
                *result = 0;
                return true;
            }
            if (!(lp & kKeyWasDown) && !t6::menu::Open() && t6::OnNativeKeyDown(wp, lp)) {
                *result = 0;
                return true;
            }
            if (!(lp & kKeyWasDown) && wp == VK_F10) {
                t6::menu::Toggle();
                *result = 0;
                return true;
            }
            if (msg == WM_KEYDOWN && wp == VK_ESCAPE && t6::menu::Open()) {
                t6::menu::SetOpen(false);
                *result = 0;
                return true;
            }
            if (t6::menu::Open()) {
                *result = 0;
                return true;
            }
            if (wp != VK_F3) t6::keys::OnKeyEvent(true, wp, lp);
            break;
        case WM_KEYUP:
        case WM_SYSKEYUP:
            t6::keys::OnKeyEvent(false, wp, lp);
            if (t6::menu::Open()) {
                *result = 0;
                return true;
            }
            break;
        case WM_KILLFOCUS:
            t6::keys::ClearState();
            break;
        case WM_ACTIVATE:
            if (LOWORD(wp) == WA_INACTIVE) t6::keys::ClearState();
            break;
        case WM_SYSCOMMAND:
            if ((wp & 0xFFF0) == SC_KEYMENU) {
                *result = 0;
                return true;
            }
            break;
        case WM_SETCURSOR:
            if (LOWORD(lp) == HTCLIENT) {
                SetCursor(t6::menu::Open() ? LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)) : nullptr);  // IDC_ARROW
                *result = TRUE;
                return true;
            }
            break;
    }
    return false;
}

}  // namespace

const app::GameInfo app::kGame = {
    .title = L"Tekken 6",
    .short_title = L"Tekken 6",
    .name = L"Tekken6",
    .log = "tekken6",
    .settings = "settings.toml",
    .splash = L"splash",
    .missing = L"Put the game in the assets folder: its disc image (.iso), or default.xex with its folders beside it.",
    .images = {{"default.xex", "Tekken6"}},
    .options = {
        {"fps_counter", t6::menu::FpsCounterFlag(), nullptr},
        {"motion_blur", t6::menu::MotionBlurFlag(), nullptr},
    },
    .load = t6::keys::Load,
    .save = t6::keys::Save,
    .init = nullptr,
    .loaded = t6::PatchRecompMenu,
    .window = nullptr,
    .message = Message,
    .ui = t6::menu::DrawUi,
    .pad = [](int port, input::Pad& pad) {
        input::Pad raw = pad;
        input::Pad combined = pad;
        if (port == input::KeyboardPort()) t6::keys::Merge(combined);
        bool suppress = t6::menu::SuppressPad(combined);
        if (!suppress && (port == 0 || port == input::KeyboardPort())) {
            suppress = t6::OnNativePad(raw, combined);
        }
        if (suppress) {
            pad.buttons = 0;
            pad.left_trigger = 0;
            pad.right_trigger = 0;
            pad.lx = 0;
            pad.ly = 0;
            pad.rx = 0;
            pad.ry = 0;
            return;
        }
        pad = combined;
    },
    .rumble = nullptr,
    .compiler_colours = {
        .background = 0xFF0C090A,
        .text = 0xFFEDE8E3,
        .dim = 0xFFA69E99,
        .bar_empty = 0xFF2E1417,
        .bar_full = 0xFFC7292E,
        .lit_text = 0xFFEDE8E3,
    },
    .languages = {app::kEnglish, app::kJapanese, app::kFrench, app::kGerman, app::kSpanish, app::kItalian,
                  app::kKorean, app::kRussian},
};
