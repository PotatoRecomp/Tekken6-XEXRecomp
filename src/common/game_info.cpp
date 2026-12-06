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
            if (!(lp & kKeyWasDown) && wp == VK_F10) {
                t6::menu::Toggle();
                *result = 0;
                return true;
            }
            if (msg == WM_KEYDOWN && wp == VK_ESCAPE && t6::menu::Open()) {
                t6::menu::Toggle();
                *result = 0;
                return true;
            }
            break;
        case WM_SYSCOMMAND:
            // suppress the Windows menu bar activation on F10 / Alt
            if ((wp & 0xFFF0) == SC_KEYMENU) {
                *result = 0;
                return true;
            }
            break;
        case WM_SETCURSOR:
            if (LOWORD(lp) == HTCLIENT && t6::menu::Open()) {
                SetCursor(LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)));  // IDC_ARROW
                *result = TRUE;
                return true;
            }
            break;
    }
    return false;
}

}  // namespace

// what the runtime asks of the game; strings must be set, hooks may stay null
const app::GameInfo app::kGame = {
    .title = L"Tekken 6",               // window and splash
    .short_title = L"Tekken 6",         // message boxes
    .name = L"Tekken6",                 // window classes, crash dumps, handover event
    .log = "tekken6",                   // log file prefix
    .settings = "settings.toml",        // settings file beside the exe
    .splash = L"splash",                // optional splash.png or splash.bmp beside the exe
    .missing = L"Put the game in the assets folder: its disc image (.iso), or default.xex with its folders beside it.",
    .images = {{"default.xex", "Tekken6"}},  // each recompiled xex and its exe, for title launches
    .options = {
        {"fps_counter", t6::menu::FpsCounterFlag(), nullptr},
    },
    .load = nullptr,                    // reads more from the settings file's toml::table
    .save = nullptr,                    // writes more into it
    .init = nullptr,                    // after the settings load, before the window and boot
    .loaded = nullptr,                  // image in memory, before its entry point runs
    .window = nullptr,                  // the game window is up
    .message = Message,                 // window messages: F10 settings overlay, Esc close, suppress SC_KEYMENU
    .ui = t6::menu::DrawUi,             // ImGui drawing each frame
    .pad = [](int port, input::Pad& pad) {
        if (t6::menu::Open()) {
            pad.buttons = 0;
            pad.left_trigger = 0;
            pad.right_trigger = 0;
            pad.lx = 0;
            pad.ly = 0;
            pad.rx = 0;
            pad.ry = 0;
            return;
        }
        if (port == input::KeyboardPort()) t6::keys::Merge(pad);
    },
    .rumble = nullptr,                  // changes a rumble before it is set
    .compiler_colours = {               // first start compiler window, matching the F10 menu
        .background = 0xFF0C090A,
        .text = 0xFFEDE8E3,
        .dim = 0xFFA69E99,
        .bar_empty = 0xFF2E1417,
        .bar_full = 0xFFC7292E,
        .lit_text = 0xFFEDE8E3,
    },
};
