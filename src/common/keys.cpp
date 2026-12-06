// The keyboard as the controller on its port (player 1 by default), merged into whatever pad is there too.
//
//   arrows or W A S D   d-pad (and the left stick, for menus that read it)
//   U I J K             X Y A B: 1 left punch, 2 right punch, 3 left kick, 4 right kick (Tekken's default layout)
//   Enter / Space       Start / A (confirm)
//   Backspace / Esc     Back / B (cancel)
//   Q E                 LB RB
//   Z C                 LT RT
//
// Keys count only while the game window has focus.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdlib>

#include "app/app.h"
#include "common/keys.h"

namespace t6::keys {

namespace {

bool Held(int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; }

struct Bind {
    int vk;
    uint16_t button;
};

constexpr Bind kButtons[] = {
    {VK_UP, input::kDpadUp},       {'W', input::kDpadUp},
    {VK_DOWN, input::kDpadDown},   {'S', input::kDpadDown},
    {VK_LEFT, input::kDpadLeft},   {'A', input::kDpadLeft},
    {VK_RIGHT, input::kDpadRight}, {'D', input::kDpadRight},
    {'U', input::kX},              {'I', input::kY},
    {'J', input::kA},              {'K', input::kB},
    {VK_RETURN, input::kStart},    {VK_SPACE, input::kA},
    {VK_BACK, input::kBack},       {VK_ESCAPE, input::kB},
    {'Q', input::kLeftShoulder},   {'E', input::kRightShoulder},
};

}  // namespace

void Merge(input::Pad& pad) {
    if (GetForegroundWindow() != static_cast<HWND>(app::Window())) return;
    uint16_t held = 0;
    for (const Bind& b : kButtons)
        if (Held(b.vk)) held |= b.button;
    pad.buttons |= held;
    if (Held('Z')) pad.left_trigger = 255;
    if (Held('C')) pad.right_trigger = 255;
    // the d-pad also tilts the left stick, unless a controller's stick already leans further
    constexpr int16_t kFull = 32767;
    auto lean = [](int16_t& axis, int16_t v) {
        if (std::abs(int(v)) > std::abs(int(axis))) axis = v;
    };
    if (held & input::kDpadLeft) lean(pad.lx, -kFull);
    if (held & input::kDpadRight) lean(pad.lx, kFull);
    if (held & input::kDpadUp) lean(pad.ly, kFull);
    if (held & input::kDpadDown) lean(pad.ly, -kFull);
}

}  // namespace t6::keys
