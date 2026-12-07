#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <array>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "common/keys.h"

namespace t6::keys {

namespace {

using namespace input;

constexpr ActionInfo kActions[kActionCount] = {
    {"up", "UP", kDpadUp, false, false, 'W', VK_UP},
    {"down", "DOWN", kDpadDown, false, false, 'S', VK_DOWN},
    {"left", "LEFT", kDpadLeft, false, false, 'A', VK_LEFT},
    {"right", "RIGHT", kDpadRight, false, false, 'D', VK_RIGHT},
    {"lp", "LP (X)", kX, false, false, 'U', 0},
    {"rp", "RP (Y)", kY, false, false, 'I', 0},
    {"lk", "LK (A)", kA, false, false, 'J', VK_SPACE},
    {"rk", "RK (B)", kB, false, false, 'K', VK_ESCAPE},
    {"lb", "LB", kLeftShoulder, false, false, 'Q', 0},
    {"rb", "RB", kRightShoulder, false, false, 'E', 0},
    {"lt", "LT", 0, true, false, 'Z', 0},
    {"rt", "RT", 0, false, true, 'C', 0},
    {"lp_rp", "LP+RP", uint16_t(kX | kY), false, false, 0, 0},
    {"lk_rk", "LK+RK", uint16_t(kA | kB), false, false, 0, 0},
    {"lp_lk", "LP+LK", uint16_t(kX | kA), false, false, 0, 0},
    {"rp_rk", "RP+RK", uint16_t(kY | kB), false, false, 0, 0},
    {"lp_rk", "LP+RK", uint16_t(kX | kB), false, false, 0, 0},
    {"rp_lk", "RP+LK", uint16_t(kY | kA), false, false, 0, 0},
    {"lp_rp_lk", "LP+RP+LK", uint16_t(kX | kY | kA), false, false, 0, 0},
    {"lp_rp_rk", "LP+RP+RK", uint16_t(kX | kY | kB), false, false, 0, 0},
    {"lp_lk_rk", "LP+LK+RK", uint16_t(kX | kA | kB), false, false, 0, 0},
    {"rp_lk_rk", "RP+LK+RK", uint16_t(kY | kA | kB), false, false, 0, 0},
    {"all4", "LP+RP+LK+RK", uint16_t(kX | kY | kA | kB), false, false, 0, 0},
    {"start", "START", kStart, false, false, VK_RETURN, 0},
    {"back", "BACK", kBack, false, false, VK_BACK, 0},
};

struct NamedVk {
    int vk;
    const char* name;
};

constexpr NamedVk kNamedVks[] = {
    {VK_UP, "UP"},           {VK_DOWN, "DOWN"},       {VK_LEFT, "LEFT"},         {VK_RIGHT, "RIGHT"},
    {VK_SPACE, "SPACE"},     {VK_RETURN, "ENTER"},    {VK_BACK, "BACKSPACE"},    {VK_ESCAPE, "ESC"},
    {VK_TAB, "TAB"},         {VK_LSHIFT, "LSHIFT"},   {VK_RSHIFT, "RSHIFT"},     {VK_SHIFT, "SHIFT"},
    {VK_LCONTROL, "LCTRL"},  {VK_RCONTROL, "RCTRL"},  {VK_CONTROL, "CTRL"},      {VK_LMENU, "LALT"},
    {VK_RMENU, "RALT"},      {VK_MENU, "ALT"},        {VK_CAPITAL, "CAPS"},      {VK_INSERT, "INS"},
    {VK_DELETE, "DEL"},      {VK_HOME, "HOME"},       {VK_END, "END"},           {VK_PRIOR, "PGUP"},
    {VK_NEXT, "PGDN"},       {VK_NUMPAD0, "NUM0"},    {VK_NUMPAD1, "NUM1"},      {VK_NUMPAD2, "NUM2"},
    {VK_NUMPAD3, "NUM3"},    {VK_NUMPAD4, "NUM4"},    {VK_NUMPAD5, "NUM5"},      {VK_NUMPAD6, "NUM6"},
    {VK_NUMPAD7, "NUM7"},    {VK_NUMPAD8, "NUM8"},    {VK_NUMPAD9, "NUM9"},      {VK_ADD, "NUM+"},
    {VK_SUBTRACT, "NUM-"},   {VK_MULTIPLY, "NUM*"},   {VK_DIVIDE, "NUM/"},       {VK_DECIMAL, "NUM."},
    {VK_OEM_1, ";"},         {VK_OEM_PLUS, "="},      {VK_OEM_COMMA, ","},       {VK_OEM_MINUS, "-"},
    {VK_OEM_PERIOD, "."},    {VK_OEM_2, "/"},         {VK_OEM_3, "`"},           {VK_OEM_4, "["},
    {VK_OEM_5, "\\"},        {VK_OEM_6, "]"},         {VK_OEM_7, "'"},           {VK_F1, "F1"},
    {VK_F2, "F2"},           {VK_F4, "F4"},           {VK_F5, "F5"},             {VK_F6, "F6"},
    {VK_F7, "F7"},           {VK_F8, "F8"},           {VK_F9, "F9"},             {VK_F11, "F11"},
    {VK_F12, "F12"},
};

struct BindingState {
    std::array<int, kActionCount> primary{};
    std::array<int, kActionCount> alt{};
    std::atomic<uint32_t> revision{1};
    bool initialized = false;
};

BindingState& State() {
    static BindingState s;
    if (!s.initialized) {
        s.initialized = true;
        for (size_t i = 0; i < kActionCount; i++) {
            s.primary[i] = kActions[i].default_primary;
            s.alt[i] = kActions[i].default_alt;
        }
    }
    return s;
}

bool Held(int vk) { return vk > 0 && (GetAsyncKeyState(vk) & 0x8000) != 0; }

bool ICaseEq(const char* a, const char* b) {
    while (*a && *b) {
        if (std::toupper(static_cast<unsigned char>(*a)) != std::toupper(static_cast<unsigned char>(*b))) return false;
        a++;
        b++;
    }
    return *a == 0 && *b == 0;
}

}  // namespace

const ActionInfo& Info(Action a) { return kActions[size_t(a)]; }
int Primary(Action a) { return State().primary[size_t(a)]; }
int Alt(Action a) { return State().alt[size_t(a)]; }
void SetPrimary(Action a, int vk) {
    BindingState& s = State();
    s.primary[size_t(a)] = vk;
    s.revision.fetch_add(1, std::memory_order_release);
}
void SetAlt(Action a, int vk) {
    BindingState& s = State();
    s.alt[size_t(a)] = vk;
    s.revision.fetch_add(1, std::memory_order_release);
}

void ResetDefaults() {
    BindingState& s = State();
    for (size_t i = 0; i < kActionCount; i++) {
        s.primary[i] = kActions[i].default_primary;
        s.alt[i] = kActions[i].default_alt;
    }
    s.revision.fetch_add(1, std::memory_order_release);
}

uint32_t Revision() { return State().revision.load(std::memory_order_acquire); }

const char* VkName(int vk) {
    if (vk <= 0) return "---";
    if ((vk >= 'A' && vk <= 'Z') || (vk >= '0' && vk <= '9')) {
        static char chars[128][2] = {};
        if (!chars[vk][0]) chars[vk][0] = char(vk);
        return chars[vk];
    }
    for (const NamedVk& n : kNamedVks) {
        if (n.vk == vk) return n.name;
    }
    static thread_local char buf[16];
    std::snprintf(buf, sizeof(buf), "VK_%02X", vk & 0xFF);
    return buf;
}

int VkFromName(const char* name) {
    if (!name || !name[0] || std::strcmp(name, "---") == 0 || ICaseEq(name, "NONE")) return 0;
    if (name[1] == 0) {
        unsigned char c = static_cast<unsigned char>(std::toupper(static_cast<unsigned char>(name[0])));
        if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) return int(c);
    }
    for (const NamedVk& n : kNamedVks) {
        if (ICaseEq(name, n.name)) return n.vk;
    }
    if ((name[0] == 'V' || name[0] == 'v') && (name[1] == 'K' || name[1] == 'k') && name[2] == '_') {
        unsigned v = 0;
        if (std::sscanf(name + 3, "%x", &v) == 1 && v < 256) return int(v);
    }
    return 0;
}

int ResolveMessageVk(uintptr_t wp, intptr_t lp) {
    int vk = int(wp & 0xFF);
    UINT sc = UINT((lp >> 16) & 0xFF);
    bool ext = (lp & (intptr_t(1) << 24)) != 0;
    if (vk == VK_SHIFT) {
        UINT mapped = MapVirtualKeyW(sc, MAPVK_VSC_TO_VK_EX);
        return mapped ? int(mapped) : VK_LSHIFT;
    }
    if (vk == VK_CONTROL) return ext ? VK_RCONTROL : VK_LCONTROL;
    if (vk == VK_MENU) return ext ? VK_RMENU : VK_LMENU;
    return vk;
}

void Load(const void* toml_table) {
    BindingState& s = State();
    if (!toml_table) return;
    const auto& root = *static_cast<const toml::table*>(toml_table);
    const toml::table* kb = root["keyboard"].as_table();
    if (!kb) return;
    for (size_t i = 0; i < kActionCount; i++) {
        if (auto v = (*kb)[kActions[i].key].value<std::string>()) {
            s.primary[i] = VkFromName(v->c_str());
        }
        std::string alt_key = std::string(kActions[i].key) + "_alt";
        if (auto v = (*kb)[alt_key].value<std::string>()) {
            s.alt[i] = VkFromName(v->c_str());
        }
    }
    s.revision.fetch_add(1, std::memory_order_release);
}

void Save(void* toml_table) {
    if (!toml_table) return;
    auto& root = *static_cast<toml::table*>(toml_table);
    const BindingState& s = State();
    toml::table kb;
    for (size_t i = 0; i < kActionCount; i++) {
        kb.insert(kActions[i].key, std::string(VkName(s.primary[i])));
        std::string alt_key = std::string(kActions[i].key) + "_alt";
        kb.insert(alt_key, std::string(VkName(s.alt[i])));
    }
    root.insert_or_assign("keyboard", std::move(kb));
}

void Merge(input::Pad& pad) {
    if (GetForegroundWindow() != static_cast<HWND>(app::Window())) return;
    const BindingState& s = State();
    uint16_t held = 0;
    for (size_t i = 0; i < kActionCount; i++) {
        if (Held(s.primary[i]) || Held(s.alt[i])) {
            held |= kActions[i].buttons;
            if (kActions[i].left_trigger) pad.left_trigger = 255;
            if (kActions[i].right_trigger) pad.right_trigger = 255;
        }
    }
    pad.buttons |= held;
    constexpr int16_t kFull = 32767;
    auto lean = [](int16_t& axis, int16_t v) {
        if (std::abs(int(v)) > std::abs(int(axis))) axis = v;
    };
    if (held & kDpadLeft) lean(pad.lx, -kFull);
    if (held & kDpadRight) lean(pad.lx, kFull);
    if (held & kDpadUp) lean(pad.ly, kFull);
    if (held & kDpadDown) lean(pad.ly, -kFull);
}

}  // namespace t6::keys
