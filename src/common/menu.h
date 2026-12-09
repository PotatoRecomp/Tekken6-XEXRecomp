#pragma once

#include <vector>

#include "app/app.h"

namespace input {
struct Pad;
}

namespace t6 {
void PatchRecompMenu();
void SyncNativeMenu();
void SetCurrentFps(double fps);
bool OnNativeKeyDown(uintptr_t wp, intptr_t lp);
bool OnNativePad(const input::Pad& raw_pad, const input::Pad& combined);
}  // namespace t6

namespace t6::menu {

bool Open();
void SetOpen(bool open);
void Toggle();
void OpenKeyboard(bool return_to_main = false);
bool CapturingKey();
bool OnKeyDown(uintptr_t wp, intptr_t lp);
bool SuppressPad(const input::Pad& pad);
void DrawUi(double fps);
bool* FpsCounterFlag();
bool* MotionBlurFlag();

std::vector<app::Mode> DisplayModes();
std::vector<app::Renderer> SupportedRenderers();
const char* RendererLabel(app::Renderer r);
void RestoreDefaults();

}  // namespace t6::menu
