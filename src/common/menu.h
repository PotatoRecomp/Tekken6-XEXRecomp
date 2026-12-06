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
}  // namespace t6

namespace t6::menu {

bool Open();
void SetOpen(bool open);
void Toggle();
bool SuppressPad(const input::Pad& pad);
void DrawUi(double fps);
bool* FpsCounterFlag();

std::vector<app::Mode> DisplayModes();
std::vector<app::Renderer> SupportedRenderers();
const char* RendererLabel(app::Renderer r);
void RestoreDefaults();

}  // namespace t6::menu
