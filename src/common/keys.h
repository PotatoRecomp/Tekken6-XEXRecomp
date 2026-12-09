#pragma once
#include <cstddef>
#include <cstdint>

#include "core/input.h"

namespace t6::keys {

enum Action : size_t {
    kUp = 0,
    kDown,
    kLeft,
    kRight,
    kLp,
    kRp,
    kLk,
    kRk,
    kLb,
    kRb,
    kLt,
    kRt,
    kLpRp,
    kLkRk,
    kLpLk,
    kRpRk,
    kLpRk,
    kRpLk,
    kLpRpLk,
    kLpRpRk,
    kLpLkRk,
    kRpLkRk,
    kAll4,
    kStart,
    kBack,
    kActionCount,
};

struct ActionInfo {
    const char* key;
    const char* label;
    uint16_t buttons;
    bool left_trigger;
    bool right_trigger;
    int default_primary;
    int default_alt;
};

const ActionInfo& Info(Action a);
int Primary(Action a);
int Alt(Action a);
void SetPrimary(Action a, int vk);
void SetAlt(Action a, int vk);
void ResetDefaults();
uint32_t Revision();

const char* VkName(int vk);
int VkFromName(const char* name);
int ResolveMessageVk(uintptr_t wp, intptr_t lp);

void Load(const void* toml_table);
void Save(void* toml_table);

void OnKeyEvent(bool down, uintptr_t wp, intptr_t lp);
void ClearState();
void Merge(input::Pad& pad);

}  // namespace t6::keys
