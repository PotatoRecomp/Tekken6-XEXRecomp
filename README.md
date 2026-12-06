# Tekken 6 - XEX Recomp

An unofficial native PC port of the Xbox 360 version of Tekken 6, with extended graphics options, keyboard and controller support, and other enhancements.

This port was created using the [Xbox 360 XEX Recomp](https://github.com/TGP482/Xbox360XEX-Recomp) tool.

> [!NOTE]
> This project does not include any game assets. You must provide the files from your own legally acquired copy of the game to install or build.

## Installation

- Put your game files in the `assets` folder. This can be an ISO, or the extracted data files.
- Run `Tekken6.exe`. The first start compiles the game's code for your PC, this only happens once.
- Recomp settings can be adjusted from the in-game **Options -> Recomp Settings** menu, at any time via `F10`, or in `settings.toml` beside the exe.

## Features

### Display
- **Display Mode** - Switch between Fullscreen, Borderless and Windowed.
- **Resolution** - Lists every mode reported by your monitor and defaults to your desktop resolution.
- **Render Resolution** - Renders the game at 20% to 200% of the output resolution, allowing supersampling or downscaling independent of the window size.
- **Vertical Sync** - Reduces screen tearing.
- **Max Frame Rate** - Caps the frame rate to your monitor's refresh rate or a custom value, or removes the cap.
- **FPS Counter** - Displays the frame rate on screen.

### Graphics
- **Renderer** - Switch live between Direct3D 12, Direct3D 11 and Vulkan without restarting.
- **Anti-Aliasing** - Choose between Off (raw sharp), FXAA (Low), FXAA (High), CAS Sharpen (AMD FidelityFX Contrast Adaptive Sharpening), or FXAA + CAS.
- **Async Shaders** - Compiles shaders in the background to prevent frame-time hitches.
- **Multisample Antialiasing (MSAA)** - Enables 2x, 4x or 8x MSAA on multisampled render targets.
- **Anisotropic Filtering** - Forces 2x, 4x, 8x or 16x anisotropic filtering on all textures.

### Textures
- **Texture Replacement** - Replaces the game's textures with `.dds` or `.png` images in the `textures\replacement` folder beside the exe.
- **Texture Dumping** - Saves every texture the game uses into the `textures\dumps` folder beside the exe.
- **Dump Format** - Choose between PNG or DDS.

### Input
- **Keyboard** - Playable on keyboard out of the box (`WASD` / Arrows to move, `U I J K` for 1/2/3/4, `Enter`/`Space` for Start/A, `Backspace`/`Esc` for Back/B, `Q`/`E` for LB/RB, `Z`/`C` for LT/RT, `F10` for Settings).
- **Controller** - Supports Xbox, PlayStation and Switch controllers via SDL3, with hot plugging and rumble.

### General
- **Audio Output** - Choose between Automatic, 2.0 Stereo, 5.1 Surround and Mono.
- **Pause On Focus Loss** - Pauses the game and its audio while the window is in the background or minimized.

### Miscellaneous
- **Boot Splash** - Place a `splash.png` (or `.bmp`) beside the exe to display a splash screen at launch.

## System Requirements

### Minimum
- **OS**
  - Windows 10 64-bit
- **CPU** with SSE4.2 and POPCNT support
- **GPU** with support for Direct3D 12, Direct3D 11 or Vulkan

## Building

### 1. Clone the Repository
Clone this repository using [Git](https://git-scm.com/).

### 2. Add the Required Game Files
Place your extracted game data files in the `assets` folder. `default.xex` must be there, with the game's folders beside it.

### 3. Install Dependencies
Install Visual Studio 2022 with **Desktop development with C++**, **C++ Clang tools for Windows** and **C++ CMake tools for Windows** (`build.bat` offers to add the last two).

### 4. Build the Project
Run `build.bat`. The first build recompiles the game and takes a while. The exe is written to `out\build\release`.

## Credits

- [Xbox 360 XEX Recomp](https://github.com/TGP482/Xbox360XEX-Recomp), the recompiler and runtime this is built on.
- [toml++](https://github.com/marzer/tomlplusplus) for the configs, [Dear ImGui](https://github.com/ocornut/imgui) for the settings overlay and [SDL](https://github.com/libsdl-org/SDL) for the window, input and controllers.
