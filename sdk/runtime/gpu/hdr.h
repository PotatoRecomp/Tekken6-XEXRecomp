#pragma once
// Windows HDR10 display detection and composite shader, shared by D3D12, D3D11 and Vulkan
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <atomic>
#include <cwchar>
#include <vector>

#include "app/app.h"
#include "core/log.h"

namespace gpu {

inline constexpr DXGI_FORMAT kHdrFormat = DXGI_FORMAT_R16G16B16A16_UNORM;  // HDR output's game frame
inline constexpr DXGI_FORMAT kHdr10Format = DXGI_FORMAT_R10G10B10A2_UNORM;
inline constexpr float kDefaultPaperNits = 200.0f;
inline constexpr float kDefaultPeakNits = 1000.0f;
inline constexpr float kSdrWhiteUnit = 0.08f;  // Windows' SDR white level: 1000 is 80 nits

// HDR output: the frame and the UI panel as HDR10, SDR white at Windows' SDR content brightness
inline constexpr char kHdr10Hlsl[] = R"hdr(
#ifndef HDR_CB_REG
#define HDR_CB_REG b0
#endif
cbuffer P : register(HDR_CB_REG) { float4 p0; };
Texture2D frame : register(t0);
Texture2D ui : register(t1);
float4 vs(uint id : SV_VertexID) : SV_Position {
#if HDR_STRIP
    float2 t = float2(id & 1, id >> 1);
    return float4(t.x * 2 - 1, 1 - t.y * 2, 0, 1);
#else
    float2 t = float2((id << 1) & 2, id & 2);
    return float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
#endif
}
static const float3 kLum = float3(0.2126, 0.7152, 0.0722);
static const float3x3 k709To2020 = {0.6274, 0.3293, 0.0433, 0.0691, 0.9195, 0.0114, 0.0164, 0.0880, 0.8956};
// gamma 2.2 as SDR monitors show it; sRGB's linear toe lifts the darks
float3 to_linear(float3 c) {
    return pow(max(c, 0), 2.2);
}
// inverse Reinhard on luminance so hues keep: the brighter, the more it gains, white reaches most
float3 expand(float3 c, float most) {
    return c / (1 - dot(c, kLum) * (1 - 1 / most));
}
float3 pq(float3 nits) {
    float3 y = pow(saturate(nits / 10000), 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * y) / (1 + 18.6875 * y), 78.84375);
}
// p0: SDR white nits, peak nits
float4 hdr10(float4 p : SV_Position) : SV_Target {
    int3 px = int3(p.xy, 0);
    float3 f = min(expand(to_linear(frame.Load(px).rgb), max(p0.y / p0.x, 1)) * p0.x, p0.y);
    float4 u = ui.Load(px);
    float3 panel = to_linear(u.a > 0 ? u.rgb / u.a : 0) * p0.x;
    return float4(pq(mul(k709To2020, lerp(f, panel, u.a))), 1);
}
)hdr";

inline bool FindHdrOutput(IDXGIFactory4* factory, HMONITOR mon, DXGI_OUTPUT_DESC1& desc) {
    if (!factory || !mon) return false;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    for (UINT a = 0; factory->EnumAdapters1(a, &adapter) != DXGI_ERROR_NOT_FOUND; a++) {
        Microsoft::WRL::ComPtr<IDXGIOutput> output;
        for (UINT o = 0; adapter->EnumOutputs(o, &output) != DXGI_ERROR_NOT_FOUND; o++) {
            Microsoft::WRL::ComPtr<IDXGIOutput6> output6;
            if (FAILED(output.As(&output6)) || FAILED(output6->GetDesc1(&desc))) continue;
            if (desc.Monitor == mon) return true;
        }
        adapter.Reset();
    }
    return false;
}

inline float SdrWhiteNits(HMONITOR mon) {
    if (!mon) return kDefaultPaperNits;
    MONITORINFOEXW info{};
    info.cbSize = sizeof(info);
    UINT32 path_count = 0;
    UINT32 mode_count = 0;
    if (!GetMonitorInfoW(mon, &info)) return kDefaultPaperNits;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &path_count, &mode_count) != ERROR_SUCCESS) {
        return kDefaultPaperNits;
    }
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(path_count);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(mode_count);
    LONG queried = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &path_count, paths.data(), &mode_count, modes.data(),
                                      nullptr);
    if (queried != ERROR_SUCCESS) return kDefaultPaperNits;
    for (UINT32 i = 0; i < path_count; i++) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
        source.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        source.header.size = sizeof(source);
        source.header.adapterId = paths[i].sourceInfo.adapterId;
        source.header.id = paths[i].sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&source.header) != ERROR_SUCCESS) continue;
        if (std::wcscmp(source.viewGdiDeviceName, info.szDevice) != 0) continue;
        DISPLAYCONFIG_SDR_WHITE_LEVEL white{};
        white.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
        white.header.size = sizeof(white);
        white.header.adapterId = paths[i].targetInfo.adapterId;
        white.header.id = paths[i].targetInfo.id;
        if (DisplayConfigGetDeviceInfo(&white.header) != ERROR_SUCCESS) break;
        float nits = float(white.SDRWhiteLevel) * kSdrWhiteUnit;
        return nits > 0 ? nits : kDefaultPaperNits;
    }
    return kDefaultPaperNits;
}

struct DisplayHdr {
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    HMONITOR mon = nullptr;
    bool active = false;
    float peak_nits = kDefaultPeakNits;
    float min_nits = 0.0f;
    float paper_nits = kDefaultPaperNits;
    float red[2] = {0.708f, 0.292f};
    float green[2] = {0.170f, 0.797f};
    float blue[2] = {0.131f, 0.046f};
    float white[2] = {0.3127f, 0.3290f};

    // a DXGI factory made before Windows HDR was toggled goes stale and stops reporting HDR
    void Detect(HWND hwnd) {
        HMONITOR cur = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        if (cur == mon && factory && factory->IsCurrent()) return;
        mon = cur;
        if (!factory || !factory->IsCurrent()) {
            Microsoft::WRL::ComPtr<IDXGIFactory4> fresh;
            if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fresh)))) factory = fresh;
        }
        DXGI_OUTPUT_DESC1 desc{};
        bool found = FindHdrOutput(factory.Get(), cur, desc);
        active = found && desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        peak_nits = found && desc.MaxLuminance > 0 ? desc.MaxLuminance : kDefaultPeakNits;
        min_nits = found && desc.MinLuminance >= 0 ? desc.MinLuminance : 0.0f;
        if (found && desc.WhitePoint[0] > 0 && desc.WhitePoint[1] > 0) {
            for (int i = 0; i < 2; i++) {
                red[i] = desc.RedPrimary[i];
                green[i] = desc.GreenPrimary[i];
                blue[i] = desc.BluePrimary[i];
                white[i] = desc.WhitePoint[i];
            }
        }
        paper_nits = SdrWhiteNits(cur);
        app::HdrDisplay().store(active, std::memory_order_relaxed);
        LOGR("Display HDR: %s, peak %.0f nits, SDR white %.0f nits", active ? "on" : "off", peak_nits, paper_nits);
    }
};

}  // namespace gpu
