#pragma once
// Shared post-process Anti-Aliasing & Sharpening HLSL for BlitToSwap across D3D12, D3D11, and Vulkan.
// Expects the including shader to define:
//   Texture2D<float4> img;
//   SamplerState ls;
//   float4 SampleRaw(float2 uv);  // handles component swizzle when needed
// Modes (opts.x):
//   0 = OFF (sharp raw blit)
//   1 = FXAA (Low)  - lightweight 5-tap FXAA 3.11 Console
//   2 = FXAA (High) - full directional edge-search FXAA 3.11 Quality
//   3 = CAS Sharpen - AMD FidelityFX Contrast Adaptive Sharpening
//   4 = FXAA + CAS  - FXAA 3.11 Quality + Contrast Adaptive Sharpening

namespace gpu {

inline constexpr char kPostAaHlsl[] = R"postaa(
float AaLuma(float3 rgb) {
    return dot(rgb, float3(0.299, 0.587, 0.114));
}

float4 AaTap(float2 uv, float2 uv_min, float2 uv_max) {
    return SampleRaw(clamp(uv, uv_min, uv_max));
}

float4 FxaaLow(float2 uv, float2 rcp, float2 uv_min, float2 uv_max) {
    float4 cM = AaTap(uv, uv_min, uv_max);
    float3 rgbNW = AaTap(uv + float2(-0.5, -0.5) * rcp, uv_min, uv_max).rgb;
    float3 rgbNE = AaTap(uv + float2( 0.5, -0.5) * rcp, uv_min, uv_max).rgb;
    float3 rgbSW = AaTap(uv + float2(-0.5,  0.5) * rcp, uv_min, uv_max).rgb;
    float3 rgbSE = AaTap(uv + float2( 0.5,  0.5) * rcp, uv_min, uv_max).rgb;

    float lumaM  = AaLuma(cM.rgb);
    float lumaNW = AaLuma(rgbNW);
    float lumaNE = AaLuma(rgbNE);
    float lumaSW = AaLuma(rgbSW);
    float lumaSE = AaLuma(rgbSE);

    float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
    float range = lumaMax - lumaMin;
    if (range < max(0.0625, lumaMax * 0.125)) return cM;

    float2 dir;
    dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));
    float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 1.0 / 128.0);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, float2(-4.0, -4.0), float2(4.0, 4.0)) * rcp;

    float3 rgbA = 0.5 * (
        AaTap(uv + dir * (1.0 / 3.0 - 0.5), uv_min, uv_max).rgb +
        AaTap(uv + dir * (2.0 / 3.0 - 0.5), uv_min, uv_max).rgb);
    float3 rgbB = rgbA * 0.5 + 0.25 * (
        AaTap(uv + dir * -0.5, uv_min, uv_max).rgb +
        AaTap(uv + dir *  0.5, uv_min, uv_max).rgb);
    float lumaB = AaLuma(rgbB);
    float3 outRgb = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
    return float4(outRgb, cM.a);
}

float4 FxaaHigh(float2 uv, float2 rcp, float2 uv_min, float2 uv_max, out float blendAmt) {
    blendAmt = 0.0;
    float4 cM = AaTap(uv, uv_min, uv_max);
    float3 rgbN = AaTap(uv + float2( 0.0, -1.0) * rcp, uv_min, uv_max).rgb;
    float3 rgbS = AaTap(uv + float2( 0.0,  1.0) * rcp, uv_min, uv_max).rgb;
    float3 rgbW = AaTap(uv + float2(-1.0,  0.0) * rcp, uv_min, uv_max).rgb;
    float3 rgbE = AaTap(uv + float2( 1.0,  0.0) * rcp, uv_min, uv_max).rgb;

    float lumaM = AaLuma(cM.rgb);
    float lumaN = AaLuma(rgbN);
    float lumaS = AaLuma(rgbS);
    float lumaW = AaLuma(rgbW);
    float lumaE = AaLuma(rgbE);

    float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
    float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
    float range = lumaMax - lumaMin;
    if (range < max(0.0312, lumaMax * 0.125)) return cM;

    float lumaNW = AaLuma(AaTap(uv + float2(-1.0, -1.0) * rcp, uv_min, uv_max).rgb);
    float lumaNE = AaLuma(AaTap(uv + float2( 1.0, -1.0) * rcp, uv_min, uv_max).rgb);
    float lumaSW = AaLuma(AaTap(uv + float2(-1.0,  1.0) * rcp, uv_min, uv_max).rgb);
    float lumaSE = AaLuma(AaTap(uv + float2( 1.0,  1.0) * rcp, uv_min, uv_max).rgb);

    float lumaNS = lumaN + lumaS;
    float lumaWE = lumaW + lumaE;
    float subpixRcpRange = 1.0 / range;
    float subpixNSWE = lumaNS + lumaWE;
    float edgeHorz = abs((-2.0 * lumaW) + (lumaNW + lumaSW)) +
                     abs((-2.0 * lumaM) + lumaNS) * 2.0 +
                     abs((-2.0 * lumaE) + (lumaNE + lumaSE));
    float edgeVert = abs((-2.0 * lumaN) + (lumaNW + lumaNE)) +
                     abs((-2.0 * lumaM) + lumaWE) * 2.0 +
                     abs((-2.0 * lumaS) + (lumaSW + lumaSE));
    bool horzSpan = edgeHorz >= edgeVert;

    float luma1 = horzSpan ? lumaN : lumaW;
    float luma2 = horzSpan ? lumaS : lumaE;
    float grad1 = abs(luma1 - lumaM);
    float grad2 = abs(luma2 - lumaM);
    bool is1Steeper = grad1 >= grad2;
    float gradScaled = 0.25 * max(grad1, grad2);

    float stepLen = horzSpan ? rcp.y : rcp.x;
    float lumaLocalAvg;
    if (is1Steeper) {
        stepLen = -stepLen;
        lumaLocalAvg = 0.5 * (luma1 + lumaM);
    } else {
        lumaLocalAvg = 0.5 * (luma2 + lumaM);
    }

    float2 curUv = uv;
    if (horzSpan) curUv.y += stepLen * 0.5;
    else          curUv.x += stepLen * 0.5;

    float2 offset = horzSpan ? float2(rcp.x, 0.0) : float2(0.0, rcp.y);
    float2 uv1 = curUv - offset;
    float2 uv2 = curUv + offset;
    float lumaEnd1 = AaLuma(AaTap(uv1, uv_min, uv_max).rgb) - lumaLocalAvg;
    float lumaEnd2 = AaLuma(AaTap(uv2, uv_min, uv_max).rgb) - lumaLocalAvg;
    bool reached1 = abs(lumaEnd1) >= gradScaled;
    bool reached2 = abs(lumaEnd2) >= gradScaled;

    static const float kSteps[7] = { 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0 };
    [unroll]
    for (int s = 0; s < 7; s++) {
        if (!reached1) {
            uv1 -= offset * kSteps[s];
            lumaEnd1 = AaLuma(AaTap(uv1, uv_min, uv_max).rgb) - lumaLocalAvg;
            reached1 = abs(lumaEnd1) >= gradScaled;
        }
        if (!reached2) {
            uv2 += offset * kSteps[s];
            lumaEnd2 = AaLuma(AaTap(uv2, uv_min, uv_max).rgb) - lumaLocalAvg;
            reached2 = abs(lumaEnd2) >= gradScaled;
        }
    }

    float dist1 = horzSpan ? (uv.x - uv1.x) : (uv.y - uv1.y);
    float dist2 = horzSpan ? (uv2.x - uv.x) : (uv2.y - uv.y);
    bool dir1 = dist1 < dist2;
    float distMin = min(dist1, dist2);
    float spanLen = max(dist1 + dist2, 1e-5);
    float pixelOffset = -distMin / spanLen + 0.5;
    bool goodSpan = ((dir1 ? lumaEnd1 : lumaEnd2) < 0.0) != ((lumaM - lumaLocalAvg) < 0.0);
    float edgeOffset = goodSpan ? pixelOffset : 0.0;

    float subpixA = subpixNSWE * 2.0 + (lumaNW + lumaNE + lumaSW + lumaSE);
    float subpixB = clamp(abs(subpixA * (1.0 / 12.0) - lumaM) * subpixRcpRange, 0.0, 1.0);
    float subpixC = (-2.0 * subpixB + 3.0) * subpixB * subpixB;
    float subpixOffset = subpixC * subpixC * 0.5;

    float finalOffset = max(edgeOffset, subpixOffset);
    blendAmt = saturate(finalOffset * 2.0);
    float2 finalUv = uv;
    if (horzSpan) finalUv.y += finalOffset * stepLen;
    else          finalUv.x += finalOffset * stepLen;
    return float4(AaTap(finalUv, uv_min, uv_max).rgb, cM.a);
}

float4 CasSharpen(float4 cM, float2 uv, float2 rcp, float2 uv_min, float2 uv_max, float sharpness) {
    float3 b = AaTap(uv + float2( 0.0, -1.0) * rcp, uv_min, uv_max).rgb;
    float3 d = AaTap(uv + float2(-1.0,  0.0) * rcp, uv_min, uv_max).rgb;
    float3 f = AaTap(uv + float2( 1.0,  0.0) * rcp, uv_min, uv_max).rgb;
    float3 h = AaTap(uv + float2( 0.0,  1.0) * rcp, uv_min, uv_max).rgb;
    float3 e = cM.rgb;

    float3 mn = min(e, min(min(b, h), min(d, f)));
    float3 mx = max(e, max(max(b, h), max(d, f)));
    float3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-5)));
    float peak = -1.0 / lerp(8.0, 5.0, saturate(sharpness));
    float3 w = amp * peak;
    float3 outRgb = saturate((e + (b + d + f + h) * w) / (1.0 + 4.0 * w));
    return float4(outRgb, cM.a);
}

float4 PostAaFilter(float2 pixelCoord, float4 activeRect, float modeFloat) {
    float2 size;
    img.GetDimensions(size.x, size.y);
    float2 rcp = 1.0 / max(size, float2(1.0, 1.0));
    float2 uv = pixelCoord * rcp;
    float2 uv_min = (activeRect.xy + 0.5) * rcp;
    float2 uv_max = (activeRect.xy + activeRect.zw - 0.5) * rcp;
    uint mode = uint(modeFloat + 0.5);
    if (mode == 1) return FxaaLow(uv, rcp, uv_min, uv_max);
    if (mode == 2) {
        float b = 0.0;
        return FxaaHigh(uv, rcp, uv_min, uv_max, b);
    }
    if (mode == 3) {
        float4 cM = AaTap(uv, uv_min, uv_max);
        return CasSharpen(cM, uv, rcp, uv_min, uv_max, 0.75);
    }
    if (mode == 4) {
        float b = 0.0;
        float4 fx = FxaaHigh(uv, rcp, uv_min, uv_max, b);
        return CasSharpen(fx, uv, rcp, uv_min, uv_max, lerp(0.70, 0.30, b));
    }
    return AaTap(uv, uv_min, uv_max);
}
)postaa";

}  // namespace gpu
