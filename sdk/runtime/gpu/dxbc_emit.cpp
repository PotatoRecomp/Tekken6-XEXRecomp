#include "gpu/dxbc_emit.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace gpu {

namespace {

uint32_t Bits(uint32_t v, uint32_t at, uint32_t n) { return v >> at & ((1u << n) - 1); }
int32_t SignedBits(uint32_t v, uint32_t at, uint32_t n) { return int32_t(Bits(v, at, n) << (32 - n)) >> (32 - n); }

uint32_t FloatBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

enum : uint32_t {
    kCfExec = 1,
    kCfExecEnd = 2,
    kCfCondExec = 3,
    kCfCondExecEnd = 4,
    kCfCondPredExec = 5,
    kCfCondPredExecEnd = 6,
    kCfLoopStart = 7,
    kCfLoopEnd = 8,
    kCfCondCall = 9,
    kCfReturn = 10,
    kCfCondJmp = 11,
    kCfCondExecPredClean = 13,
    kCfCondExecPredCleanEnd = 14,
};

struct Cf {
    uint64_t bits = 0;
    uint32_t Op() const { return uint32_t(bits >> 44); }
    uint32_t Address() const { return uint32_t(bits & 0xFFF); }
    uint32_t Count() const { return uint32_t(bits >> 12 & 7); }
    uint32_t Serialize() const { return uint32_t(bits >> 16 & 0xFFF); }
    uint32_t Target() const { return uint32_t(bits & 0x1FFF); }
    bool Unconditional() const { return bits >> 13 & 1; }
    bool OnPredicate() const { return bits >> 14 & 1; }
    uint32_t LoopId() const { return uint32_t(bits >> 16 & 31); }
    uint32_t BoolIndex() const { return uint32_t(bits >> 34 & 0xFF); }
    bool Condition() const { return bits >> 42 & 1; }
    bool IsExec() const {
        uint32_t op = Op();
        return (op >= kCfExec && op <= kCfCondPredExecEnd) || op == kCfCondExecPredClean ||
               op == kCfCondExecPredCleanEnd;
    }
    bool EndsShader() const {
        uint32_t op = Op();
        return op == kCfExecEnd || op == kCfCondExecEnd || op == kCfCondPredExecEnd || op == kCfCondExecPredCleanEnd;
    }
    bool Branches() const {
        uint32_t op = Op();
        return op == kCfLoopStart || op == kCfLoopEnd || op == kCfCondCall || op == kCfReturn || op == kCfCondJmp;
    }
};

std::vector<Cf> ParseControlFlow(const uint32_t* code, size_t dwords) {
    std::vector<Cf> cfs;
    size_t limit = dwords / 3;
    for (size_t i = 0; i / 2 < limit; i++) {
        const uint32_t* g = code + i / 2 * 3;
        Cf cf;
        if (i % 2 == 0) cf.bits = g[0] | uint64_t(g[1] & 0xFFFF) << 32;
        else cf.bits = (g[1] >> 16) | uint64_t(g[2]) << 16;
        if (cf.IsExec() && cf.Count()) limit = std::min<size_t>(limit, cf.Address());
        cfs.push_back(cf);
    }
    return cfs;
}

enum : uint32_t {
    kAdd = 0,
    kMul = 1,
    kMax = 2,
    kMin = 3,
    kSetE = 4,
    kSetGt = 5,
    kSetGte = 6,
    kSetNe = 7,
    kFrac = 8,
    kTrunc = 9,
    kFloor = 10,
    kMulAdd = 11,
    kCndE = 12,
    kCndGte = 13,
    kCndGt = 14,
    kDot4 = 15,
    kDot3 = 16,
    kDot2Add = 17,
    kCube = 18,
    kMax4 = 19,
    kPredSetEPush = 20,
    kPredSetNePush = 21,
    kPredSetGtPush = 22,
    kPredSetGtePush = 23,
    kKillE = 24,
    kKillGt = 25,
    kKillGte = 26,
    kKillNe = 27,
    kDst = 28,
    kMaxA = 29,
};

enum : uint32_t {
    kAddS = 0,
    kAddPrev = 1,
    kMulS = 2,
    kMulPrev = 3,
    kMulPrev2 = 4,
    kMaxS = 5,
    kMinS = 6,
    kSetES = 7,
    kSetGtS = 8,
    kSetGteS = 9,
    kSetNeS = 10,
    kFracS = 11,
    kTruncS = 12,
    kFloorS = 13,
    kExpIeee = 14,
    kLogClamp = 15,
    kLogIeee = 16,
    kRecipClamp = 17,
    kRecipFf = 18,
    kRecipIeee = 19,
    kRecipSqClamp = 20,
    kRecipSqFf = 21,
    kRecipSqIeee = 22,
    kMaxAS = 23,
    kMaxAFloorS = 24,
    kSubS = 25,
    kSubPrev = 26,
    kPredSetE = 27,
    kPredSetNe = 28,
    kPredSetGt = 29,
    kPredSetGte = 30,
    kPredSetInv = 31,
    kPredSetPop = 32,
    kPredSetClr = 33,
    kPredSetRestore = 34,
    kKillES = 35,
    kKillGtS = 36,
    kKillGteS = 37,
    kKillNeS = 38,
    kKillOne = 39,
    kSqrtIeee = 40,
    kMulConst0 = 42,
    kMulConst1 = 43,
    kAddConst0 = 44,
    kAddConst1 = 45,
    kSubConst0 = 46,
    kSubConst1 = 47,
    kSin = 48,
    kCos = 49,
    kRetainPrev = 50,
};

uint32_t VectorOperands(uint32_t op) {
    switch (op) {
        case kFrac:
        case kTrunc:
        case kFloor:
        case kMax4:
        case kCube:
            return 1;
        case kMulAdd:
        case kCndE:
        case kCndGte:
        case kCndGt:
        case kDot2Add:
            return 3;
        default:
            return 2;
    }
}

bool ScalarReadsSource(uint32_t op) { return op != kRetainPrev && op != kPredSetClr; }
bool ScalarReadsSb(uint32_t op) {
    return op == kAddS || op == kMulS || op == kMulPrev2 || op == kMaxS || op == kMinS || op == kMaxAS ||
           op == kMaxAFloorS || op == kSubS || (op >= kMulConst0 && op <= kSubConst1);
}
bool ScalarConstOp(uint32_t op) { return op >= kMulConst0 && op <= kSubConst1; }
bool ScalarReadsPs(uint32_t op) {
    return op == kAddPrev || op == kMulPrev || op == kMulPrev2 || op == kSubPrev || op == kRetainPrev;
}

struct Alu {
    uint32_t w0, w1, w2;
    uint32_t VectorDest() const { return Bits(w0, 0, 6); }
    bool VectorDestRel() const { return Bits(w0, 6, 1); }
    bool AbsConstants() const { return Bits(w0, 7, 1); }
    uint32_t ScalarDest() const { return Bits(w0, 8, 6); }
    bool ScalarDestRel() const { return Bits(w0, 14, 1); }
    bool Export() const { return Bits(w0, 15, 1); }
    uint32_t VectorMask() const { return Bits(w0, 16, 4); }
    uint32_t ScalarMask() const { return Bits(w0, 20, 4); }
    bool VectorClamp() const { return Bits(w0, 24, 1); }
    bool ScalarClamp() const { return Bits(w0, 25, 1); }
    uint32_t ScalarOp() const { return Bits(w0, 26, 6); }
    uint32_t Swizzle(int n) const { return Bits(w1, 24 - 8 * n, 8); }
    bool Negate(int n) const { return Bits(w1, 27 - n, 1); }
    uint32_t Reg(int n) const { return Bits(w2, 24 - 8 * n, 8); }
    bool IsReg(int n) const { return Bits(w2, 32 - n, 1); }
    bool Predicated() const { return Bits(w1, 28, 1); }
    bool PredCondition() const { return Bits(w1, 27, 1); }
    bool ConstRelToA0() const { return Bits(w1, 29, 1); }
    bool ConstRel(int slot) const { return Bits(w1, 31 - slot, 1); }
    uint32_t VectorOp() const { return Bits(w2, 24, 5); }
};

enum : uint32_t {
    kVertexFetch = 0,
    kTextureFetch = 1,
    kGetBorderColorFrac = 16,
    kGetCompTexLod = 17,
    kGetGradients = 18,
    kGetWeights = 19,
    kSetTexLod = 24,
    kSetGradientsH = 25,
    kSetGradientsV = 26,
};

struct Fetch {
    uint32_t w0, w1, w2;
    uint32_t Op() const { return Bits(w0, 0, 5); }
    uint32_t Src() const { return Bits(w0, 5, 6); }
    bool SrcRel() const { return Bits(w0, 11, 1); }
    uint32_t Dst() const { return Bits(w0, 12, 6); }
    bool DstRel() const { return Bits(w0, 18, 1); }
    uint32_t DstSwizzle() const { return Bits(w1, 0, 12); }
    bool Predicated() const { return Bits(w1, 31, 1); }
    bool PredCondition() const { return Bits(w2, 31, 1); }
    uint32_t VertexConst() const { return Bits(w0, 20, 5) * 3 + Bits(w0, 25, 2); }
    uint32_t IndexComponent() const { return Bits(w0, 30, 2); }
    uint32_t TextureConst() const { return Bits(w0, 20, 5); }
    bool Unnormalized() const { return Bits(w0, 25, 1); }
    uint32_t CoordComponent(int i) const { return Bits(w0, 26 + 2 * i, 2); }
    uint32_t MagFilter() const { return Bits(w1, 12, 2); }
    uint32_t MinFilter() const { return Bits(w1, 14, 2); }
    uint32_t MipFilter() const { return Bits(w1, 16, 2); }
    uint32_t Aniso() const { return Bits(w1, 18, 3); }
    bool RegisterLod() const { return Bits(w1, 29, 1); }
    bool RegisterGradients() const { return Bits(w2, 0, 1); }
    float LodBias() const { return SignedBits(w2, 2, 7) / 16.0f; }
    uint32_t Dimension() const { return Bits(w2, 14, 2); }
    int32_t Offset(int axis) const { return SignedBits(w2, 16 + 5 * axis, 5); }
};

enum : uint32_t { kDim1D = 0, kDim2D = 1, kDim3D = 2, kDimCube = 3 };

constexpr uint32_t kExportPosition = 62;
constexpr uint32_t kExportDepth = 61;
constexpr uint32_t kMemExportFirst = 32;
constexpr uint32_t kMemExportLast = 37;
constexpr uint32_t kInterpolators = 16;
constexpr uint32_t kColorTargets = 4;

// DXBC MD5 (custom padding variant used by Microsoft Direct3D)
void DxbcMd5(const uint8_t* data, uint32_t size, uint32_t out_hash[4]) {
    static constexpr uint32_t kK[64] = {
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
    };
    static constexpr uint32_t kS[64] = {
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    };
    uint32_t h[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    auto step = [&](const uint32_t m[16]) {
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        for (uint32_t i = 0; i < 64; i++) {
            uint32_t f, g;
            if (i < 16) {
                f = (b & c) | (~b & d);
                g = i;
            } else if (i < 32) {
                f = (d & b) | (~d & c);
                g = (5 * i + 1) & 15;
            } else if (i < 48) {
                f = b ^ c ^ d;
                g = (3 * i + 5) & 15;
            } else {
                f = c ^ (b | ~d);
                g = (7 * i) & 15;
            }
            uint32_t tmp = d;
            d = c;
            c = b;
            uint32_t x = a + f + kK[i] + m[g];
            b += (x << kS[i]) | (x >> (32 - kS[i]));
            a = tmp;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
    };

    uint32_t full = size & ~63u;
    for (uint32_t off = 0; off < full; off += 64) {
        uint32_t m[16];
        std::memcpy(m, data + off, 64);
        step(m);
    }
    uint32_t rem = size - full;
    uint32_t bits = size << 3;
    uint32_t w15 = (size << 1) | 1u;
    if (rem >= 56) {
        uint8_t tail[64] = {};
        std::memcpy(tail, data + full, rem);
        tail[rem] = 0x80;
        uint32_t m[16];
        std::memcpy(m, tail, 64);
        step(m);
        uint32_t last[16] = {};
        last[0] = bits;
        last[15] = w15;
        step(last);
    } else {
        uint8_t tail[64] = {};
        std::memcpy(tail, &bits, 4);
        if (rem) std::memcpy(tail + 4, data + full, rem);
        tail[4 + rem] = 0x80;
        std::memcpy(tail + 60, &w15, 4);
        uint32_t m[16];
        std::memcpy(m, tail, 64);
        step(m);
    }
    std::memcpy(out_hash, h, 16);
}

enum : uint32_t {
    kOpAdd = 0,
    kOpAnd = 1,
    kOpBreak = 2,
    kOpBreakC = 3,
    kOpCase = 6,
    kOpDefault = 10,
    kOpDiscard = 13,
    kOpDiv = 14,
    kOpDp2 = 15,
    kOpDp3 = 16,
    kOpDp4 = 17,
    kOpElse = 18,
    kOpEndIf = 21,
    kOpEndLoop = 22,
    kOpEndSwitch = 23,
    kOpEq = 24,
    kOpExp = 25,
    kOpFrc = 26,
    kOpFtoI = 27,
    kOpFtoU = 28,
    kOpGe = 29,
    kOpIAdd = 30,
    kOpIf = 31,
    kOpIEq = 32,
    kOpIGe = 33,
    kOpILt = 34,
    kOpIMad = 35,
    kOpIMax = 36,
    kOpIMin = 37,
    kOpINe = 39,
    kOpINeg = 40,
    kOpIShl = 41,
    kOpIShr = 42,
    kOpItoF = 43,
    kOpLog = 47,
    kOpLoop = 48,
    kOpLt = 49,
    kOpMad = 50,
    kOpMin = 51,
    kOpMax = 52,
    kOpMov = 54,
    kOpMovC = 55,
    kOpMul = 56,
    kOpNe = 57,
    kOpOr = 60,
    kOpRet = 62,
    kOpRoundNe = 64,
    kOpRoundNi = 65,
    kOpRoundZ = 67,
    kOpRsq = 68,
    kOpSample = 69,
    kOpSampleL = 72,
    kOpSqrt = 75,
    kOpSwitch = 76,
    kOpSinCos = 77,
    kOpULt = 79,
    kOpUShr = 85,
    kOpUtoF = 86,
    kOpDclResource = 88,
    kOpDclCb = 89,
    kOpDclSampler = 90,
    kOpDclInput = 95,
    kOpDclInputSgv = 96,
    kOpDclInputSiv = 97,
    kOpDclInputPs = 98,
    kOpDclInputPsSgv = 99,
    kOpDclInputPsSiv = 100,
    kOpDclOutput = 101,
    kOpDclOutputSiv = 103,
    kOpDclTemps = 104,
    kOpDclGlobalFlags = 106,
    kOpDerivRtxFine = 123,
    kOpDerivRtyFine = 125,
    kOpRcp = 129,
    kOpF16ToF32 = 131,
    kOpDclResourceRaw = 161,
    kOpLdRaw = 165,
};

enum : uint32_t {
    kTyTemp = 0,
    kTyInput = 1,
    kTyOutput = 2,
    kTyImm32 = 4,
    kTySampler = 6,
    kTyResource = 7,
    kTyCb = 8,
    kTyOutputDepth = 12,
    kTyNull = 13,
};

constexpr uint32_t Swz(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return (x & 3) | ((y & 3) << 2) | ((z & 3) << 4) | ((w & 3) << 6);
}
constexpr uint32_t kSwzXYZW = Swz(0, 1, 2, 3);
constexpr uint32_t kSwzXXXX = Swz(0, 0, 0, 0);
constexpr uint32_t kSwzYYYY = Swz(1, 1, 1, 1);
constexpr uint32_t kSwzZZZZ = Swz(2, 2, 2, 2);
constexpr uint32_t kSwzWWWW = Swz(3, 3, 3, 3);

struct Opnd {
    uint32_t words[6] = {};
    uint32_t n = 0;
    void Push(uint32_t w) { words[n++] = w; }
};

Opnd DstReg(uint32_t type, uint32_t idx, uint32_t mask = 0xF) {
    Opnd o;
    o.Push(2u | (0u << 2) | ((mask & 0xF) << 4) | (type << 12) | (1u << 20));
    o.Push(idx);
    return o;
}
Opnd DstTemp(uint32_t r, uint32_t mask = 0xF) { return DstReg(kTyTemp, r, mask); }
Opnd DstOut(uint32_t r, uint32_t mask = 0xF) { return DstReg(kTyOutput, r, mask); }
Opnd DstDepth() {
    Opnd o;
    o.Push(1u | (kTyOutputDepth << 12));
    return o;
}
Opnd NullOpnd() {
    Opnd o;
    o.Push(0u | (kTyNull << 12));
    return o;
}

Opnd SrcReg(uint32_t type, uint32_t idx, uint32_t swz = kSwzXYZW, bool neg = false, bool abs_v = false) {
    Opnd o;
    uint32_t mod = (neg ? 0x40u : 0u) | (abs_v ? 0x80u : 0u);
    o.Push(2u | (1u << 2) | ((swz & 0xFF) << 4) | (type << 12) | (1u << 20) | (mod ? (1u << 31) : 0u));
    if (mod) o.Push(1u | mod);
    o.Push(idx);
    return o;
}
Opnd SrcTemp(uint32_t r, uint32_t swz = kSwzXYZW, bool neg = false, bool abs_v = false) {
    return SrcReg(kTyTemp, r, swz, neg, abs_v);
}
Opnd SrcTemp1(uint32_t r, uint32_t comp, bool neg = false, bool abs_v = false) {
    Opnd o;
    uint32_t mod = (neg ? 0x40u : 0u) | (abs_v ? 0x80u : 0u);
    o.Push(2u | (2u << 2) | ((comp & 3) << 4) | (kTyTemp << 12) | (1u << 20) | (mod ? (1u << 31) : 0u));
    if (mod) o.Push(1u | mod);
    o.Push(r);
    return o;
}
Opnd SrcIn(uint32_t r, uint32_t swz = kSwzXYZW) { return SrcReg(kTyInput, r, swz); }
Opnd SrcIn1(uint32_t r, uint32_t comp) {
    Opnd o;
    o.Push(2u | (2u << 2) | ((comp & 3) << 4) | (kTyInput << 12) | (1u << 20));
    o.Push(r);
    return o;
}
Opnd Imm4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    Opnd o;
    o.Push(2u | (kTyImm32 << 12));
    o.Push(x);
    o.Push(y);
    o.Push(z);
    o.Push(w);
    return o;
}
Opnd Imm4F(float x, float y, float z, float w) { return Imm4(FloatBits(x), FloatBits(y), FloatBits(z), FloatBits(w)); }
Opnd Imm4F(float v) {
    uint32_t u = FloatBits(v);
    return Imm4(u, u, u, u);
}
Opnd Imm1(uint32_t x) {
    Opnd o;
    o.Push(1u | (kTyImm32 << 12));
    o.Push(x);
    return o;
}
Opnd Imm1F(float x) { return Imm1(FloatBits(x)); }
bool IsSingleBit(uint32_t mask) { return mask != 0 && (mask & (mask - 1)) == 0; }
Opnd ImmMask(uint32_t mask, uint32_t x) { return IsSingleBit(mask) ? Imm1(x) : Imm4(x, x, x, x); }
Opnd ImmMaskF(uint32_t mask, float f) { return ImmMask(mask, FloatBits(f)); }
uint32_t SingleComp(uint32_t mask) {
    if (mask & 1) return 0;
    if (mask & 2) return 1;
    if (mask & 4) return 2;
    return 3;
}
Opnd SrcTempMask(uint32_t r, uint32_t mask, uint32_t swz = kSwzXYZW, bool neg = false, bool abs_v = false) {
    if (IsSingleBit(mask)) {
        uint32_t c = SingleComp(mask);
        uint32_t sc = (swz >> (2 * c)) & 3;
        return SrcTemp1(r, sc, neg, abs_v);
    }
    return SrcTemp(r, swz, neg, abs_v);
}

struct SigEntry {
    const char* name;
    uint32_t index;
    uint32_t sysval;
    uint32_t comp_type;
    uint32_t reg;
    uint8_t mask;
    uint8_t rw_mask;
};

std::vector<uint8_t> BuildSigChunk(const std::vector<SigEntry>& entries) {
    std::vector<uint8_t> buf;
    auto push32 = [&](uint32_t v) {
        size_t at = buf.size();
        buf.resize(at + 4);
        std::memcpy(buf.data() + at, &v, 4);
    };
    push32(uint32_t(entries.size()));
    push32(8);
    std::vector<std::string> names;
    std::vector<uint32_t> name_offs;
    uint32_t str_base = 8u + uint32_t(entries.size()) * 24u;
    uint32_t cur_str = str_base;
    auto intern = [&](const char* s) -> uint32_t {
        for (size_t i = 0; i < names.size(); i++) {
            if (names[i] == s) return name_offs[i];
        }
        names.emplace_back(s);
        name_offs.push_back(cur_str);
        cur_str += uint32_t(std::strlen(s)) + 1u;
        return name_offs.back();
    };
    for (const auto& e : entries) {
        push32(intern(e.name));
        push32(e.index);
        push32(e.sysval);
        push32(e.comp_type);
        push32(e.reg);
        uint32_t masks = uint32_t(e.mask) | (uint32_t(e.rw_mask) << 8);
        push32(masks);
    }
    for (const auto& s : names) {
        buf.insert(buf.end(), s.begin(), s.end());
        buf.push_back(0);
    }
    while (buf.size() & 3) buf.push_back(0xAB);
    return buf;
}

class DxbcEmitter {
public:
    DxbcEmitter(ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& opt, ShaderInfo& info,
                ShaderTarget target)
        : stage_(stage),
          code_(code),
          dwords_(dwords),
          opt_(opt),
          info_(info),
          sm51_(target == ShaderTarget::Dxil) {}

    bool Emit(std::vector<uint8_t>& out);

private:
    bool Pixel() const { return stage_ == ShaderStage::Pixel; }
    bool Sm51() const { return sm51_; }

    void Inst(uint32_t op, uint32_t flags = 0) {
        cur_.push_back((op & 0x7FF) | flags | (1u << 24));
    }
    void Inst1(uint32_t op, const Opnd& a, uint32_t flags = 0) {
        uint32_t len = 1 + a.n;
        cur_.push_back((op & 0x7FF) | flags | (len << 24));
        EmitOpnd(a);
    }
    void Inst2(uint32_t op, const Opnd& a, const Opnd& b, uint32_t flags = 0) {
        uint32_t len = 1 + a.n + b.n;
        cur_.push_back((op & 0x7FF) | flags | (len << 24));
        EmitOpnd(a);
        EmitOpnd(b);
    }
    void Inst3(uint32_t op, const Opnd& a, const Opnd& b, const Opnd& c, uint32_t flags = 0) {
        uint32_t len = 1 + a.n + b.n + c.n;
        cur_.push_back((op & 0x7FF) | flags | (len << 24));
        EmitOpnd(a);
        EmitOpnd(b);
        EmitOpnd(c);
    }
    void Inst4(uint32_t op, const Opnd& a, const Opnd& b, const Opnd& c, const Opnd& d, uint32_t flags = 0) {
        uint32_t len = 1 + a.n + b.n + c.n + d.n;
        cur_.push_back((op & 0x7FF) | flags | (len << 24));
        EmitOpnd(a);
        EmitOpnd(b);
        EmitOpnd(c);
        EmitOpnd(d);
    }
    void Inst5(uint32_t op, const Opnd& a, const Opnd& b, const Opnd& c, const Opnd& d, const Opnd& e,
               uint32_t flags = 0) {
        uint32_t len = 1 + a.n + b.n + c.n + d.n + e.n;
        cur_.push_back((op & 0x7FF) | flags | (len << 24));
        EmitOpnd(a);
        EmitOpnd(b);
        EmitOpnd(c);
        EmitOpnd(d);
        EmitOpnd(e);
    }
    void EmitOpnd(const Opnd& o) {
        for (uint32_t i = 0; i < o.n; i++) cur_.push_back(o.words[i]);
    }

    Opnd SrcCb(uint32_t cb_slot, uint32_t vec_idx, uint32_t swz = kSwzXYZW, bool neg = false, bool abs_v = false) {
        Opnd o;
        uint32_t mod = (neg ? 0x40u : 0u) | (abs_v ? 0x80u : 0u);
        if (Sm51()) {
            o.Push(2u | (1u << 2) | ((swz & 0xFF) << 4) | (kTyCb << 12) | (3u << 20) | (mod ? (1u << 31) : 0u));
            if (mod) o.Push(1u | mod);
            o.Push(cb_id_[cb_slot]);
            o.Push(cb_slot);
            o.Push(vec_idx);
        } else {
            o.Push(2u | (1u << 2) | ((swz & 0xFF) << 4) | (kTyCb << 12) | (2u << 20) | (mod ? (1u << 31) : 0u));
            if (mod) o.Push(1u | mod);
            o.Push(cb_slot);
            o.Push(vec_idx);
        }
        return o;
    }
    Opnd SrcCb1(uint32_t cb_slot, uint32_t vec_idx, uint32_t comp, bool neg = false, bool abs_v = false) {
        Opnd o;
        uint32_t mod = (neg ? 0x40u : 0u) | (abs_v ? 0x80u : 0u);
        if (Sm51()) {
            o.Push(2u | (2u << 2) | ((comp & 3) << 4) | (kTyCb << 12) | (3u << 20) | (mod ? (1u << 31) : 0u));
            if (mod) o.Push(1u | mod);
            o.Push(cb_id_[cb_slot]);
            o.Push(cb_slot);
            o.Push(vec_idx);
        } else {
            o.Push(2u | (2u << 2) | ((comp & 3) << 4) | (kTyCb << 12) | (2u << 20) | (mod ? (1u << 31) : 0u));
            if (mod) o.Push(1u | mod);
            o.Push(cb_slot);
            o.Push(vec_idx);
        }
        return o;
    }
    Opnd SrcResource(uint32_t tex_idx, uint32_t swz = kSwzXYZW) {
        Opnd o;
        if (Sm51()) {
            o.Push(2u | (1u << 2) | ((swz & 0xFF) << 4) | (kTyResource << 12) | (2u << 20));
            o.Push(tex_id_[tex_idx]);
            o.Push(tex_idx);
        } else {
            o.Push(2u | (1u << 2) | ((swz & 0xFF) << 4) | (kTyResource << 12) | (1u << 20));
            o.Push(tex_idx);
        }
        return o;
    }
    Opnd SrcRawVertices() {
        Opnd o;
        if (Sm51()) {
            o.Push(2u | (1u << 2) | (kSwzXYZW << 4) | (kTyResource << 12) | (2u << 20));
            o.Push(vbuf_id_);
            o.Push(0);
        } else {
            o.Push(2u | (1u << 2) | (kSwzXYZW << 4) | (kTyResource << 12) | (1u << 20));
            o.Push(kDxbcVertexSlot);
        }
        return o;
    }
    Opnd SrcSamplerFixed(uint32_t slot) {
        Opnd o;
        if (Sm51()) {
            o.Push(0u | (kTySampler << 12) | (2u << 20));
            o.Push(samp_id_[slot]);
            o.Push(slot);
        } else {
            o.Push(0u | (kTySampler << 12) | (1u << 20));
            o.Push(slot);
        }
        return o;
    }
    Opnd SrcSamplerHeap(uint32_t idx_temp_reg, uint32_t idx_comp) {
        Opnd o;
        o.Push(0u | (kTySampler << 12) | (2u << 20) | (2u << 25));
        o.Push(0);
        o.Push(2u | (2u << 2) | ((idx_comp & 3) << 4) | (kTyTemp << 12) | (1u << 20));
        o.Push(idx_temp_reg);
        return o;
    }

    void EmitXMul4(uint32_t dst, uint32_t mask, const Opnd& a, const Opnd& b, bool sat = false);
    void EmitXMul1(uint32_t dst, uint32_t comp, const Opnd& a, const Opnd& b, bool sat = false);
    void EmitBoolConstTest(uint32_t idx, bool cond, uint32_t dst_reg);
    void EmitSwap4(uint32_t dst, uint32_t src, uint32_t endian_reg, uint32_t endian_comp);
    void EmitVertexFetch(uint32_t fetch_idx, uint32_t idx_reg, uint32_t idx_comp, uint32_t out_reg);
    void EmitSwizzled(uint32_t reg, uint32_t tex_idx);
    void EmitCube(uint32_t dst, uint32_t src);
    void EmitCubeDir(uint32_t dst, uint32_t src);

    bool PreScan(const std::vector<Cf>& cfs);
    uint32_t TextureSlot(const Fetch& f);
    uint32_t VertexSlot(const Fetch& f, uint32_t address);
    void EmitFetch(const Fetch& f, uint32_t address);
    uint32_t GprTemp(uint32_t r) const { return gpr_map_[r & 63]; }
    Opnd AluSource(const Alu& a, int n, bool force_const, uint32_t swz_override = 0xFFFFFFFFu);
    Opnd AluSource1(const Alu& a, int n, bool force_const, uint32_t comp);

    void EmitExec(const Cf& cf);
    void EmitAlu(const Alu& a);
    void EmitVectorOp(const Alu& a, uint32_t vop, uint32_t dst, uint32_t mask);
    void EmitScalarOp(const Alu& a, uint32_t sop, uint32_t dst, uint32_t comp);
    void EmitExport(const Alu& a, bool vector, bool scalar);
    void EmitDispatch(const std::vector<Cf>& cfs);
    void EmitStraight(const std::vector<Cf>& cfs);
    void EmitPrologue();
    void EmitEpilogue();
    void EmitDecls(std::vector<uint32_t>& decls);

    ShaderStage stage_;
    const uint32_t* code_;
    size_t dwords_;
    ShaderOptions opt_;
    ShaderInfo& info_;
    bool sm51_ = false;

    std::vector<uint32_t> cur_;
    bool supported_ = true;

    bool branches_ = false;
    uint64_t reg_used_ = 0;
    bool uses_consts_ = false;
    bool uses_bools_ = false;
    bool uses_loops_ = false;
    bool uses_vfetch_ = false;
    bool uses_swizzles_ = false;
    bool uses_ps_ = false;
    bool uses_p_ = false;
    bool uses_pn_ = false;
    bool uses_a0_ = false;
    bool uses_aL_ = false;
    uint32_t max_const_used_ = 0;

    uint32_t gpr_map_[64] = {};
    uint32_t r_o_pos_ = 0;
    uint32_t r_o_[16] = {};
    uint32_t r_oC_[4] = {};
    uint32_t r_oDepth_ = 0;
    uint32_t r_ps_ = 0;   // .x = ps, .y = p, .z = pn, .w = a0
    uint32_t r_aux_ = 0;  // .x = a0n, .y = aL, .z = pc, .w = loop_cnt
    uint32_t r_a1_ = 0, r_a2_ = 0, r_a3_ = 0, r_vt_ = 0;
    uint32_t r_sa_ = 0;  // .x = sa, .y = sb, .z = st, .w = scratch
    uint32_t r_t0_ = 0, r_t1_ = 0, r_t2_ = 0, r_t3_ = 0, r_t4_ = 0, r_t5_ = 0, r_t6_ = 0;
    uint32_t total_temps_ = 0;

    uint32_t cb_id_[5] = {};
    uint32_t tex_id_[32] = {};
    uint32_t samp_id_[32] = {};
    uint32_t vbuf_id_ = 0;

    uint32_t exported_mask_ = 0;
    bool index_written_ = false;
};

constexpr uint32_t kSatFlag = 1u << 13;
constexpr uint32_t kTestNz = 1u << 18;
constexpr uint32_t kTestZ = 0u;

bool DxbcEmitter::PreScan(const std::vector<Cf>& cfs) {
    if (g_shader_hooks || opt_.motion) return false;
    if (!Pixel()) reg_used_ |= 1ull;
    if (Pixel() && opt_.vpos_reg >= 0) reg_used_ |= 1ull << (opt_.vpos_reg & 63);

    branches_ = std::any_of(cfs.begin(), cfs.end(), [](const Cf& cf) { return cf.Branches(); });
    uint32_t loop_depth = 0;
    for (const Cf& cf : cfs) {
        uint32_t op = cf.Op();
        if (op == kCfCondCall || op == kCfReturn) return false;
        if (op == kCfLoopStart) {
            uses_loops_ = true;
            uses_aL_ = true;
            if (++loop_depth > 1) return false;
        } else if (op == kCfLoopEnd) {
            uses_loops_ = true;
            if (loop_depth > 0) loop_depth--;
        } else if (op == kCfCondJmp) {
            if (!cf.Unconditional()) {
                if (cf.OnPredicate()) uses_p_ = true;
                else uses_bools_ = true;
            }
        }
        if (op == kCfCondExec || op == kCfCondExecEnd || op == kCfCondExecPredClean || op == kCfCondExecPredCleanEnd) {
            uses_bools_ = true;
        }
        if (op == kCfCondPredExec || op == kCfCondPredExecEnd) {
            uses_p_ = true;
        }
        if (!cf.IsExec()) continue;
        for (uint32_t i = 0; i < cf.Count(); i++) {
            uint32_t at = (cf.Address() + i) * 3;
            if (at + 2 >= dwords_) break;
            if (cf.Serialize() >> (2 * i) & 1) {
                Fetch f{code_[at], code_[at + 1], code_[at + 2]};
                uint32_t fop = f.Op();
                if (f.SrcRel() || f.DstRel()) return false;
                if (f.Predicated()) uses_p_ = true;
                reg_used_ |= 1ull << (f.Src() & 63);
                reg_used_ |= 1ull << (f.Dst() & 63);
                if (fop == kVertexFetch) {
                    if (Pixel()) return false;
                    uses_vfetch_ = true;
                    VertexSlot(f, cf.Address() + i);
                    if (f.Dst() == 0 && Bits(f.DstSwizzle(), 0, 3) != 7) index_written_ = true;
                } else if (fop == kTextureFetch) {
                    if (f.Unnormalized() || f.RegisterLod() || f.RegisterGradients() || f.LodBias() != 0.0f ||
                        f.Offset(0) != 0 || f.Offset(1) != 0 || f.Offset(2) != 0) {
                        return false;
                    }
                    TextureSlot(f);
                    if (!Sm51()) uses_swizzles_ = true;
                    if (f.Dst() == 0 && Bits(f.DstSwizzle(), 0, 3) != 7) index_written_ = true;
                } else {
                    return false;
                }
            } else {
                Alu a{code_[at], code_[at + 1], code_[at + 2]};
                if (a.VectorDestRel() || (a.ScalarDestRel() && !a.Export())) return false;
                if (a.ConstRel(0) || a.ConstRel(1)) return false;
                if (a.Predicated()) uses_p_ = true;
                uint32_t vop = a.VectorOp();
                uint32_t sop = a.ScalarOp();
                bool vector = a.VectorMask() != 0 || (vop >= kPredSetEPush && vop <= kKillNe) || vop == kMaxA;
                bool scalar = a.ScalarMask() != 0 || sop != kRetainPrev;
                bool const_op = ScalarConstOp(sop);
                if (vector) {
                    uint32_t nops = VectorOperands(vop);
                    for (uint32_t n = 1; n <= nops; n++) {
                        bool fc = (n == 3 && const_op);
                        if (a.IsReg(n) && !fc) {
                            if (a.Reg(n) & 64) return false;
                            reg_used_ |= 1ull << (a.Reg(n) & 63);
                        } else {
                            uses_consts_ = true;
                            max_const_used_ = std::max(max_const_used_, a.Reg(n) + 1);
                            info_.constants[a.Reg(n) >> 7] |= 1ull << ((a.Reg(n) >> 1) & 63);
                        }
                    }
                    if (!a.Export() && a.VectorMask()) {
                        reg_used_ |= 1ull << (a.VectorDest() & 63);
                        if (a.VectorDest() == 0 && (a.VectorMask() & 1)) index_written_ = true;
                    }
                    if (vop >= kPredSetEPush && vop <= kPredSetGtePush) {
                        uses_p_ = uses_pn_ = true;
                    }
                    if (vop == kMaxA) uses_a0_ = true;
                    if (vop >= kKillE && vop <= kKillNe) info_.kills = true;
                }
                if (scalar) {
                    if (ScalarReadsSource(sop)) {
                        if (a.IsReg(3) && !const_op) {
                            if (a.Reg(3) & 64) return false;
                            reg_used_ |= 1ull << (a.Reg(3) & 63);
                        } else {
                            uses_consts_ = true;
                            max_const_used_ = std::max(max_const_used_, a.Reg(3) + 1);
                            info_.constants[a.Reg(3) >> 7] |= 1ull << ((a.Reg(3) >> 1) & 63);
                        }
                        if (ScalarReadsSb(sop) && const_op) {
                            uint32_t swz = a.Swizzle(3);
                            uint32_t reg = (sop & 1) | uint32_t(a.IsReg(3)) << 1 | (swz & 0x3C);
                            reg_used_ |= 1ull << (reg & 63);
                        }
                    }
                    if (ScalarReadsPs(sop)) uses_ps_ = true;
                    if (sop != kRetainPrev) uses_ps_ = true;
                    if (!a.Export() && a.ScalarMask()) {
                        reg_used_ |= 1ull << (a.ScalarDest() & 63);
                        if (a.ScalarDest() == 0 && (a.ScalarMask() & 1)) index_written_ = true;
                    }
                    if (sop >= kPredSetE && sop <= kPredSetRestore) {
                        uses_p_ = uses_pn_ = true;
                    }
                    if (sop == kMaxAS || sop == kMaxAFloorS) uses_a0_ = true;
                    if (sop >= kKillES && sop <= kKillOne) info_.kills = true;
                }
                if (a.Export()) {
                    uint32_t d = a.VectorDest();
                    if (!Pixel() && d == kExportPosition) {
                    } else if (!Pixel() && d < kInterpolators) {
                        uint32_t slot = opt_.export_map[d] & 15;
                        info_.exports |= 1u << slot;
                        exported_mask_ |= 1u << slot;
                    } else if (Pixel() && d < kColorTargets) {
                        info_.exports |= 1u << d;
                        exported_mask_ |= 1u << d;
                    } else if (Pixel() && d == kExportDepth) {
                        info_.writes_depth = true;
                    } else if (d >= kMemExportFirst && d <= kMemExportLast) {
                        info_.memexport = true;
                    }
                }
            }
        }
        if (!branches_ && cf.EndsShader()) break;
    }
    if (info_.textures.size() > 32 || info_.fetches.size() > 32) return false;
    return true;
}

uint32_t DxbcEmitter::TextureSlot(const Fetch& f) {
    TextureBinding b;
    b.fetch = uint8_t(f.TextureConst());
    b.dimension = uint8_t(f.Dimension());
    b.mag = uint8_t(f.MagFilter());
    b.min = uint8_t(f.MinFilter());
    b.mip = uint8_t(f.MipFilter());
    b.aniso = uint8_t(f.Aniso());
    for (uint32_t i = 0; i < info_.textures.size(); i++) {
        const TextureBinding& o = info_.textures[i];
        if (o.fetch == b.fetch && o.dimension == b.dimension && o.mag == b.mag && o.min == b.min && o.mip == b.mip &&
            o.aniso == b.aniso) {
            return i;
        }
    }
    uint32_t slot = uint32_t(info_.textures.size());
    info_.textures.push_back(b);
    if (!Sm51()) {
        uint8_t s = uint8_t(slot);
        if (slot >= kDxbcSamplers) {
            s = uint8_t(kDxbcSamplers - 1);
            for (uint32_t i = 0; i < kDxbcSamplers; i++) {
                if (info_.textures[i].fetch == b.fetch) {
                    s = uint8_t(i);
                    break;
                }
            }
        }
        info_.sampler_slots.push_back(s);
    }
    return slot;
}

uint32_t DxbcEmitter::VertexSlot(const Fetch& f, uint32_t address) {
    for (uint32_t i = 0; i < info_.fetches.size(); i++) {
        if (info_.fetches[i].address == uint16_t(address)) return i;
    }
    bool own_index = f.Src() == 0 && !f.SrcRel() && f.IndexComponent() == 0 && !index_written_;
    if (!own_index) info_.fetch_anywhere = true;
    uint32_t k = uint32_t(info_.fetches.size());
    info_.fetches.push_back({uint16_t(address), uint8_t(f.VertexConst()), uint8_t(f.Dst()), !own_index});
    return k;
}

void DxbcEmitter::EmitXMul4(uint32_t dst, uint32_t mask, const Opnd& a, const Opnd& b, bool sat) {
    Opnd zero = ImmMaskF(mask, 0.0f);
    Inst3(kOpMul, DstTemp(r_t0_, mask), a, b, sat ? kSatFlag : 0);
    Inst3(kOpEq, DstTemp(r_t1_, mask), a, zero);
    Inst3(kOpEq, DstTemp(r_t2_, mask), b, zero);
    Inst3(kOpOr, DstTemp(r_t1_, mask), SrcTempMask(r_t1_, mask), SrcTempMask(r_t2_, mask));
    Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t1_, mask), zero, SrcTempMask(r_t0_, mask));
}

void DxbcEmitter::EmitXMul1(uint32_t dst, uint32_t comp, const Opnd& a, const Opnd& b, bool sat) {
    uint32_t mask = 1u << comp;
    Inst3(kOpMul, DstTemp(r_t0_, 1), a, b, sat ? kSatFlag : 0);
    Inst3(kOpEq, DstTemp(r_t1_, 1), a, Imm1F(0.0f));
    Inst3(kOpEq, DstTemp(r_t2_, 1), b, Imm1F(0.0f));
    Inst3(kOpOr, DstTemp(r_t1_, 1), SrcTemp1(r_t1_, 0), SrcTemp1(r_t2_, 0));
    Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_t1_, 0), Imm1F(0.0f), SrcTemp1(r_t0_, 0));
}

void DxbcEmitter::EmitBoolConstTest(uint32_t idx, bool cond, uint32_t dst_reg) {
    uint32_t vec = idx >> 7;
    uint32_t comp = (idx >> 5) & 3;
    uint32_t bit = idx & 31;
    Inst3(kOpUShr, DstTemp(dst_reg, 1), SrcCb1(1, vec, comp), Imm1(bit));
    Inst3(kOpAnd, DstTemp(dst_reg, 1), SrcTemp1(dst_reg, 0), Imm1(1));
    Inst3(cond ? kOpINe : kOpIEq, DstTemp(dst_reg, 1), SrcTemp1(dst_reg, 0), Imm1(0));
}

Opnd DxbcEmitter::AluSource(const Alu& a, int n, bool force_const, uint32_t swz_override) {
    uint32_t swz_raw = a.Swizzle(n);
    uint32_t s[4];
    for (uint32_t i = 0; i < 4; i++) s[i] = (i + Bits(swz_raw, 2 * i, 2)) & 3;
    uint32_t swz = (swz_override != 0xFFFFFFFFu) ? swz_override : Swz(s[0], s[1], s[2], s[3]);
    bool neg = a.Negate(n);
    if (a.IsReg(n) && !force_const) {
        uint32_t reg = a.Reg(n);
        bool abs_v = (reg >> 7 & 1) != 0;
        return SrcTemp(GprTemp(reg & 63), swz, neg, abs_v);
    }
    return SrcCb(0, a.Reg(n), swz, neg, a.AbsConstants());
}

Opnd DxbcEmitter::AluSource1(const Alu& a, int n, bool force_const, uint32_t comp) {
    bool neg = a.Negate(n);
    if (a.IsReg(n) && !force_const) {
        uint32_t reg = a.Reg(n);
        bool abs_v = (reg >> 7 & 1) != 0;
        return SrcTemp1(GprTemp(reg & 63), comp, neg, abs_v);
    }
    return SrcCb1(0, a.Reg(n), comp, neg, a.AbsConstants());
}

void DxbcEmitter::EmitVectorOp(const Alu& a, uint32_t vop, uint32_t dst, uint32_t mask) {
    uint32_t nops = VectorOperands(vop);
    Inst2(kOpMov, DstTemp(r_a1_, 0xF), AluSource(a, 1, false));
    if (nops >= 2) Inst2(kOpMov, DstTemp(r_a2_, 0xF), AluSource(a, 2, false));
    if (nops >= 3) Inst2(kOpMov, DstTemp(r_a3_, 0xF), AluSource(a, 3, ScalarConstOp(a.ScalarOp())));

    uint32_t sat = a.VectorClamp() ? kSatFlag : 0;
    auto a1 = [&]() { return SrcTempMask(r_a1_, mask); };
    auto a2 = [&]() { return SrcTempMask(r_a2_, mask); };
    auto a3 = [&]() { return SrcTempMask(r_a3_, mask); };

    switch (vop) {
        case kAdd:
            Inst3(kOpAdd, DstTemp(dst, mask), a1(), a2(), sat);
            break;
        case kMul:
            EmitXMul4(dst, mask, a1(), a2(), sat != 0);
            break;
        case kMax:
            Inst3(kOpMax, DstTemp(dst, mask), a1(), a2(), sat);
            break;
        case kMin:
            Inst3(kOpMin, DstTemp(dst, mask), a1(), a2(), sat);
            break;
        case kSetE:
            Inst3(kOpEq, DstTemp(r_t0_, mask), a1(), a2());
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t0_, mask), ImmMaskF(mask, 1.0f), ImmMaskF(mask, 0.0f));
            break;
        case kSetGt:
            Inst3(kOpLt, DstTemp(r_t0_, mask), a2(), a1());
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t0_, mask), ImmMaskF(mask, 1.0f), ImmMaskF(mask, 0.0f));
            break;
        case kSetGte:
            Inst3(kOpGe, DstTemp(r_t0_, mask), a1(), a2());
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t0_, mask), ImmMaskF(mask, 1.0f), ImmMaskF(mask, 0.0f));
            break;
        case kSetNe:
            Inst3(kOpNe, DstTemp(r_t0_, mask), a1(), a2());
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t0_, mask), ImmMaskF(mask, 1.0f), ImmMaskF(mask, 0.0f));
            break;
        case kFrac:
            Inst2(kOpFrc, DstTemp(dst, mask), a1(), sat);
            break;
        case kTrunc:
            Inst2(kOpRoundZ, DstTemp(dst, mask), a1(), sat);
            break;
        case kFloor:
            Inst2(kOpRoundNi, DstTemp(dst, mask), a1(), sat);
            break;
        case kMulAdd:
            EmitXMul4(r_t3_, mask, a1(), a2(), false);
            Inst3(kOpAdd, DstTemp(dst, mask), SrcTempMask(r_t3_, mask), a3(), sat);
            break;
        case kCndE:
            Inst3(kOpEq, DstTemp(r_t0_, mask), a1(), ImmMaskF(mask, 0.0f));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t0_, mask), a2(), a3(), sat);
            break;
        case kCndGte:
            Inst3(kOpGe, DstTemp(r_t0_, mask), a1(), ImmMaskF(mask, 0.0f));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t0_, mask), a2(), a3(), sat);
            break;
        case kCndGt:
            Inst3(kOpLt, DstTemp(r_t0_, mask), ImmMaskF(mask, 0.0f), a1());
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t0_, mask), a2(), a3(), sat);
            break;
        case kDot4:
            EmitXMul4(r_t3_, 0xF, SrcTemp(r_a1_), SrcTemp(r_a2_), false);
            Inst3(kOpAdd, DstTemp(r_t3_, 1), SrcTemp1(r_t3_, 0), SrcTemp1(r_t3_, 1));
            Inst3(kOpAdd, DstTemp(r_t3_, 4), SrcTemp1(r_t3_, 2), SrcTemp1(r_t3_, 3));
            Inst3(kOpAdd, DstTemp(dst, mask), SrcTempMask(r_t3_, mask, kSwzXXXX), SrcTempMask(r_t3_, mask, kSwzZZZZ),
                  sat);
            break;
        case kDot3:
            EmitXMul4(r_t3_, 0x7, SrcTemp(r_a1_), SrcTemp(r_a2_), false);
            Inst3(kOpAdd, DstTemp(r_t3_, 1), SrcTemp1(r_t3_, 0), SrcTemp1(r_t3_, 1));
            Inst3(kOpAdd, DstTemp(dst, mask), SrcTempMask(r_t3_, mask, kSwzXXXX), SrcTempMask(r_t3_, mask, kSwzZZZZ),
                  sat);
            break;
        case kDot2Add:
            EmitXMul4(r_t3_, 0x3, SrcTemp(r_a1_), SrcTemp(r_a2_), false);
            Inst3(kOpAdd, DstTemp(r_t3_, 1), SrcTemp1(r_t3_, 0), SrcTemp1(r_t3_, 1));
            Inst3(kOpAdd, DstTemp(dst, mask), SrcTempMask(r_t3_, mask, kSwzXXXX), SrcTempMask(r_a3_, mask, kSwzXXXX),
                  sat);
            break;
        case kCube:
            EmitCube(dst, r_a1_);
            if (sat) Inst2(kOpMov, DstTemp(dst, mask), SrcTempMask(dst, mask), sat);
            break;
        case kMax4:
            Inst3(kOpMax, DstTemp(r_t0_, 1), SrcTemp1(r_a1_, 0), SrcTemp1(r_a1_, 1));
            Inst3(kOpMax, DstTemp(r_t0_, 2), SrcTemp1(r_a1_, 2), SrcTemp1(r_a1_, 3));
            Inst3(kOpMax, DstTemp(dst, mask), SrcTempMask(r_t0_, mask, kSwzXXXX), SrcTempMask(r_t0_, mask, kSwzYYYY),
                  sat);
            break;
        case kPredSetEPush:
        case kPredSetNePush:
        case kPredSetGtPush:
        case kPredSetGtePush: {
            Inst3(kOpEq, DstTemp(r_t0_, 1), SrcTemp1(r_a1_, 3), Imm1F(0.0f));
            Inst3(kOpEq, DstTemp(r_t0_, 4), SrcTemp1(r_a1_, 0), Imm1F(0.0f));
            if (vop == kPredSetEPush) {
                Inst3(kOpEq, DstTemp(r_t0_, 2), SrcTemp1(r_a2_, 3), Imm1F(0.0f));
                Inst3(kOpEq, DstTemp(r_t0_, 8), SrcTemp1(r_a2_, 0), Imm1F(0.0f));
            } else if (vop == kPredSetNePush) {
                Inst3(kOpNe, DstTemp(r_t0_, 2), SrcTemp1(r_a2_, 3), Imm1F(0.0f));
                Inst3(kOpNe, DstTemp(r_t0_, 8), SrcTemp1(r_a2_, 0), Imm1F(0.0f));
            } else if (vop == kPredSetGtPush) {
                Inst3(kOpLt, DstTemp(r_t0_, 2), Imm1F(0.0f), SrcTemp1(r_a2_, 3));
                Inst3(kOpLt, DstTemp(r_t0_, 8), Imm1F(0.0f), SrcTemp1(r_a2_, 0));
            } else {
                Inst3(kOpGe, DstTemp(r_t0_, 2), SrcTemp1(r_a2_, 3), Imm1F(0.0f));
                Inst3(kOpGe, DstTemp(r_t0_, 8), SrcTemp1(r_a2_, 0), Imm1F(0.0f));
            }
            Inst3(kOpAnd, DstTemp(r_ps_, 4), SrcTemp1(r_t0_, 0), SrcTemp1(r_t0_, 1));
            Inst3(kOpAnd, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 2), SrcTemp1(r_t0_, 3));
            Inst3(kOpAdd, DstTemp(r_t1_, 1), SrcTemp1(r_a1_, 0), Imm1F(1.0f));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t0_, mask, kSwzXXXX), ImmMaskF(mask, 0.0f),
                  SrcTempMask(r_t1_, mask, kSwzXXXX), sat);
            break;
        }
        case kKillE:
        case kKillGt:
        case kKillGte:
        case kKillNe: {
            if (vop == kKillE) Inst3(kOpEq, DstTemp(r_t0_, 0xF), SrcTemp(r_a1_), SrcTemp(r_a2_));
            else if (vop == kKillGt) Inst3(kOpLt, DstTemp(r_t0_, 0xF), SrcTemp(r_a2_), SrcTemp(r_a1_));
            else if (vop == kKillGte) Inst3(kOpGe, DstTemp(r_t0_, 0xF), SrcTemp(r_a1_), SrcTemp(r_a2_));
            else Inst3(kOpNe, DstTemp(r_t0_, 0xF), SrcTemp(r_a1_), SrcTemp(r_a2_));
            Inst3(kOpOr, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), SrcTemp1(r_t0_, 1));
            Inst3(kOpOr, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 2), SrcTemp1(r_t0_, 3));
            Inst3(kOpOr, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), SrcTemp1(r_t0_, 1));
            if (Pixel()) Inst1(kOpDiscard, SrcTemp1(r_t0_, 0), kTestNz);
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTempMask(r_t0_, mask, kSwzXXXX), ImmMaskF(mask, 1.0f),
                  ImmMaskF(mask, 0.0f));
            break;
        }
        case kDst: {
            Inst2(kOpMov, DstTemp(r_t3_, 1), Imm1F(1.0f));
            EmitXMul1(r_t3_, 1, SrcTemp1(r_a1_, 1), SrcTemp1(r_a2_, 1), false);
            Inst2(kOpMov, DstTemp(r_t3_, 4), SrcTemp1(r_a1_, 2));
            Inst2(kOpMov, DstTemp(r_t3_, 8), SrcTemp1(r_a2_, 3));
            Inst2(kOpMov, DstTemp(dst, mask), SrcTempMask(r_t3_, mask), sat);
            break;
        }
        case kMaxA: {
            Inst3(kOpAdd, DstTemp(r_t0_, 1), SrcTemp1(r_a1_, 3), Imm1F(0.5f));
            Inst2(kOpRoundNi, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0));
            Inst2(kOpFtoI, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0));
            Inst3(kOpIMax, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), Imm1(uint32_t(-256)));
            Inst3(kOpIMin, DstTemp(r_aux_, 1), SrcTemp1(r_t0_, 0), Imm1(255u));
            Inst3(kOpMax, DstTemp(dst, mask), a1(), a2(), sat);
            break;
        }
        default:
            info_.unknown++;
            Inst2(kOpMov, DstTemp(dst, mask), ImmMaskF(mask, 0.0f));
            break;
    }
}

void DxbcEmitter::EmitScalarOp(const Alu& a, uint32_t sop, uint32_t dst, uint32_t comp) {
    uint32_t sat = a.ScalarClamp() ? kSatFlag : 0;
    uint32_t mask = 1u << comp;
    bool const_op = ScalarConstOp(sop);

    if (ScalarReadsSource(sop)) {
        uint32_t swz3 = a.Swizzle(3);
        uint32_t ca = (3 + Bits(swz3, 6, 2)) & 3;
        uint32_t cb = (0 + Bits(swz3, 0, 2)) & 3;
        if (const_op) {
            Inst2(kOpMov, DstTemp(r_sa_, 1), SrcCb1(0, a.Reg(3), ca, a.Negate(3), a.AbsConstants()));
            uint32_t reg = (sop & 1) | uint32_t(a.IsReg(3)) << 1 | (swz3 & 0x3C);
            uint32_t rcomp = Bits(swz3, 0, 2);
            Inst2(kOpMov, DstTemp(r_sa_, 2), SrcTemp1(GprTemp(reg & 63), rcomp, a.Negate(3), a.AbsConstants()));
        } else {
            Inst2(kOpMov, DstTemp(r_sa_, 1), AluSource1(a, 3, false, ca));
            if (ScalarReadsSb(sop)) {
                Inst2(kOpMov, DstTemp(r_sa_, 2), AluSource1(a, 3, false, cb));
            }
        }
    }

    auto sa = [&]() { return SrcTemp1(r_sa_, 0); };
    auto sb = [&]() { return SrcTemp1(r_sa_, 1); };
    auto ps = [&]() { return SrcTemp1(r_ps_, 0); };
    constexpr uint32_t kFltMaxBits = 0x7F7FFFFFu;
    constexpr uint32_t kNegFltMaxBits = 0xFF7FFFFFu;

    switch (sop) {
        case kAddS:
        case kAddConst0:
        case kAddConst1:
            Inst3(kOpAdd, DstTemp(dst, mask), sa(), sb(), sat);
            break;
        case kAddPrev:
            Inst3(kOpAdd, DstTemp(dst, mask), sa(), ps(), sat);
            break;
        case kMulS:
        case kMulConst0:
        case kMulConst1:
            EmitXMul1(dst, comp, sa(), sb(), sat != 0);
            break;
        case kMulPrev:
            EmitXMul1(dst, comp, sa(), ps(), sat != 0);
            break;
        case kMulPrev2: {
            Inst3(kOpNe, DstTemp(r_t0_, 1), ps(), Imm1(kNegFltMaxBits));
            Inst3(kOpGe, DstTemp(r_t0_, 2), Imm1(kFltMaxBits), SrcTemp1(r_ps_, 0, false, true));
            Inst3(kOpGe, DstTemp(r_t0_, 4), Imm1(kFltMaxBits), SrcTemp1(r_sa_, 1, false, true));
            Inst3(kOpLt, DstTemp(r_t0_, 8), Imm1F(0.0f), sb());
            Inst3(kOpAnd, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), SrcTemp1(r_t0_, 1));
            Inst3(kOpAnd, DstTemp(r_t0_, 4), SrcTemp1(r_t0_, 2), SrcTemp1(r_t0_, 3));
            Inst3(kOpAnd, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), SrcTemp1(r_t0_, 2));
            EmitXMul1(r_t3_, 0, sa(), ps(), false);
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_t0_, 0), SrcTemp1(r_t3_, 0), Imm1(kNegFltMaxBits), sat);
            break;
        }
        case kMaxS:
            Inst3(kOpMax, DstTemp(dst, mask), sa(), sb(), sat);
            break;
        case kMinS:
            Inst3(kOpMin, DstTemp(dst, mask), sa(), sb(), sat);
            break;
        case kSetES:
            Inst3(kOpEq, DstTemp(r_t0_, 1), sa(), Imm1F(0.0f));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_t0_, 0), Imm1F(1.0f), Imm1F(0.0f));
            break;
        case kSetGtS:
            Inst3(kOpLt, DstTemp(r_t0_, 1), Imm1F(0.0f), sa());
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_t0_, 0), Imm1F(1.0f), Imm1F(0.0f));
            break;
        case kSetGteS:
            Inst3(kOpGe, DstTemp(r_t0_, 1), sa(), Imm1F(0.0f));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_t0_, 0), Imm1F(1.0f), Imm1F(0.0f));
            break;
        case kSetNeS:
            Inst3(kOpNe, DstTemp(r_t0_, 1), sa(), Imm1F(0.0f));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_t0_, 0), Imm1F(1.0f), Imm1F(0.0f));
            break;
        case kFracS:
            Inst2(kOpFrc, DstTemp(dst, mask), sa(), sat);
            break;
        case kTruncS:
            Inst2(kOpRoundZ, DstTemp(dst, mask), sa(), sat);
            break;
        case kFloorS:
            Inst2(kOpRoundNi, DstTemp(dst, mask), sa(), sat);
            break;
        case kExpIeee:
            Inst2(kOpExp, DstTemp(dst, mask), sa(), sat);
            break;
        case kLogIeee:
            Inst2(kOpLog, DstTemp(dst, mask), sa(), sat);
            break;
        case kLogClamp:
            Inst2(kOpLog, DstTemp(r_t0_, 1), sa());
            Inst3(kOpMax, DstTemp(dst, mask), SrcTemp1(r_t0_, 0), Imm1(kNegFltMaxBits), sat);
            break;
        case kRecipIeee:
            Inst2(kOpRcp, DstTemp(dst, mask), sa(), sat);
            break;
        case kRecipClamp:
            Inst2(kOpRcp, DstTemp(r_t0_, 1), sa());
            Inst3(kOpMax, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), Imm1(kNegFltMaxBits));
            Inst3(kOpMin, DstTemp(dst, mask), SrcTemp1(r_t0_, 0), Imm1(kFltMaxBits), sat);
            break;
        case kRecipFf:
            Inst2(kOpRcp, DstTemp(r_t0_, 1), sa());
            Inst3(kOpGe, DstTemp(r_t1_, 1), Imm1(kFltMaxBits), SrcTemp1(r_t0_, 0, false, true));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_t1_, 0), SrcTemp1(r_t0_, 0), Imm1F(0.0f), sat);
            break;
        case kRecipSqIeee:
            Inst2(kOpRsq, DstTemp(dst, mask), sa(), sat);
            break;
        case kRecipSqClamp:
            Inst2(kOpRsq, DstTemp(r_t0_, 1), sa());
            Inst3(kOpMin, DstTemp(dst, mask), SrcTemp1(r_t0_, 0), Imm1(kFltMaxBits), sat);
            break;
        case kRecipSqFf:
            Inst2(kOpRsq, DstTemp(r_t0_, 1), sa());
            Inst3(kOpGe, DstTemp(r_t1_, 1), Imm1(kFltMaxBits), SrcTemp1(r_t0_, 0, false, true));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_t1_, 0), SrcTemp1(r_t0_, 0), Imm1F(0.0f), sat);
            break;
        case kMaxAS:
        case kMaxAFloorS:
            if (sop == kMaxAS) {
                Inst3(kOpAdd, DstTemp(r_t0_, 1), sa(), Imm1F(0.5f));
                Inst2(kOpRoundNi, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0));
            } else {
                Inst2(kOpRoundNi, DstTemp(r_t0_, 1), sa());
            }
            Inst2(kOpFtoI, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0));
            Inst3(kOpIMax, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), Imm1(uint32_t(-256)));
            Inst3(kOpIMin, DstTemp(r_aux_, 1), SrcTemp1(r_t0_, 0), Imm1(255u));
            Inst3(kOpMax, DstTemp(dst, mask), sa(), sb(), sat);
            break;
        case kSubS:
        case kSubConst0:
        case kSubConst1:
            Inst3(kOpAdd, DstTemp(dst, mask), sa(), SrcTemp1(r_sa_, 1, true), sat);
            break;
        case kSubPrev:
            Inst3(kOpAdd, DstTemp(dst, mask), sa(), SrcTemp1(r_ps_, 0, true), sat);
            break;
        case kPredSetE:
        case kPredSetNe:
        case kPredSetGt:
        case kPredSetGte:
            if (sop == kPredSetE) Inst3(kOpEq, DstTemp(r_ps_, 4), sa(), Imm1F(0.0f));
            else if (sop == kPredSetNe) Inst3(kOpNe, DstTemp(r_ps_, 4), sa(), Imm1F(0.0f));
            else if (sop == kPredSetGt) Inst3(kOpLt, DstTemp(r_ps_, 4), Imm1F(0.0f), sa());
            else Inst3(kOpGe, DstTemp(r_ps_, 4), sa(), Imm1F(0.0f));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_ps_, 2), Imm1F(0.0f), Imm1F(1.0f));
            break;
        case kPredSetInv:
            Inst3(kOpEq, DstTemp(r_ps_, 4), sa(), Imm1F(1.0f));
            Inst3(kOpEq, DstTemp(r_t0_, 1), sa(), Imm1F(0.0f));
            Inst4(kOpMovC, DstTemp(r_t1_, 1), SrcTemp1(r_t0_, 0), Imm1F(1.0f), sa());
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_ps_, 2), Imm1F(0.0f), SrcTemp1(r_t1_, 0));
            break;
        case kPredSetPop:
            Inst3(kOpAdd, DstTemp(r_t0_, 1), sa(), Imm1F(-1.0f));
            Inst3(kOpGe, DstTemp(r_ps_, 4), Imm1F(0.0f), SrcTemp1(r_t0_, 0));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_ps_, 2), Imm1F(0.0f), SrcTemp1(r_t0_, 0));
            break;
        case kPredSetClr:
            Inst2(kOpMov, DstTemp(r_ps_, 4), Imm1(0));
            Inst2(kOpMov, DstTemp(dst, mask), Imm1(kFltMaxBits));
            break;
        case kPredSetRestore:
            Inst3(kOpEq, DstTemp(r_ps_, 4), sa(), Imm1F(0.0f));
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_ps_, 2), Imm1F(0.0f), SrcTemp1(r_sa_, 0));
            break;
        case kKillES:
        case kKillGtS:
        case kKillGteS:
        case kKillNeS:
        case kKillOne:
            if (sop == kKillES) Inst3(kOpEq, DstTemp(r_t0_, 1), sa(), Imm1F(0.0f));
            else if (sop == kKillGtS) Inst3(kOpLt, DstTemp(r_t0_, 1), Imm1F(0.0f), sa());
            else if (sop == kKillGteS) Inst3(kOpGe, DstTemp(r_t0_, 1), sa(), Imm1F(0.0f));
            else if (sop == kKillNeS) Inst3(kOpNe, DstTemp(r_t0_, 1), sa(), Imm1F(0.0f));
            else Inst3(kOpEq, DstTemp(r_t0_, 1), sa(), Imm1F(1.0f));
            if (Pixel()) Inst1(kOpDiscard, SrcTemp1(r_t0_, 0), kTestNz);
            Inst4(kOpMovC, DstTemp(dst, mask), SrcTemp1(r_t0_, 0), Imm1F(1.0f), Imm1F(0.0f));
            break;
        case kSqrtIeee:
            Inst2(kOpSqrt, DstTemp(dst, mask), sa(), sat);
            break;
        case kSin:
            Inst3(kOpSinCos, DstTemp(dst, mask), NullOpnd(), sa());
            if (sat) Inst2(kOpMov, DstTemp(dst, mask), SrcTemp1(dst, comp), sat);
            break;
        case kCos:
            Inst3(kOpSinCos, NullOpnd(), DstTemp(dst, mask), sa());
            if (sat) Inst2(kOpMov, DstTemp(dst, mask), SrcTemp1(dst, comp), sat);
            break;
        case kRetainPrev:
            Inst2(kOpMov, DstTemp(dst, mask), ps());
            break;
        default:
            info_.unknown++;
            Inst2(kOpMov, DstTemp(dst, mask), Imm1F(0.0f));
            break;
    }
}

void DxbcEmitter::EmitExport(const Alu& a, bool vector, bool scalar) {
    uint32_t d = a.VectorDest();
    uint32_t target_reg = 0;
    if (!Pixel() && d == kExportPosition) {
        target_reg = r_o_pos_;
    } else if (!Pixel() && d < kInterpolators) {
        target_reg = r_o_[opt_.export_map[d] & 15];
    } else if (Pixel() && d < kColorTargets) {
        target_reg = r_oC_[d];
    } else if (Pixel() && d == kExportDepth) {
        if (a.VectorMask() & 1) {
            if (a.ScalarMask() & 1) Inst2(kOpMov, DstTemp(r_oDepth_, 1), Imm1F(1.0f));
            else Inst2(kOpMov, DstTemp(r_oDepth_, 1), SrcTemp1(r_vt_, 0));
        } else if (a.ScalarMask() & 1) {
            Inst2(kOpMov, DstTemp(r_oDepth_, 1), SrcTemp1(r_sa_, 2));
        }
        return;
    } else {
        return;
    }
    uint32_t vm = vector ? a.VectorMask() : 0;
    uint32_t sm = scalar ? a.ScalarMask() : 0;
    uint32_t zero = a.ScalarDestRel() ? (~(a.VectorMask() | a.ScalarMask()) & 0xF) : 0;
    if (zero == 0 && sm == 0 && vm == 0xF) {
        Inst2(kOpMov, DstTemp(target_reg, 0xF), SrcTemp(r_vt_));
        return;
    }
    uint32_t both = vm & sm;
    uint32_t v_only = vm & ~sm;
    uint32_t s_only = sm & ~vm;
    if (zero) Inst2(kOpMov, DstTemp(target_reg, zero), ImmMaskF(zero, 0.0f));
    if (both) Inst2(kOpMov, DstTemp(target_reg, both), ImmMaskF(both, 1.0f));
    if (v_only) Inst2(kOpMov, DstTemp(target_reg, v_only), SrcTempMask(r_vt_, v_only));
    if (s_only) Inst2(kOpMov, DstTemp(target_reg, s_only), SrcTempMask(r_sa_, s_only, kSwzZZZZ));
}

void DxbcEmitter::EmitAlu(const Alu& a) {
    uint32_t vop = a.VectorOp();
    uint32_t sop = a.ScalarOp();
    bool vector = a.VectorMask() != 0 || vop >= kPredSetEPush;
    bool scalar = a.ScalarMask() != 0 || sop != kRetainPrev;
    if (!vector && !scalar && !a.Export()) return;

    bool pred = a.Predicated();
    if (pred) Inst1(kOpIf, SrcTemp1(r_ps_, 1), a.PredCondition() ? kTestNz : kTestZ);

    bool sets_p = (vector && vop >= kPredSetEPush && vop <= kPredSetGtePush) ||
                  (scalar && sop >= kPredSetE && sop <= kPredSetRestore);
    bool sets_a0 = (vector && vop == kMaxA) || (scalar && (sop == kMaxAS || sop == kMaxAFloorS));

    if (vector) EmitVectorOp(a, vop, r_vt_, a.VectorMask() ? a.VectorMask() : 0xF);
    if (scalar) EmitScalarOp(a, sop, r_sa_, 2);

    if (a.Export()) {
        EmitExport(a, vector, scalar);
    } else {
        if (vector && a.VectorMask()) {
            Inst2(kOpMov, DstTemp(GprTemp(a.VectorDest()), a.VectorMask()), SrcTempMask(r_vt_, a.VectorMask()));
        }
        if (scalar && a.ScalarMask()) {
            Inst2(kOpMov, DstTemp(GprTemp(a.ScalarDest()), a.ScalarMask()),
                  SrcTempMask(r_sa_, a.ScalarMask(), kSwzZZZZ));
        }
    }
    if (scalar && sop != kRetainPrev && uses_ps_) {
        Inst2(kOpMov, DstTemp(r_ps_, 1), SrcTemp1(r_sa_, 2));
    }
    if (sets_p) Inst2(kOpMov, DstTemp(r_ps_, 2), SrcTemp1(r_ps_, 2));
    if (sets_a0) Inst2(kOpMov, DstTemp(r_ps_, 8), SrcTemp1(r_aux_, 0));
    if (pred) Inst(kOpEndIf);
}

void DxbcEmitter::EmitCube(uint32_t dst, uint32_t src) {
    Inst2(kOpMov, DstTemp(r_t0_, 0x7), SrcTemp(src, Swz(2, 3, 0, 0)));
    Inst2(kOpMov, DstTemp(r_t1_, 0x7), SrcTemp(r_t0_, kSwzXYZW, false, true));
    Inst3(kOpGe, DstTemp(r_t2_, 1), SrcTemp1(r_t1_, 2), SrcTemp1(r_t1_, 0));
    Inst3(kOpGe, DstTemp(r_t2_, 2), SrcTemp1(r_t1_, 2), SrcTemp1(r_t1_, 1));
    Inst3(kOpAnd, DstTemp(r_t2_, 1), SrcTemp1(r_t2_, 0), SrcTemp1(r_t2_, 1));
    Inst1(kOpIf, SrcTemp1(r_t2_, 0), kTestNz);
    {
        Inst3(kOpLt, DstTemp(r_t2_, 4), SrcTemp1(r_t0_, 2), Imm1F(0.0f));
        Inst2(kOpMov, DstTemp(dst, 1), SrcTemp1(r_t0_, 1, true));
        Inst4(kOpMovC, DstTemp(dst, 2), SrcTemp1(r_t2_, 2), SrcTemp1(r_t0_, 0, true), SrcTemp1(r_t0_, 0));
        Inst3(kOpMul, DstTemp(dst, 4), SrcTemp1(r_t0_, 2), Imm1F(2.0f));
        Inst4(kOpMovC, DstTemp(dst, 8), SrcTemp1(r_t2_, 2), Imm1F(5.0f), Imm1F(4.0f));
    }
    Inst(kOpElse);
    {
        Inst3(kOpGe, DstTemp(r_t2_, 2), SrcTemp1(r_t1_, 1), SrcTemp1(r_t1_, 0));
        Inst1(kOpIf, SrcTemp1(r_t2_, 1), kTestNz);
        {
            Inst3(kOpLt, DstTemp(r_t2_, 4), SrcTemp1(r_t0_, 1), Imm1F(0.0f));
            Inst4(kOpMovC, DstTemp(dst, 1), SrcTemp1(r_t2_, 2), SrcTemp1(r_t0_, 2, true), SrcTemp1(r_t0_, 2));
            Inst2(kOpMov, DstTemp(dst, 2), SrcTemp1(r_t0_, 0));
            Inst3(kOpMul, DstTemp(dst, 4), SrcTemp1(r_t0_, 1), Imm1F(2.0f));
            Inst4(kOpMovC, DstTemp(dst, 8), SrcTemp1(r_t2_, 2), Imm1F(3.0f), Imm1F(2.0f));
        }
        Inst(kOpElse);
        {
            Inst3(kOpLt, DstTemp(r_t2_, 4), SrcTemp1(r_t0_, 0), Imm1F(0.0f));
            Inst2(kOpMov, DstTemp(dst, 1), SrcTemp1(r_t0_, 1, true));
            Inst4(kOpMovC, DstTemp(dst, 2), SrcTemp1(r_t2_, 2), SrcTemp1(r_t0_, 2), SrcTemp1(r_t0_, 2, true));
            Inst3(kOpMul, DstTemp(dst, 4), SrcTemp1(r_t0_, 0), Imm1F(2.0f));
            Inst4(kOpMovC, DstTemp(dst, 8), SrcTemp1(r_t2_, 2), Imm1F(1.0f), Imm1F(0.0f));
        }
        Inst(kOpEndIf);
    }
    Inst(kOpEndIf);
}

void DxbcEmitter::EmitCubeDir(uint32_t dst, uint32_t src) {
    Inst4(kOpMad, DstTemp(r_t1_, 3), SrcTemp(src), Imm4F(2.0f), Imm4F(-3.0f));
    Inst2(kOpFtoU, DstTemp(r_t1_, 4), SrcTemp1(src, 2));
    Inst2(kOpMov, DstTemp(dst, 1), SrcTemp1(r_t1_, 0, true));
    Inst2(kOpMov, DstTemp(dst, 2), SrcTemp1(r_t1_, 1, true));
    Inst2(kOpMov, DstTemp(dst, 4), Imm1F(-1.0f));
    auto face_case = [&](uint32_t f, const Opnd& x, const Opnd& y, const Opnd& z) {
        Inst3(kOpIEq, DstTemp(r_t1_, 8), SrcTemp1(r_t1_, 2), Imm1(f));
        Inst4(kOpMovC, DstTemp(dst, 1), SrcTemp1(r_t1_, 3), x, SrcTemp1(dst, 0));
        Inst4(kOpMovC, DstTemp(dst, 2), SrcTemp1(r_t1_, 3), y, SrcTemp1(dst, 1));
        Inst4(kOpMovC, DstTemp(dst, 4), SrcTemp1(r_t1_, 3), z, SrcTemp1(dst, 2));
    };
    face_case(4, SrcTemp1(r_t1_, 0), SrcTemp1(r_t1_, 1, true), Imm1F(1.0f));
    face_case(3, SrcTemp1(r_t1_, 0), Imm1F(-1.0f), SrcTemp1(r_t1_, 1, true));
    face_case(2, SrcTemp1(r_t1_, 0), Imm1F(1.0f), SrcTemp1(r_t1_, 1));
    face_case(1, Imm1F(-1.0f), SrcTemp1(r_t1_, 1, true), SrcTemp1(r_t1_, 0));
    face_case(0, Imm1F(1.0f), SrcTemp1(r_t1_, 1, true), SrcTemp1(r_t1_, 0, true));
}

void DxbcEmitter::EmitSwizzled(uint32_t reg, uint32_t tex_idx) {
    Inst2(kOpMov, DstTemp(r_t3_, 0xF), SrcTemp(reg));
    Inst2(kOpMov, DstTemp(r_t4_, 1), SrcCb1(4, tex_idx >> 2, tex_idx & 3));
    for (uint32_t c = 0; c < 4; c++) {
        uint32_t cmask = 1u << c;
        if (c == 0) {
            Inst3(kOpAnd, DstTemp(r_t4_, 2), SrcTemp1(r_t4_, 0), Imm1(7));
        } else {
            Inst3(kOpUShr, DstTemp(r_t4_, 2), SrcTemp1(r_t4_, 0), Imm1(3 * c));
            Inst3(kOpAnd, DstTemp(r_t4_, 2), SrcTemp1(r_t4_, 1), Imm1(7));
        }
        Inst2(kOpMov, DstTemp(reg, cmask), Imm1F(0.0f));
        auto pick = [&](uint32_t s, const Opnd& val) {
            Inst3(kOpIEq, DstTemp(r_t4_, 4), SrcTemp1(r_t4_, 1), Imm1(s));
            Inst4(kOpMovC, DstTemp(reg, cmask), SrcTemp1(r_t4_, 2), val, SrcTemp1(reg, c));
        };
        pick(5, Imm1F(1.0f));
        pick(3, SrcTemp1(r_t3_, 3));
        pick(2, SrcTemp1(r_t3_, 2));
        pick(1, SrcTemp1(r_t3_, 1));
        pick(0, SrcTemp1(r_t3_, 0));
    }
}

void DxbcEmitter::EmitSwap4(uint32_t dst, uint32_t src, uint32_t endian_reg, uint32_t endian_comp) {
    // Split swap16 and swap8 across movc to avoid Intel IGC's broken bswap.i32 lowering.
    Inst3(kOpIShl, DstTemp(r_t5_, 0xF), SrcTemp(src), Imm4(16, 16, 16, 16));
    Inst3(kOpUShr, DstTemp(r_t6_, 0xF), SrcTemp(src), Imm4(16, 16, 16, 16));
    Inst3(kOpOr, DstTemp(r_t4_, 0xF), SrcTemp(r_t5_), SrcTemp(r_t6_));
    Inst3(kOpAnd, DstTemp(r_t5_, 1), SrcTemp1(endian_reg, endian_comp), Imm1(2));
    Inst4(kOpMovC, DstTemp(r_t4_, 0xF), SrcTemp(r_t5_, kSwzXXXX), SrcTemp(r_t4_), SrcTemp(src));

    Inst3(kOpAnd, DstTemp(r_t5_, 0xF), SrcTemp(r_t4_), Imm4(0x00FF00FFu, 0x00FF00FFu, 0x00FF00FFu, 0x00FF00FFu));
    Inst3(kOpIShl, DstTemp(r_t5_, 0xF), SrcTemp(r_t5_), Imm4(8, 8, 8, 8));
    Inst3(kOpUShr, DstTemp(r_t6_, 0xF), SrcTemp(r_t4_), Imm4(8, 8, 8, 8));
    Inst3(kOpAnd, DstTemp(r_t6_, 0xF), SrcTemp(r_t6_), Imm4(0x00FF00FFu, 0x00FF00FFu, 0x00FF00FFu, 0x00FF00FFu));
    Inst3(kOpOr, DstTemp(r_t5_, 0xF), SrcTemp(r_t5_), SrcTemp(r_t6_));
    Inst3(kOpIEq, DstTemp(r_t6_, 1), SrcTemp1(endian_reg, endian_comp), Imm1(1));
    Inst3(kOpIEq, DstTemp(r_t6_, 2), SrcTemp1(endian_reg, endian_comp), Imm1(2));
    Inst3(kOpOr, DstTemp(r_t6_, 1), SrcTemp1(r_t6_, 0), SrcTemp1(r_t6_, 1));
    Inst4(kOpMovC, DstTemp(dst, 0xF), SrcTemp(r_t6_, kSwzXXXX), SrcTemp(r_t5_), SrcTemp(r_t4_));
}

void DxbcEmitter::EmitVertexFetch(uint32_t fetch_idx, uint32_t idx_reg, uint32_t idx_comp, uint32_t out_reg) {
    Inst2(kOpMov, DstTemp(r_a1_, 0xF), SrcCb(3, fetch_idx));
    Inst2(kOpRoundNe, DstTemp(r_t0_, 1), SrcTemp1(idx_reg, idx_comp));
    Inst2(kOpFtoI, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0));
    Inst3(kOpIMax, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), Imm1(0));
    Inst4(kOpIMad, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), SrcTemp1(r_a1_, 1), SrcTemp1(r_a1_, 0));
    Inst3(kOpLdRaw, DstTemp(r_t1_, 0xF), SrcTemp1(r_t0_, 0), SrcRawVertices());
    Inst3(kOpUShr, DstTemp(r_t0_, 2), SrcTemp1(r_a1_, 2), Imm1(8));
    Inst3(kOpAnd, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 1), Imm1(3));
    EmitSwap4(r_a2_, r_t1_, r_t0_, 1);

    Inst3(kOpAnd, DstTemp(r_t0_, 1), SrcTemp1(r_a1_, 2), Imm1(63));
    Inst3(kOpUShr, DstTemp(r_t0_, 2), SrcTemp1(r_a1_, 2), Imm1(6));
    Inst3(kOpAnd, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 1), Imm1(3));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(0));

    Inst2(kOpMov, DstTemp(r_vt_, 0xF), Imm4F(0.0f, 0.0f, 0.0f, 1.0f));
    Inst2(kOpMov, DstTemp(r_t1_, 0xF), Imm4(0, 0, 0, 0));
    Inst2(kOpMov, DstTemp(r_t2_, 0xF), Imm4(0, 0, 0, 0));
    Inst2(kOpMov, DstTemp(r_t3_, 0xF), Imm4F(1.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 0xF), Imm4F(1.0f));

    Inst1(kOpSwitch, SrcTemp1(r_t0_, 0));
    Inst1(kOpCase, Imm1(6));
    Inst3(kOpUShr, DstTemp(r_t1_, 0xF), SrcTemp(r_a2_, kSwzXXXX), Imm4(0, 8, 16, 24));
    Inst3(kOpAnd, DstTemp(r_t1_, 0xF), SrcTemp(r_t1_), Imm4(255, 255, 255, 255));
    Inst2(kOpMov, DstTemp(r_t2_, 0xF), Imm4(24, 24, 24, 24));
    Inst2(kOpMov, DstTemp(r_t3_, 0xF), Imm4F(127.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 0xF), Imm4F(255.0f));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(4));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(7));
    Inst3(kOpUShr, DstTemp(r_t1_, 0xF), SrcTemp(r_a2_, kSwzXXXX), Imm4(0, 10, 20, 30));
    Inst3(kOpAnd, DstTemp(r_t1_, 0xF), SrcTemp(r_t1_), Imm4(1023, 1023, 1023, 3));
    Inst2(kOpMov, DstTemp(r_t2_, 0xF), Imm4(22, 22, 22, 30));
    Inst2(kOpMov, DstTemp(r_t3_, 0xF), Imm4F(511.0f, 511.0f, 511.0f, 1.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 0xF), Imm4F(1023.0f, 1023.0f, 1023.0f, 3.0f));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(4));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(16));
    Inst3(kOpUShr, DstTemp(r_t1_, 0x7), SrcTemp(r_a2_, kSwzXXXX), Imm4(0, 11, 22, 0));
    Inst3(kOpAnd, DstTemp(r_t1_, 0x7), SrcTemp(r_t1_), Imm4(2047, 2047, 1023, 0));
    Inst2(kOpMov, DstTemp(r_t2_, 0x7), Imm4(21, 21, 22, 0));
    Inst2(kOpMov, DstTemp(r_t3_, 0x7), Imm4F(1023.0f, 1023.0f, 511.0f, 1.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 0x7), Imm4F(2047.0f, 2047.0f, 1023.0f, 1.0f));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(3));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(17));
    Inst3(kOpUShr, DstTemp(r_t1_, 0x7), SrcTemp(r_a2_, kSwzXXXX), Imm4(0, 10, 21, 0));
    Inst3(kOpAnd, DstTemp(r_t1_, 0x7), SrcTemp(r_t1_), Imm4(1023, 2047, 2047, 0));
    Inst2(kOpMov, DstTemp(r_t2_, 0x7), Imm4(22, 21, 21, 0));
    Inst2(kOpMov, DstTemp(r_t3_, 0x7), Imm4F(511.0f, 1023.0f, 1023.0f, 1.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 0x7), Imm4F(1023.0f, 2047.0f, 2047.0f, 1.0f));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(3));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(25));
    Inst3(kOpUShr, DstTemp(r_t1_, 0x3), SrcTemp(r_a2_, kSwzXXXX), Imm4(0, 16, 0, 0));
    Inst3(kOpAnd, DstTemp(r_t1_, 0x3), SrcTemp(r_t1_), Imm4(65535, 65535, 0, 0));
    Inst2(kOpMov, DstTemp(r_t2_, 0x3), Imm4(16, 16, 0, 0));
    Inst2(kOpMov, DstTemp(r_t3_, 0x3), Imm4F(32767.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 0x3), Imm4F(65535.0f));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(2));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(26));
    Inst3(kOpUShr, DstTemp(r_t1_, 0xF), SrcTemp(r_a2_, Swz(0, 0, 1, 1)), Imm4(0, 16, 0, 16));
    Inst3(kOpAnd, DstTemp(r_t1_, 0xF), SrcTemp(r_t1_), Imm4(65535, 65535, 65535, 65535));
    Inst2(kOpMov, DstTemp(r_t2_, 0xF), Imm4(16, 16, 16, 16));
    Inst2(kOpMov, DstTemp(r_t3_, 0xF), Imm4F(32767.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 0xF), Imm4F(65535.0f));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(4));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(31));
    Inst3(kOpUShr, DstTemp(r_t5_, 0x3), SrcTemp(r_a2_, kSwzXXXX), Imm4(0, 16, 0, 0));
    Inst3(kOpAnd, DstTemp(r_t5_, 0x3), SrcTemp(r_t5_), Imm4(65535, 65535, 0, 0));
    Inst2(kOpF16ToF32, DstTemp(r_vt_, 0x3), SrcTemp(r_t5_));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(32));
    Inst3(kOpUShr, DstTemp(r_t5_, 0xF), SrcTemp(r_a2_, Swz(0, 0, 1, 1)), Imm4(0, 16, 0, 16));
    Inst3(kOpAnd, DstTemp(r_t5_, 0xF), SrcTemp(r_t5_), Imm4(65535, 65535, 65535, 65535));
    Inst2(kOpF16ToF32, DstTemp(r_vt_, 0xF), SrcTemp(r_t5_));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(33));
    Inst2(kOpMov, DstTemp(r_t1_, 1), SrcTemp1(r_a2_, 0));
    Inst2(kOpMov, DstTemp(r_t3_, 1), Imm1F(2147483647.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 1), Imm1F(4294967295.0f));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(1));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(34));
    Inst2(kOpMov, DstTemp(r_t1_, 0x3), SrcTemp(r_a2_));
    Inst2(kOpMov, DstTemp(r_t3_, 0x3), Imm4F(2147483647.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 0x3), Imm4F(4294967295.0f));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(2));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(35));
    Inst2(kOpMov, DstTemp(r_t1_, 0xF), SrcTemp(r_a2_));
    Inst2(kOpMov, DstTemp(r_t3_, 0xF), Imm4F(2147483647.0f));
    Inst2(kOpMov, DstTemp(r_t4_, 0xF), Imm4F(4294967295.0f));
    Inst2(kOpMov, DstTemp(r_t0_, 4), Imm1(4));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(36));
    Inst2(kOpMov, DstTemp(r_vt_, 1), SrcTemp1(r_a2_, 0));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(37));
    Inst2(kOpMov, DstTemp(r_vt_, 0x3), SrcTemp(r_a2_));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(38));
    Inst2(kOpMov, DstTemp(r_vt_, 0xF), SrcTemp(r_a2_));
    Inst(kOpBreak);
    Inst1(kOpCase, Imm1(57));
    Inst2(kOpMov, DstTemp(r_vt_, 0x7), SrcTemp(r_a2_));
    Inst(kOpBreak);
    Inst(kOpEndSwitch);

    Inst1(kOpIf, SrcTemp1(r_t0_, 2), kTestNz);
    {
        Inst3(kOpIShl, DstTemp(r_t5_, 0xF), SrcTemp(r_t1_), SrcTemp(r_t2_));
        Inst3(kOpIShr, DstTemp(r_t5_, 0xF), SrcTemp(r_t5_), SrcTemp(r_t2_));
        Inst2(kOpItoF, DstTemp(r_t5_, 0xF), SrcTemp(r_t5_));
        Inst3(kOpAnd, DstTemp(r_t0_, 8), SrcTemp1(r_t0_, 1), Imm1(2));
        Inst3(kOpDiv, DstTemp(r_t6_, 0xF), SrcTemp(r_t5_), SrcTemp(r_t3_));
        Inst3(kOpMax, DstTemp(r_t6_, 0xF), SrcTemp(r_t6_), Imm4F(-1.0f));
        Inst4(kOpMovC, DstTemp(r_t5_, 0xF), SrcTemp(r_t0_, kSwzWWWW), SrcTemp(r_t5_), SrcTemp(r_t6_));
        Inst2(kOpUtoF, DstTemp(r_t1_, 0xF), SrcTemp(r_t1_));
        Inst3(kOpDiv, DstTemp(r_t6_, 0xF), SrcTemp(r_t1_), SrcTemp(r_t4_));
        Inst4(kOpMovC, DstTemp(r_t6_, 0xF), SrcTemp(r_t0_, kSwzWWWW), SrcTemp(r_t1_), SrcTemp(r_t6_));
        Inst3(kOpAnd, DstTemp(r_t0_, 8), SrcTemp1(r_t0_, 1), Imm1(1));
        Inst4(kOpMovC, DstTemp(r_t5_, 0xF), SrcTemp(r_t0_, kSwzWWWW), SrcTemp(r_t5_), SrcTemp(r_t6_));
        Inst1(kOpSwitch, SrcTemp1(r_t0_, 2));
        Inst1(kOpCase, Imm1(1));
        Inst2(kOpMov, DstTemp(r_vt_, 1), SrcTemp1(r_t5_, 0));
        Inst(kOpBreak);
        Inst1(kOpCase, Imm1(2));
        Inst2(kOpMov, DstTemp(r_vt_, 3), SrcTemp(r_t5_));
        Inst(kOpBreak);
        Inst1(kOpCase, Imm1(3));
        Inst2(kOpMov, DstTemp(r_vt_, 7), SrcTemp(r_t5_));
        Inst(kOpBreak);
        Inst(kOpDefault);
        Inst2(kOpMov, DstTemp(r_vt_, 0xF), SrcTemp(r_t5_));
        Inst(kOpBreak);
        Inst(kOpEndSwitch);
        Inst3(kOpIShl, DstTemp(r_t0_, 8), SrcTemp1(r_a1_, 2), Imm1(16));
        Inst3(kOpIShr, DstTemp(r_t0_, 8), SrcTemp1(r_t0_, 3), Imm1(26));
        Inst1(kOpIf, SrcTemp1(r_t0_, 3), kTestNz);
        Inst2(kOpItoF, DstTemp(r_t0_, 8), SrcTemp1(r_t0_, 3));
        Inst2(kOpExp, DstTemp(r_t0_, 8), SrcTemp1(r_t0_, 3));
        Inst3(kOpMul, DstTemp(r_vt_, 0xF), SrcTemp(r_vt_), SrcTemp(r_t0_, kSwzWWWW));
        Inst(kOpEndIf);
    }
    Inst(kOpEndIf);

    for (uint32_t c = 0; c < 4; c++) {
        uint32_t cmask = 1u << c;
        if (c == 0) {
            Inst3(kOpAnd, DstTemp(r_t0_, 1), SrcTemp1(r_a1_, 3), Imm1(7));
        } else {
            Inst3(kOpUShr, DstTemp(r_t0_, 1), SrcTemp1(r_a1_, 3), Imm1(3 * c));
            Inst3(kOpAnd, DstTemp(r_t0_, 1), SrcTemp1(r_t0_, 0), Imm1(7));
        }
        Inst2(kOpMov, DstTemp(out_reg, cmask), Imm1F(0.0f));
        auto pick = [&](uint32_t s, const Opnd& val) {
            Inst3(kOpIEq, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 0), Imm1(s));
            Inst4(kOpMovC, DstTemp(out_reg, cmask), SrcTemp1(r_t0_, 1), val, SrcTemp1(out_reg, c));
        };
        pick(5, Imm1F(1.0f));
        pick(3, SrcTemp1(r_vt_, 3));
        pick(2, SrcTemp1(r_vt_, 2));
        pick(1, SrcTemp1(r_vt_, 1));
        pick(0, SrcTemp1(r_vt_, 0));
    }
}

void DxbcEmitter::EmitFetch(const Fetch& f, uint32_t address) {
    uint32_t op = f.Op();
    bool pred = f.Predicated();
    if (pred) Inst1(kOpIf, SrcTemp1(r_ps_, 1), f.PredCondition() ? kTestNz : kTestZ);

    if (op == kVertexFetch) {
        uint32_t slot = VertexSlot(f, address);
        EmitVertexFetch(slot, GprTemp(f.Src()), f.IndexComponent(), r_a3_);
        uint32_t dst = GprTemp(f.Dst());
        uint32_t swz = f.DstSwizzle();
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t s = Bits(swz, 3 * i, 3);
            uint32_t cmask = 1u << i;
            if (s < 4) Inst2(kOpMov, DstTemp(dst, cmask), SrcTemp1(r_a3_, s));
            else if (s == 4 || s == 6) Inst2(kOpMov, DstTemp(dst, cmask), Imm1F(0.0f));
            else if (s == 5) Inst2(kOpMov, DstTemp(dst, cmask), Imm1F(1.0f));
        }
    } else if (op == kTextureFetch) {
        uint32_t slot = TextureSlot(f);
        uint32_t dim = f.Dimension() & 3;
        if (dim == kDim3D && opt_.flat[slot & 31]) dim = kDim2D;
        uint32_t c0 = f.CoordComponent(0);
        uint32_t c1 = f.CoordComponent(1);
        uint32_t c2 = f.CoordComponent(2);
        uint32_t src_r = GprTemp(f.Src());
        if (dim == kDimCube) {
            Inst2(kOpMov, DstTemp(r_t0_, 0x7), SrcTemp(src_r, Swz(c0, c1, c2, 0)));
            EmitCubeDir(r_a3_, r_t0_);
        } else if (dim == kDim3D) {
            Inst2(kOpMov, DstTemp(r_a3_, 0x7), SrcTemp(src_r, Swz(c0, c1, c2, 0)));
        } else {
            Inst2(kOpMov, DstTemp(r_a3_, 0x3), SrcTemp(src_r, Swz(c0, c1, 0, 0)));
            if (dim == kDim1D) Inst2(kOpMov, DstTemp(r_a3_, 2), Imm1F(0.5f));
        }
        Opnd samp;
        if (Sm51() && opt_.sampler_heap) {
            uint32_t cb_vec = (Pixel() ? 19u : 11u) + (slot >> 2);
            Inst2(kOpMov, DstTemp(r_t0_, 1), SrcCb1(2, cb_vec, slot & 3));
            samp = SrcSamplerHeap(r_t0_, 0);
        } else {
            uint32_t sslot = Sm51() ? slot : info_.sampler_slots[slot];
            samp = SrcSamplerFixed(sslot);
        }
        Opnd coord = (dim == kDim3D || dim == kDimCube) ? SrcTemp(r_a3_, Swz(0, 1, 2, 0)) : SrcTemp(r_a3_, Swz(0, 1, 0, 0));
        if (!Pixel()) {
            Inst5(kOpSampleL, DstTemp(r_vt_, 0xF), coord, SrcResource(slot), samp, Imm1F(0.0f));
        } else {
            Inst4(kOpSample, DstTemp(r_vt_, 0xF), coord, SrcResource(slot), samp);
        }
        if (!Sm51()) EmitSwizzled(r_vt_, slot);

        uint32_t dst = GprTemp(f.Dst());
        uint32_t swz = f.DstSwizzle();
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t s = Bits(swz, 3 * i, 3);
            uint32_t cmask = 1u << i;
            if (s < 4) Inst2(kOpMov, DstTemp(dst, cmask), SrcTemp1(r_vt_, s));
            else if (s == 4 || s == 6) Inst2(kOpMov, DstTemp(dst, cmask), Imm1F(0.0f));
            else if (s == 5) Inst2(kOpMov, DstTemp(dst, cmask), Imm1F(1.0f));
        }
    }

    if (pred) Inst(kOpEndIf);
}

void DxbcEmitter::EmitExec(const Cf& cf) {
    uint32_t op = cf.Op();
    bool cond_bool =
        op == kCfCondExec || op == kCfCondExecEnd || op == kCfCondExecPredClean || op == kCfCondExecPredCleanEnd;
    bool cond_pred = op == kCfCondPredExec || op == kCfCondPredExecEnd;
    if (cond_bool) {
        EmitBoolConstTest(cf.BoolIndex(), cf.Condition(), r_t0_);
        Inst1(kOpIf, SrcTemp1(r_t0_, 0), kTestNz);
    } else if (cond_pred) {
        Inst1(kOpIf, SrcTemp1(r_ps_, 1), cf.Condition() ? kTestNz : kTestZ);
    }
    for (uint32_t i = 0; i < cf.Count(); i++) {
        uint32_t at = (cf.Address() + i) * 3;
        if (at + 2 >= dwords_) break;
        if (cf.Serialize() >> (2 * i) & 1) {
            EmitFetch({code_[at], code_[at + 1], code_[at + 2]}, cf.Address() + i);
        } else {
            EmitAlu({code_[at], code_[at + 1], code_[at + 2]});
        }
    }
    if (cond_bool || cond_pred) Inst(kOpEndIf);
}

void DxbcEmitter::EmitStraight(const std::vector<Cf>& cfs) {
    for (const Cf& cf : cfs) {
        if (cf.IsExec()) EmitExec(cf);
        if (cf.EndsShader()) break;
    }
}

void DxbcEmitter::EmitDispatch(const std::vector<Cf>& cfs) {
    Inst2(kOpMov, DstTemp(r_aux_, 4), Imm1(0));
    Inst(kOpLoop);
    Inst1(kOpSwitch, SrcTemp1(r_aux_, 2));
    uint32_t count = uint32_t(cfs.size());
    for (uint32_t i = 0; i < count; i++) {
        const Cf& cf = cfs[i];
        uint32_t op = cf.Op();
        uint32_t next_pc = (i + 1 < count) ? (i + 1) : 0xFFFFFFFFu;
        Inst1(kOpCase, Imm1(i));
        if (cf.IsExec()) {
            EmitExec(cf);
            Inst2(kOpMov, DstTemp(r_aux_, 4), Imm1(cf.EndsShader() ? 0xFFFFFFFFu : next_pc));
        } else if (op == kCfLoopStart) {
            uint32_t lid = cf.LoopId();
            Inst2(kOpMov, DstTemp(r_t0_, 1), SrcCb1(1, 2 + (lid >> 2), lid & 3));
            Inst3(kOpAnd, DstTemp(r_aux_, 8), SrcTemp1(r_t0_, 0), Imm1(255));
            Inst3(kOpUShr, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 0), Imm1(8));
            Inst3(kOpAnd, DstTemp(r_aux_, 2), SrcTemp1(r_t0_, 1), Imm1(255));
            Inst3(kOpIEq, DstTemp(r_t0_, 4), SrcTemp1(r_aux_, 3), Imm1(0));
            Inst4(kOpMovC, DstTemp(r_aux_, 4), SrcTemp1(r_t0_, 2), Imm1(cf.Target()), Imm1(next_pc));
        } else if (op == kCfLoopEnd) {
            uint32_t lid = cf.LoopId();
            Inst2(kOpMov, DstTemp(r_t0_, 1), SrcCb1(1, 2 + (lid >> 2), lid & 3));
            Inst3(kOpIShl, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 0), Imm1(8));
            Inst3(kOpIShr, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 1), Imm1(24));
            Inst3(kOpIAdd, DstTemp(r_aux_, 2), SrcTemp1(r_aux_, 1), SrcTemp1(r_t0_, 1));
            Inst3(kOpIAdd, DstTemp(r_aux_, 8), SrcTemp1(r_aux_, 3), Imm1(0xFFFFFFFFu));
            Inst3(kOpULt, DstTemp(r_t0_, 4), Imm1(0), SrcTemp1(r_aux_, 3));
            Inst4(kOpMovC, DstTemp(r_aux_, 4), SrcTemp1(r_t0_, 2), Imm1(cf.Target()), Imm1(next_pc));
        } else if (op == kCfCondJmp) {
            if (cf.Unconditional()) {
                Inst2(kOpMov, DstTemp(r_aux_, 4), Imm1(cf.Target()));
            } else {
                if (cf.OnPredicate()) {
                    Inst3(cf.Condition() ? kOpINe : kOpIEq, DstTemp(r_t0_, 1), SrcTemp1(r_ps_, 1), Imm1(0));
                } else {
                    EmitBoolConstTest(cf.BoolIndex(), cf.Condition(), r_t0_);
                }
                Inst4(kOpMovC, DstTemp(r_aux_, 4), SrcTemp1(r_t0_, 0), Imm1(cf.Target()), Imm1(next_pc));
            }
        } else {
            Inst2(kOpMov, DstTemp(r_aux_, 4), Imm1(next_pc));
        }
        Inst(kOpBreak);
    }
    Inst(kOpDefault);
    Inst2(kOpMov, DstTemp(r_aux_, 4), Imm1(0xFFFFFFFFu));
    Inst(kOpBreak);
    Inst(kOpEndSwitch);
    Inst3(kOpIEq, DstTemp(r_t0_, 1), SrcTemp1(r_aux_, 2), Imm1(0xFFFFFFFFu));
    Inst1(kOpBreakC, SrcTemp1(r_t0_, 0), kTestNz);
    Inst(kOpEndLoop);
}

void DxbcEmitter::EmitPrologue() {
    for (uint32_t i = 0; i < 64; i++) {
        if (reg_used_ >> i & 1) Inst2(kOpMov, DstTemp(gpr_map_[i], 0xF), Imm4F(0.0f));
    }
    if (!Pixel()) {
        Inst2(kOpMov, DstTemp(r_o_pos_, 0xF), Imm4F(0.0f));
        for (uint32_t i = 0; i < kInterpolators; i++) {
            if (exported_mask_ >> i & 1) Inst2(kOpMov, DstTemp(r_o_[i], 0xF), Imm4F(0.0f));
        }
        Inst3(kOpIAdd, DstTemp(r_t0_, 1), SrcIn1(0, 0), SrcCb1(2, 10, 0));
        Inst2(kOpItoF, DstTemp(GprTemp(0), 1), SrcTemp1(r_t0_, 0));
    } else {
        for (uint32_t i = 0; i < kColorTargets; i++) {
            if (exported_mask_ >> i & 1) Inst2(kOpMov, DstTemp(r_oC_[i], 0xF), Imm4F(0.0f));
        }
        if (info_.writes_depth) Inst2(kOpMov, DstTemp(r_oDepth_, 1), Imm1F(0.0f));
        uint32_t interp_mask = uint32_t(reg_used_ & 0xFFFFu);
        if (opt_.vpos_reg >= 0 && opt_.vpos_reg < 16) interp_mask &= ~(1u << opt_.vpos_reg);
        for (uint32_t k = 0; k < 16; k++) {
            if (interp_mask >> k & 1) Inst2(kOpMov, DstTemp(GprTemp(k), 0xF), SrcIn(1 + k));
        }
        if (interp_mask) {
            Inst3(kOpNe, DstTemp(r_t0_, 1), SrcCb1(2, 10, 1), Imm1F(0.0f));
            Inst1(kOpIf, SrcTemp1(r_t0_, 0), kTestNz);
            for (uint32_t k = 0; k < 16; k++) {
                if (!(interp_mask >> k & 1)) continue;
                Inst2(kOpDerivRtxFine, DstTemp(r_t1_, 0xF), SrcIn(1 + k));
                Inst2(kOpDerivRtyFine, DstTemp(r_t2_, 0xF), SrcIn(1 + k));
                Inst3(kOpAdd, DstTemp(r_t1_, 0xF), SrcTemp(r_t1_), SrcTemp(r_t2_));
                Inst4(kOpMad, DstTemp(GprTemp(k), 0xF), SrcTemp(r_t1_, kSwzXYZW, true), SrcCb(2, 10, kSwzYYYY),
                      SrcTemp(GprTemp(k)));
            }
            Inst(kOpEndIf);
        }
        if (opt_.vpos_reg >= 0) {
            Inst3(kOpMul, DstTemp(r_t0_, 0x3), SrcIn(0), SrcCb(2, 2, kSwzZZZZ));
            Inst2(kOpRoundNi, DstTemp(r_t0_, 0x3), SrcTemp(r_t0_));
            uint32_t vr = GprTemp(uint32_t(opt_.vpos_reg & 63));
            Inst4(kOpMovC, DstTemp(vr, 1), SrcIn1(17, 0), SrcTemp1(r_t0_, 0), SrcTemp1(r_t0_, 0, true));
            Inst2(kOpMov, DstTemp(vr, 2), SrcTemp1(r_t0_, 1));
            Inst2(kOpMov, DstTemp(vr, 0xC), Imm4F(0.0f));
        }
    }
    if (uses_ps_ || uses_p_ || uses_pn_ || uses_a0_) Inst2(kOpMov, DstTemp(r_ps_, 0xF), Imm4(0, 0, 0, 0));
    if (uses_a0_ || uses_aL_ || branches_) Inst2(kOpMov, DstTemp(r_aux_, 0xF), Imm4(0, 0, 0, 0));
}

void DxbcEmitter::EmitEpilogue() {
    if (!Pixel()) {
        Inst2(kOpMov, DstTemp(r_t0_, 0xF), SrcTemp(r_o_pos_));
        Inst3(kOpAnd, DstTemp(r_t1_, 1), SrcCb1(2, 2, 3), Imm1(4));
        Inst1(kOpIf, SrcTemp1(r_t1_, 0), kTestZ);
        Inst2(kOpRcp, DstTemp(r_t0_, 8), SrcTemp1(r_t0_, 3));
        Inst(kOpEndIf);
        Inst3(kOpAnd, DstTemp(r_t1_, 1), SrcCb1(2, 2, 3), Imm1(1));
        Inst1(kOpIf, SrcTemp1(r_t1_, 0), kTestNz);
        Inst3(kOpEq, DstTemp(r_t1_, 2), SrcTemp1(r_t0_, 3), Imm1F(0.0f));
        Inst3(kOpGe, DstTemp(r_t1_, 4), Imm1(0x7F7FFFFFu), SrcTemp1(r_t0_, 3, false, true));
        Inst3(kOpIEq, DstTemp(r_t1_, 4), SrcTemp1(r_t1_, 2), Imm1(0));
        Inst3(kOpOr, DstTemp(r_t1_, 2), SrcTemp1(r_t1_, 1), SrcTemp1(r_t1_, 2));
        Inst4(kOpMovC, DstTemp(r_t0_, 8), SrcTemp1(r_t1_, 1), Imm1F(1.0f), SrcTemp1(r_t0_, 3));
        Inst3(kOpMul, DstTemp(r_t0_, 3), SrcTemp(r_t0_), SrcTemp(r_t0_, kSwzWWWW));
        Inst(kOpEndIf);
        Inst3(kOpAnd, DstTemp(r_t1_, 1), SrcCb1(2, 2, 3), Imm1(2));
        Inst1(kOpIf, SrcTemp1(r_t1_, 0), kTestNz);
        Inst3(kOpMul, DstTemp(r_t0_, 4), SrcTemp1(r_t0_, 2), SrcTemp1(r_t0_, 3));
        Inst(kOpEndIf);
        for (uint32_t i = 0; i < 4; i++) {
            Inst3(kOpDp4, DstOut(17, 1u << i), SrcTemp(r_t0_), SrcCb(2, 4 + i));
        }
        Inst3(kOpDp4, DstOut(18, 1), SrcTemp(r_t0_), SrcCb(2, 8));
        Inst3(kOpDp4, DstOut(18, 2), SrcTemp(r_t0_), SrcCb(2, 9));
        Inst3(kOpMul, DstTemp(r_t1_, 7), SrcCb(2, 1), SrcTemp(r_t0_, kSwzWWWW));
        Inst4(kOpMad, DstTemp(r_t0_, 7), SrcTemp(r_t0_), SrcCb(2, 0), SrcTemp(r_t1_));
        Inst3(kOpAdd, DstTemp(r_t0_, 4), SrcTemp1(r_t0_, 3), SrcTemp1(r_t0_, 2, true));
        Inst2(kOpMov, DstOut(0, 0xF), SrcTemp(r_t0_));
        for (uint32_t i = 0; i < kInterpolators; i++) {
            if (exported_mask_ >> i & 1) Inst2(kOpMov, DstOut(1 + i, 0xF), SrcTemp(r_o_[i]));
            else Inst2(kOpMov, DstOut(1 + i, 0xF), Imm4F(0.0f));
        }
    } else {
        if (opt_.alpha_test) {
            if (exported_mask_ & 1) Inst2(kOpMov, DstTemp(r_t0_, 1), SrcTemp1(r_oC_[0], 3));
            else Inst2(kOpMov, DstTemp(r_t0_, 1), Imm1F(0.0f));
            Inst2(kOpMov, DstTemp(r_t0_, 2), Imm1(0xFFFFFFFFu));
            Inst1(kOpSwitch, SrcCb1(2, 2, 0));
            Inst1(kOpCase, Imm1(0));
            Inst2(kOpMov, DstTemp(r_t0_, 2), Imm1(0));
            Inst(kOpBreak);
            Inst1(kOpCase, Imm1(1));
            Inst3(kOpLt, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 0), SrcCb1(2, 2, 1));
            Inst(kOpBreak);
            Inst1(kOpCase, Imm1(2));
            Inst3(kOpEq, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 0), SrcCb1(2, 2, 1));
            Inst(kOpBreak);
            Inst1(kOpCase, Imm1(3));
            Inst3(kOpGe, DstTemp(r_t0_, 2), SrcCb1(2, 2, 1), SrcTemp1(r_t0_, 0));
            Inst(kOpBreak);
            Inst1(kOpCase, Imm1(4));
            Inst3(kOpLt, DstTemp(r_t0_, 2), SrcCb1(2, 2, 1), SrcTemp1(r_t0_, 0));
            Inst(kOpBreak);
            Inst1(kOpCase, Imm1(5));
            Inst3(kOpNe, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 0), SrcCb1(2, 2, 1));
            Inst(kOpBreak);
            Inst1(kOpCase, Imm1(6));
            Inst3(kOpGe, DstTemp(r_t0_, 2), SrcTemp1(r_t0_, 0), SrcCb1(2, 2, 1));
            Inst(kOpBreak);
            Inst(kOpEndSwitch);
            Inst1(kOpDiscard, SrcTemp1(r_t0_, 1), kTestZ);
        }
        for (uint32_t i = 0; i < kColorTargets; i++) {
            if (exported_mask_ >> i & 1) Inst2(kOpMov, DstOut(i, 0xF), SrcTemp(r_oC_[i]));
        }
        if (info_.writes_depth) {
            Inst3(kOpAdd, DstDepth(), SrcTemp1(r_oDepth_, 0, true), Imm1F(1.0f));
        }
        if (!exported_mask_ && !info_.writes_depth) {
            Inst2(kOpMov, DstOut(0, 0xF), Imm4F(0.0f));
        }
    }
    Inst(kOpRet);
}

void DxbcEmitter::EmitDecls(std::vector<uint32_t>& d) {
    auto push = [&](std::initializer_list<uint32_t> ws) { d.insert(d.end(), ws.begin(), ws.end()); };
    push({kOpDclGlobalFlags | (1u << 11) | (1u << 24)});

    auto dcl_cb = [&](uint32_t slot, uint32_t vecs) {
        if (Sm51()) {
            push({kOpDclCb | (7u << 24), 2u | (1u << 2) | (kSwzXYZW << 4) | (kTyCb << 12) | (3u << 20), cb_id_[slot],
                  slot, slot, vecs, 0});
        } else {
            push({kOpDclCb | (4u << 24), 2u | (1u << 2) | (kSwzXYZW << 4) | (kTyCb << 12) | (2u << 20), slot, vecs});
        }
    };
    if (uses_consts_) dcl_cb(0, std::max(max_const_used_, 1u));
    if (uses_bools_ || uses_loops_) dcl_cb(1, 10);
    dcl_cb(2, 27);
    if (!Pixel() && uses_vfetch_) dcl_cb(3, 32);
    if (!Sm51() && uses_swizzles_) dcl_cb(4, 8);

    if (!info_.textures.empty()) {
        if (Sm51() && opt_.sampler_heap) {
            push({kOpDclSampler | (6u << 24), 2u | (1u << 2) | (kSwzXYZW << 4) | (kTySampler << 12) | (3u << 20), 0, 0,
                  kSamplerHeapSlots - 1, 1});
        } else {
            for (uint32_t i = 0; i < info_.textures.size(); i++) {
                if (!Sm51() && info_.sampler_slots[i] != i) continue;
                if (Sm51()) {
                    push({kOpDclSampler | (6u << 24),
                          2u | (1u << 2) | (kSwzXYZW << 4) | (kTySampler << 12) | (3u << 20), samp_id_[i], i, i, 0});
                } else {
                    push({kOpDclSampler | (3u << 24), (kTySampler << 12) | (1u << 20), i});
                }
            }
        }
    }

    if (!Pixel() && uses_vfetch_) {
        if (Sm51()) {
            push({kOpDclResourceRaw | (6u << 24), 2u | (1u << 2) | (kSwzXYZW << 4) | (kTyResource << 12) | (3u << 20),
                  vbuf_id_, 0, 0, 1});
        } else {
            push({kOpDclResourceRaw | (3u << 24), (kTyResource << 12) | (1u << 20), kDxbcVertexSlot});
        }
    }

    for (uint32_t i = 0; i < info_.textures.size(); i++) {
        uint32_t dim = info_.textures[i].dimension & 3;
        if (dim == kDim3D && opt_.flat[i & 31]) dim = kDim2D;
        uint32_t rdim = (dim == kDim3D) ? 5u : ((dim == kDimCube) ? 6u : 3u);
        if (Sm51()) {
            push({kOpDclResource | (rdim << 11) | (7u << 24),
                  2u | (1u << 2) | (kSwzXYZW << 4) | (kTyResource << 12) | (3u << 20), tex_id_[i], i, i, 0x5555u, 0});
        } else {
            push({kOpDclResource | (rdim << 11) | (4u << 24), (kTyResource << 12) | (1u << 20), i, 0x5555u});
        }
    }

    if (!Pixel()) {
        push({kOpDclInputSgv | (4u << 24), 2u | (1u << 4) | (kTyInput << 12) | (1u << 20), 0, 6});
        push({kOpDclOutputSiv | (4u << 24), 2u | (0xFu << 4) | (kTyOutput << 12) | (1u << 20), 0, 1});
        for (uint32_t i = 0; i < kInterpolators; i++) {
            push({kOpDclOutput | (3u << 24), 2u | (0xFu << 4) | (kTyOutput << 12) | (1u << 20), 1 + i});
        }
        push({kOpDclOutputSiv | (4u << 24), 2u | (0xFu << 4) | (kTyOutput << 12) | (1u << 20), 17, 2});
        push({kOpDclOutputSiv | (4u << 24), 2u | (0x3u << 4) | (kTyOutput << 12) | (1u << 20), 18, 2});
    } else {
        if (opt_.vpos_reg >= 0) {
            push({kOpDclInputPsSiv | (4u << 11) | (4u << 24), 2u | (0x3u << 4) | (kTyInput << 12) | (1u << 20), 0, 1});
        }
        uint32_t interp_mask = uint32_t(reg_used_ & 0xFFFFu);
        if (opt_.vpos_reg >= 0 && opt_.vpos_reg < 16) interp_mask &= ~(1u << opt_.vpos_reg);
        for (uint32_t k = 0; k < 16; k++) {
            if (interp_mask >> k & 1) {
                push({kOpDclInputPs | (2u << 11) | (3u << 24), 2u | (0xFu << 4) | (kTyInput << 12) | (1u << 20), 1 + k});
            }
        }
        if (opt_.vpos_reg >= 0) {
            push({kOpDclInputPsSgv | (1u << 11) | (4u << 24), 2u | (1u << 4) | (kTyInput << 12) | (1u << 20), 17, 9});
        }
        for (uint32_t i = 0; i < kColorTargets; i++) {
            if (exported_mask_ >> i & 1) {
                push({kOpDclOutput | (3u << 24), 2u | (0xFu << 4) | (kTyOutput << 12) | (1u << 20), i});
            }
        }
        if (info_.writes_depth) {
            push({kOpDclOutput | (2u << 24), 1u | (kTyOutputDepth << 12)});
        }
        if (!exported_mask_ && !info_.writes_depth) {
            push({kOpDclOutput | (3u << 24), 2u | (0xFu << 4) | (kTyOutput << 12) | (1u << 20), 0});
        }
    }

    push({kOpDclTemps | (2u << 24), total_temps_});
}

bool DxbcEmitter::Emit(std::vector<uint8_t>& out) {
    info_ = {};
    std::vector<Cf> cfs = ParseControlFlow(code_, dwords_);
    if (!PreScan(cfs)) return false;

    uint32_t next_cb = 0;
    if (uses_consts_) cb_id_[0] = next_cb++;
    if (uses_bools_ || uses_loops_) cb_id_[1] = next_cb++;
    cb_id_[2] = next_cb++;
    if (!Pixel() && uses_vfetch_) cb_id_[3] = next_cb++;
    if (!Sm51() && uses_swizzles_) cb_id_[4] = next_cb++;

    uint32_t next_tex = 0;
    if (!Pixel() && uses_vfetch_) vbuf_id_ = next_tex++;
    for (uint32_t i = 0; i < info_.textures.size(); i++) tex_id_[i] = next_tex++;
    for (uint32_t i = 0; i < info_.textures.size(); i++) samp_id_[i] = i;

    uint32_t nr = 0;
    for (uint32_t i = 0; i < 64; i++) {
        if (reg_used_ >> i & 1) gpr_map_[i] = nr++;
    }
    if (!Pixel()) {
        r_o_pos_ = nr++;
        for (uint32_t i = 0; i < kInterpolators; i++) {
            if (exported_mask_ >> i & 1) r_o_[i] = nr++;
        }
    } else {
        for (uint32_t i = 0; i < kColorTargets; i++) {
            if (exported_mask_ >> i & 1) r_oC_[i] = nr++;
        }
        if (info_.writes_depth) r_oDepth_ = nr++;
    }
    if (uses_ps_ || uses_p_ || uses_pn_ || uses_a0_) r_ps_ = nr++;
    if (uses_a0_ || uses_aL_ || branches_) r_aux_ = nr++;
    r_a1_ = nr++;
    r_a2_ = nr++;
    r_a3_ = nr++;
    r_vt_ = nr++;
    r_sa_ = nr++;
    r_t0_ = nr++;
    r_t1_ = nr++;
    r_t2_ = nr++;
    r_t3_ = nr++;
    r_t4_ = nr++;
    r_t5_ = nr++;
    r_t6_ = nr++;
    total_temps_ = nr;

    cur_.reserve(2048);
    EmitPrologue();
    if (branches_) EmitDispatch(cfs);
    else EmitStraight(cfs);
    EmitEpilogue();
    if (!supported_) return false;

    std::vector<uint32_t> shex;
    uint32_t ver = (Pixel() ? 0x00000000u : 0x00010000u) | (Sm51() ? 0x51u : 0x50u);
    shex.push_back(ver);
    shex.push_back(0);
    EmitDecls(shex);
    shex.insert(shex.end(), cur_.begin(), cur_.end());
    shex[1] = uint32_t(shex.size());

    std::vector<SigEntry> isgn_e, osgn_e;
    if (!Pixel()) {
        isgn_e.push_back({"SV_VertexID", 0, 6, 1, 0, 0x1, 0x1});
        osgn_e.push_back({"SV_Position", 0, 1, 3, 0, 0xF, 0x0});
        for (uint32_t i = 0; i < kInterpolators; i++) {
            osgn_e.push_back({"TEXCOORD", i, 0, 3, 1 + i, 0xF, 0x0});
        }
        osgn_e.push_back({"SV_ClipDistance", 0, 2, 3, 17, 0xF, 0x0});
        osgn_e.push_back({"SV_ClipDistance", 1, 2, 3, 18, 0x3, 0xC});
    } else {
        uint32_t interp_mask = uint32_t(reg_used_ & 0xFFFFu);
        if (opt_.vpos_reg >= 0 && opt_.vpos_reg < 16) interp_mask &= ~(1u << opt_.vpos_reg);
        isgn_e.push_back({"SV_Position", 0, 1, 3, 0, 0xF, opt_.vpos_reg >= 0 ? uint8_t(0x3) : uint8_t(0x0)});
        for (uint32_t i = 0; i < kInterpolators; i++) {
            isgn_e.push_back({"TEXCOORD", i, 0, 3, 1 + i, 0xF, (interp_mask >> i & 1) ? uint8_t(0xF) : uint8_t(0x0)});
        }
        isgn_e.push_back({"SV_IsFrontFace", 0, 9, 1, 17, 0x1, opt_.vpos_reg >= 0 ? uint8_t(0x1) : uint8_t(0x0)});

        for (uint32_t i = 0; i < kColorTargets; i++) {
            if (exported_mask_ >> i & 1) osgn_e.push_back({"SV_Target", i, 0, 3, i, 0xF, 0x0});
        }
        if (info_.writes_depth) osgn_e.push_back({"SV_Depth", 0, 0, 3, 0xFFFFFFFFu, 0x1, 0xE});
        if (!exported_mask_ && !info_.writes_depth) osgn_e.push_back({"SV_Target", 0, 0, 3, 0, 0xF, 0x0});
    }
    std::vector<uint8_t> isgn = BuildSigChunk(isgn_e);
    std::vector<uint8_t> osgn = BuildSigChunk(osgn_e);
    uint32_t shex_bytes = uint32_t(shex.size() * 4);

    uint32_t off_isgn = 32 + 12;
    uint32_t off_osgn = off_isgn + 8 + uint32_t(isgn.size());
    uint32_t off_shex = off_osgn + 8 + uint32_t(osgn.size());
    uint32_t total_size = off_shex + 8 + shex_bytes;

    out.resize(total_size);
    uint8_t* p = out.data();
    auto w32 = [&](uint32_t at, uint32_t v) { std::memcpy(p + at, &v, 4); };
    std::memcpy(p, "DXBC", 4);
    std::memset(p + 4, 0, 16);
    w32(20, 1);
    w32(24, total_size);
    w32(28, 3);
    w32(32, off_isgn);
    w32(36, off_osgn);
    w32(40, off_shex);

    std::memcpy(p + off_isgn, "ISGN", 4);
    w32(off_isgn + 4, uint32_t(isgn.size()));
    std::memcpy(p + off_isgn + 8, isgn.data(), isgn.size());

    std::memcpy(p + off_osgn, "OSGN", 4);
    w32(off_osgn + 4, uint32_t(osgn.size()));
    std::memcpy(p + off_osgn + 8, osgn.data(), osgn.size());

    std::memcpy(p + off_shex, "SHEX", 4);
    w32(off_shex + 4, shex_bytes);
    std::memcpy(p + off_shex + 8, shex.data(), shex_bytes);

    uint32_t hash[4];
    DxbcMd5(p + 20, total_size - 20, hash);
    std::memcpy(p + 4, hash, 16);
    return true;
}

}  // namespace

bool EmitDxbc(ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& opt, ShaderInfo& info,
              ShaderTarget target, std::vector<uint8_t>& out) {
    static const bool enabled = std::getenv("XEX_NO_DIRECT_DXBC") == nullptr;
    if (!enabled) return false;
    if (target != ShaderTarget::Dxbc && target != ShaderTarget::Dxil) return false;
    DxbcEmitter e(stage, code, dwords, opt, info, target);
    return e.Emit(out);
}

}  // namespace gpu
