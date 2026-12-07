#include "gpu/shaders.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>

namespace gpu {

namespace {

std::string F(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return buf;
}

uint32_t Bits(uint32_t v, uint32_t at, uint32_t n) { return v >> at & ((1u << n) - 1); }
int32_t SignedBits(uint32_t v, uint32_t at, uint32_t n) { return int32_t(Bits(v, at, n) << (32 - n)) >> (32 - n); }

constexpr const char* kComp = "xyzw";

// control flow opcodes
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

// a control flow instruction, 48 bits, two packed in three dwords
struct Cf {
    uint64_t bits = 0;

    uint32_t Op() const { return uint32_t(bits >> 44); }
    uint32_t Address() const { return uint32_t(bits & 0xFFF); }  // exec: first instruction
    uint32_t Count() const { return uint32_t(bits >> 12 & 7); }
    uint32_t Serialize() const { return uint32_t(bits >> 16 & 0xFFF); }  // 2 bits per instruction, bit 0 fetch
    uint32_t Target() const { return uint32_t(bits & 0x1FFF); }        // jump, call, loop: control flow index
    bool Unconditional() const { return bits >> 13 & 1; }
    bool OnPredicate() const { return bits >> 14 & 1; }  // jump, call: tests the predicate, not a bool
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

// up to the first instruction an exec names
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

// vector ALU opcodes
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

// scalar ALU opcodes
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
bool ComponentWiseVecOp(uint32_t op) {
    return op <= kCndGt;
}

// an ALU instruction: a vector and a scalar op issued together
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
    // sources 1 to 3
    uint32_t Swizzle(int n) const { return Bits(w1, 24 - 8 * n, 8); }
    bool Negate(int n) const { return Bits(w1, 27 - n, 1); }
    uint32_t Reg(int n) const { return Bits(w2, 24 - 8 * n, 8); }
    bool IsReg(int n) const { return Bits(w2, 32 - n, 1); }
    bool Predicated() const { return Bits(w1, 28, 1); }
    bool PredCondition() const { return Bits(w1, 27, 1); }
    bool ConstRelToA0() const { return Bits(w1, 29, 1); }  // else to aL
    bool ConstRel(int slot) const { return Bits(w1, 31 - slot, 1); }
    uint32_t VectorOp() const { return Bits(w2, 24, 5); }
};

// fetch opcodes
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
    uint32_t DstSwizzle() const { return Bits(w1, 0, 12); }  // 3 bits per component: 0 to 3, 4 zero, 5 one, 7 kept
    bool Predicated() const { return Bits(w1, 31, 1); }
    bool PredCondition() const { return Bits(w2, 31, 1); }
    // vertex: 3 two dword constants per fetch slot
    uint32_t VertexConst() const { return Bits(w0, 20, 5) * 3 + Bits(w0, 25, 2); }
    uint32_t IndexComponent() const { return Bits(w0, 30, 2); }
    // texture
    uint32_t TextureConst() const { return Bits(w0, 20, 5); }
    bool Unnormalized() const { return Bits(w0, 25, 1); }
    uint32_t CoordComponent(int i) const { return Bits(w0, 26 + 2 * i, 2); }  // absolute, not slot relative
    uint32_t MagFilter() const { return Bits(w1, 12, 2); }
    uint32_t MinFilter() const { return Bits(w1, 14, 2); }
    uint32_t MipFilter() const { return Bits(w1, 16, 2); }
    uint32_t Aniso() const { return Bits(w1, 18, 3); }
    bool RegisterLod() const { return Bits(w1, 29, 1); }
    bool RegisterGradients() const { return Bits(w2, 0, 1); }
    float LodBias() const { return SignedBits(w2, 2, 7) / 16.0f; }
    uint32_t Dimension() const { return Bits(w2, 14, 2); }
    int32_t Offset(int axis) const { return SignedBits(w2, 16 + 5 * axis, 5); }  // half texels
};

enum : uint32_t { kDim1D = 0, kDim2D = 1, kDim3D = 2, kDimCube = 3 };

// export registers
constexpr uint32_t kExportPosition = 62;
constexpr uint32_t kExportDepth = 61;
constexpr uint32_t kMemExportFirst = 32;
constexpr uint32_t kMemExportLast = 37;
constexpr uint32_t kInterpolators = 16;
constexpr uint32_t kColorTargets = 4;

const ShaderHooks& Hooks() {
    static const ShaderHooks plain;
    return g_shader_hooks ? *g_shader_hooks : plain;
}

const char* kCbufferConsts = "cbuffer Consts : register(b0) { float4 c[256]; };\n";
const char* kCbufferFlow = "cbuffer Flow : register(b1) { uint4 g_bools[2]; uint4 g_loops[8]; };\n";
const char* kCbufferDrawHead = R"(cbuffer Draw : register(b2) {
    float4 g_ndc_scale;
    float4 g_ndc_offset;
    uint g_alpha_func;
    float g_alpha_ref;
    float g_vpos_scale;
    uint g_vtx_fmt;
)";
const char* kCbufferDrawTail = R"(    float4 g_clip[6];
    int g_base_vertex;
    float g_input_shift;
    uint4 g_vs_samplers[8];
    uint4 g_ps_samplers[8];
};
)";

// FXC lacks HLSL 2021's select and or; its ?: and || run per component
const char* kDxbcDefines = R"(#define select(c, a, b) ((c) ? (a) : (b))
#define or(a, b) ((a) || (b))
)";
const char* kDxbcSwizzles = R"(cbuffer Swizzles : register(b4) { uint4 g_swizzles[8]; };
float4 Swizzled(float4 v, uint t) {
    uint m = g_swizzles[t >> 2][t & 3];
    float c[6] = {v.x, v.y, v.z, v.w, 0, 1};
    return float4(c[m & 7], c[(m >> 3) & 7], c[(m >> 6) & 7], c[(m >> 9) & 7]);
}
)";

const char* kVertexFetchHelpers = R"(cbuffer Fetch : register(b3) { uint4 g_vfetch[32]; };
ByteAddressBuffer g_vertices : register(t0, space1);

uint4 Swap4(uint4 v, uint endian) {
    uint4 b1 = ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
    uint4 b2 = (v << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) | (v >> 24);
    uint4 b3 = (v << 16) | (v >> 16);
    return endian == 2 ? b2 : (endian == 1 ? b1 : (endian == 3 ? b3 : v));
}

float Pick(float4 v, uint s) {
    return s == 0 ? v.x : (s == 1 ? v.y : (s == 2 ? v.z : (s == 3 ? v.w : (s == 5 ? 1.0 : 0.0))));
}

float4 VertexFetch(uint k, float index) {
    uint4 d = g_vfetch[k];
    uint at = d.x + uint(max(int(round(index)), 0)) * d.y;
    uint fmt = d.z & 63;
    uint fl = (d.z >> 6) & 3;
    uint4 w = Swap4(uint4(g_vertices.Load(at), g_vertices.Load(at + 4),
                          g_vertices.Load(at + 8), g_vertices.Load(at + 12)), (d.z >> 8) & 3);
    float4 v = float4(0, 0, 0, 1);
    uint4 u = 0;
    uint4 sh = 0;
    float4 sdiv = 1.0;
    float4 udiv = 1.0;
    uint comps = 0;
    switch (fmt) {
        case 6:
            u = uint4(w.x, w.x >> 8, w.x >> 16, w.x >> 24) & 255u;
            sh = 24u; sdiv = 127.0; udiv = 255.0; comps = 4;
            break;
        case 7:
            u = uint4(w.x & 1023u, (w.x >> 10) & 1023u, (w.x >> 20) & 1023u, w.x >> 30);
            sh = uint4(22u, 22u, 22u, 30u); sdiv = float4(511.0, 511.0, 511.0, 1.0); udiv = float4(1023.0, 1023.0, 1023.0, 3.0); comps = 4;
            break;
        case 16:
            u = uint4(w.x & 2047u, (w.x >> 11) & 2047u, w.x >> 22, 0u);
            sh = uint4(21u, 21u, 22u, 0u); sdiv = float4(1023.0, 1023.0, 511.0, 1.0); udiv = float4(2047.0, 2047.0, 1023.0, 1.0); comps = 3;
            break;
        case 17:
            u = uint4(w.x & 1023u, (w.x >> 10) & 2047u, w.x >> 21, 0u);
            sh = uint4(22u, 21u, 21u, 0u); sdiv = float4(511.0, 1023.0, 1023.0, 1.0); udiv = float4(1023.0, 2047.0, 2047.0, 1.0); comps = 3;
            break;
        case 25:
            u = uint4(w.x & 65535u, w.x >> 16, 0u, 0u);
            sh = 16u; sdiv = 32767.0; udiv = 65535.0; comps = 2;
            break;
        case 26:
            u = uint4(w.x & 65535u, w.x >> 16, w.y & 65535u, w.y >> 16);
            sh = 16u; sdiv = 32767.0; udiv = 65535.0; comps = 4;
            break;
        case 31: v.xy = f16tof32(uint2(w.x & 0xFFFFu, w.x >> 16)); break;
        case 32: v = f16tof32(uint4(w.x & 0xFFFFu, w.x >> 16, w.y & 0xFFFFu, w.y >> 16)); break;
        case 33: u.x = w.x; sdiv = 2147483647.0; udiv = 4294967295.0; comps = 1; break;
        case 34: u.xy = w.xy; sdiv = 2147483647.0; udiv = 4294967295.0; comps = 2; break;
        case 35: u = w; sdiv = 2147483647.0; udiv = 4294967295.0; comps = 4; break;
        case 36: v.x = asfloat(w.x); break;
        case 37: v.xy = asfloat(w.xy); break;
        case 38: v = asfloat(w); break;
        case 57: v.xyz = asfloat(w.xyz); break;
    }
    if (comps != 0) {
        int4 s = int4(u << sh) >> sh;
        float4 sf = (fl & 2) ? float4(s) : max(float4(s) / sdiv, (float4)-1.0);
        float4 uf = (fl & 2) ? float4(u) : float4(u) / udiv;
        float4 f = (fl & 1) ? sf : uf;
        if (comps == 1) v.x = f.x;
        else if (comps == 2) v.xy = f.xy;
        else if (comps == 3) v.xyz = f.xyz;
        else v = f;
        int exp_adjust = int(d.z << 16) >> 26;
        if (exp_adjust != 0) v *= exp2(float(exp_adjust));
    }
    return float4(Pick(v, d.w & 7), Pick(v, (d.w >> 3) & 7), Pick(v, (d.w >> 6) & 7), Pick(v, (d.w >> 9) & 7));
}
)";

class Translator {
public:
    Translator(ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& opt, ShaderInfo& info,
               ShaderTarget target)
        : stage_(stage), code_(code), dwords_(dwords), opt_(opt), info_(info), target_(target) {}

    std::string Translate();

private:
    bool Pixel() const { return stage_ == ShaderStage::Pixel; }
    bool Dxbc() const { return target_ == ShaderTarget::Dxbc; }
    bool Spirv() const { return target_ == ShaderTarget::Spirv; }
    // a texture or sampler register of the stage: SPIR-V puts each stage's in a set of its own
    std::string Slot(char kind, uint32_t i) const {
        if (!Spirv()) return F("%c%u", kind, i);
        return F("%c%u, space%u", kind, i, Pixel() ? 2u : 1u);
    }
    void Line(const std::string& s) { body_ += std::string(indent_ * 4, ' ') + s + "\n"; }
    void Open(const std::string& s) {
        Line(s + (s.empty() ? "{" : " {"));
        indent_++;
    }
    void Close() {
        indent_--;
        Line("}");
    }

    void Scan(const std::vector<Cf>& cfs);
    void EmitStraight(const std::vector<Cf>& cfs);
    void EmitDispatch(const std::vector<Cf>& cfs);
    bool EmitBranch(const Cf& cf, uint32_t index, uint32_t count);
    void EmitExec(const Cf& cf);
    void EmitAlu(const Alu& a);
    void EmitVertexFetch(const Fetch& f, uint32_t address);
    void EmitTextureFetch(const Fetch& f);
    void EmitExport(const Alu& a, bool vector, bool scalar);
    void EmitWrite(const std::string& dst, uint32_t swizzle, const char* src);
    void NoteWrite(uint32_t reg, bool rel, bool x);

    std::string Source(const Alu& a, int n, bool force_const, uint32_t mask = 15);
    std::string VectorExpr(const Alu& a);
    std::string VectorExprNarrow(const Alu& a, uint32_t width);
    bool FetchedSource(const Alu& a, int n) const;
    std::string CompareHook(const Alu& a);
    std::string Sampler(uint32_t t) const;
    std::string ScalarExpr(const Alu& a);
    std::string Reg(uint32_t index, bool rel) const;
    uint32_t Binding(const Fetch& f);
    uint8_t DxbcSampler(const TextureBinding& b) const;
    std::string LocalDecls() const;
    std::string Head() const;
    std::string Entry() const;

    ShaderStage stage_;
    const uint32_t* code_;
    size_t dwords_;
    const ShaderOptions& opt_;
    ShaderInfo& info_;
    ShaderTarget target_;
    std::string body_;
    int indent_ = 0;
    bool index_written_ = false;  // vertex: r0.x, where the vertex's index arrives, written
    // pixel: per register the flagged texture plus one its last 2D fetch read, 0 none (CompareSite)
    uint8_t fetched_[64] = {};
    uint32_t coords_kept_ = 0;  // textures whose fetches keep their coordinates in g_tc<i>
    bool weighted_ = false;     // a getWeights of a flagged texture came before
    bool hooked_ = false;       // ShaderHooks::Compare replaced a compare

    bool branches_ = false;
    bool reg_rel_ = false;
    uint64_t reg_used_ = 0;
    bool uses_consts_ = false;
    bool uses_bool_const_ = false;
    bool uses_loop_const_ = false;
    bool uses_p_ = false;
    bool writes_p_ = false;
    bool uses_a0_ = false;
    bool writes_a0_ = false;
    bool uses_aL_ = false;
    bool reads_ps_ = false;
    bool uses_lod_ = false;
    bool uses_grad_ = false;
    bool uses_fltmax_ = false;
    bool uses_xdot4_ = false;
    bool uses_xdot3_ = false;
    bool uses_xdot2_ = false;
    bool uses_cube_ = false;
    bool uses_cubedir_ = false;
    bool uses_addr_ = false;
    bool uses_pred_push_ = false;
    bool uses_pred_set_ = false;
    bool uses_pred_inv_ = false;
    bool uses_pred_pop_ = false;
    bool uses_pred_clr_ = false;
    bool uses_pred_restore_ = false;
    bool uses_maxa_ = false;
    bool uses_maxas_ = false;
    bool uses_ff_ = false;
    bool uses_mulprev2_ = false;
    bool uses_kill_ = false;
    bool uses_vfetch_ = false;
    bool uses_swizzled_ = false;
    bool uses_s1_ = false;
    bool uses_s2_ = false;
    bool uses_s3_ = false;
    bool uses_vt_ = false;
    bool uses_sa_ = false;
    bool uses_sb_ = false;
    bool uses_st_ = false;
    bool uses_fv_ = false;
};

void Translator::Scan(const std::vector<Cf>& cfs) {
    if (!Pixel()) reg_used_ |= 1ull;
    if (Pixel() && opt_.vpos_reg >= 0) reg_used_ |= 1ull << (opt_.vpos_reg & 63);

    branches_ = std::any_of(cfs.begin(), cfs.end(), [](const Cf& cf) { return cf.Branches(); });
    for (const Cf& cf : cfs) {
        uint32_t op = cf.Op();
        if (op == kCfCondExec || op == kCfCondExecEnd || op == kCfCondExecPredClean || op == kCfCondExecPredCleanEnd) {
            uses_bool_const_ = true;
        } else if (op == kCfCondPredExec || op == kCfCondPredExecEnd) {
            uses_p_ = true;
        } else if (op == kCfLoopStart || op == kCfLoopEnd) {
            uses_loop_const_ = true;
            uses_aL_ = true;
        } else if (op == kCfCondJmp || op == kCfCondCall) {
            if (!cf.Unconditional()) {
                if (cf.OnPredicate()) uses_p_ = true;
                else uses_bool_const_ = true;
            }
        }
        if (!cf.IsExec()) continue;
        for (uint32_t k = 0; k < cf.Count(); k++) {
            uint32_t at = cf.Address() + k;
            if (size_t(at) * 3 + 3 > dwords_) break;
            const uint32_t* w = code_ + at * 3;
            if (cf.Serialize() >> (2 * k) & 1) {
                Fetch f{w[0], w[1], w[2]};
                if (f.Predicated()) uses_p_ = true;
                if (f.SrcRel() || f.DstRel()) {
                    reg_rel_ = true;
                    uses_aL_ = true;
                }
                reg_used_ |= 1ull << (f.Src() & 63);
                reg_used_ |= 1ull << (f.Dst() & 63);
                if (f.Op() == kVertexFetch) {
                    if (!Pixel()) uses_vfetch_ = true;
                } else {
                    uint32_t fop = f.Op();
                    if (fop == kSetTexLod) uses_lod_ = true;
                    else if (fop == kSetGradientsH || fop == kSetGradientsV) uses_grad_ = true;
                    else if (fop == kTextureFetch || fop == kGetWeights || fop == kGetCompTexLod ||
                             fop == kGetGradients) {
                        if (f.Dimension() == kDimCube) uses_cubedir_ = true;
                        if (f.RegisterLod()) uses_lod_ = true;
                        if (f.RegisterGradients()) uses_grad_ = true;
                        if (Dxbc() && fop == kTextureFetch) uses_swizzled_ = true;
                    }
                }
            } else {
                Alu a{w[0], w[1], w[2]};
                if (a.Predicated()) uses_p_ = true;
                uint32_t vop = a.VectorOp();
                uint32_t sop = a.ScalarOp();
                bool vector = a.VectorMask() || (vop >= kPredSetEPush && vop <= kKillNe) || vop == kMaxA;
                bool scalar = sop != kRetainPrev || a.ScalarMask();
                uint32_t used = vector ? VectorOperands(vop) : 0;
                bool const_op = ScalarConstOp(sop);
                for (int n = 1; n <= 3; n++) {
                    bool scalar_reads = n == 3 && scalar && ScalarReadsSource(sop);
                    if (uint32_t(n) <= used || scalar_reads) {
                        if (uint32_t(n) <= used) {
                            if (n == 1) uses_s1_ = true;
                            if (n == 2) uses_s2_ = true;
                            if (n == 3) uses_s3_ = true;
                        }
                        if (a.IsReg(n) && !(n == 3 && const_op)) {
                            uint32_t r = a.Reg(n);
                            if (r & 64) {
                                reg_rel_ = true;
                                uses_aL_ = true;
                            }
                            reg_used_ |= 1ull << (r & 63);
                        } else {
                            uses_consts_ = true;
                            int slot = n == 1 ? 0 : (n == 2 ? !a.IsReg(1) : !(a.IsReg(1) && a.IsReg(2)));
                            if (a.ConstRel(slot)) {
                                if (a.ConstRelToA0()) uses_a0_ = true;
                                else uses_aL_ = true;
                            }
                        }
                    }
                }
                if (scalar && ScalarReadsSource(sop)) {
                    uses_sa_ = true;
                    if (ScalarReadsSb(sop)) uses_sb_ = true;
                    if (const_op) {
                        uint32_t swz = a.Swizzle(3);
                        uint32_t reg = (sop & 1) | uint32_t(a.IsReg(3)) << 1 | (swz & 0x3C);
                        reg_used_ |= 1ull << (reg & 63);
                    }
                }
                if (vector) {
                    uses_vt_ = true;
                    switch (vop) {
                        case kDot4: uses_xdot4_ = true; break;
                        case kDot3: uses_xdot3_ = true; break;
                        case kDot2Add: uses_xdot2_ = true; break;
                        case kCube: uses_cube_ = true; break;
                        case kPredSetEPush:
                        case kPredSetNePush:
                        case kPredSetGtPush:
                        case kPredSetGtePush:
                            uses_p_ = true;
                            writes_p_ = true;
                            uses_pred_push_ = true;
                            break;
                        case kKillE:
                        case kKillGt:
                        case kKillGte:
                        case kKillNe:
                            uses_kill_ = true;
                            break;
                        case kMaxA:
                            uses_a0_ = true;
                            writes_a0_ = true;
                            uses_maxa_ = true;
                            uses_addr_ = true;
                            break;
                        default: break;
                    }
                }
                if (scalar) {
                    uses_st_ = true;
                    if (ScalarReadsPs(sop)) reads_ps_ = true;
                    switch (sop) {
                        case kMulPrev2:
                            uses_mulprev2_ = true;
                            uses_fltmax_ = true;
                            break;
                        case kLogClamp:
                        case kRecipClamp:
                        case kRecipSqClamp:
                            uses_fltmax_ = true;
                            break;
                        case kRecipFf:
                        case kRecipSqFf:
                            uses_ff_ = true;
                            break;
                        case kMaxAS:
                        case kMaxAFloorS:
                            uses_a0_ = true;
                            writes_a0_ = true;
                            uses_maxas_ = true;
                            uses_addr_ = true;
                            break;
                        case kPredSetE:
                        case kPredSetNe:
                        case kPredSetGt:
                        case kPredSetGte:
                            uses_p_ = true;
                            writes_p_ = true;
                            uses_pred_set_ = true;
                            break;
                        case kPredSetInv:
                            uses_p_ = true;
                            writes_p_ = true;
                            uses_pred_inv_ = true;
                            break;
                        case kPredSetPop:
                            uses_p_ = true;
                            writes_p_ = true;
                            uses_pred_pop_ = true;
                            break;
                        case kPredSetClr:
                            uses_p_ = true;
                            writes_p_ = true;
                            uses_pred_clr_ = true;
                            uses_fltmax_ = true;
                            break;
                        case kPredSetRestore:
                            uses_p_ = true;
                            writes_p_ = true;
                            uses_pred_restore_ = true;
                            break;
                        case kKillES:
                        case kKillGtS:
                        case kKillGteS:
                        case kKillNeS:
                        case kKillOne:
                            uses_kill_ = true;
                            break;
                        default: break;
                    }
                }
                if (!a.Export()) {
                    if (a.VectorMask()) {
                        if (a.VectorDestRel()) {
                            reg_rel_ = true;
                            uses_aL_ = true;
                        }
                        reg_used_ |= 1ull << (a.VectorDest() & 63);
                    }
                    if (a.ScalarMask()) {
                        if (a.ScalarDestRel()) {
                            reg_rel_ = true;
                            uses_aL_ = true;
                        }
                        reg_used_ |= 1ull << (a.ScalarDest() & 63);
                    }
                }
            }
        }
        if (!branches_ && cf.EndsShader()) break;
    }
}

std::string Translator::Reg(uint32_t index, bool rel) const {
    if (reg_rel_) return rel ? F("r[(%u + aL) & 63]", index) : F("r[%u]", index);
    return F("r%u", index & 63);
}

// source n with only the lanes selected by mask (bit 0..3); a constant's relative flag is picked by sources before it
std::string Translator::Source(const Alu& a, int n, bool force_const, uint32_t mask) {
    uint32_t reg = a.Reg(n);
    std::string s;
    bool take_abs = false;
    if (a.IsReg(n) && !force_const) {
        s = Reg(reg & 63, reg & 64);
        take_abs = (reg & 128) != 0;
    } else {
        int slot = n == 1 ? 0 : (n == 2 ? !a.IsReg(1) : !(a.IsReg(1) && a.IsReg(2)));
        if (a.ConstRel(slot)) {
            s = F("c[(%u + %s) & 255]", reg, a.ConstRelToA0() ? "a0" : "aL");
            info_.constants[0] = info_.constants[1] = ~0ull;
        } else {
            s = F("c[%u]", reg);
            info_.constants[reg / 128] |= 1ull << (reg / 2 % 64);
        }
        take_abs = a.AbsConstants();
    }
    std::string swizzle = ".";
    for (int i = 0; i < 4; i++) {
        if (mask >> i & 1) swizzle += kComp[(Bits(a.Swizzle(n), 2 * i, 2) + i) & 3];
    }
    if (swizzle != ".xyzw") s += swizzle;
    if (take_abs) s = "abs(" + s + ")";
    return a.Negate(n) ? "-" + s : s;
}

std::string Translator::Sampler(uint32_t t) const {
    if (Dxbc()) return F("s%u", info_.sampler_slots[t]);
    if (!opt_.sampler_heap) return F("s%u", t);
    return F("g_samplers[g_%s_samplers[%u].%c]", Pixel() ? "ps" : "vs", (t & 31) / 4, "xyzw"[t % 4]);
}

// source n is a register the fetches of a flagged texture wrote, as read
bool Translator::FetchedSource(const Alu& a, int n) const {
    return a.IsReg(n) && !(a.Reg(n) & 0xC0) && !a.Negate(n) && fetched_[a.Reg(n) & 63];
}

// source n reads one component in all four
bool OneComponent(const Alu& a, int n) {
    uint32_t swizzle = a.Swizzle(n);
    for (int i = 1; i < 4; i++) {
        if (((Bits(swizzle, 2 * i, 2) + i) & 3) != Bits(swizzle, 0, 2)) return false;
    }
    return true;
}

// a CompareSite handed to ShaderHooks::Compare, empty when it is none: s1 one value and s2 the fetches' register as
// read, or flipped, s1 the fetches and s2 the value
std::string Translator::CompareHook(const Alu& a) {
    uint32_t op = a.VectorOp();
    if (!Pixel() || !weighted_ || (op != kSetGt && op != kSetGte)) return {};
    bool flipped = FetchedSource(a, 1) && OneComponent(a, 2);
    if (!flipped && !(FetchedSource(a, 2) && OneComponent(a, 1))) return {};
    int fetches = flipped ? 1 : 2;
    uint32_t t = fetched_[a.Reg(fetches) & 63] - 1u;
    CompareSite site{t, opt_.tex_flags[t], Sampler(t), F("g_tc%u", t), flipped ? "a2.x" : "a1.x", flipped};
    std::string hooked = Hooks().Compare(site);
    hooked_ = hooked_ || !hooked.empty();
    return hooked;
}

std::string Translator::VectorExpr(const Alu& a) {
    switch (a.VectorOp()) {
        case kAdd: return "a1 + a2";
        case kMul: return "select(or(a1 == 0, a2 == 0), (float4)0, a1 * a2)";
        case kMax: return "max(a1, a2)";
        case kMin: return "min(a1, a2)";
        case kSetE: return "float4(a1 == a2)";
        case kSetGt: return "float4(a1 > a2)";
        case kSetGte: return "float4(a1 >= a2)";
        case kSetNe: return "float4(a1 != a2)";
        case kFrac: return "frac(a1)";
        case kTrunc: return "trunc(a1)";
        case kFloor: return "floor(a1)";
        case kMulAdd: return "select(or(a1 == 0, a2 == 0), (float4)0, a1 * a2) + a3";
        case kCndE: return "select(a1 == 0, a2, a3)";
        case kCndGte: return "select(a1 >= 0, a2, a3)";
        case kCndGt: return "select(a1 > 0, a2, a3)";
        case kDot4: return "xdot4(a1, a2).xxxx";
        case kDot3: return "xdot3(a1, a2).xxxx";
        case kDot2Add: return "(xdot2(a1, a2) + a3.x).xxxx";
        case kCube: return "Cube(a1)";
        case kMax4: return "max(max(a1.x, a1.y), max(a1.z, a1.w)).xxxx";
        case kPredSetEPush: return "PredPush(a1.w == 0 && a2.w == 0, a1.x == 0 && a2.x == 0, a1)";
        case kPredSetNePush: return "PredPush(a1.w == 0 && a2.w != 0, a1.x == 0 && a2.x != 0, a1)";
        case kPredSetGtPush: return "PredPush(a1.w == 0 && a2.w > 0, a1.x == 0 && a2.x > 0, a1)";
        case kPredSetGtePush: return "PredPush(a1.w == 0 && a2.w >= 0, a1.x == 0 && a2.x >= 0, a1)";
        case kKillE: return "Kill(any(a1 == a2))";
        case kKillGt: return "Kill(any(a1 > a2))";
        case kKillGte: return "Kill(any(a1 >= a2))";
        case kKillNe: return "Kill(any(a1 != a2))";
        case kDst: return "float4(1, (a1.y == 0 || a2.y == 0) ? 0 : a1.y * a2.y, a1.z, a2.w)";
        case kMaxA: return "MaxA(a1, a2)";
        default:
            info_.unknown++;
            return "(float4)0";
    }
}

// sa and sb: the source's w and x slots
std::string Translator::ScalarExpr(const Alu& a) {
    switch (a.ScalarOp()) {
        case kAddS: return "sa + sb";
        case kAddPrev: return "sa + ps";
        case kMulS: return "(sa == 0 || sb == 0) ? 0 : sa * sb";
        case kMulPrev: return "(sa == 0 || ps == 0) ? 0 : sa * ps";
        case kMulPrev2: return "MulPrev2(sa, sb)";
        case kMaxS: return "max(sa, sb)";
        case kMinS: return "min(sa, sb)";
        case kSetES: return "float(sa == 0)";
        case kSetGtS: return "float(sa > 0)";
        case kSetGteS: return "float(sa >= 0)";
        case kSetNeS: return "float(sa != 0)";
        case kFracS: return "frac(sa)";
        case kTruncS: return "trunc(sa)";
        case kFloorS: return "floor(sa)";
        case kExpIeee: return "exp2(sa)";
        case kLogClamp: return "max(log2(sa), -kFltMax)";
        case kLogIeee: return "log2(sa)";
        case kRecipClamp: return "clamp(1 / sa, -kFltMax, kFltMax)";
        case kRecipFf: return "Ff(1 / sa)";
        case kRecipIeee: return "1 / sa";
        case kRecipSqClamp: return "clamp(rsqrt(sa), -kFltMax, kFltMax)";
        case kRecipSqFf: return "Ff(rsqrt(sa))";
        case kRecipSqIeee: return "rsqrt(sa)";
        case kMaxAS: return "MaxAS(sa, sb, false)";
        case kMaxAFloorS: return "MaxAS(sa, sb, true)";
        case kSubS: return "sa - sb";
        case kSubPrev: return "sa - ps";
        case kPredSetE: return "PredSet(sa == 0)";
        case kPredSetNe: return "PredSet(sa != 0)";
        case kPredSetGt: return "PredSet(sa > 0)";
        case kPredSetGte: return "PredSet(sa >= 0)";
        case kPredSetInv: return "PredSetInv(sa)";
        case kPredSetPop: return "PredSetPop(sa)";
        case kPredSetClr: return "PredSetClr()";
        case kPredSetRestore: return "PredSetRestore(sa)";
        case kKillES: return "Kill(sa == 0)";
        case kKillGtS: return "Kill(sa > 0)";
        case kKillGteS: return "Kill(sa >= 0)";
        case kKillNeS: return "Kill(sa != 0)";
        case kKillOne: return "Kill(sa == 1)";
        case kSqrtIeee: return "sqrt(sa)";
        case kMulConst0:
        case kMulConst1: return "(sa == 0 || sb == 0) ? 0 : sa * sb";
        case kAddConst0:
        case kAddConst1: return "sa + sb";
        case kSubConst0:
        case kSubConst1: return "sa - sb";
        case kSin: return "sin(sa)";
        case kCos: return "cos(sa)";
        case kRetainPrev: return "ps";
        default:
            info_.unknown++;
            return "0";
    }
}

std::string Translator::VectorExprNarrow(const Alu& a, uint32_t width) {
    static const char* kLane[4] = {"", ".x", ".xy", ".xyz"};
    static const char* kType[4] = {"", "float", "float2", "float3"};
    const char* l = kLane[width];
    const char* t = kType[width];
    switch (a.VectorOp()) {
        case kAdd: return F("a1%s + a2%s", l, l);
        case kMul:
            if (width == 1) return "(a1.x == 0 || a2.x == 0) ? 0 : a1.x * a2.x";
            return F("select(or(a1%s == 0, a2%s == 0), (%s)0, a1%s * a2%s)", l, l, t, l, l);
        case kMax: return F("max(a1%s, a2%s)", l, l);
        case kMin: return F("min(a1%s, a2%s)", l, l);
        case kSetE: return F("%s(a1%s == a2%s)", t, l, l);
        case kSetGt: return F("%s(a1%s > a2%s)", t, l, l);
        case kSetGte: return F("%s(a1%s >= a2%s)", t, l, l);
        case kSetNe: return F("%s(a1%s != a2%s)", t, l, l);
        case kFrac: return F("frac(a1%s)", l);
        case kTrunc: return F("trunc(a1%s)", l);
        case kFloor: return F("floor(a1%s)", l);
        case kMulAdd:
            if (width == 1) return "((a1.x == 0 || a2.x == 0) ? 0 : a1.x * a2.x) + a3.x";
            return F("select(or(a1%s == 0, a2%s == 0), (%s)0, a1%s * a2%s) + a3%s", l, l, t, l, l, l);
        case kCndE:
            return width == 1 ? "(a1.x == 0 ? a2.x : a3.x)" : F("select(a1%s == 0, a2%s, a3%s)", l, l, l);
        case kCndGte:
            return width == 1 ? "(a1.x >= 0 ? a2.x : a3.x)" : F("select(a1%s >= 0, a2%s, a3%s)", l, l, l);
        case kCndGt:
            return width == 1 ? "(a1.x > 0 ? a2.x : a3.x)" : F("select(a1%s > 0, a2%s, a3%s)", l, l, l);
        default:
            return VectorExpr(a);
    }
}

// both ops read the register file before either writes: results stay in vt and st until the end
void Translator::EmitAlu(const Alu& a) {
    bool pred = a.Predicated();
    if (pred) Open(a.PredCondition() ? "if (p)" : "if (!p)");
    uint32_t vop = a.VectorOp();
    uint32_t sop = a.ScalarOp();
    bool vector = a.VectorMask() || (vop >= kPredSetEPush && vop <= kKillNe) || vop == kMaxA;
    bool scalar = sop != kRetainPrev || a.ScalarMask();
    uint32_t used = vector ? VectorOperands(vop) : 0;
    bool const_op = ScalarConstOp(sop);

    std::string compare = vector ? CompareHook(a) : std::string();
    uint32_t vmask = a.VectorMask();
    uint32_t vwidth = uint32_t((vmask & 1) + ((vmask >> 1) & 1) + ((vmask >> 2) & 1) + ((vmask >> 3) & 1));
    bool narrow = vector && !a.Export() && compare.empty() && ComponentWiseVecOp(vop) && vwidth >= 1 && vwidth <= 3;
    bool scalar_vec =
        vector && !a.Export() && (vop == kDot4 || vop == kDot3 || vop == kDot2Add || vop == kMax4) && vmask != 0;

    static const char* kPackLane[4] = {"", "x", "xy", "xyz"};
    for (uint32_t n = 1; n <= used; n++) {
        bool fc = (n == 3 && const_op);
        if (narrow) {
            Line(F("a%u.%s = %s;", n, kPackLane[vwidth], Source(a, int(n), fc, vmask).c_str()));
        } else {
            Line(F("a%u = %s;", n, Source(a, int(n), fc).c_str()));
        }
    }
    if (scalar && ScalarReadsSource(sop)) {
        Line(F("sa = %s;", Source(a, 3, const_op, 8u).c_str()));
        if (ScalarReadsSb(sop)) {
            if (const_op) {
                // the register's number hides in the opcode's low bit, the source select and the middle swizzle bits
                uint32_t swz = a.Swizzle(3);
                uint32_t reg = (sop & 1) | uint32_t(a.IsReg(3)) << 1 | (swz & 0x3C);
                std::string sb = F("%s.%c", Reg(reg, false).c_str(), kComp[Bits(swz, 0, 2)]);
                // the register takes the constant's abs and negate
                if (a.AbsConstants()) sb = "abs(" + sb + ")";
                if (a.Negate(3)) sb = "-" + sb;
                Line("sb = " + sb + ";");
            } else {
                Line(F("sb = %s;", Source(a, 3, false, 1u).c_str()));
            }
        }
    }
    if (vector) {
        if (narrow) {
            std::string expr = VectorExprNarrow(a, vwidth);
            const char* pl = kPackLane[vwidth];
            if (a.VectorClamp()) Line(F("vt.%s = saturate(%s);", pl, expr.c_str()));
            else Line(F("vt.%s = %s;", pl, expr.c_str()));
        } else if (scalar_vec) {
            std::string expr;
            if (vop == kDot4) expr = "xdot4(a1, a2)";
            else if (vop == kDot3) expr = "xdot3(a1, a2)";
            else if (vop == kDot2Add) expr = "xdot2(a1, a2) + a3.x";
            else expr = "max(max(a1.x, a1.y), max(a1.z, a1.w))";
            if (a.VectorClamp()) Line(F("vt.x = saturate(%s);", expr.c_str()));
            else Line(F("vt.x = %s;", expr.c_str()));
        } else {
            std::string expr = compare.empty() ? VectorExpr(a) : compare;
            if (a.VectorClamp()) Line(F("vt = saturate(%s);", expr.c_str()));
            else Line(F("vt = %s;", expr.c_str()));
        }
    }
    if (scalar) {
        std::string expr = ScalarExpr(a);
        if (a.ScalarClamp()) Line(F("st = saturate(%s);", expr.c_str()));
        else Line(F("st = %s;", expr.c_str()));
    }
    if (a.Export()) {
        EmitExport(a, vector, scalar);
    } else {
        static const char* kMasks[16] = {"",   "x",   "y",   "xy",   "z",   "xz",   "yz",   "xyz",
                                         "w",  "xw",  "yw",  "xyw",  "zw",  "xzw",  "yzw",  "xyzw"};
        if (vmask && !a.VectorDestRel()) fetched_[a.VectorDest() & 63] = 0;
        if (a.ScalarMask() && !a.ScalarDestRel()) fetched_[a.ScalarDest() & 63] = 0;
        if (vmask) {
            std::string dst = Reg(a.VectorDest(), a.VectorDestRel());
            if (narrow) {
                Line(F("%s.%s = vt.%s;", dst.c_str(), kMasks[vmask], kPackLane[vwidth]));
            } else if (scalar_vec) {
                Line(F("%s.%s = vt.x;", dst.c_str(), kMasks[vmask]));
            } else if (vmask == 15) {
                Line(F("%s = vt;", dst.c_str()));
            } else {
                const char* m = kMasks[vmask];
                Line(F("%s.%s = vt.%s;", dst.c_str(), m, m));
            }
            NoteWrite(a.VectorDest(), a.VectorDestRel(), vmask & 1);
        }
        if (a.ScalarMask()) {
            Line(F("%s.%s = st;", Reg(a.ScalarDest(), a.ScalarDestRel()).c_str(), kMasks[a.ScalarMask()]));
            NoteWrite(a.ScalarDest(), a.ScalarDestRel(), a.ScalarMask() & 1);
        }
    }
    if (reads_ps_ && scalar && sop != kRetainPrev) Line("ps = st;");
    bool sets_p =
        (vector && vop >= kPredSetEPush && vop <= kPredSetGtePush) || (scalar && sop >= kPredSetE && sop <= kPredSetRestore);
    bool sets_a0 = (vector && vop == kMaxA) || (scalar && (sop == kMaxAS || sop == kMaxAFloorS));
    if (sets_p) Line("p = pn;");
    if (sets_a0) Line("a0 = a0n;");
    if (pred) Close();
}

// an export takes the vector result where only its mask is set, the scalar where only the scalar's is, 1 where both are;
// with a relative scalar dest the components neither sets are 0
void Translator::EmitExport(const Alu& a, bool vector, bool scalar) {
    uint32_t d = a.VectorDest();
    std::string target;
    if (!Pixel() && d == kExportPosition) {
        target = "o_pos";
    } else if (!Pixel() && d < kInterpolators) {
        uint32_t slot = opt_.export_map[d] & 15;
        target = branches_ ? F("o%u", slot) : F("o[%u]", slot);
        info_.exports |= 1u << slot;
    } else if (Pixel() && d < kColorTargets) {
        target = branches_ ? F("oC%u", d) : F("oC[%u]", d);
        info_.exports |= 1u << d;
    } else if (Pixel() && d == kExportDepth) {
        info_.writes_depth = true;
        if (a.VectorMask() & 1) Line(a.ScalarMask() & 1 ? "oDepth = 1;" : "oDepth = vt.x;");
        else if (a.ScalarMask() & 1) Line("oDepth = st;");
        return;
    } else {
        if (d >= kMemExportFirst && d <= kMemExportLast) info_.memexport = true;
        return;
    }
    uint32_t vm = vector ? a.VectorMask() : 0;
    uint32_t sm = scalar ? a.ScalarMask() : 0;
    uint32_t zero = a.ScalarDestRel() ? ~(a.VectorMask() | a.ScalarMask()) : 0;
    if (zero == 0 && sm == 0 && vm == 15) {
        Line(F("%s = vt;", target.c_str()));
        return;
    }
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t bit = 1u << i;
        if (zero & bit) Line(F("%s.%c = 0;", target.c_str(), kComp[i]));
        else if (vm & sm & bit) Line(F("%s.%c = 1;", target.c_str(), kComp[i]));
        else if (vm & bit) Line(F("%s.%c = vt.%c;", target.c_str(), kComp[i], kComp[i]));
        else if (sm & bit) Line(F("%s.%c = st;", target.c_str(), kComp[i]));
    }
}

// dst.c = src's selected component per the fetch's 3 bit selects: 0 to 3, 4 and 6 zero, 5 one, 7 leaves it
void Translator::EmitWrite(const std::string& dst, uint32_t swizzle, const char* src) {
    bool pure_src = true;
    bool all_written = true;
    std::string dmask, sswz;
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t s = Bits(swizzle, 3 * i, 3);
        if (s == 7) {
            all_written = false;
        } else if (s < 4) {
            dmask += kComp[i];
            sswz += kComp[s];
        } else {
            pure_src = false;
        }
    }
    if (pure_src) {
        if (dmask.empty()) return;
        if (dmask == "xyzw" && sswz == "xyzw") Line(F("%s = %s;", dst.c_str(), src));
        else if (dmask == "xyzw") Line(F("%s = %s.%s;", dst.c_str(), src, sswz.c_str()));
        else Line(F("%s.%s = %s.%s;", dst.c_str(), dmask.c_str(), src, sswz.c_str()));
        return;
    }
    if (all_written) {
        std::string parts[4];
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t s = Bits(swizzle, 3 * i, 3);
            if (s < 4) parts[i] = F("%s.%c", src, kComp[s]);
            else parts[i] = (s == 5 ? "1" : "0");
        }
        Line(F("%s = float4(%s, %s, %s, %s);", dst.c_str(), parts[0].c_str(), parts[1].c_str(), parts[2].c_str(),
               parts[3].c_str()));
        return;
    }
    for (uint32_t i = 0; i < 4; i++) {
        uint32_t s = Bits(swizzle, 3 * i, 3);
        if (s < 4) Line(F("%s.%c = %s.%c;", dst.c_str(), kComp[i], src, kComp[s]));
        else if (s != 7) Line(F("%s.%c = %u;", dst.c_str(), kComp[i], s == 5 ? 1u : 0u));
    }
}

// r0.x holds the vertex's index until something writes it
void Translator::NoteWrite(uint32_t reg, bool rel, bool x) {
    if (rel || (reg == 0 && x)) index_written_ = true;
}

void Translator::EmitVertexFetch(const Fetch& f, uint32_t address) {
    if (Pixel()) {
        info_.unknown++;
        return;
    }
    bool own_index = f.Src() == 0 && !f.SrcRel() && f.IndexComponent() == 0 && !index_written_;
    if (!own_index) info_.fetch_anywhere = true;
    uint32_t k = uint32_t(info_.fetches.size());
    info_.fetches.push_back({uint16_t(address), uint8_t(f.VertexConst()), uint8_t(f.Dst()), !own_index});
    uses_fv_ = true;
    bool pred = f.Predicated();
    if (pred) Open(f.PredCondition() ? "if (p)" : "if (!p)");
    std::string index = Reg(f.Src(), f.SrcRel()) + "." + kComp[f.IndexComponent()];
    Line(F("fv = VertexFetch(%u, %s);", k, index.c_str()));
    EmitWrite(Reg(f.Dst(), f.DstRel()), f.DstSwizzle(), "fv");
    NoteWrite(f.Dst(), f.DstRel(), Bits(f.DstSwizzle(), 0, 3) != 7);
    if (pred) Close();
}

uint32_t Translator::Binding(const Fetch& f) {
    TextureBinding b;
    b.fetch = uint8_t(f.TextureConst());
    b.dimension = uint8_t(f.Dimension());
    b.mag = uint8_t(f.MagFilter());
    b.min = uint8_t(f.MinFilter());
    b.mip = uint8_t(f.MipFilter());
    b.aniso = uint8_t(f.Aniso());
    auto& list = info_.textures;
    for (uint32_t i = 0; i < list.size(); i++) {
        const TextureBinding& o = list[i];
        if (o.fetch == b.fetch && o.dimension == b.dimension && o.mag == b.mag && o.min == b.min && o.mip == b.mip &&
            o.aniso == b.aniso)
            return i;
    }
    list.push_back(b);
    if (Dxbc()) info_.sampler_slots.push_back(DxbcSampler(b));
    return uint32_t(list.size() - 1);
}

// a slot per texture while they last, then the slot of the first texture of the same fetch constant
uint8_t Translator::DxbcSampler(const TextureBinding& b) const {
    uint32_t i = uint32_t(info_.sampler_slots.size());
    if (i < kDxbcSamplers) return uint8_t(i);
    for (uint32_t k = 0; k < kDxbcSamplers; k++) {
        if (info_.textures[k].fetch == b.fetch) return uint8_t(k);
    }
    return uint8_t(kDxbcSamplers - 1);
}

void Translator::EmitTextureFetch(const Fetch& f) {
    uint32_t op = f.Op();
    NoteWrite(f.Dst(), f.DstRel(), Bits(f.DstSwizzle(), 0, 3) != 7);
    std::string src = Reg(f.Src(), f.SrcRel());
    std::string coord = F("%s.%c%c%c", src.c_str(), kComp[f.CoordComponent(0)], kComp[f.CoordComponent(1)],
                          kComp[f.CoordComponent(2)]);
    Open(f.Predicated() ? (f.PredCondition() ? "if (p)" : "if (!p)") : "");
    Line("float3 tc = " + coord + ";");
    if (op == kSetTexLod) {
        Line("lod = tc.x;");
    } else if (op == kSetGradientsH || op == kSetGradientsV) {
        Line(F("grad_%c = float4(tc, 0);", op == kSetGradientsH ? 'h' : 'v'));
    } else if (op == kGetBorderColorFrac) {
        Line("float4 ft = 0;");
        EmitWrite(Reg(f.Dst(), f.DstRel()), f.DstSwizzle(), "ft");
    } else if (op == kTextureFetch || op == kGetWeights || op == kGetCompTexLod || op == kGetGradients) {
        uint32_t t = Binding(f);
        uint32_t dim = f.Dimension();
        bool cube = dim == kDimCube;
        bool volume = dim == kDim3D && !opt_.flat[t & 31];
        const char* uvt = volume ? "float3" : "float2";
        int32_t ox = f.Offset(0);
        int32_t oy = f.Offset(1);
        int32_t oz = f.Offset(2);
        bool need_size = (op == kGetWeights) || (!cube && (f.Unnormalized() || ox || oy || oz));
        if (need_size) {
            if (volume) Line(F("float3 size; t%u.GetDimensions(size.x, size.y, size.z);", t));
            else Line(F("float2 size; t%u.GetDimensions(size.x, size.y);", t));
        }
        if (cube) Line("float2 uv = tc.xy;");
        else if (dim == kDim1D) Line("float2 uv = float2(tc.x, 0.5);");
        else Line(F("%s uv = tc.%s;", uvt, volume ? "xyz" : "xy"));
        if (f.Unnormalized() && !cube) Line("uv /= size;");
        if (!cube && (ox || oy || oz)) {
            Line(volume ? F("uv += float3(%d, %d, %d) * 0.5 / size;", ox, oy, oz)
                        : F("uv += float2(%d, %d) * 0.5 / size;", ox, oy));
        }
        std::string at = cube ? "CubeDir(tc)" : "uv";
        std::string smp = Sampler(t);
        std::string fetch;
        if (op == kGetWeights) {
            fetch = cube ? "float4(frac((tc.xy - 1) * size - 0.5), 0, 0)"
                         : (volume ? "float4(frac(uv * size - 0.5), 0)" : "float4(frac(uv * size - 0.5), 0, 0)");
        } else if (op == kGetCompTexLod) {
            fetch = Pixel() ? F("float4(t%u.CalculateLevelOfDetail(%s, %s), 0, 0, 0)", t, smp.c_str(), at.c_str())
                            : "(float4)0";
        } else if (op == kGetGradients) {
            fetch = Pixel() ? "float4(ddx(tc.xy), ddy(tc.xy))" : "(float4)0";
        } else if (f.RegisterGradients()) {
            const char* g = cube || volume ? "xyz" : "xy";
            fetch = F("t%u.SampleGrad(%s, %s, grad_h.%s, grad_v.%s)", t, smp.c_str(), at.c_str(), g, g);
        } else if (f.RegisterLod() || !Pixel()) {
            const char* lod = f.RegisterLod() ? "lod + " : "";
            fetch = F("t%u.SampleLevel(%s, %s, %s%g)", t, smp.c_str(), at.c_str(), lod, f.LodBias());
        } else if (f.LodBias() != 0) {
            fetch = F("t%u.SampleBias(%s, %s, %g)", t, smp.c_str(), at.c_str(), f.LodBias());
        } else {
            fetch = F("t%u.Sample(%s, %s)", t, smp.c_str(), at.c_str());
        }
        Line("float4 ft = " + fetch + ";");
        if (Dxbc() && op == kTextureFetch) Line(F("ft = Swizzled(ft, %u);", t));
        bool plane = dim == kDim2D || (dim == kDim3D && opt_.flat[t & 31]);
        bool flagged = Pixel() && plane && !f.Unnormalized() && t < 32 && opt_.tex_flags[t];
        weighted_ = weighted_ || (flagged && op == kGetWeights);
        if (!f.DstRel()) fetched_[f.Dst() & 63] = flagged && op == kTextureFetch ? uint8_t(t + 1) : 0;
        if (flagged && op == kTextureFetch) {
            Line(F("g_tc%u = tc;", t));
            coords_kept_ |= 1u << t;
        }
        std::string fetched = op == kTextureFetch ? Hooks().Fetched(t, opt_.tex_flags[t & 31]) : std::string();
        if (!fetched.empty()) Line(fetched);
        EmitWrite(Reg(f.Dst(), f.DstRel()), f.DstSwizzle(), "ft");
    } else {
        info_.unknown++;
    }
    Close();
}

void Translator::EmitExec(const Cf& cf) {
    uint32_t op = cf.Op();
    bool cond = false;
    if (op == kCfCondExec || op == kCfCondExecEnd || op == kCfCondExecPredClean || op == kCfCondExecPredCleanEnd) {
        Open(F("if (BoolConst(%u) == %s)", cf.BoolIndex(), cf.Condition() ? "true" : "false"));
        cond = true;
    } else if (op == kCfCondPredExec || op == kCfCondPredExecEnd) {
        Open(cf.Condition() ? "if (p)" : "if (!p)");
        cond = true;
    }
    for (uint32_t k = 0; k < cf.Count(); k++) {
        uint32_t at = cf.Address() + k;
        if (size_t(at) * 3 + 3 > dwords_) {
            info_.unknown++;
            break;
        }
        const uint32_t* w = code_ + at * 3;
        if (cf.Serialize() >> (2 * k) & 1) {
            Fetch f{w[0], w[1], w[2]};
            if (f.Op() == kVertexFetch) EmitVertexFetch(f, at);
            else EmitTextureFetch(f);
        } else {
            EmitAlu(Alu{w[0], w[1], w[2]});
        }
    }
    if (cond) Close();
}

// no jumps, calls or loops: the execs in order
void Translator::EmitStraight(const std::vector<Cf>& cfs) {
    for (const Cf& cf : cfs) {
        if (!cf.IsExec()) continue;
        EmitExec(cf);
        if (cf.EndsShader()) return;
    }
}

// a jump, call or loop instruction inside the dispatch loop, the last of its entry point: pc set once, to the target
// where taken and past the branch where not
bool Translator::EmitBranch(const Cf& cf, uint32_t index, uint32_t count) {
    std::string cond = cf.OnPredicate() ? (cf.Condition() ? "p" : "!p")
                                        : F("BoolConst(%u) == %s", cf.BoolIndex(), cf.Condition() ? "true" : "false");
    // not taken: the next entry point, or the shader's end
    auto jump = [&](const std::string& taken, uint32_t target) {
        if (index + 1 < count) {
            Line(F("pc = (%s) ? %u : %u;", taken.c_str(), target, index + 1));
        } else {
            Line(F("if (!(%s)) return;", taken.c_str()));
            Line(F("pc = %u;", target));
        }
    };
    switch (cf.Op()) {
        case kCfCondJmp:
            if (cf.Unconditional()) {
                Line(F("pc = %u;", cf.Target()));
                return true;
            }
            jump(cond, cf.Target());
            return true;
        case kCfCondCall: {
            std::string taken = cf.Unconditional() ? "true" : cond;
            Line(F("if (%s) { calls[sp & 3] = %u; sp++; }", taken.c_str(), index + 1));
            jump(taken, cf.Target());
            return true;
        }
        case kCfReturn:
            Line("if (sp == 0) return;");
            Line("sp--;");
            Line("pc = calls[sp & 3];");
            return true;
        case kCfLoopStart:
            Open("");
            Line(F("uint lc = LoopConst(%u);", cf.LoopId()));
            Line("loop_al[lp & 3] = aL;");
            Line("loop_n[lp & 3] = lc & 255;");
            Line("lp++;");
            Line("aL = int((lc >> 8) & 255);");
            Line("bool skip = (lc & 255) == 0;");
            Line("if (skip) { lp--; aL = loop_al[lp & 3]; }");
            jump("skip", cf.Target());
            Close();
            return true;
        case kCfLoopEnd:
            Open("");
            Line("uint top = (lp - 1) & 3;");
            Line(F("aL += int(LoopConst(%u) << 8) >> 24;", cf.LoopId()));
            Line("loop_n[top]--;");
            Line("bool again = loop_n[top] > 0;");
            Line("if (!again) { aL = loop_al[top]; lp--; }");
            jump("again", cf.Target());
            Close();
            return true;
    }
    return false;
}

// jumps, calls or loops: an if per entry point, pc picks the next; with only forward jumps the ifs in turn reach the
// later ones, else a loop runs the chain again. No switch: FXC fails a write to its selector inside it
void Translator::EmitDispatch(const std::vector<Cf>& cfs) {
    std::vector<uint32_t> labels = {0};
    for (uint32_t i = 0; i < cfs.size(); i++) {
        const Cf& cf = cfs[i];
        if (cf.Branches()) {
            labels.push_back(cf.Target());
            labels.push_back(i + 1);
        }
    }
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    labels.erase(std::remove_if(labels.begin(), labels.end(), [&](uint32_t l) { return l >= cfs.size(); }),
                 labels.end());

    Line("uint pc = 0;");
    Line("uint calls[4] = {0, 0, 0, 0};");
    Line("uint sp = 0;");
    Line("int loop_al[4] = {0, 0, 0, 0};");
    Line("uint loop_n[4] = {0, 0, 0, 0};");
    Line("uint lp = 0;");
    bool looped = false;
    for (uint32_t i = 0; i < cfs.size(); i++) {
        bool forward = cfs[i].Op() == kCfCondJmp && cfs[i].Target() > i;
        looped = looped || (cfs[i].Branches() && !forward);
    }
    if (looped) Open("[loop] for (;;)");
    for (size_t l = 0; l < labels.size(); l++) {
        uint32_t end = l + 1 < labels.size() ? labels[l + 1] : uint32_t(cfs.size());
        Open(F("%sif (pc == %u)", l && looped ? "else " : "", labels[l]));
        bool done = false;
        for (uint32_t i = labels[l]; i < end && !done; i++) {
            const Cf& cf = cfs[i];
            if (cf.IsExec()) {
                EmitExec(cf);
                if (cf.EndsShader()) {
                    Line("return;");
                    done = true;
                }
            } else if (cf.Branches()) {
                done = EmitBranch(cf, i, uint32_t(cfs.size()));
            }
        }
        if (!done) Line(end < cfs.size() ? F("pc = %u;", end) : "return;");
        Close();
    }
    if (!looped) return;
    Line("else return;");
    Close();
}

std::string Translator::LocalDecls() const {
    std::string s;
    std::string f4;
    if (uses_s1_) f4 += (f4.empty() ? "" : ", ") + std::string("a1 = 0");
    if (uses_s2_) f4 += (f4.empty() ? "" : ", ") + std::string("a2 = 0");
    if (uses_s3_) f4 += (f4.empty() ? "" : ", ") + std::string("a3 = 0");
    if (uses_vt_) f4 += (f4.empty() ? "" : ", ") + std::string("vt = 0");
    if (uses_fv_) f4 += (f4.empty() ? "" : ", ") + std::string("fv = 0");
    if (!f4.empty()) s += "    float4 " + f4 + ";\n";
    std::string f1;
    if (uses_sa_) f1 += (f1.empty() ? "" : ", ") + std::string("sa = 0");
    if (uses_sb_) f1 += (f1.empty() ? "" : ", ") + std::string("sb = 0");
    if (uses_st_) f1 += (f1.empty() ? "" : ", ") + std::string("st = 0");
    if (!f1.empty()) s += "    float " + f1 + ";\n";
    return s;
}

std::string Translator::Head() const {
    std::string s;
    if (Dxbc()) s += kDxbcDefines;
    if (uses_consts_) {
        std::string cb = kCbufferConsts;
        if (Spirv() && Pixel()) cb.replace(cb.find("register(b0)"), 12, F("register(b%u)", kSpirvPixelFloats));
        s += cb;
    }
    if (uses_bool_const_ || uses_loop_const_) s += kCbufferFlow;
    s += kCbufferDrawHead + Hooks().Constants() + kCbufferDrawTail;
    if (Dxbc() && uses_swizzled_) s += kDxbcSwizzles;

    if (branches_) {
        if (reg_rel_) {
            s += "static float4 r[64];\n";
        } else {
            for (uint32_t i = 0; i < 64; i++) {
                if (reg_used_ >> i & 1) s += F("static float4 r%u;\n", i);
            }
        }
        if (Pixel()) {
            s += "static float4 oC0 = 0, oC1 = 0, oC2 = 0, oC3 = 0;\n";
            if (info_.writes_depth) s += "static float oDepth = 0;\n";
        } else {
            s += "static float4 o_pos = 0;\n";
            for (uint32_t i = 0; i < kInterpolators; i++) {
                if (info_.exports >> i & 1) s += F("static float4 o%u = 0;\n", i);
            }
        }
    }
    if (reads_ps_) s += "static float ps;\n";
    if (uses_p_) s += "static bool p;\n";
    if (writes_p_) s += "static bool pn;\n";
    if (uses_a0_) s += "static int a0;\n";
    if (writes_a0_) s += "static int a0n;\n";
    if (uses_aL_) s += "static int aL;\n";
    if (uses_lod_) s += "static float lod;\n";
    if (uses_grad_) s += "static float4 grad_h;\nstatic float4 grad_v;\n";
    if (uses_fltmax_) s += "static const float kFltMax = 3.402823466e38;\n";

    if (uses_bool_const_) s += "bool BoolConst(uint i) { return ((g_bools[i >> 7][(i >> 5) & 3] >> (i & 31)) & 1) != 0; }\n";
    if (uses_loop_const_) s += "uint LoopConst(uint i) { return g_loops[i >> 2][i & 3]; }\n";

    if (uses_xdot4_) {
        s += "float xdot4(float4 a, float4 b) { float4 m = select(or(a == 0, b == 0), (float4)0, a * b); return m.x + m.y + m.z + m.w; }\n";
    }
    if (uses_xdot3_) {
        s += "float xdot3(float4 a, float4 b) { float4 m = select(or(a == 0, b == 0), (float4)0, a * b); return m.x + m.y + m.z; }\n";
    }
    if (uses_xdot2_) {
        s += "float xdot2(float4 a, float4 b) { float4 m = select(or(a == 0, b == 0), (float4)0, a * b); return m.x + m.y; }\n";
    }
    if (uses_addr_) s += "int AddressReg(float v) { return clamp(int(floor(v + 0.5)), -256, 255); }\n";
    if (uses_cube_) {
        s += R"(float4 Cube(float4 s1) {
    float3 v = float3(s1.z, s1.w, s1.x);
    float3 m = abs(v);
    if (m.z >= m.x && m.z >= m.y) return float4(-v.y, v.z < 0 ? -v.x : v.x, 2 * v.z, v.z < 0 ? 5 : 4);
    if (m.y >= m.x) return float4(v.y < 0 ? -v.z : v.z, v.x, 2 * v.y, v.y < 0 ? 3 : 2);
    return float4(-v.y, v.x < 0 ? v.z : -v.z, 2 * v.x, v.x < 0 ? 1 : 0);
}
)";
    }
    if (uses_cubedir_) {
        s += R"(float3 CubeDir(float3 c) {
    float s = c.x * 2 - 3;
    float t = c.y * 2 - 3;
    switch (uint(c.z)) {
        case 0: return float3(1, -t, -s);
        case 1: return float3(-1, -t, s);
        case 2: return float3(s, 1, t);
        case 3: return float3(s, -1, -t);
        case 4: return float3(s, -t, 1);
        default: return float3(-s, -t, -1);
    }
}
)";
    }
    if (!Pixel() && uses_vfetch_) {
        std::string vf = kVertexFetchHelpers;
        if (Dxbc()) vf.replace(vf.find("t0, space1"), 10, F("t%u", kDxbcVertexSlot));
        if (Spirv()) vf.replace(vf.find("t0, space1"), 10, "t0");
        s += vf;
    }
    if (uses_pred_push_) {
        s += "float4 PredPush(bool c, bool zero, float4 s1) { pn = c; return zero ? (float4)0 : (s1.x + 1).xxxx; }\n";
    }
    if (uses_pred_set_) s += "float PredSet(bool c) { pn = c; return c ? 0 : 1; }\n";
    if (uses_pred_inv_) s += "float PredSetInv(float a) { pn = a == 1; return pn ? 0 : (a == 0 ? 1 : a); }\n";
    if (uses_pred_pop_) s += "float PredSetPop(float a) { float v = a - 1; pn = v <= 0; return pn ? 0 : v; }\n";
    if (uses_pred_clr_) s += "float PredSetClr() { pn = false; return kFltMax; }\n";
    if (uses_pred_restore_) s += "float PredSetRestore(float a) { pn = a == 0; return pn ? 0 : a; }\n";
    if (uses_maxa_) s += "float4 MaxA(float4 s1, float4 s2) { a0n = AddressReg(s1.w); return max(s1, s2); }\n";
    if (uses_maxas_) {
        s += "float MaxAS(float a, float b, bool floor_only) { a0n = floor_only ? clamp(int(floor(a)), -256, 255) : AddressReg(a); return max(a, b); }\n";
    }
    if (uses_ff_) s += "float Ff(float v) { return isinf(v) ? 0 : v; }\n";
    if (uses_mulprev2_) {
        s += "float MulPrev2(float a, float b) { bool bad = ps == -kFltMax || isinf(ps) || isnan(ps) || isinf(b) || isnan(b) || b <= 0; return bad ? -kFltMax : ((a == 0 || ps == 0) ? 0 : a * ps); }\n";
    }
    if (uses_kill_) {
        s += Pixel() ? "float Kill(bool c) { if (c) discard; return c ? 1 : 0; }\n"
                     : "float Kill(bool c) { return c ? 1 : 0; }\n";
    }
    if (opt_.sampler_heap && !info_.textures.empty()) {
        s += F("SamplerState g_samplers[%u] : register(s0, space1);\n", kSamplerHeapSlots);
    }
    for (uint32_t i = 0; i < 32; i++) {
        if (coords_kept_ >> i & 1) s += F("static float3 g_tc%u;\n", i);
    }
    if (hooked_) s += "static float2 g_pixel;\n" + Hooks().Helpers();
    for (uint32_t i = 0; i < info_.textures.size(); i++) {
        static const char* kTypes[4] = {"Texture2D", "Texture2D", "Texture3D", "TextureCube"};
        uint32_t dim = opt_.flat[i & 31] ? kDim2D : info_.textures[i].dimension & 3;
        s += F("%s<float4> t%u : register(%s);\n", kTypes[dim], i, Slot('t', i).c_str());
        bool slot_owner = !Dxbc() || info_.sampler_slots[i] == i;
        if (!opt_.sampler_heap && slot_owner) s += F("SamplerState s%u : register(%s);\n", i, Slot('s', i).c_str());
    }
    return s;
}

std::string Translator::Entry() const {
    if (!Pixel()) {
        std::string s = R"(
struct VOut {
    float4 pos : SV_Position;
    float4 o[16] : TEXCOORD0;
    float4 clip0 : SV_ClipDistance0;
    float2 clip1 : SV_ClipDistance1;
};

VOut main(uint id : SV_VertexID) {
)";
        if (!branches_) {
            if (reg_rel_) {
                s += "    float4 r[64] = (float4[64])0;\n";
            } else {
                for (uint32_t i = 0; i < 64; i++) {
                    if (reg_used_ >> i & 1) s += F("    float4 r%u = (float4)0;\n", i);
                }
            }
            s += "    float4 o_pos = (float4)0;\n";
            s += "    float4 o[16] = (float4[16])0;\n";
            s += LocalDecls();
        }
        s += F("    %s.x = float(int(id) + g_base_vertex);\n", Reg(0, false).c_str());
        if (branches_) s += "    Run();\n";
        else s += body_;
        s += "    float4 pos = o_pos;\n" + Hooks().Position() + R"(    // VTX_W0_FMT clear: w is given as 1/w
    if (!(g_vtx_fmt & 4)) pos.w = 1 / pos.w;
    if ((g_vtx_fmt & 1) && (pos.w == 0 || !isfinite(pos.w))) pos.w = 1;
    // xy and z given already divided by w go back to clip space so the host's divide returns them
    if (g_vtx_fmt & 1) pos.xy *= pos.w;
    if (g_vtx_fmt & 2) pos.z *= pos.w;
    VOut v;
    v.clip0 = float4(dot(pos, g_clip[0]), dot(pos, g_clip[1]), dot(pos, g_clip[2]), dot(pos, g_clip[3]));
    v.clip1 = float2(dot(pos, g_clip[4]), dot(pos, g_clip[5]));
    pos.xyz = pos.xyz * g_ndc_scale.xyz + g_ndc_offset.xyz * pos.w;
    // depth stored reversed
    pos.z = pos.w - pos.z;
    v.pos = pos;
)";
        if (branches_) {
            s += "    v.o = (float4[16])0;\n";
            for (uint32_t i = 0; i < kInterpolators; i++) {
                if (info_.exports >> i & 1) s += F("    v.o[%u] = o%u;\n", i, i);
            }
        } else {
            s += "    v.o = o;\n";
        }
        s += "    return v;\n}\n";
        return s;
    }
    std::string s = R"(
struct PIn {
    float4 pos : SV_Position;
    float4 v[16] : TEXCOORD0;
    bool front : SV_IsFrontFace;
};

struct POut {
)";
    for (uint32_t i = 0; i < kColorTargets; i++) {
        if (info_.exports >> i & 1) s += F("    float4 c%u : SV_Target%u;\n", i, i);
    }
    if (info_.writes_depth) s += "    float depth : SV_Depth;\n";
    if (!info_.exports && !info_.writes_depth) s += "    float4 c0 : SV_Target0;\n";
    s += "};\n\nPOut main(PIn i) {\n";
    if (!branches_) {
        if (reg_rel_) {
            s += "    float4 r[64] = (float4[64])0;\n";
        } else {
            for (uint32_t k = 0; k < 64; k++) {
                if (reg_used_ >> k & 1) s += F("    float4 r%u = (float4)0;\n", k);
            }
        }
        s += "    float4 oC[4] = (float4[4])0;\n";
        if (info_.writes_depth) s += "    float oDepth = 0;\n";
        s += LocalDecls();
    }
    if (reg_rel_) {
        s += "    [unroll] for (uint k = 0; k < 16; k++) r[k] = i.v[k];\n";
        s += "    if (g_input_shift != 0) {\n";
        s += "        [unroll] for (uint k = 0; k < 16; k++) r[k] -= (ddx_fine(i.v[k]) + ddy_fine(i.v[k])) * g_input_shift;\n";
        s += "    }\n";
    } else {
        uint32_t interp_mask = uint32_t(reg_used_ & 0xFFFFu);
        if (opt_.vpos_reg >= 0 && opt_.vpos_reg < 16) interp_mask &= ~(1u << opt_.vpos_reg);
        for (uint32_t k = 0; k < 16; k++) {
            if (interp_mask >> k & 1) s += F("    r%u = i.v[%u];\n", k, k);
        }
        if (interp_mask) {
            s += "    if (g_input_shift != 0) {\n";
            for (uint32_t k = 0; k < 16; k++) {
                if (interp_mask >> k & 1) {
                    s += F("        r%u -= (ddx_fine(i.v[%u]) + ddy_fine(i.v[%u])) * g_input_shift;\n", k, k, k);
                }
            }
            s += "    }\n";
        }
    }
    // VPOS as whole pixels, VFACE in the sign of x as the console hands them over
    if (opt_.vpos_reg >= 0) {
        s += "    float2 vpos = floor(i.pos.xy * g_vpos_scale);\n";
        s += F("    %s = float4(i.front ? vpos.x : -vpos.x, vpos.y, 0, 0);\n",
               Reg(uint32_t(opt_.vpos_reg & 63), false).c_str());
    }
    if (hooked_) s += "    g_pixel = i.pos.xy;\n";
    if (branches_) {
        s += "    Run();\n";
        s += "    float4 oC[4] = {oC0, oC1, oC2, oC3};\n";
    } else {
        s += body_;
    }
    s += Hooks().Output();
    if (opt_.alpha_test) {
        s += R"(    float a = oC[0].a;
    bool shown = true;
    switch (g_alpha_func) {
        case 0: shown = false; break;
        case 1: shown = a < g_alpha_ref; break;
        case 2: shown = a == g_alpha_ref; break;
        case 3: shown = a <= g_alpha_ref; break;
        case 4: shown = a > g_alpha_ref; break;
        case 5: shown = a != g_alpha_ref; break;
        case 6: shown = a >= g_alpha_ref; break;
    }
    if (!shown) discard;
)";
    }
    s += "    POut o;\n";
    for (uint32_t i = 0; i < kColorTargets; i++) {
        if (info_.exports >> i & 1) s += F("    o.c%u = oC[%u];\n", i, i);
    }
    if (info_.writes_depth) s += "    o.depth = 1 - oDepth;\n";
    if (!info_.exports && !info_.writes_depth) s += "    o.c0 = 0;\n";
    s += "    return o;\n}\n";
    return s;
}

std::string Translator::Translate() {
    std::vector<Cf> cfs = ParseControlFlow(code_, dwords_);
    Scan(cfs);
    indent_ = 1;
    if (branches_) EmitDispatch(cfs);
    else EmitStraight(cfs);
    info_.kills = uses_kill_;
    if (branches_) return Head() + "\nvoid Run() {\n" + LocalDecls() + body_ + "}\n" + Entry();
    return Head() + Entry();
}

}  // namespace

std::string TranslateShader(ShaderStage stage, const uint32_t* code, size_t dwords, const ShaderOptions& opt,
                            ShaderInfo& info, ShaderTarget target) {
    info = {};
    return Translator(stage, code, dwords, opt, info, target).Translate();
}

FirstFetch FindFirstFetch(const uint32_t* code, size_t dwords) {
    for (const Cf& cf : ParseControlFlow(code, dwords)) {
        if (cf.Branches()) return {};
        if (!cf.IsExec()) continue;
        bool plain = cf.Op() == kCfExec || cf.Op() == kCfExecEnd;
        if (!plain || !cf.Count() || !(cf.Serialize() & 1) || size_t(cf.Address()) * 3 + 3 > dwords) return {};
        const uint32_t* w = code + cf.Address() * 3;
        Fetch f{w[0], w[1], w[2]};
        bool interpolated = f.Src() < kInterpolators && !f.SrcRel();
        bool plain_2d = f.Dimension() == kDim2D && !f.Unnormalized() && !f.Predicated();
        if (f.Op() != kTextureFetch || !interpolated || !plain_2d) return {};
        return {int8_t(f.Src()), uint8_t(f.CoordComponent(0)), uint8_t(f.CoordComponent(1))};
    }
    return {};
}

}  // namespace gpu
