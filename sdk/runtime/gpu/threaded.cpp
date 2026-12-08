// The title's thread records what it draws and a render thread runs it on the renderer, one frame in flight as the
// console's back buffer allows. A draw's indices and vertices are read when it runs where fences keep them, copied when
// the title waits on a fence before then, else copied as recorded since the title may rewrite them at once; its
// registers and constants travel as the blocks that changed; textures are read when drawn. The renderer is swapped
// at a present with nothing left to run, when the setting names another or the GPU was lost.
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <immintrin.h>

#include "app/app.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/prof.h"
#include "gpu/xenos_format.h"
#include "kernel/kernel.h"

namespace gpu {

namespace {

// State's banks
constexpr size_t kConstBytes = 512 * 16;
constexpr size_t kBoolBytes = 8 * 4;
constexpr size_t kLoopBytes = 32 * 4;
constexpr size_t kFetchBytes = 32 * 6 * 4;

constexpr uint64_t kNotEnded = UINT64_MAX;
// a renderer leaving answers its queries within this, and counts the rest as all seen
constexpr std::chrono::seconds kAnswerWait{1};
constexpr uint32_t kAllSeen = 1u << 24;  // more samples than any title target holds

// a State's banks in one place: regs, then the four from guest memory; they travel as the blocks that changed
enum : uint32_t { kRegs, kConsts, kBools, kLoops, kFetch, kBankCount };
constexpr uint32_t kRegBytes = sizeof(State::regs);
constexpr uint32_t kBankBytes[kBankCount] = {kRegBytes, kConstBytes, kBoolBytes, kLoopBytes, kFetchBytes};
constexpr uint32_t kBankAt[kBankCount] = {0, kRegBytes, kRegBytes + kConstBytes, kRegBytes + kConstBytes + kBoolBytes,
                                          kRegBytes + kConstBytes + kBoolBytes + kLoopBytes};
constexpr uint32_t kBankTotal = kBankAt[kFetch] + kFetchBytes;
constexpr uint32_t kBlock = 32;
static_assert(kBankTotal <= UINT16_MAX && kBoolBytes % kBlock == 0 && kRegBytes == 128 * kBlock);
static_assert(kConstBytes == 256 * kBlock && kFetchBytes <= 64 * kBlock);
static_assert(std::is_trivially_copyable_v<State> && offsetof(State, regs) == 0);

constexpr uint64_t kNoConstants[4] = {};  // clears and resolves read none
constexpr uint64_t kNoFetches[1] = {};
constexpr uint32_t kFetchConstBytes = 6 * 4;

struct Change {
    uint16_t at;  // in the banks
    uint8_t bytes[kBlock];
};

// draws, clears and signals go to the render thread this many at a time; every other command at once
constexpr size_t kWakeBatch = 32;
constexpr size_t kRunBatch = 32;  // commands the render thread takes per lock
constexpr size_t kBatchDraws = 512;  // draws in a row it takes past that for a renderer recording them side by side
constexpr uint32_t kSpins = 4096;  // pauses before a fence wait yields, about what a batch takes
constexpr double kTitleRate = 60;  // the title steps its game once a vertical blank
constexpr double kTitleFrame = 1.0 / kTitleRate;
constexpr double kLeastRate = 1.25 * kTitleRate;  // below it too few game frames get a second run to be worth it
constexpr double kMostRate = 360;
constexpr uint32_t kMostPresents = 6;  // a game frame
constexpr uint32_t kZEnable = 1u << 1;  // RB_DEPTHCONTROL
constexpr uint32_t kLeastSuspend = 120;  // frames frame interpolation stays off after running slow, doubling each time
constexpr uint32_t kMostSuspend = 480;
constexpr double kMostRatio = 16;

enum class Op { Draw, Clear, Resolve, Copy, Present, BeginQuery, EndQuery, Poll, Signal, Job };

struct Command {
    Op op = Op::Draw;
    uint64_t seq = 0;
    State state;                  // all but regs and the banks
    uint32_t banks = 0;           // bit per bank the state has
    std::vector<Change> changes;  // the banks' blocks that differ from the command before
    DrawArgs draw;
    std::vector<StreamFetch> streams;
    std::vector<uint8_t> data;  // indices, then each stream's vertices
    ResolveArgs resolve;
    CopyArgs copy;
    uint32_t flags = 0;
    float color[4] = {};
    float z = 1;
    uint32_t stencil = 0;
    Rect rect{};
    bool has_rect = false;
    uint32_t front[6] = {};
    uint32_t query = 0;
    uint64_t ended = 0;  // Poll: the EndQuery it asks about
    uint32_t* where = nullptr;  // Signal
    uint32_t value = 0;
    std::function<void(Backend&, uint64_t)> job;
};

// State's fields after regs
void CopyRest(const State& from, State& to) {
    constexpr size_t kAt = sizeof(State::regs);
    const uint8_t* rest = reinterpret_cast<const uint8_t*>(&from) + kAt;
    std::memcpy(reinterpret_cast<uint8_t*>(&to) + kAt, rest, sizeof(State) - kAt);
}

const uint8_t* Bank(const State& s, uint32_t b) {
    const uint8_t* regs = reinterpret_cast<const uint8_t*>(s.regs);
    const uint8_t* from[kBankCount] = {regs, s.consts, s.bools, s.loops, s.fetch};
    return from[b];
}

// the banks of a State in one place, as each side of the queue last saw them
class Banks {
public:
    // the title's side: s's blocks that differ from the last recorded, kept as the new last; of the float constants
    // and fetch constants only the blocks in consts (a bit each, vertex then pixel) and fetches, as the renderer reads
    // only what the shaders read
    void Record(const State& s, Command& c, const uint64_t (&consts)[4], const uint64_t (&fetches)[1]) {
        CopyRest(s, c.state);
        c.banks |= 1u << kRegs;
        // recorded last, s left its unchanged blocks as they are here
        const uint64_t(&regs)[2] = &s == last_ ? s.changed_regs : s.kept_regs;
        last_ = &s;
        TakeBlocks(Bank(s, kRegs), kBankAt[kRegs], regs, c);
        for (uint32_t b = kConsts; b < kBankCount; b++) {
            const uint8_t* from = Bank(s, b);
            if (!from) continue;
            c.banks |= 1u << b;
            if (b == kConsts) {
                TakeBlocks(from, kBankAt[b], consts, c);
                continue;
            }
            if (b == kFetch) {
                TakeBlocks(from, kBankAt[b], fetches, c);
                continue;
            }
            if (std::memcmp(from, bytes_ + kBankAt[b], kBankBytes[b]) == 0) continue;
            for (uint32_t i = 0; i < kBankBytes[b]; i += kBlock) Take(from + i, kBankAt[b] + i, c);
        }
    }
    // the render thread's side: c's changes applied, its state in s with the banks pointing here
    void Apply(const Command& c, State& s) {
        // s is the state the command before left: of its registers only the changed blocks are copied
        uint8_t* regs = reinterpret_cast<uint8_t*>(s.regs);
        for (const Change& ch : c.changes) {
            std::memcpy(bytes_ + ch.at, ch.bytes, kBlock);
            if (ch.at < sizeof(s.regs)) std::memcpy(regs + ch.at, ch.bytes, kBlock);
        }
        CopyRest(c.state, s);
        const uint8_t** to[kBankCount] = {nullptr, &s.consts, &s.bools, &s.loops, &s.fetch};
        for (uint32_t b = kConsts; b < kBankCount; b++) {
            bool carried = c.banks >> b & 1;
            *to[b] = carried ? bytes_ + kBankAt[b] : nullptr;
        }
    }

private:
    // the blocks of a bank with their bit set in mask
    template <size_t N>
    void TakeBlocks(const uint8_t* from, uint32_t bank_at, const uint64_t (&mask)[N], Command& c) {
        for (uint32_t w = 0; w < N; w++) {
            // a whole span read, as a relative read takes them, mostly matches: one compare first
            uint32_t span = w * 64 * kBlock;
            if (mask[w] == ~0ull && std::memcmp(from + span, bytes_ + bank_at + span, 64 * kBlock) == 0) continue;
            for (uint64_t m = mask[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                Take(from + at, bank_at + at, c);
            }
        }
    }
    // the block at in the banks, when it differs from the last recorded
    void Take(const uint8_t* from, uint32_t at, Command& c) {
        uint8_t* last = bytes_ + at;
        if (std::memcmp(from, last, kBlock) == 0) return;
        std::memcpy(last, from, kBlock);
        Change& ch = c.changes.emplace_back();
        ch.at = uint16_t(at);
        std::memcpy(ch.bytes, last, kBlock);
    }

    alignas(64) uint8_t bytes_[kBankTotal] = {};
    const State* last_ = nullptr;  // the State recorded last
};

// the fetch bank's blocks holding the texture fetch constants a shader samples
void AddFetchBlocks(const ShaderInfo& info, uint64_t& blocks) {
    for (const TextureBinding& t : info.textures) {
        uint32_t first = t.fetch * kFetchConstBytes;
        for (uint32_t b = first / kBlock; b <= (first + kFetchConstBytes - 1) / kBlock; b++) blocks |= 1ull << b;
    }
}

// a 32 bit index in host order; the swaps of xenos::SwapEndian, inline
uint32_t SwapIndex32(uint32_t v, xenos::Endian e) {
    switch (e) {
        case xenos::Endian::Swap8In16: return (v & 0xFF00FF00u) >> 8 | (v & 0x00FF00FFu) << 8;
        case xenos::Endian::Swap8In32: return __builtin_bswap32(v);
        case xenos::Endian::Swap16In32: return v >> 16 | v << 16;
        default: return v;
    }
}

// the vertices a draw reads, strip cuts left out; false for none
bool VertexRange(const DrawArgs& a, int64_t& low, int64_t& high) {
    if (!a.indices) {
        low = a.start;
        high = int64_t(a.start) + a.count;
        return a.count != 0;
    }
    uint32_t min = UINT32_MAX;
    uint32_t max = 0;
    auto take = [&](uint32_t v) {
        if (v == 0xFFFF || v == 0xFFFFFFFF) return;
        min = std::min(min, v);
        max = std::max(max, v);
    };
    xenos::Endian e = xenos::Endian(a.index_endian);
    if (a.index32) {
        for (uint32_t i = 0; i < a.count; i++) {
            uint32_t v;
            std::memcpy(&v, a.indices + i * 4, 4);
            take(SwapIndex32(v, e));
        }
    } else {
        // of the swaps only 8 in 16 stays within a 16 bit index; a cut (0xFFFF) never lowers the minimum and counts
        // as 0 for the maximum, which keeps the loop free of branches
        bool swap = e == xenos::Endian::Swap8In16;
        uint16_t lo = 0xFFFF;
        uint16_t hi = 0;
        for (uint32_t i = 0; i < a.count; i++) {
            uint16_t v;
            std::memcpy(&v, a.indices + i * 2, 2);
            v = swap ? __builtin_bswap16(v) : v;
            lo = std::min(lo, v);
            hi = std::max(hi, uint16_t(v == 0xFFFF ? 0 : v));
        }
        min = lo;
        max = hi;
    }
    low = int64_t(min) + a.base_vertex;
    high = int64_t(max) + a.base_vertex + 1;
    return min <= max;
}

// the bytes of each stream the draw reads, once per stream and stride
void CopyDraw(const DrawArgs& a, size_t stream_count, bool whole, Command& c) {
    c.draw = a;
    c.streams.assign(a.streams, a.streams + (a.streams ? stream_count : 0));
    c.draw.streams = c.streams.empty() ? nullptr : c.streams.data();
    // read as the draw runs, before the render thread signals a fence past it
    if (a.fenced) return;
    int64_t low = 0;
    int64_t high = UINT32_MAX;
    // a shader computing its fetch indices may read any vertex of a stream
    bool any = whole || VertexRange(a, low, high);
    size_t index_bytes = a.indices ? size_t(a.count) * (a.index32 ? 4 : 2) : 0;

    // a draw has a few streams: a linear search, in memory kept from draw to draw
    struct Span {
        const uint8_t* data;
        uint32_t stride;
        uint32_t first, end;
        size_t at;
    };
    static thread_local std::vector<Span> spans;
    spans.clear();
    auto find = [&](const StreamFetch& sf) {
        uint32_t stride = std::max(sf.fetch.stride, 4u);
        auto same = [&](const Span& p) { return p.data == sf.data && p.stride == stride; };
        return std::find_if(spans.begin(), spans.end(), same);
    };
    size_t total = index_bytes;
    for (const StreamFetch& sf : c.streams) {
        uint32_t stride = std::max(sf.fetch.stride, 4u);
        if (find(sf) != spans.end()) continue;
        Span& span = spans.emplace_back();
        uint64_t first = std::max<uint64_t>(uint64_t(std::max<int64_t>(low, 0)) * stride, sf.first);
        uint64_t end = std::min<uint64_t>(uint64_t(std::max<int64_t>(high, 0)) * stride, sf.size);
        if (!sf.data || !any || end <= first) first = end = sf.first;
        span = {sf.data, stride, uint32_t(first), uint32_t(end), total};
        total += end - first;
    }

    c.data.resize(total);
    if (index_bytes) {
        std::memcpy(c.data.data(), a.indices, index_bytes);
        c.draw.indices = c.data.data();
    }
    for (StreamFetch& sf : c.streams) {
        const Span& span = *find(sf);
        uint8_t* to = c.data.data() + span.at;
        if (span.end > span.first) std::memcpy(to, sf.data + (span.first - sf.first), span.end - span.first);
        sf.data = to;
        sf.first = span.first;
        sf.size = span.end;
    }
}

// the 32 byte blocks of mask, a bit each, from one bank into another
void CopyBlocks(const uint8_t* from, uint8_t* to, const uint64_t (&mask)[4]) {
    for (uint32_t w = 0; w < 4; w++) {
        for (uint64_t m = mask[w]; m;) {
            uint32_t first = uint32_t(std::countr_zero(m));
            uint32_t run = uint32_t(std::countr_one(m >> first));
            uint32_t at = (w * 64 + first) * kBlock;
            std::memcpy(to + at, from + at, run * kBlock);
            m = first + run < 64 ? m & (~0ull << (first + run)) : 0;
        }
    }
}

// a queued draw's buffers copied into it, as for a draw whose buffers the title may rewrite at once
void Detach(Command& c, bool whole) {
    static thread_local std::vector<StreamFetch> streams;
    streams = c.streams;
    DrawArgs a = c.draw;
    a.streams = streams.empty() ? nullptr : streams.data();
    a.fenced = false;
    CopyDraw(a, streams.size(), whole, c);
}

// a big endian fence stored at where, unless a later one is there already
void PassFence(uint32_t* where, uint32_t value) {
    std::atomic_ref<uint32_t> at(*where);
    uint32_t now = at.load(std::memory_order_relaxed);
    auto later = [&] { return int32_t(__builtin_bswap32(value) - __builtin_bswap32(now)) > 0; };
    while (later() && !at.compare_exchange_weak(now, value, std::memory_order_release)) {
    }
}

class ThreadedBackend final : public Backend {
public:
    explicit ThreadedBackend(app::Renderer renderer) : renderer_(renderer) {
        std::fill(std::begin(answered_), std::end(answered_), kNotEnded);
        std::fill(std::begin(polled_), std::end(polled_), kNotEnded);
    }
    ~ThreadedBackend() override {
        {
            std::lock_guard lock(queue_lock_);
            stop_ = true;
        }
        ready_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    bool Init(uint32_t width, uint32_t height) override {
        width_ = width;
        height_ = height;
        LogSupport();
        if (!Start(renderer_) && !StartOther(renderer_)) return false;
        thread_ = std::thread([this] {
            kernel::UseHostCores();
            Run();
        });
        return true;
    }
    void Adopt(Shader& s, const std::string& hlsl) override { inner_->Adopt(s, hlsl); }

    void Draw(const State& s, const DrawArgs& a) override {
        if (!s.vs) return;
        std::unique_ptr<Command> c = New(Op::Draw);
        const ShaderInfo& vs = inner_->Info(s.vs);
        uint64_t consts[4] = {vs.constants[0], vs.constants[1]};
        uint64_t fetches[1] = {};
        AddFetchBlocks(vs, fetches[0]);
        if (s.ps) {
            const ShaderInfo& ps = inner_->Info(s.ps);
            consts[2] = ps.constants[0];
            consts[3] = ps.constants[1];
            AddFetchBlocks(ps, fetches[0]);
        }
        recorded_banks_.Record(s, *c, consts, fetches);
        CopyDraw(a, vs.fetches.size(), vs.fetch_anywhere, *c);
        Push(std::move(c));
    }
    void Clear(const State& s, uint32_t flags, const float color[4], float z, uint32_t stencil,
               const Rect* rect) override {
        std::unique_ptr<Command> c = New(Op::Clear);
        recorded_banks_.Record(s, *c, kNoConstants, kNoFetches);
        c->flags = flags;
        std::memcpy(c->color, color, sizeof(c->color));
        c->z = z;
        c->stencil = stencil;
        c->has_rect = rect != nullptr;
        if (rect) c->rect = *rect;
        Push(std::move(c));
    }
    void Resolve(const State& s, const ResolveArgs& r) override {
        std::unique_ptr<Command> c = New(Op::Resolve);
        recorded_banks_.Record(s, *c, kNoConstants, kNoFetches);
        c->resolve = r;
        Push(std::move(c));
    }
    void Copy(const CopyArgs& a) override {
        std::unique_ptr<Command> c = New(Op::Copy);
        c->copy = a;
        Push(std::move(c));
    }
    void Present(const uint32_t front[6]) override {
        std::unique_ptr<Command> c = New(Op::Present);
        std::memcpy(c->front, front, sizeof(c->front));
        Push(std::move(c));
        {
            std::unique_lock lock(queue_lock_);
            queued_presents_++;
            presented_.wait(lock, [&] { return presents_ + 1 >= queued_presents_; });
        }
        if (inner_->Lost()) {
            Recover();
        } else if (Renderer(app::Get().renderer) != renderer_) {
            Swap();
        }
    }
    void SetGamma(const uint16_t* ramp) override {
        constexpr size_t kEntries = 3 * 256;
        ramp_.assign(ramp, ramp + kEntries);
        Run([ramp = ramp_](Backend& b, uint64_t) { b.SetGamma(ramp.data()); });
    }
    void BeginQuery(uint32_t query) override {
        {
            std::lock_guard lock(queue_lock_);
            uint32_t slot = query % kQuerySlots;
            ended_[slot] = kNotEnded;
            open_[slot] = true;
            queries_[slot] = query;
            carried_[slot] = 0;
        }
        std::unique_ptr<Command> c = New(Op::BeginQuery);
        c->query = query;
        Push(std::move(c));
    }
    void EndQuery(uint32_t query) override {
        std::unique_ptr<Command> c = New(Op::EndQuery);
        c->query = query;
        uint64_t seq = Push(std::move(c));
        std::lock_guard lock(queue_lock_);
        ended_[query % kQuerySlots] = seq;
        open_[query % kQuerySlots] = false;
    }
    // pending until the render thread answered a poll of the ended query, which the title queues and never waits on
    bool QueryResult(uint32_t query, uint32_t& samples) override {
        uint32_t slot = query % kQuerySlots;
        uint64_t ended;
        {
            std::lock_guard lock(queue_lock_);
            ended = ended_[slot];
            if (ended > ran_) return false;
            if (answered_[slot] == ended) {
                samples = answers_[slot];
                return true;
            }
            if (polled_[slot] == ended) return false;
            polled_[slot] = ended;
        }
        std::unique_ptr<Command> c = New(Op::Poll);
        c->query = query;
        c->ended = ended;
        Push(std::move(c));
        return false;
    }
    void Signal(uint32_t* where, uint32_t value) override {
        std::unique_ptr<Command> c = New(Op::Signal);
        c->where = where;
        c->value = value;
        {
            std::lock_guard lock(queue_lock_);
            signal_where_ = where;
            signal_value_ = value;
        }
        Push(std::move(c));
    }
    void Run(std::function<void(Backend&, uint64_t)> job) override {
        std::unique_ptr<Command> c = New(Op::Job);
        c->job = std::move(job);
        Push(std::move(c));
    }
    // queued draws copy what they read now, so the title never waits on the render thread behind it; a queued job
    // can't, so it is waited for
    void PassSignals() override {
        uint32_t* where;
        uint32_t value;
        uint64_t reading;
        Flush();
        {
            std::lock_guard lock(queue_lock_);
            if (!signal_where_) return;
            uint64_t job = 0;
            for (std::unique_ptr<Command>& c : queue_) {
                if (c->op == Op::Draw && c->draw.fenced) Detach(*c, c->state.vs->info.fetch_anywhere);
                if (c->op == Op::Job) job = c->seq;
            }
            where = signal_where_;
            value = signal_value_;
            reading = std::max(reading_, job);
        }
        // the running batch ends sooner than a sleep and its wake would
        for (uint32_t spins = 0; ran_.load(std::memory_order_acquire) < reading; spins++) {
            if (spins < kSpins) {
                _mm_pause();
            } else {
                std::this_thread::yield();
            }
        }
        fences_.fetch_add(1, std::memory_order_release);
        PassFence(where, value);
    }

private:
    // inner_ made and started, given every shader and the open queries; on the title's thread with the render thread
    // idle
    bool Start(app::Renderer r) {
        inner_ = CreateRenderer(r);
        if (!inner_ || !inner_->Init(width_, height_)) {
            LOGE("Renderer: %s could not be started", app::RendererName(r));
            inner_.reset();
            return false;
        }
        renderer_ = r;
        LOGR("Renderer: %s", app::RendererName(r));
        ForEachShader([&](Shader& s, const std::string& hlsl) { inner_->Adopt(s, hlsl); });
        if (!ramp_.empty()) inner_->SetGamma(ramp_.data());
        std::lock_guard lock(queue_lock_);
        for (uint32_t slot = 0; slot < kQuerySlots; slot++)
            if (open_[slot]) inner_->BeginQuery(queries_[slot]);
        return true;
    }

    // the first renderer in order that starts, skip aside, and none an extension rules out; the settings keep it
    bool StartOther(app::Renderer skip) {
        for (app::Renderer r : {app::Renderer::D3D12, app::Renderer::D3D11, app::Renderer::Vulkan}) {
            if (r == skip || Renderer(r) != r || !Start(r)) continue;
            LOGR("Renderer: %s in place of %s", app::RendererName(r), app::RendererName(skip));
            app::Get().renderer = r;
            app::Save();
            return true;
        }
        return false;
    }

    // every command run and every query the title may poll answered, then the renderer gone; the title's other
    // threads stay out, as d3d9 holds its lock through Present
    void Stop() {
        std::promise<void> ran;
        Run([&ran](Backend&, uint64_t) { ran.set_value(); });
        ran.get_future().wait();
        AnswerQueries();
        inner_.reset();
    }

    // the leaving renderer answers each ended query not answered yet and counts what each open one saw so far; one it
    // can't answer in time counts as all seen
    void AnswerQueries() {
        auto until = std::chrono::steady_clock::now() + kAnswerWait;
        std::lock_guard lock(queue_lock_);
        for (uint32_t slot = 0; slot < kQuerySlots; slot++) {
            bool ended = ended_[slot] && ended_[slot] != kNotEnded && answered_[slot] != ended_[slot];
            if (!open_[slot] && !ended) continue;
            if (open_[slot]) inner_->EndQuery(queries_[slot]);
            uint32_t samples = 0;
            bool done = inner_->QueryResult(queries_[slot], samples);
            while (!done && std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
                done = inner_->QueryResult(queries_[slot], samples);
            }
            if (!done) samples = kAllSeen;
            if (open_[slot]) {
                carried_[slot] = samples;
                continue;
            }
            answered_[slot] = ended_[slot];
            answers_[slot] = samples + carried_[slot];
            polled_[slot] = kNotEnded;
        }
    }

    void Swap() {
        app::Renderer want = Renderer(app::Get().renderer);
        app::Renderer was = renderer_;
        LOGR("Renderer: %s to %s", app::RendererName(was), app::RendererName(want));
        Stop();
        if (Start(want)) return;
        app::Get().renderer = was;
        if (Start(was)) {
            app::Save();
        } else if (!StartOther(was)) {
            NoRenderer();
        }
    }

    // the same renderer again only when none of the others starts
    void Recover() {
        app::Renderer lost = renderer_;
        LOGE("Renderer: %s lost the GPU", app::RendererName(lost));
        Stop();
        if (!StartOther(lost) && !Start(lost)) NoRenderer();
    }

    // spare_ refills with every command the render thread finished, in one lock
    std::unique_ptr<Command> New(Op op) {
        if (spare_.empty()) {
            std::lock_guard lock(queue_lock_);
            std::swap(spare_, free_);
        }
        std::unique_ptr<Command> c;
        if (!spare_.empty()) {
            c = std::move(spare_.back());
            spare_.pop_back();
        }
        if (!c) c = std::make_unique<Command>();
        c->op = op;
        c->banks = 0;
        c->changes.clear();
        return c;
    }

    // a lock and a wake per draw cost the title more than the render thread waits for a batch; whatever the title
    // may wait on next (present, resolve, copy, query) goes at once
    uint64_t Push(std::unique_ptr<Command> c) {
        bool now = c->op != Op::Draw && c->op != Op::Clear && c->op != Op::Signal;
        uint64_t seq = c->seq = ++recorded_;
        pending_.push_back(std::move(c));
        if (now || pending_.size() >= kWakeBatch) Flush();
        return seq;
    }

    void Flush() {
        if (pending_.empty()) return;
        {
            std::lock_guard lock(queue_lock_);
            for (std::unique_ptr<Command>& c : pending_) queue_.push_back(std::move(c));
        }
        pending_.clear();
        ready_.notify_one();
    }

    void Execute(Command& c) {
        if (c.banks) ran_banks_.Apply(c, state_);
        switch (c.op) {
            case Op::Draw:
                c.draw.fences = fences_.load(std::memory_order_acquire);
                inner_->Draw(state_, c.draw);
                break;
            case Op::Clear:
                inner_->Clear(state_, c.flags, c.color, c.z, c.stencil, c.has_rect ? &c.rect : nullptr);
                break;
            case Op::Resolve: inner_->Resolve(state_, c.resolve); break;
            case Op::Copy: inner_->Copy(c.copy); break;
            case Op::Present: inner_->Present(c.front); break;
            case Op::BeginQuery: inner_->BeginQuery(c.query); break;
            case Op::EndQuery: inner_->EndQuery(c.query); break;
            case Op::Poll: Answer(c); break;
            case Op::Signal:
                fences_.fetch_add(1, std::memory_order_release);
                PassFence(c.where, c.value);
                break;
            case Op::Job:
                c.job(*inner_, fences_.load(std::memory_order_acquire));
                c.job = nullptr;  // what it holds is the title's again
                break;
        }
    }

    // a draw with the state it runs in, kept for the renderer to record with the draws around it; of the float
    // constants only the blocks its shaders read
    void Keep(Command& c, const DrawArgs* draw = nullptr) {
        Kept& k = kept_[kept_count_++];
        std::memcpy(&k.state, &state_, sizeof(State));
        const ShaderInfo& vs = inner_->Info(state_.vs);
        uint64_t read[4] = {vs.constants[0], vs.constants[1]};
        if (state_.ps) {
            const ShaderInfo& ps = inner_->Info(state_.ps);
            read[2] = ps.constants[0];
            read[3] = ps.constants[1];
        }
        uint8_t* banks = k.banks;
        if (state_.consts) {
            CopyBlocks(state_.consts, banks, read);
            k.state.consts = banks;
        }
        auto keep = [&](const uint8_t* from, const uint8_t*& to, uint32_t bank) {
            if (!from) return;
            uint8_t* at = banks + kBankAt[bank] - kRegBytes;
            std::memcpy(at, from, kBankBytes[bank]);
            to = at;
        };
        keep(state_.bools, k.state.bools, kBools);
        keep(state_.loops, k.state.loops, kLoops);
        keep(state_.fetch, k.state.fetch, kFetch);
        k.draw = draw ? draw : &c.draw;
        kept_last_ = c.seq;
    }

    // the kept draws recorded, then counted as run
    void DrawKept() {
        if (!kept_count_) return;
        DrawKeptAgain();
        ran_.store(kept_last_, std::memory_order_release);
    }
    void DrawKeptAgain() {
        if (!kept_count_) return;
        inner_->DrawBatch(kept_count_, [&](size_t i, const State*& s, const DrawArgs*& a) {
            s = &kept_[i].state;
            a = kept_[i].draw;
        });
        kept_count_ = 0;
    }

    struct Snap;
    struct PoseSpan {
        const uint8_t* now;
        const uint8_t* before;
        uint32_t bytes;
        uint32_t scratch;
    };
    struct PoseBlend {
        uint32_t draw = 0;
        uint32_t first = 0;
        uint32_t end = 0;
        const Command* c = nullptr;
        DrawArgs args;
        std::vector<StreamFetch> streams;
    };

    // a draw tested against depth: a 3D one
    bool Depth() const { return state_.Reg(kRbDepthControl) & kZEnable; }

    // frame interpolation: a frame held to its present, then run once per output frame with the vertex constants
    // blended from the frame before's; on when the fps cap asks for more than 60 and two runs fit in the title's
    // frame, off for a while when frames took longer than the title's
    bool Hold(std::unique_ptr<Command>& c) {
        if (frame_start_) {
            frame_start_ = false;
            if (suspended_) suspended_--;
            double rate = suspended_ ? kTitleRate : OutputRate();
            if ((rate > kTitleRate) != (rate_ > kTitleRate)) {
                if (rate > kTitleRate) {
                    held_cost_ = unheld_cost_ * ratio_;
                    LOGR("frame interpolation: on, %.0f fps, a run %.1f ms", rate, held_cost_ * 1000);
                } else {
                    LOGR("frame interpolation: off, a run %.1f ms", RunCost() * 1000);
                    if (unheld_cost_ > 0) {
                        ratio_ = std::clamp(std::max(ratio_, held_cost_ / unheld_cost_), 1.0, kMostRatio);
                    }
                }
            }
            rate_ = rate;
            holding_ = rate_ > kTitleRate;
            if (holding_) {
                DrawKept();
                frame_banks_ = ran_banks_;
                frame_state_ = state_;
            } else {
                have_prev_ = false;
            }
        }
        if (!holding_) {
            if (c->op == Op::Present) {
                frame_start_ = true;
                present_ran_ = true;
            }
            return false;
        }
        if (c->op == Op::Signal) {
            Execute(*c);
            ran_.store(c->seq, std::memory_order_release);
            return true;
        }
        if (c->op == Op::Job) {
            RunHeldOnce();
            Execute(*c);
            ran_.store(c->seq, std::memory_order_release);
            frame_banks_ = ran_banks_;
            frame_state_ = state_;
            blend_frame_ = false;
            return true;
        }
        // read now, before ran_ passes it
        if (c->op == Op::Draw && c->draw.fenced) Detach(*c, c->state.vs->info.fetch_anywhere);
        uint64_t seq = c->seq;
        bool present = c->op == Op::Present;
        frame_.push_back(std::move(c));
        ran_.store(seq, std::memory_order_release);
        if (present) {
            RunHeld();
            frame_start_ = true;
        }
        return true;
    }

    // output frames a second: as many as the fps cap and the monitor ask for, as far as the runs fit in a share of
    // the title's frame on average (a frame of 2 runs then one of 1 at 90 fps), the rest left for its hitches; 60
    // when fewer than kLeastRate fit
    double OutputRate() {
        uint32_t cap = app::FrameRateCap();
        double want = std::min(cap ? double(cap) : kMostRate, kMostRate);
        // no faster than the monitor shows: past it frames only tear (a 119.88 Hz mode reads as 119)
        if (uint32_t hz = app::DisplayRate()) want = std::min(want, hz * 1.01);
        double cost = RunCost();
        if (want < kLeastRate || cost <= 0) return kTitleRate;
        double share = rate_ > kTitleRate ? 0.9 : 0.8;
        double rate = std::min(want, kTitleRate * share * kTitleFrame / cost);
        return rate < kLeastRate ? kTitleRate : rate;
    }

    double RunCost() const { return rate_ > kTitleRate ? held_cost_ : unheld_cost_ * ratio_; }

    // rises fast so heavier scenes drop runs before the backstop trips; falls slowly
    static void Average(double& average, double seconds) {
        average += (seconds - average) * (seconds > average ? 0.5 : 0.05);
    }

    void TakeHeldCost(double seconds) {
        Average(held_cost_, seconds);
        if (unheld_cost_ > 0) ratio_ = std::clamp(ratio_ + (seconds / unheld_cost_ - ratio_) * 0.05, 1.0, kMostRatio);
    }

    void RunHeldOnce() {
        double slept = 0;
        inner_->Rerun(0, 1);
        RunPass(1.0f, true, 0, 0.0, slept);
        have_prev_ = false;
        RetireHeld();
    }

    // the vertices the snaps point into kept for the next frame's blend, the commands given the frame before's
    void RetireHeld() {
        prev_data_.resize(frame_.size());
        for (size_t i = 0; i < frame_.size(); i++) {
            if (frame_[i]) std::swap(frame_[i]->data, prev_data_[i]);
        }
        std::lock_guard lock(queue_lock_);
        Retire(frame_);
    }

    // the blended runs, then the recorded one, 1 / rate_ apart; a game frame's share of rate_ carried to the next, so
    // a 144 Hz output takes 2 and 3 in turn
    void RunHeld() {
        using clock = std::chrono::steady_clock;
        auto start = clock::now();
        carry_ += rate_ * kTitleFrame;
        uint32_t n = std::clamp(uint32_t(carry_), 1u, kMostPresents);
        carry_ = std::clamp(carry_ - n, 0.0, 1.0);
        double interval = 1.0 / rate_;
        double slept = 0;
        bool matched = n > 1 && have_prev_ && blend_frame_ && MatchFrame(n);
        uint32_t runs = matched ? n : 1;
        if (matched) {
            for (uint32_t k = 1; k < n; k++) {
                inner_->Rerun(k - 1, runs);
                RunPass(float(k) / float(n), false, k - 1, interval, slept);
            }
        }
        inner_->Rerun(runs - 1, runs);
        RunPass(1.0f, true, 0, interval, slept);
        have_prev_ = true;
        blend_frame_ = true;
        RetireHeld();
        double work = std::chrono::duration<double>(clock::now() - start).count() - slept;
        TakeHeldCost(work / runs);
        if (work <= kTitleFrame) {
            slow_frames_ = 0;
            // 10 seconds without one: the next stretch off is the shortest again
            if (++good_frames_ >= 600) suspend_for_ = kLeastSuspend;
            return;
        }
        good_frames_ = 0;
        if (++slow_frames_ < 3) return;
        slow_frames_ = 0;
        suspended_ = suspend_for_;
        suspend_for_ = std::min(suspend_for_ * 2, kMostSuspend);
        LOGR("frame interpolation: %.1f ms of work in a %.1f ms frame, off for %u frames", work * 1000,
             kTitleFrame * 1000, suspended_);
    }

    // each draw's blends in blends_: 3D draws paired with the frame before's, and each block of vertex constants a
    // pair changed blended alike in every draw holding it, so layers drawn over each other stay together; none for
    // 2D (menus, the HUD); false at a camera cut, when a quarter of the paired draws jump. Vertices posed on the CPU
    // (characters) are paired too, in MatchPose
    bool MatchFrame(uint32_t runs) {
        ran_banks_ = frame_banks_;
        state_ = frame_state_;
        pass_++;
        occurrences_.clear();
        pose_spans_.clear();
        pose_count_ = 0;
        by_value_.clear();
        from_pool_.clear();
        uint32_t paired = 0;
        uint32_t jumped = 0;
        for (std::unique_ptr<Command>& cp : frame_) {
            Command& c = *cp;
            if (c.banks) ran_banks_.Apply(c, state_);
            if (c.op != Op::Draw || !Depth()) continue;
            uint32_t m = Match(MeshKey(c.draw), c.draw);
            if (m == kNoSnap) continue;
            paired++;
            const Snap& from = snaps_[prev_snap_][m];
            if (Jumps(from)) {
                jumped++;
                continue;
            }
            const ShaderInfo& vs = inner_->Info(state_.vs);
            for (uint32_t w = 0; w < 2; w++) {
                for (uint64_t mask = vs.constants[w] & from.mask[w]; mask; mask &= mask - 1) {
                    uint32_t at = (w * 64 + uint32_t(std::countr_zero(mask))) * kBlock;
                    const uint8_t* now = state_.consts + at;
                    if (std::memcmp(now, from.consts + at, kBlock) == 0) continue;
                    auto [it, added] = by_value_.try_emplace(ValueKey(at, now), uint32_t(from_pool_.size()));
                    if (!added) continue;
                    from_pool_.insert(from_pool_.end(), now, now + kBlock);
                    from_pool_.insert(from_pool_.end(), from.consts + at, from.consts + at + kBlock);
                }
            }
        }
        if (jumped * 4 >= paired && paired) return false;
        ran_banks_ = frame_banks_;
        state_ = frame_state_;
        blends_.clear();
        draw_blends_.clear();
        for (std::unique_ptr<Command>& cp : frame_) {
            Command& c = *cp;
            if (c.banks) ran_banks_.Apply(c, state_);
            if (c.op != Op::Draw) continue;
            if (Depth()) MatchPose(c, uint32_t(draw_blends_.size()));
            draw_blends_.push_back(uint32_t(blends_.size()));
            if (!Depth() || !state_.consts || !state_.vs || by_value_.empty()) continue;
            const ShaderInfo& vs = inner_->Info(state_.vs);
            for (uint32_t w = 0; w < 2; w++) {
                for (uint64_t mask = vs.constants[w]; mask; mask &= mask - 1) {
                    uint32_t at = (w * 64 + uint32_t(std::countr_zero(mask))) * kBlock;
                    const uint8_t* now = state_.consts + at;
                    auto it = by_value_.find(ValueKey(at, now));
                    if (it == by_value_.end()) continue;
                    if (std::memcmp(from_pool_.data() + it->second, now, kBlock) != 0) continue;
                    blends_.push_back({at, it->second + kBlock});
                }
            }
        }
        draw_blends_.push_back(uint32_t(blends_.size()));
        FinishPoses(runs);
        return true;
    }

    static uint32_t FloatComponents(const StreamFetch& sf) {
        uint32_t n = 0;
        switch (xenos::TexFormat(sf.fetch.format & 0x3F)) {
            case xenos::TexFormat::k_32_FLOAT: n = 1; break;
            case xenos::TexFormat::k_32_32_FLOAT: n = 2; break;
            case xenos::TexFormat::k_32_32_32_FLOAT: n = 3; break;
            case xenos::TexFormat::k_32_32_32_32_FLOAT: n = 4; break;
            default: return 0;
        }
        return sf.fetch.stride >= n * 4 ? n : 0;
    }

    // what a draw of posed vertices draws, its buffers' addresses left out, as the title writes them anew each
    // frame: its shaders, its primitives and each stream's layout and span; 0 for one with no float vec3
    uint64_t PoseKey(const Command& c) {
        if (!state_.vs) return 0;
        auto mix = [](uint64_t h, uint64_t v) { return (h ^ v) * 0x9E3779B97F4A7C15ull; };
        uint64_t h = mix(uint64_t(reinterpret_cast<uintptr_t>(state_.vs)), reinterpret_cast<uintptr_t>(state_.ps));
        h = mix(h, uint64_t(c.draw.prim) << 32 | c.draw.count);
        bool any = false;
        for (const StreamFetch& sf : c.streams) {
            any |= FloatComponents(sf) >= 3 && sf.data && sf.size > sf.first;
            h = mix(h, uint64_t(sf.fetch.address) << 32 | sf.fetch.stride);
            h = mix(h, uint64_t(sf.fetch.format) << 32 | sf.endian);
            h = mix(h, uint64_t(sf.first) << 32 | sf.size);
        }
        return any ? h | 1 : 0;
    }

    static float LoadElement(const uint8_t* p, uint32_t endian) {
        uint32_t u;
        std::memcpy(&u, p, 4);
        return std::bit_cast<float>(SwapIndex32(u, xenos::Endian(endian)));
    }
    static void StoreElement(uint8_t* p, float f, uint32_t endian) {
        uint32_t u = SwapIndex32(std::bit_cast<uint32_t>(f), xenos::Endian(endian));
        std::memcpy(p, &u, 4);
    }

    template <typename Fn>
    static void ForEachElement(const StreamFetch& sf, uint32_t components, Fn&& fn, uint32_t every = 1) {
        uint32_t stride = sf.fetch.stride;
        uint32_t address = sf.fetch.address;
        uint64_t at = address;
        if (sf.first > address) at += (uint64_t(sf.first - address) + stride - 1) / stride * stride;
        for (; at + components * 4 <= sf.size; at += uint64_t(stride) * every) fn(uint32_t(at - sf.first));
    }

    // of the frame before's draws of the same posed mesh not taken, the one whose vertices lie nearest, as the title
    // sorts what it draws anew each frame (by depth, for blending); its streams' bytes that changed kept as spans
    void MatchPose(const Command& c, uint32_t draw) {
        uint64_t key = state_.consts ? PoseKey(c) : 0;
        if (!key) return;
        auto it = pose_index_[prev_snap_].find(key);
        if (it == pose_index_[prev_snap_].end()) return;
        size_t at = c.streams.size();
        for (size_t i = 0; i < c.streams.size() && at == c.streams.size(); i++) {
            if (FloatComponents(c.streams[i]) >= 3 && c.streams[i].data) at = i;
        }
        if (at == c.streams.size()) return;
        const StreamFetch& pos = c.streams[at];
        // up to 16 vertices spread over the draw, enough to tell one object from another
        uint32_t step = std::max((pos.size - pos.first) / pos.fetch.stride / 16, 1u);
        Snap* best = nullptr;
        float best_distance = INFINITY;
        for (uint32_t i : it->second) {
            Snap& candidate = snaps_[prev_snap_][i];
            if (candidate.pose_used == pass_) continue;
            const uint8_t* before = pose_data_[prev_snap_][candidate.pose_at + at];
            if (!before) continue;
            float distance = 0;
            ForEachElement(pos, 3, [&](uint32_t e) {
                for (uint32_t k = 0; k < 3; k++) {
                    float now = LoadElement(pos.data + e + k * 4, pos.endian);
                    float d = now - LoadElement(before + e + k * 4, pos.endian);
                    if (std::isfinite(d)) distance += d * d;
                }
            }, step);
            if (distance < best_distance) {
                best = &candidate;
                best_distance = distance;
                if (distance == 0) break;
            }
        }
        if (!best) return;
        best->pose_used = pass_;
        const Snap& s = *best;
        const uint8_t* const* before = pose_data_[prev_snap_].data() + s.pose_at;
        uint32_t first = uint32_t(pose_spans_.size());
        for (size_t i = 0; i < c.streams.size(); i++) {
            const StreamFetch& sf = c.streams[i];
            if (!FloatComponents(sf) || !sf.data || !before[i] || sf.size <= sf.first) continue;
            auto same = [&](const PoseSpan& p) { return p.now == sf.data; };
            if (std::any_of(pose_spans_.begin() + first, pose_spans_.end(), same)) continue;
            uint32_t bytes = sf.size - sf.first;
            if (std::memcmp(sf.data, before[i], bytes) == 0) continue;
            pose_spans_.push_back({sf.data, before[i], bytes, 0});
        }
        if (pose_spans_.size() == first) return;
        if (pose_count_ == pose_blends_.size()) pose_blends_.emplace_back();
        PoseBlend& p = pose_blends_[pose_count_++];
        p.draw = draw;
        p.first = first;
        p.end = uint32_t(pose_spans_.size());
        p.c = &c;
    }

    const StreamFetch* Positions(const PoseBlend& p, const PoseSpan*& span) const {
        for (const StreamFetch& sf : p.c->streams) {
            if (FloatComponents(sf) < 3) continue;
            for (uint32_t i = p.first; i < p.end; i++) {
                if (pose_spans_[i].now != sf.data) continue;
                span = &pose_spans_[i];
                return &sf;
            }
            return nullptr;
        }
        return nullptr;
    }

    // none blended when a paired posed draw's vertices moved further than a quarter of all of them span (a character
    // put back at a round's start, a throw's cut): leaving out only some would tear a character apart; else each
    // given room in each run's scratch
    void FinishPoses(uint32_t runs) {
        float low[3] = {INFINITY, INFINITY, INFINITY};
        float high[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (uint32_t b = 0; b < pose_count_; b++) {
            const PoseSpan* span = nullptr;
            const StreamFetch* sf = Positions(pose_blends_[b], span);
            if (!sf) continue;
            ForEachElement(*sf, 3, [&](uint32_t at) {
                for (uint32_t k = 0; k < 3; k++) {
                    float v = LoadElement(span->now + at + k * 4, sf->endian);
                    if (!std::isfinite(v)) continue;
                    low[k] = std::min(low[k], v);
                    high[k] = std::max(high[k], v);
                }
            });
        }
        float size = 0;
        for (uint32_t k = 0; k < 3; k++) {
            if (high[k] >= low[k]) size += (high[k] - low[k]) * (high[k] - low[k]);
        }
        float limit = std::sqrt(size) * 0.25f;
        uint32_t total = 0;
        for (uint32_t b = 0; b < pose_count_; b++) {
            PoseBlend& p = pose_blends_[b];
            const PoseSpan* span = nullptr;
            const StreamFetch* sf = Positions(p, span);
            bool jumps = false;
            if (sf) {
                ForEachElement(*sf, 3, [&](uint32_t at) {
                    float d = 0;
                    for (uint32_t k = 0; k < 3; k++) {
                        float now = LoadElement(span->now + at + k * 4, sf->endian);
                        float before = LoadElement(span->before + at + k * 4, sf->endian);
                        if (std::isfinite(now) && std::isfinite(before)) d += (now - before) * (now - before);
                    }
                    jumps |= d > limit * limit;
                });
            }
            if (jumps) {
                pose_count_ = 0;
                return;
            }
            for (uint32_t i = p.first; i < p.end; i++) {
                pose_spans_[i].scratch = total;
                total += (pose_spans_[i].bytes + 15) & ~15u;
            }
            p.args = p.c->draw;
            p.streams = p.c->streams;
            p.args.streams = p.streams.data();
        }
        // each run its own, so a renderer keeping uploads by address across runs takes each anew
        for (uint32_t r = 0; r + 1 < runs; r++) scratch_[r].resize(total);
    }

    static void BlendLanes(const StreamFetch& sf, const PoseSpan& span, uint8_t* to, float t, uint32_t n) {
        const __m128i swap = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
        const __m128 at_t = _mm_set1_ps(t);
        const __m128 zero = _mm_setzero_ps();
        ForEachElement(sf, 4, [&](uint32_t at) {
            __m128 a = _mm_castsi128_ps(_mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(span.before + at)), swap));
            __m128 b = _mm_castsi128_ps(_mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(span.now + at)), swap));
            __m128 out = _mm_add_ps(a, _mm_mul_ps(_mm_sub_ps(b, a), at_t));
            // x - x is 0 only for finite x
            __m128 finite = _mm_and_ps(_mm_cmpeq_ps(_mm_sub_ps(a, a), zero), _mm_cmpeq_ps(_mm_sub_ps(b, b), zero));
            out = _mm_blendv_ps(b, out, finite);
            if (n == 3) out = _mm_blend_ps(out, b, 8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(to + at), _mm_shuffle_epi8(_mm_castps_si128(out), swap));
        });
    }

    const DrawArgs* BlendPose(PoseBlend& p, float t, uint32_t run) {
        uint8_t* scratch = scratch_[run].data();
        for (uint32_t i = p.first; i < p.end; i++) {
            const PoseSpan& span = pose_spans_[i];
            std::memcpy(scratch + span.scratch, span.now, span.bytes);
        }
        for (size_t s = 0; s < p.c->streams.size(); s++) {
            const StreamFetch& sf = p.c->streams[s];
            const PoseSpan* span = nullptr;
            for (uint32_t i = p.first; i < p.end && !span; i++) {
                if (pose_spans_[i].now == sf.data) span = &pose_spans_[i];
            }
            if (!span) continue;
            uint8_t* to = scratch + span->scratch;
            p.streams[s].data = to;
            uint32_t n = FloatComponents(sf);
            if (!n) continue;
            // a vec3 or vec4 swapped 8 in 32, with its vertex holding the 16 bytes from it, four lanes at once
            if (n >= 3 && sf.endian == 2 && sf.fetch.address % sf.fetch.stride + 16 <= sf.fetch.stride) {
                BlendLanes(sf, *span, to, t, n);
                continue;
            }
            ForEachElement(sf, n, [&](uint32_t at) {
                for (uint32_t k = 0; k < n; k++) {
                    float now = LoadElement(span->now + at + k * 4, sf.endian);
                    float before = LoadElement(span->before + at + k * 4, sf.endian);
                    if (!std::isfinite(now) || !std::isfinite(before)) continue;
                    StoreElement(to + at + k * 4, before + (now - before) * t, sf.endian);
                }
            });
        }
        p.args.fences = p.c->draw.fences;
        return &p.args;
    }

    static uint64_t ValueKey(uint32_t at, const uint8_t* block) {
        uint64_t h = at * 0x9E3779B97F4A7C15ull;
        for (uint32_t i = 0; i < kBlock; i += 8) {
            uint64_t v;
            std::memcpy(&v, block + i, 8);
            h = (h ^ v) * 0x100000001B3ull;
            h ^= h >> 29;
        }
        return h;
    }

    void RunPass(float t, bool recorded, uint32_t run, double interval, double& slept) {
        using clock = std::chrono::steady_clock;
        ran_banks_ = frame_banks_;
        state_ = frame_state_;
        bool gather = inner_->BatchesDraws();
        size_t draw = 0;
        uint32_t pose = 0;
        if (recorded) {
            snap_count_[next_snap_] = 0;
            snap_index_[next_snap_].clear();
            pose_index_[next_snap_].clear();
            pose_data_[next_snap_].clear();
        }
        for (std::unique_ptr<Command>& cp : frame_) {
            Command& c = *cp;
            switch (c.op) {
                case Op::Draw: {
                    if (c.banks) ran_banks_.Apply(c, state_);
                    c.draw.fences = fences_.load(std::memory_order_acquire);
                    const uint8_t* consts = state_.consts;
                    const DrawArgs* args = &c.draw;
                    if (recorded) {
                        Snapshot(c);
                    } else {
                        if (draw + 1 < draw_blends_.size() && draw_blends_[draw] != draw_blends_[draw + 1]) {
                            Blend(draw_blends_[draw], draw_blends_[draw + 1], t);
                        }
                        if (pose < pose_count_ && pose_blends_[pose].draw == draw) {
                            args = BlendPose(pose_blends_[pose++], t, run);
                        }
                    }
                    draw++;
                    if (gather) {
                        if (kept_count_ == kBatchDraws) DrawKeptAgain();
                        Keep(c, args);
                    } else {
                        inner_->Draw(state_, *args);
                    }
                    state_.consts = consts;
                    break;
                }
                case Op::BeginQuery:
                case Op::EndQuery:
                case Op::Poll:
                    if (!recorded) break;
                    DrawKeptAgain();
                    Execute(c);
                    break;
                case Op::Present: {
                    DrawKeptAgain();
                    auto due = last_present_ + std::chrono::duration_cast<clock::duration>(
                                                   std::chrono::duration<double>(interval));
                    auto before = clock::now();
                    while (clock::now() + std::chrono::milliseconds(2) < due) std::this_thread::sleep_for(
                        std::chrono::milliseconds(1));
                    while (clock::now() < due) std::this_thread::yield();
                    slept += std::chrono::duration<double>(clock::now() - before).count();
                    inner_->Present(c.front);
                    last_present_ = clock::now();
                    break;
                }
                default:
                    DrawKeptAgain();
                    Execute(c);
                    break;
            }
        }
        DrawKeptAgain();
        if (recorded) {
            prev_snap_ = next_snap_;
            next_snap_ ^= 1;
        }
    }

    uint64_t MeshKey(const DrawArgs& a) {
        auto mix = [](uint64_t h, uint64_t v) { return (h ^ v) * 0x9E3779B97F4A7C15ull; };
        uint64_t h = mix(uint64_t(reinterpret_cast<uintptr_t>(state_.vs)), reinterpret_cast<uintptr_t>(state_.ps));
        h = mix(h, uint64_t(a.prim) << 32 | a.count);
        if (state_.fetch && state_.vs) {
            for (const VertexFetch& f : inner_->Info(state_.vs).fetches) {
                uint64_t v;
                std::memcpy(&v, state_.fetch + f.fetch * 8u, 8);
                h = mix(h, v);
            }
        }
        return h;
    }

    void Snapshot(const Command& c) {
        if (!state_.consts || !state_.vs) return;
        const DrawArgs& a = c.draw;
        uint64_t key = MeshKey(a);
        const ShaderInfo& vs = inner_->Info(state_.vs);
        std::vector<Snap>& snaps = snaps_[next_snap_];
        uint32_t i = snap_count_[next_snap_]++;
        if (i >= snaps.size()) snaps.resize(std::max<size_t>(64, snaps.size() * 2));
        Snap& s = snaps[i];
        s.vs = state_.vs;
        s.ps = state_.ps;
        s.prim = a.prim;
        s.count = a.count;
        s.mask[0] = vs.constants[0];
        s.mask[1] = vs.constants[1];
        for (uint32_t w = 0; w < 2; w++) {
            for (uint64_t m = s.mask[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                std::memcpy(s.consts + at, state_.consts + at, kBlock);
            }
        }
        snap_index_[next_snap_][key].push_back(i);
        s.used = 0;
        uint64_t pose = Depth() ? PoseKey(c) : 0;
        if (!pose) return;
        std::vector<const uint8_t*>& data = pose_data_[next_snap_];
        s.pose_at = uint32_t(data.size());
        for (const StreamFetch& sf : c.streams) data.push_back(sf.data);
        s.pose_used = 0;
        pose_index_[next_snap_][pose].push_back(i);
    }

    static float LoadFloat(const uint8_t* p) {
        uint32_t u;
        std::memcpy(&u, p, 4);
        return std::bit_cast<float>(__builtin_bswap32(u));
    }

    // of the frame before's draws of the mesh not taken, the nearest; the one in the same place in its order first,
    // taken at once when unchanged
    uint32_t Match(uint64_t key, const DrawArgs& a) {
        if (!state_.consts || !state_.vs) return kNoSnap;
        auto it = snap_index_[prev_snap_].find(key);
        uint32_t order = occurrences_[key]++;
        if (it == snap_index_[prev_snap_].end()) return kNoSnap;
        const std::vector<uint32_t>& list = it->second;
        auto fits = [&](const Snap& c) {
            return c.used != pass_ && c.vs == state_.vs && c.ps == state_.ps && c.prim == a.prim && c.count == a.count;
        };
        const ShaderInfo& vs = inner_->Info(state_.vs);
        uint32_t best = kNoSnap;
        float best_distance = INFINITY;
        auto distance_to = [&](const Snap& c) {
            float distance = 0;
            for (uint32_t w = 0; w < 2 && distance < best_distance; w++) {
                for (uint64_t m = vs.constants[w] & c.mask[w]; m && distance < best_distance; m &= m - 1) {
                    uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                    for (uint32_t k = 0; k < kBlock; k += 4) {
                        float d = std::fabs(LoadFloat(state_.consts + at + k) - LoadFloat(c.consts + at + k));
                        if (std::isfinite(d)) distance += d;
                    }
                }
            }
            return distance;
        };
        if (order < list.size()) {
            const Snap& c = snaps_[prev_snap_][list[order]];
            if (fits(c) && !Jumps(c)) {
                best = list[order];
                best_distance = distance_to(c);
            }
        }
        for (uint32_t i : list) {
            if (best_distance == 0) break;
            const Snap& c = snaps_[prev_snap_][i];
            if (!fits(c)) continue;
            float distance = distance_to(c);
            if (distance < best_distance) {
                best = i;
                best_distance = distance;
            }
        }
        if (best != kNoSnap) snaps_[prev_snap_][best].used = pass_;
        return best;
    }

    // since the frame before, a value past 1 moved by more than half its size, or one within 1 by more than half: a
    // cut, or a draw of something else (a screen-space quad across the screen)
    bool Jumps(const Snap& s) {
        const ShaderInfo& vs = inner_->Info(state_.vs);
        for (uint32_t w = 0; w < 2; w++) {
            for (uint64_t m = vs.constants[w] & s.mask[w]; m; m &= m - 1) {
                uint32_t at = (w * 64 + uint32_t(std::countr_zero(m))) * kBlock;
                for (uint32_t i = 0; i < kBlock; i += 4) {
                    float from = LoadFloat(s.consts + at + i);
                    float to = LoadFloat(state_.consts + at + i);
                    if (!std::isfinite(from) || !std::isfinite(to)) continue;
                    float size = std::max(std::max(std::fabs(from), std::fabs(to)), 1.0f);
                    if (std::fabs(to - from) > size * 0.5f) return true;
                }
            }
        }
        return false;
    }

    void Blend(uint32_t first, uint32_t end, float t) {
        std::memcpy(blend_bank_, state_.consts, kConstBytes);
        for (uint32_t b = first; b < end; b++) {
            const BlendFrom& f = blends_[b];
            for (uint32_t i = 0; i < kBlock; i += 16) BlendRegister(from_pool_.data() + f.from + i, f.at + i, t);
        }
        state_.consts = blend_bank_;
    }

    // one float4 register, a plain lerp: a projection's z row stays the same multiple of its w row, which any
    // renormalising would break, clipping what lies near the far plane (the sky)
    void BlendRegister(const uint8_t* before, uint32_t at, float t) {
        for (int i = 0; i < 4; i++) {
            float a = LoadFloat(before + i * 4);
            float b = LoadFloat(state_.consts + at + i * 4);
            if (!std::isfinite(a) || !std::isfinite(b)) continue;
            uint32_t u = __builtin_bswap32(std::bit_cast<uint32_t>(a + (b - a) * t));
            std::memcpy(blend_bank_ + at + i * 4, &u, 4);
        }
    }

    // the renderer's result of a poll, kept for the title unless the query began again since
    void Answer(const Command& c) {
        uint32_t samples = 0;
        bool done = inner_->QueryResult(c.query, samples);
        uint32_t slot = c.query % kQuerySlots;
        std::lock_guard lock(queue_lock_);
        if (ended_[slot] != c.ended) return;
        polled_[slot] = kNotEnded;
        if (!done) return;
        answered_[slot] = c.ended;
        answers_[slot] = samples + carried_[slot];
    }

    // one lock per batch: the last one finished, the next one taken
    void Run() {
        std::vector<std::unique_ptr<Command>> batch;
        bool gather = inner_->BatchesDraws();
        for (;;) {
            {
                std::unique_lock lock(queue_lock_);
                Retire(batch);
                int64_t wait_t0 = prof::Enabled() ? prof::NowNs() : 0;
                ready_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                if (wait_t0) prof::OnRenderIdleNs(prof::NowNs() - wait_t0);
                if (queue_.empty()) return;
                Take(batch, gather);
            }
            auto busy_from = std::chrono::steady_clock::now();
            // draws in a row go to the renderer together, the rest in order between them
            for (std::unique_ptr<Command>& c : batch) {
                if (Hold(c)) continue;
                if (c->op == Op::Draw && gather && kept_count_ < kBatchDraws) {
                    if (c->banks) ran_banks_.Apply(*c, state_);
                    c->draw.fences = fences_.load(std::memory_order_acquire);
                    Keep(*c);
                    continue;
                }
                DrawKept();
                Execute(*c);
                ran_.store(c->seq, std::memory_order_release);
                gather = inner_->BatchesDraws();
            }
            DrawKept();
            gather = inner_->BatchesDraws();
            frame_busy_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - busy_from).count();
            if (holding_) frame_busy_ = 0;
            if (present_ran_) {
                Average(unheld_cost_, frame_busy_);
                frame_busy_ = 0;
                present_ran_ = false;
            }
        }
    }

    // under queue_lock_; a present ends the batch, the title waits on it; with gather draws in a row run on past
    // kRunBatch
    void Take(std::vector<std::unique_ptr<Command>>& batch, bool gather) {
        reading_ = 0;
        auto more = [&] {
            if (queue_.empty()) return false;
            if (batch.size() < kRunBatch) return true;
            return gather && batch.size() < kBatchDraws && queue_.front()->op == Op::Draw;
        };
        while (more()) {
            std::unique_ptr<Command>& c = batch.emplace_back(std::move(queue_.front()));
            queue_.pop_front();
            if ((c->op == Op::Draw && c->draw.fenced) || c->op == Op::Job) reading_ = c->seq;
            if (c->op == Op::Present) break;
        }
    }

    // under queue_lock_
    void Retire(std::vector<std::unique_ptr<Command>>& batch) {
        for (std::unique_ptr<Command>& c : batch) {
            if (!c) continue;  // held
            if (c->op == Op::Present) {
                presents_++;
                presented_.notify_all();
            }
            free_.push_back(std::move(c));
        }
        batch.clear();
    }

    std::unique_ptr<Backend> inner_;
    app::Renderer renderer_;  // inner_'s
    uint32_t width_ = 0;      // the title's back buffer, for a renderer started later
    uint32_t height_ = 0;
    std::vector<uint16_t> ramp_;  // the title's gamma ramp, given again to each renderer started
    Banks recorded_banks_;  // as the title last recorded them
    Banks ran_banks_;       // as the render thread last ran them, for state_
    State state_;           // the command running
    // draws in a row kept with their state for DrawBatch, each its own banks as kBankAt lays them out past regs
    struct Kept {
        State state;
        alignas(64) uint8_t banks[kBankTotal - kRegBytes];
        const DrawArgs* draw = nullptr;
    };
    std::vector<Kept> kept_ = std::vector<Kept>(kBatchDraws);
    size_t kept_count_ = 0;
    uint64_t kept_last_ = 0;  // seq of the last kept draw
    std::thread thread_;
    std::mutex queue_lock_;  // the rest below
    std::condition_variable ready_;
    std::condition_variable presented_;
    std::deque<std::unique_ptr<Command>> queue_;
    std::vector<std::unique_ptr<Command>> free_;
    // recording's own, outside the lock: the caller records from one thread at a time
    std::vector<std::unique_ptr<Command>> spare_;
    std::vector<std::unique_ptr<Command>> pending_;  // recorded, not queued yet
    uint64_t recorded_ = 0;
    uint64_t ended_[kQuerySlots] = {};  // the command that ends each query
    uint64_t answered_[kQuerySlots];    // the EndQuery each answer is for
    uint32_t answers_[kQuerySlots] = {};
    uint64_t polled_[kQuerySlots];  // the EndQuery a queued poll asks about
    bool open_[kQuerySlots] = {};       // begun, not ended
    uint32_t queries_[kQuerySlots] = {};  // the title's number, by slot
    uint32_t carried_[kQuerySlots] = {};  // samples a renderer swapped out counted before the query ended
    std::atomic<uint64_t> ran_{0};
    std::atomic<uint64_t> fences_{0};  // passed, by either thread
    uint64_t queued_presents_ = 0;
    uint64_t presents_ = 0;
    uint32_t* signal_where_ = nullptr;  // the last Signal's
    uint32_t signal_value_ = 0;
    uint64_t reading_ = 0;  // the last command of the running batch that reads the title's buffers
    bool stop_ = false;

    // frame interpolation, render thread only
    struct Snap {
        Shader* vs = nullptr;
        Shader* ps = nullptr;
        uint32_t prim = 0;
        uint32_t count = 0;
        uint64_t used = 0;
        uint32_t pose_at = 0;
        uint64_t pose_used = 0;
        uint64_t mask[2] = {};
        alignas(16) uint8_t consts[kConstBytes / 2];  // vertex half
    };
    bool frame_start_ = true;
    bool holding_ = false;
    bool present_ran_ = false;
    double frame_busy_ = 0;
    double unheld_cost_ = 0;
    double held_cost_ = 0;
    double ratio_ = 2;
    double rate_ = kTitleRate;
    double carry_ = 0;
    struct BlendFrom {
        uint32_t at;
        uint32_t from;
    };
    std::vector<BlendFrom> blends_;
    std::vector<uint32_t> draw_blends_;  // by draw in the held frame, its first in blends_, then the end
    std::unordered_map<uint64_t, uint32_t> by_value_;  // a block's value now to its now and before in from_pool_
    std::vector<uint8_t> from_pool_;
    bool have_prev_ = false;
    bool blend_frame_ = true;
    std::vector<std::unique_ptr<Command>> frame_;
    Banks frame_banks_;
    State frame_state_;
    std::vector<Snap> snaps_[2];
    uint32_t snap_count_[2] = {};
    static constexpr uint32_t kNoSnap = UINT32_MAX;
    std::unordered_map<uint64_t, std::vector<uint32_t>> snap_index_[2];
    std::unordered_map<uint64_t, uint32_t> occurrences_;
    // posed vertices: PoseKey to its snaps in draw order; RetireHeld keeps their buffers alive in prev_data_
    std::unordered_map<uint64_t, std::vector<uint32_t>> pose_index_[2];
    std::vector<const uint8_t*> pose_data_[2];
    std::vector<std::vector<uint8_t>> prev_data_;
    std::vector<PoseSpan> pose_spans_;
    std::vector<PoseBlend> pose_blends_;
    uint32_t pose_count_ = 0;
    std::vector<uint8_t> scratch_[kMostPresents - 1];
    uint32_t prev_snap_ = 0;
    uint32_t next_snap_ = 1;
    uint64_t pass_ = 0;
    alignas(64) uint8_t blend_bank_[kConstBytes] = {};
    std::chrono::steady_clock::time_point last_present_{};
    uint32_t slow_frames_ = 0;
    uint32_t suspended_ = 0;
    uint32_t suspend_for_ = kLeastSuspend;
    uint32_t good_frames_ = 0;
};

}  // namespace

std::unique_ptr<Backend> Threaded(app::Renderer renderer) {
    return std::make_unique<ThreadedBackend>(Renderer(renderer));
}

}  // namespace gpu
