/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <cstdio>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <time.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <new>
#include <vector>

#include <mcl/bit_cast.hpp>

#include "dynarmic/backend/arm64/a64_address_space.h"
#include "dynarmic/backend/arm64/pcache.h"
#include "dynarmic/backend/arm64/a64_jitstate.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/devirtualize.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/llvm_disassemble.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/interface/halt_reason.h"

namespace Dynarmic::Backend::Arm64 {

namespace {
// Source of lookup cache generations (LookupCache): unique across spaces, never 0.
std::atomic<u64> g_lookup_gen_source{0};
}  // namespace

AddressSpace::AddressSpace(size_t code_cache_size)
        : code_cache_size(code_cache_size)
        , lookup_gen(++g_lookup_gen_source)
        , mem(code_cache_size)
        , code(mem.wptr(), mem.ptr())
        , cur_chunk_size(code_cache_size)
        , fastmem_manager(exception_handler) {
    ASSERT_MSG(code_cache_size <= 128 * 1024 * 1024, "code_cache_size > 128 MiB not currently supported");

    cur_ref = ChunkRef{mcl::bit_cast<u64>(mem.ptr()), mem.wptr(), code_cache_size, &prelude_info, mcl::bit_cast<u64>(mem.ptr()), mcl::bit_cast<u64>(mem.ptr()) + code_cache_size};
    chunk_index.emplace(cur_ref.rx, cur_ref);

    // Robin hood probing copes with high load; with the mixing hash this halves bucket arrays.
    blocks.max_load_factor(0.85f);

    // Purplish: IOSUSER_JIT_NO_EH=1 (macOS tests of the flip code-write mode, native/cpu/dual_map.cpp): no Mach
    // exception handler, so the host's SIGBUS handler sees faults in JIT code (iOS builds have none anyway).
    if (!std::getenv("IOSUSER_JIT_NO_EH")) {
        exception_handler.Register(mem, code_cache_size);
        exception_handler.SetFastmemCallback([this](u64 host_pc) {
            return FastmemCallback(host_pc);
        });
    }
    reserved_bytes = code_cache_size;
}

AddressSpace::~AddressSpace() {
    delete[] hooked_pages.load(std::memory_order_relaxed);
}

bool AddressSpace::SpansIntoHooked(u32 pc, u32 end_pc) const {
    if (!AnyHookedPages() || end_pc <= pc) {
        return false;
    }
    for (u32 page = (pc >> 12) + 1; page <= ((end_pc - 1) >> 12); ++page) {
        if (PageHooked(page)) {
            return true;
        }
    }
    return false;
}

namespace {
bool JitStatsOn() {
    static const bool on = std::getenv("IOSUSER_JIT_STATS") != nullptr;
    return on;
}
// Block links not made because the target is out of B range (they go through the dispatcher instead).
std::atomic<u64> g_far_links{0};
std::atomic<size_t> g_max_block_bytes{0};
std::atomic<size_t> g_max_fill_pct{0};
std::atomic<u64> g_tail_waste{0};
void CountFarLink(const char* what) {
    const u64 n = ++g_far_links;
    if (JitStatsOn() && (n & (n - 1)) == 0) {
        std::fprintf(stderr, "[jit] far links (unlinked, via dispatcher): %llu (%s)\n", (unsigned long long)n, what);
    }
}
}  // namespace
}  // namespace Dynarmic::Backend::Arm64

extern "C" unsigned long long dynarmic_jit_far_links() {
    return Dynarmic::Backend::Arm64::g_far_links.load();
}

extern "C" unsigned long long dynarmic_jit_tail_waste() {
    return Dynarmic::Backend::Arm64::g_tail_waste.load();
}

namespace Dynarmic::Backend::Arm64 {
namespace {
// Every live space, for pool-pressure reclaim and stats. Lock order: a space's space_mutex may be held
// when taking g_spaces_mu; other spaces' mutexes are then only try-locked.
std::mutex g_spaces_mu;
std::vector<AddressSpace*> g_spaces;
std::atomic<u64> g_reclaims{0}, g_reclaimed_bytes{0}, g_alloc_failures{0}, g_small_chunks{0}, g_bails{0};
std::atomic<u64> g_sc_overflow{0};  // shared-cache blocks translated in a task space because the shared space was at its cap
// FastDispatchHint site cache (FillDispatchSite): sites filled, sites marked never (target in another space or a
// hooked page), ptr rewrites to the dispatcher (target dropped) and to a new entry (target retranslated).
std::atomic<u64> g_site_fills{0}, g_site_never{0}, g_site_unlinks{0}, g_site_relinks{0};
}  // namespace
}  // namespace Dynarmic::Backend::Arm64

extern "C" void dynarmic_jit_site_stats(unsigned long long* fills, unsigned long long* never, unsigned long long* unlinks,
                                        unsigned long long* relinks) {
    using namespace Dynarmic::Backend::Arm64;
    *fills = g_site_fills.load();
    *never = g_site_never.load();
    *unlinks = g_site_unlinks.load();
    *relinks = g_site_relinks.load();
}

// Live pool use by kind (IOSUSER_JIT_STATS): shared-cache space bytes, per-task spaces' bytes and their
// count, and the unused tails of retired chunks (both kinds; included in the first two).
extern "C" void dynarmic_jit_space_stats(size_t* sc_bytes, size_t* task_bytes, size_t* task_spaces, size_t* tails) {
    using namespace Dynarmic::Backend::Arm64;
    std::lock_guard<std::mutex> g(g_spaces_mu);
    *sc_bytes = *task_bytes = *task_spaces = *tails = 0;
    for (AddressSpace* a : g_spaces) {
        if (a->reclaimable) {
            *task_bytes += a->reserved_bytes.load();
            ++*task_spaces;
        } else {
            *sc_bytes += a->reserved_bytes.load();
        }
        *tails += a->tail_bytes.load();
    }
}

// A64 spaces by role: shared-cache, per-task (and count), per-thread (and count).
extern "C" void dynarmic_jit_space_stats64(size_t* sc, size_t* task, size_t* ntask, size_t* thr, size_t* nthr) {
    using namespace Dynarmic::Backend::Arm64;
    std::lock_guard<std::mutex> g(g_spaces_mu);
    *sc = *task = *ntask = *thr = *nthr = 0;
    for (AddressSpace* a : g_spaces) {
        const size_t b = a->reserved_bytes.load();
        if (a->role64 == 1) *sc += b;
        else if (a->role64 == 2) { *task += b; ++*ntask; }
        else if (!a->reclaimable) { *thr += b; ++*nthr; }
    }
}

// Pool-pressure events: reclaims (spaces emptied), bytes they freed, chunk allocations that failed,
// chunks opened smaller than asked, and Run() exits for CodeMemoryLow.
extern "C" void dynarmic_jit_pressure_stats(unsigned long long* reclaims, unsigned long long* reclaimed_bytes,
                                            unsigned long long* alloc_failures, unsigned long long* small_chunks,
                                            unsigned long long* bails) {
    using namespace Dynarmic::Backend::Arm64;
    *reclaims = g_reclaims.load();
    *reclaimed_bytes = g_reclaimed_bytes.load();
    *alloc_failures = g_alloc_failures.load();
    *small_chunks = g_small_chunks.load();
    *bails = g_bails.load();
}

// Purplish: cap on the A32 shared-cache space (bytes; 0 = none), and the blocks that went to task spaces past it.
extern "C" void dynarmic_set_shared_cap(size_t bytes) {
    Dynarmic::Backend::Arm64::AddressSpace::sc_cap_bytes.store(bytes, std::memory_order_relaxed);
}
extern "C" unsigned long long dynarmic_jit_sc_overflow() {
    return Dynarmic::Backend::Arm64::g_sc_overflow.load();
}

namespace Dynarmic::Backend::Arm64 {
std::atomic<size_t> AddressSpace::sc_cap_bytes{0};

bool AddressSpace::AtSharedCap() const {
    if (table_full.load(std::memory_order_relaxed)) {  // set only for the A32 shared-cache space (ReserveBlockHeadroom)
        return true;
    }
    const size_t cap = sc_cap_bytes.load(std::memory_order_relaxed);
    return cap && !reclaimable && role64 == 0 && (sc_capped.load(std::memory_order_relaxed) || reserved_bytes.load(std::memory_order_relaxed) >= cap);
}

// Purplish: the block table grows here, not inside an insert. FinishBlock, Link and FillDispatchSite insert keys
// (a block's own, one per link target); a rehash that could not allocate threw std::bad_alloc out of Link with the
// block half installed and ended the app (iOS 10 first boot on an iPhone 16 Pro, host VA out, 766k shared-cache
// blocks, 2026-12-20). The old and new bucket arrays coexist during a rehash, so this is the biggest single
// allocation the space makes. On failure the table is unchanged (tsl rehash builds the new table first): the block
// is refused, and the shared space stops taking new code (Resolve sends it to task spaces, as at the SC cap).
bool AddressSpace::ReserveBlockHeadroom() {
    if (reclaimable || role64 != 0) {
        return true;  // only the A32 shared-cache space (hundreds of thousands of keys; per-task tables stay small)
    }
    constexpr size_t kMargin = 256;  // keys one block (plus dispatch-site fills before the next) can add
    const size_t n = blocks.size();
    if (n + kMargin <= static_cast<size_t>(static_cast<double>(blocks.bucket_count()) * blocks.max_load_factor())) {
        return true;
    }
    static const size_t fail_at = [] {  // IOSUSER_JIT_TABLE_FAIL_AT=<keys> (test only): fail the growth past that size
        const char* e = std::getenv("IOSUSER_JIT_TABLE_FAIL_AT");
        return e ? static_cast<size_t>(std::atoll(e)) : size_t(0);
    }();
    try {
        if (fail_at && n >= fail_at) {
            throw std::bad_alloc();
        }
        std::unique_lock<JitTableMutex> table_lock(table_mu);
        blocks.reserve(std::max(n * 2, n + kMargin));
        return true;
    } catch (const std::bad_alloc&) {
        if (!table_full.exchange(true)) {
            std::fprintf(stderr, "[jit] shared-cache block table cannot grow past %zu keys (%zu buckets): new shared-cache code goes to task spaces\n",
                         n, blocks.bucket_count());
        }
        return false;
    }
}
}  // namespace Dynarmic::Backend::Arm64

// Purplish perf hook (native/host/perf.cpp sets it when IOSUSER_PERF=1; null = off, one load and branch per
// compile / invalidation, nothing on block-cache hits). Called on the thread doing the work, except kind 4.
//   0 block compiled: ns = GenerateIR + Emit wall (0 for one nested in another's Link), a = W, b = ns waited for space_mutex
//   1 block found after waiting for space_mutex (dispatcher lookup): ns = wait, a = W
//   2 InvalidateBasicBlocks: ns, a = blocks dropped     3 ClearCache: ns
//   4 fastmem fault patched to the slow path (FastmemCallback; may run in an exception handler: count only)
//   5 waited for space_mutex to invalidate / clear: ns = wait, a = W
//   6 dispatcher lookups (Resolve), batched per thread: a = lookups, b = of those, lookup cache hits
//     (sent every 1024 lookups and at Run() exit once 64 are pending; counted only while the hook is set)
// W = bit 0 shared-cache space, bits 1-2 what the holder was doing when the wait began (perf_holder:
// 0 lookup, 1 compile, 2 invalidate/clear, 3 reclaim). perf_holder is only written while the hook is set.
void (*dynarmic_perf_hook)(int kind, unsigned long long ns, unsigned long long a, unsigned long long b) = nullptr;
void (*dynarmic_pcache_record)(int role, const DynarmicPcacheBlock* b) = nullptr;
const DynarmicPcacheBlock* (*dynarmic_pcache_find)(int role, uint64_t desc, dynarmic_pcache_hash_fn hash, void* ctx) = nullptr;
namespace {
unsigned long long PerfNow() {
    return static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
thread_local int perf_depth = 0;  // GetOrEmit nesting (IOSUSER_JIT_XLINK: Link emits into the shared-cache space)
// Purplish parallel translation: space_mutex sections of GetOrEmit this thread is in (a nested GetOrEmit translates
// under the lock), and the Branch sites FinishBlock left for GetOrEmit to flush after unlocking.
thread_local int t_lock_depth = 0;
struct LockDepth {
    LockDepth() { ++t_lock_depth; }
    ~LockDepth() { --t_lock_depth; }
};
thread_local std::vector<Dynarmic::Backend::Arm64::CodePtr> t_defer_sites;
// Parallel translation counters: installed, dropped (another thread installed the block first), retranslated under
// the lock because guest code may have changed (epoch) / a page was hooked meanwhile, locked path because the block
// was too big for scratch / had fastmem patch sites or an interpret terminal; verify mode: same, different.
std::atomic<unsigned long long> g_par_installs{0}, g_par_dup{0}, g_par_stale{0}, g_par_hooked{0}, g_par_big{0}, g_par_other{0};
std::atomic<unsigned long long> g_par_vsame{0}, g_par_vdiff{0}, g_par_waits{0};
// Scratch buffers: a small free list shared by all threads (a buffer is held only while translating one block).
constexpr size_t kScratchBytes = 64 * 1024;
std::mutex g_scratch_mu;
std::vector<u32*> g_scratch_free;
std::atomic<size_t> g_scratch_count{0};
u32* ScratchGet() {
    {
        std::lock_guard<std::mutex> g(g_scratch_mu);
        if (!g_scratch_free.empty()) {
            u32* b = g_scratch_free.back();
            g_scratch_free.pop_back();
            return b;
        }
    }
    void* m = std::aligned_alloc(64, kScratchBytes);
    if (!m) {
        throw std::bad_alloc();
    }
    ++g_scratch_count;
    return static_cast<u32*>(m);
}
void ScratchPut(u32* b) {
    std::lock_guard<std::mutex> g(g_scratch_mu);
    g_scratch_free.push_back(b);
}
}  // namespace

extern "C" void dynarmic_jit_par_stats(unsigned long long* out, size_t n) {
    const unsigned long long v[] = {g_par_installs.load(), g_par_dup.load(), g_par_stale.load(), g_par_hooked.load(), g_par_big.load(),
                                    g_par_other.load(), g_par_vsame.load(), g_par_vdiff.load(), g_scratch_count.load(), g_par_waits.load()};
    for (size_t i = 0; i < n && i < sizeof(v) / sizeof(v[0]); i++) out[i] = v[i];
}

// Empty idle per-task spaces until about `want` bytes are back in the pool (host-side retry loops).
extern "C" size_t dynarmic_jit_reclaim(size_t want) {
    return Dynarmic::Backend::Arm64::AddressSpace::ReclaimIdleSpaces(want, nullptr);
}

namespace Dynarmic::Backend::Arm64 {
namespace {
constexpr s64 kBranchReach = 120ll << 20;  // B/BL reach is +-128 MB; keep a margin
s64 Distance(const void* from, const void* to) {
    return static_cast<s64>(mcl::bit_cast<u64>(to)) - static_cast<s64>(mcl::bit_cast<u64>(from));
}
}  // namespace

void AddressSpace::EmitChunkHelpers(PreludeInfo&) {
    ASSERT_FALSE("EmitChunkHelpers not implemented for this frontend");
}

size_t AddressSpace::UsedBytes() const {
    size_t n = static_cast<size_t>(code.offset());
    if (!extra_chunks.empty()) {
        n += code_cache_size;  // chunk 0
        for (size_t i = 0; i + 1 < extra_chunks.size(); i++) {
            n += extra_chunks[i]->size;
        }
    }
    return n;
}

const AddressSpace::ChunkRef& AddressSpace::FindChunk(CodePtr xp) const {
    const u64 p = mcl::bit_cast<u64>(xp);
    if (p >= cur_ref.rx && p < cur_ref.rx + cur_ref.size) {
        return cur_ref;
    }
    auto it = chunk_index.upper_bound(p);
    if (it != chunk_index.begin()) {
        --it;
        if (p < it->second.rx + it->second.size) {
            return it->second;
        }
    }
    std::fprintf(stderr, "[jit] addr %p outside: mem %p +%zx, %zu extra chunks, cache %zx, this=%p\n", (void*)xp, (void*)mem.ptr(), code_cache_size, extra_chunks.size(), code_cache_size, (void*)this);
    for (auto& ch : extra_chunks) std::fprintf(stderr, "   chunk %p +%zx\n", (void*)ch->mem.ptr(), ch->size);
    ASSERT_FALSE("code address outside the code cache");
}

CodePtr AddressSpace::Get(IR::LocationDescriptor descriptor) {
    if (const auto iter = blocks.find(descriptor); iter != blocks.end()) {
        return iter->second.code;
    }
    return nullptr;
}

void AddressSpace::ReserveBlockTables(size_t blocks) {
    std::lock_guard<std::recursive_mutex> space_lock(space_mutex);
    std::unique_lock<JitTableMutex> table_lock(table_mu);
    this->blocks.reserve(blocks);
}

thread_local AddressSpace* AddressSpace::tls_private = nullptr;

thread_local volatile u32* AddressSpace::tls_halt = nullptr;

namespace {
struct LookupCounts {
    u32 n, hits;
};
thread_local LookupCounts tls_lookups{0, 0};
}  // namespace

const std::atomic<u64> LookupCache::kNever{~0ull};

void LookupCache::Flush() {
    Entry* const p = e();
    for (size_t i = 0, n = size_t(1) << bits; i < n; i++) {
        p[i] = Entry{0, nullptr, 0, &kNever};
    }
    // evictions survive a flush: Jits that are flushed often (A64 invalidations) still grow to their working set.
}

LookupCache* LookupCache::Create(unsigned bits) {
    void* m = std::malloc(sizeof(LookupCache) + (sizeof(Entry) << bits));
    if (!m) {
        throw std::bad_alloc();
    }
    LookupCache* c = new (m) LookupCache;
    c->bits = bits;
    c->shift = 64 - bits;
    c->Flush();
    return c;
}

LookupCache::Entry& LookupCache::SlotFor(LookupCache** cache, u64 desc, unsigned min_bits) {
    LookupCache* c = *cache;
    if (!c) {
        c = *cache = Create(min_bits);  // first miss of this Jit
    } else if (c->bits < kMaxBits && c->evictions >= (u32(1) << c->bits)) {
        // Working set bigger than the cache: double it, keeping the entries (rehashed; a lost collision is a miss).
        LookupCache* const n = Create(c->bits + 1);
        const Entry* const old = c->e();
        for (size_t i = 0, k = size_t(1) << c->bits; i < k; i++) {
            if (old[i].gen) {
                n->e()[n->Index(old[i].desc)] = old[i];
            }
        }
        Destroy(c);
        c = *cache = n;
    }
    Entry& slot = c->e()[c->Index(desc)];
    if (slot.gen && slot.desc != desc) {
        ++c->evictions;  // counted here, where every miss that will fill this slot passes
    }
    return slot;
}

unsigned LookupCache::A64MinBits() {
    static const unsigned bits = [] {
        const char* e = std::getenv("PURPLISH_JIT_A64_LC_SMALL");
        if (!e) e = std::getenv("IOSUSER_JIT_A64_LC_SMALL");
        return (e && std::atoi(e) == 0) ? kMaxBits : kMinBits;
    }();
    return bits;
}

void EmitLookupProbe(oaknut::CodeGenerator& code, size_t cache_offset) {
    using namespace oaknut;
    using namespace oaknut::util;
    Label miss;
    code.LDR(X2, Xstate, cache_offset);
    code.CBZ(X2, miss);  // no cache yet (first miss creates it)
    code.MOV(X3, LookupCache::kHashMul);
    code.LDR(X1, X2);  // shift (header +0)
    code.MUL(X3, X0, X3);
    code.LSR(X3, X3, X1);
    code.ADD(X2, X2, X3, LSL, 5);
    code.LDP(X3, Xscratch0, X2, 32);  // desc, ptr (entries start after the 32-byte header)
    code.CMP(X3, X0);
    code.B(NE, miss);
    code.LDP(X3, X1, X2, 48);  // gen, genp
    code.LDAR(X1, X1);
    code.CMP(X1, X3);
    code.B(NE, miss);
    code.BR(Xscratch0);
    code.l(miss);
}

bool AddressSpace::LookupCacheOn() {
    // Read on first use (a guest thread: after the iPhone app has applied purplish.env).
    static const bool on = [] {
        const char* e = std::getenv("PURPLISH_JIT_LOOKUP_CACHE");
        if (!e) e = std::getenv("IOSUSER_JIT_LOOKUP_CACHE");
        return !e || std::atoi(e) != 0;
    }();
    return on;
}

void AddressSpace::FlushLookupCounts(u32 min) {
    LookupCounts& c = tls_lookups;
    if (c.n < min || !c.n) {
        return;
    }
    if (auto* const hook = dynarmic_perf_hook) {
        hook(6, 0, c.n, c.hits);
    }
    c = {0, 0};
}

void AddressSpace::BumpLookupGen() {
    lookup_gen.store(++g_lookup_gen_source, std::memory_order_seq_cst);
}

// Lookup cache hit path: no lock. Safety: an entry is used only if its tag equals the target space's
// current lookup_gen (acquire load). Every path that drops blocks or may reuse code memory bumps the
// generation under space_mutex before it changes anything, and the tag stored with an entry was read
// under space_mutex together with the pointer (GetOrEmit), so a pointer is never tagged with a generation
// newer than its validity. Race: a thread can load the old generation, then another thread bumps and
// drops / reuses, then the first thread jumps. That is the same window the locked path always had (it
// releases space_mutex before the dispatcher's BR X0), so this is no worse: dropped blocks keep their code
// until the space is cleared or reclaimed; reclaim needs no active thread in the space (Dekker in
// TryReclaim / EnterActive, seq_cst bump before reclaiming = false); ClearCache resetting code memory is
// requested per Jit (PerformRequestedCacheInvalidation, which also flushes the cache). Guest-visible
// invalidations reach a Jit through its halt word and its own InvalidateCacheRanges, which takes
// space_mutex, so its later generation loads see every earlier bump.
CodePtr AddressSpace::Resolve(IR::LocationDescriptor descriptor, LookupCache** cache) {
    AddressSpace* priv = tls_private ? tls_private : this;
    if (const unsigned every = StressSiteDropEvery()) {
        // Test only (IOSUSER_JIT_STRESS_SITEDROP=n): every n-th dispatcher lookup on this thread drops a block a
        // FastDispatchHint site was recently filled with (this task's space or the shared one, in turn), while
        // other threads may be running through the sites: exercises unlink + relink of cached sites.
        thread_local unsigned n = 0;
        if (++n % every == 0) {
            AddressSpace* s = ((n / every) & 1) && priv->sc_space ? priv->sc_space : priv;
            s->StressSiteDrop(n / every);
        }
    }
    const u32 pc = static_cast<u32>(descriptor.Value());
    if (const unsigned every = StressHookEvery()) {
        thread_local unsigned n = 0;
        if (++n % every == 0 && priv->sc_space && priv->InSharedRange(pc + 0x1000)) {
            priv->sc_space->StressMarkHooked(pc + 0x1000);
        }
    }
    // Purplish: a shared-cache page this task stored into (TaskPagePrivate) is translated in its own space.
    AddressSpace* target = (priv->sc_space && priv->InSharedRange(pc) && !priv->TaskPagePrivate(pc)) ? priv->sc_space : priv;
    const bool counting = dynarmic_perf_hook != nullptr;
    LookupCache::Entry* slot = nullptr;
    const u64 key = descriptor.Value();
    if (cache && LookupCacheOn()) {
        slot = &LookupCache::SlotFor(cache, key);
        if (slot->desc == key && slot->gen == target->lookup_gen.load(std::memory_order_acquire)) {
            if (counting) {
                LookupCounts& lc = tls_lookups;
                lc.hits++;
                if (++lc.n >= 1024) FlushLookupCounts(1024);
            }
            return slot->ptr;
        }
    }
    if (counting) {
        if (++tls_lookups.n >= 1024) FlushLookupCounts(1024);
    }
    u64 gen = 0;
    // Purplish: the shared space at its cap (AtSharedCap) only serves what it already holds.
    const bool sc_full = target != priv && target->AtSharedCap();
    CodePtr p = target->GetOrEmit(descriptor, &gen, !sc_full);
    if (!p && target != priv) {
        // The page went private for this task while this lookup was on its way into the shared space
        // (GetOrEmit refused to translate it there), or the shared space is at its cap or found no code memory:
        // translate it here instead. Unmodified shared-cache code translates the same in any space, and per-task
        // spaces are reclaimable.
        if (!priv->TaskPagePrivate(pc)) {
            ++g_sc_overflow;
        }
        target = priv;
        p = target->GetOrEmit(descriptor, &gen);
    }
    if (p) {
        if (slot) {
            // Counting: keep the inline probe missing so every lookup reaches here and hits are counted.
            *slot = LookupCache::Entry{key, p, gen, counting ? &LookupCache::kNever : &target->lookup_gen};
        }
        return p;
    }
    // Code pool exhausted: leave Run() with CodeMemoryLow (the dispatcher sees the halt word and returns
    // from run_code); the guest PC is untouched, so the next Run() retries this block.
    ++g_bails;
    if (tls_halt) {
        __atomic_or_fetch(tls_halt, static_cast<u32>(HaltReason::CodeMemoryLow), __ATOMIC_SEQ_CST);
    } else {
        std::fprintf(stderr, "[jit] code pool exhausted outside Run()\n");
        std::abort();
    }
    return mcl::bit_cast<CodePtr>(priv->prelude_info.return_to_dispatcher);
}

// Purplish: FastDispatchHint site cache fill (see address_space.h). Correctness rests on the block-link rules:
// the site is registered in this space's link_sites under descriptor before its desc is published, all under
// space_mutex, so every later drop of the target (InvalidateBasicBlocks, MarkHookedPage) points ptr back at the
// dispatcher and every retranslation at the new entry (RelinkForDescriptor), exactly like a MoveToScratch1 link;
// ClearCache / TryReclaim discard the sites with the code holding them. Only a target this space may link to
// directly is cached: its own block (so the link-site chain covers it) and not in a hooked page (LinkAllowed: a
// shared-space site runs for every task; a task that made the page private has it hooked here, see
// MarkHookedPage, and must reach its own translation through Resolve). The block must be the one Resolve just
// chose for this thread (same routing). Anything else marks the site never-cache: later misses take the
// dispatcher. desc is written once; a reader that sees it (acquire) sees a ptr that is the fill's or a later
// relink's, never one for another descriptor.
CodePtr AddressSpace::FillDispatchSite(IR::LocationDescriptor descriptor, LookupCache** cache, CodePtr lit) {
    const CodePtr p = Resolve(descriptor, cache);
    if (tls_halt && *tls_halt) {
        return p;  // CodeMemoryLow bail (p = the dispatcher) or another halt pending: leave the site empty for now
    }
    std::unique_lock<std::recursive_mutex> space_lock(space_mutex);
    const ChunkRef& ch = FindChunk(lit);
    auto* const slots = reinterpret_cast<std::atomic<u64>*>(reinterpret_cast<std::byte*>(ch.rw) + (reinterpret_cast<u64>(lit) - ch.rx));
    if (slots[0].load(std::memory_order_relaxed) != kDispatchSiteEmpty) {
        return p;  // another thread filled (or refused) it meanwhile
    }
    const oaknut::JitWriteScope write_scope;  // MAP_JIT mode: the literals are in code memory
    UnprotectCodeMemory();
    const CodePtr own = LinkAllowed(descriptor) ? Get(descriptor) : nullptr;
    if (!own || own != p) {
        slots[0].store(kDispatchSiteNever, std::memory_order_release);
        ++g_site_never;
    } else {
        {
            std::unique_lock<JitTableMutex> table_lock(table_mu);
            auto [ref, inserted] = blocks.try_emplace(descriptor, BlockSlot{nullptr, kNoSite});
            link_sites.push_back(LinkSite{lit, ref->second.sites, BlockRelocationType::DispatchSite});
            ref.value().sites = static_cast<u32>(link_sites.size() - 1);
        }
        slots[1].store(reinterpret_cast<u64>(own), std::memory_order_relaxed);
        slots[0].store(descriptor.Value(), std::memory_order_release);
        ++g_site_fills;
        if (StressSiteDropEvery()) {
            recent_site_targets[recent_site_n++ % recent_site_targets.size()] = descriptor.Value();
        }
    }
    ProtectCodeMemory();
    return p;
}

unsigned AddressSpace::StressSiteDropEvery() {
    static const unsigned every = [] {
        const char* e = std::getenv("IOSUSER_JIT_STRESS_SITEDROP");
        return e ? static_cast<unsigned>(std::atoi(e)) : 0u;
    }();
    return every;
}

unsigned AddressSpace::StressHookEvery() {
    static const unsigned every = [] {
        const char* e = std::getenv("IOSUSER_JIT_STRESS_HOOK");
        return e ? static_cast<unsigned>(std::atoi(e)) : 0u;
    }();
    return every;
}

void AddressSpace::StressSiteDrop(unsigned pick) {
    std::unique_lock<std::recursive_mutex> space_lock(space_mutex);
    if (!recent_site_n) {
        return;
    }
    const u64 d = recent_site_targets[pick % std::min<size_t>(recent_site_n, recent_site_targets.size())];
    tsl::robin_set<IR::LocationDescriptor> one;
    one.insert(IR::LocationDescriptor{d});
    InvalidateBasicBlocks(one);  // the guest code is unchanged: the next lookup translates it again
}

unsigned long long AddressSpace::PerfLock(std::unique_lock<std::recursive_mutex>& lk, unsigned long long& wait_ns, u8 doing) {
    unsigned long long cause = 0;
    wait_ns = 0;
    if (!lk.try_lock()) {
        cause = perf_holder.load(std::memory_order_relaxed);
        const auto w0 = PerfNow();
        lk.lock();
        wait_ns = PerfNow() - w0;
    }
    perf_holder.store(doing, std::memory_order_relaxed);
    return (reclaimable ? 0ull : 1ull) | (cause << 1);
}

CodePtr AddressSpace::GetOrEmit(IR::LocationDescriptor descriptor, u64* gen_out, bool may_emit) {
    // Hit path without space_mutex. The generation is read before the lookup: every change that drops an
    // entry also bumps lookup_gen after it (under table_mu), so a pointer seen just before its erase is tagged
    // with a generation that is already stale; entries are inserted only after their code is flushed.
    {
        const u64 gen = lookup_gen.load(std::memory_order_acquire);
        const u64 key = descriptor.Value();
        L2Entry& e = l2[L2Index(key)];
        // Seqlock read: data loads are relaxed, bracketed by seq (acquire) and an acquire fence + re-read.
        if (const u64 s1 = e.seq.load(std::memory_order_acquire); !(s1 & 1)) {
            const u64 d = e.desc.load(std::memory_order_relaxed);
            const CodePtr p = e.ptr.load(std::memory_order_relaxed);
            const u64 g = e.gen.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (e.seq.load(std::memory_order_relaxed) == s1 && d == key && g == gen) {
                if (gen_out) {
                    *gen_out = gen;
                }
                return p;
            }
        }
        std::shared_lock<JitTableMutex> table_lock(table_mu);
        if (const auto iter = blocks.find(descriptor); iter != blocks.end() && iter->second.code) {
            const CodePtr p = iter->second.code;
            table_lock.unlock();
            // Fill (skip if another thread is filling this entry). gen was read before the lookup, so the
            // pointer is never tagged with a generation newer than its validity (see Resolve).
            u64 s = e.seq.load(std::memory_order_relaxed);
            if (!(s & 1) && e.seq.compare_exchange_strong(s, s + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                std::atomic_thread_fence(std::memory_order_release);
                e.desc.store(key, std::memory_order_relaxed);
                e.ptr.store(p, std::memory_order_relaxed);
                e.gen.store(gen, std::memory_order_relaxed);
                e.seq.store(s + 2, std::memory_order_release);
            }
            if (gen_out) {
                *gen_out = gen;
            }
            return p;
        }
    }
    auto* const hook = dynarmic_perf_hook;
    // Purplish parallel translation: translate into scratch before taking space_mutex (see ParTranslate). Not when
    // this thread already holds a space's lock (a nested GetOrEmit: IOSUSER_JIT_XLINK links), and not with the
    // precompiled cache installing (its blocks need the lock anyway; it is checked first below).
    ParBlock par;
    unsigned long long par_ns = 0;
    struct InflightClaim {
        std::atomic<u64>* slot = nullptr;
        ~InflightClaim() {
            if (slot) {
                slot->store(0, std::memory_order_release);  // after the install and unlock (or a locked-path translation)
                slot->notify_all();
            }
        }
    } claim;  // destroyed after space_lock (declared before it)
    if (may_emit && !t_lock_depth && ParEmitAllowed() && !(dynarmic_pcache_find && PcacheRole()) && ParEmitMode()) {
        const u64 key = descriptor.Value() + 1;
        std::atomic<u64>& slot = inflight[static_cast<size_t>((key * LookupCache::kHashMul) >> (64 - kInflightBits))];
        u64 cur = 0;
        if (slot.compare_exchange_strong(cur, key, std::memory_order_acq_rel, std::memory_order_acquire)) {
            claim.slot = &slot;
        }
        if (cur == key) {
            // Another thread is translating this block: wait for it, then find it under the lock as usual.
            ++g_par_waits;
            while (slot.load(std::memory_order_acquire) == key) {
                slot.wait(key, std::memory_order_acquire);
            }
        } else {
            const auto t0 = hook ? PerfNow() : 0;
            ParTranslate(descriptor, par);
            par_ns = hook ? PerfNow() - t0 : 0;
            static const unsigned delay_us = [] {
                const char* e = std::getenv("IOSUSER_JIT_PAR_DELAY_US");  // test only: widen the translate-install window
                return e ? static_cast<unsigned>(std::atoi(e)) : 0u;
            }();
            if (delay_us && par.buf) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
            }
        }
    }
    std::unique_lock<std::recursive_mutex> space_lock(space_mutex, std::defer_lock);
    unsigned long long wait_ns = 0, wait_a = 0;
    if (hook) {
        wait_a = PerfLock(space_lock, wait_ns, 0);
    } else {
        space_lock.lock();
    }
    LockDepth depth_guard;
    if (CodePtr block_entry = Get(descriptor)) {
        if (par.buf) {
            ++g_par_dup;  // another thread installed it while this one translated: drop ours
        }
        if (gen_out) {
            *gen_out = lookup_gen.load(std::memory_order_relaxed);  // under space_mutex
        }
        if (wait_ns) {
            hook(1, wait_ns, wait_a, 0);
        }
        return block_entry;
    }
    if (!may_emit) {
        return nullptr;
    }
    if (AnyHookedPages() && tls_private && tls_private != this && tls_private->sc_space == this &&
        tls_private->TaskPagePrivate(static_cast<u32>(descriptor.Value()))) {
        // Purplish: the requesting task made this page private after choosing this space (its store into the
        // page may land while we translate): never translate its patched code into the cross-task space.
        // Resolve retries in the task's own space. (MarkHookedPage takes space_mutex after the task's page bit
        // is set and before the store, so a translation that got the lock first read the unpatched code; one made
        // outside the lock, ParTranslate, is installed only if MarkHookedPage has not bumped emit_epoch since.)
        return nullptr;
    }
    if (!ReserveBlockHeadroom()) {
        return nullptr;  // shared-cache table out of host memory: Resolve translates it in the task space
    }
    // Purplish MAP_JIT mode: this thread writes code from here (translation, linking, new chunks) and is back to
    // RX before it returns to JIT code.
    const oaknut::JitWriteScope write_scope;

    if (dynarmic_pcache_find && PcacheRole()) {
        if (CodePtr p = InstallCached(descriptor)) {
            if (gen_out) {
                *gen_out = lookup_gen.load(std::memory_order_relaxed);
            }
            return p;
        }
    }

    if (par.buf) {
        if (hook) {
            perf_holder.store(1, std::memory_order_relaxed);
        }
        std::vector<CodePtr>& sites = t_defer_sites;
        sites.clear();
        bool no_mem = false;
        const auto t0 = hook ? PerfNow() : 0;
        CodePtr p = ParInstall(descriptor, par, &no_mem);
        if (p || no_mem) {
            if (gen_out) {
                *gen_out = lookup_gen.load(std::memory_order_relaxed);
            }
            if (hook) {
                hook(0, par_ns + (PerfNow() - t0), wait_a, wait_ns);
            }
            space_lock.unlock();
            // Branch sites relinked to the new block (flushed itself before they were patched): until this flush
            // another core may still fetch their unlinked form, which goes through the dispatcher.
            for (CodePtr site : sites) {
                mem.invalidate(reinterpret_cast<u32*>(site), 4);
            }
            return p;  // nullptr: no code memory
        }
        // Guest code changed, a page was hooked, or no room without clearing: translate here, under the lock.
    }

    if (!hook) {
        IR::Block ir_block = GenerateIR(descriptor);
        const EmittedBlockInfo block_info = Emit(std::move(ir_block));
        if (gen_out) {
            *gen_out = lookup_gen.load(std::memory_order_relaxed);  // after any ClearCache inside Emit
        }
        return block_info.entry_point;  // nullptr: no code memory
    }
    const auto t0 = PerfNow();
    perf_holder.store(1, std::memory_order_relaxed);
    ++perf_depth;
    IR::Block ir_block = GenerateIR(descriptor);
    const EmittedBlockInfo block_info = Emit(std::move(ir_block));
    --perf_depth;
    if (gen_out) {
        *gen_out = lookup_gen.load(std::memory_order_relaxed);
    }
    hook(0, perf_depth ? 0 : PerfNow() - t0, wait_a, wait_ns);
    return block_info.entry_point;  // nullptr: no code memory
}

void AddressSpace::InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& descriptors) {
    auto* const hook = dynarmic_perf_hook;
    std::unique_lock<std::recursive_mutex> space_lock(space_mutex, std::defer_lock);
    if (hook) {
        unsigned long long wait_ns;
        const auto a = PerfLock(space_lock, wait_ns, 2);
        if (wait_ns) {
            hook(5, wait_ns, a, 0);
        }
    } else {
        space_lock.lock();
    }
    BumpEmitEpoch();  // before the empty return: a translation in flight may have read the changed code
    const auto t0 = hook ? PerfNow() : 0;
    size_t dropped = 0;
    struct Report {
        decltype(hook) h;
        unsigned long long t0;
        size_t& n;
        ~Report() {
            if (h) h(2, PerfNow() - t0, n, 0);
        }
    } report{hook, t0, dropped};
    if (descriptors.empty()) {
        return;  // nothing in the range (still reported as one invalidation)
    }
    // MAP_JIT mode: also called from callbacks (fastmem, guest stores to code), which return straight to JIT code.
    const oaknut::JitWriteScope write_scope;
    UnprotectCodeMemory();

    for (const auto& descriptor : descriptors) {
        const auto iter = blocks.find(descriptor);
        if (iter == blocks.end() || !iter->second.code) {
            continue;
        }
        if (!dropped) {
            BumpLookupGen();  // before the first block goes (lookup caches miss from here on)
        }

        // Unlink before removal because InvalidateBasicBlocks can be called within a fastmem callback,
        // and the currently executing block may have references to itself which need to be unlinked.
        RelinkForDescriptor(descriptor, nullptr);

        {
            std::unique_lock<JitTableMutex> table_lock(table_mu);
            // Kept with its link sites (their code may still be running; a retranslation relinks them).
            if (iter->second.sites == kNoSite) {
                blocks.erase(iter);
            } else {
                blocks.find(descriptor).value().code = nullptr;
            }
            block_count--;
        }
        dropped++;
    }
    if (dropped) {
        std::unique_lock<JitTableMutex> table_lock(table_mu);
        BumpLookupGen();  // after the erases too (GetOrEmit hit path)
    }

    ProtectCodeMemory();
}

void AddressSpace::ClearCache() {
    auto* const hook = dynarmic_perf_hook;
    std::unique_lock<std::recursive_mutex> space_lock(space_mutex, std::defer_lock);
    if (hook) {
        unsigned long long wait_ns;
        const auto a = PerfLock(space_lock, wait_ns, 2);
        if (wait_ns) {
            hook(5, wait_ns, a, 0);
        }
    } else {
        space_lock.lock();
    }
    struct Report {
        decltype(hook) h;
        unsigned long long t0;
        ~Report() {
            if (h) h(3, PerfNow() - t0, 0, 0);
        }
    } report{hook, hook ? PerfNow() : 0};
    BumpEmitEpoch();
    BumpLookupGen();  // code memory may be reused below
    {
        std::unique_lock<JitTableMutex> table_lock(table_mu);
        blocks.clear();
        block_count = 0;
        BumpLookupGen();
    }
    link_sites.clear();
    fastmem_patches.clear();
    if (!extra_chunks.empty() && shared_space_users <= 1) {
        extra_chunks.clear();
        chunk_index.clear();
        code.~CodeGenerator();
        new (&code) oaknut::CodeGenerator(mem.wptr(), mem.ptr());
        cur_chunk_size = code_cache_size;
        cur_ref = ChunkRef{mcl::bit_cast<u64>(mem.ptr()), mem.wptr(), code_cache_size, &prelude_info, mcl::bit_cast<u64>(mem.ptr()), mcl::bit_cast<u64>(mem.ptr()) + static_cast<u64>(prelude_info.end_of_prelude)};
        chunk_index.emplace(cur_ref.rx, cur_ref);
    }
    if (extra_chunks.empty()) {
        code.set_offset(prelude_info.end_of_prelude);
    }
}

void AddressSpace::DumpDisassembly() const {
    for (u32* ptr = mem.ptr(); ptr < code.xptr<u32*>(); ptr++) {
        std::printf("%s", Common::DisassembleAArch64(*ptr, mcl::bit_cast<u64>(ptr)).c_str());
    }
}

size_t AddressSpace::GetRemainingSize() {
    return cur_chunk_size - static_cast<size_t>(code.offset());
}

bool AddressSpace::AddChunk(size_t min_size) {
    const oaknut::JitWriteScope write_scope;  // MAP_JIT mode: helpers are emitted into the new chunk
    // Prefer a slice right after the current chunk (keeps a space's code within B range, so links stay direct).
    const void* hint = reinterpret_cast<const void*>(cur_ref.rx + cur_ref.size);
    const auto round64k = [](size_t x) { return (x + 0xffff) & ~size_t(0xffff); };
    size_t n = code_cache_size;
    if (reclaimable) {
        // Purplish: a growing task space takes bigger chunks (a quarter of what it holds, up to 512 KB): fewer
        // pool slices, a shorter free-list scan, fewer helper copies. Unused tails go back with the space.
        n = std::max(n, std::min(round64k(reserved_bytes.load() / 4), size_t(512) << 10));
    }
    if (min_size > n) {
        n = round64k(min_size);  // oversized block: a one-off larger chunk
    }
    // Pool exhausted (oaknut throws bad_alloc before touching `code`): empty idle per-task spaces and
    // retry; then smaller chunks (a 4 MB shared-cache chunk may find no 4 MB hole), down to what this
    // block needs.
    const size_t floor = std::max(round64k(min_size), size_t(64) << 10);
    if (const size_t cap = sc_cap_bytes.load(std::memory_order_relaxed); cap && !reclaimable && role64 == 0) {
        // Purplish: the A32 shared-cache space stops at its cap (Resolve sends the rest to task spaces). Take a
        // smaller last chunk that still fits, else refuse.
        const size_t have = reserved_bytes.load();
        const size_t room = have < cap ? ((cap - have) & ~size_t(0xffff)) : 0;
        if (room < floor) {
            if (!sc_capped.exchange(true)) {
                std::fprintf(stderr, "[jit] shared-cache space at its cap (%zu MB): new shared-cache code goes to task spaces\n", cap >> 20);
            }
            return false;
        }
        n = std::min(n, room);
    }
    std::unique_ptr<Chunk> chunk;
    bool reclaimed = false;
    while (!chunk) {
        try {
            chunk = std::make_unique<Chunk>(n, hint);
        } catch (const std::bad_alloc&) {
            ++g_alloc_failures;
            if (!reclaimed) {
                reclaimed = true;
                ReclaimIdleSpaces(std::max(n, size_t(16) << 20), this);
                continue;
            }
            if (n > floor) {
                n = std::max(floor, round64k(n / 2));
                ++g_small_chunks;
                continue;
            }
            // Purplish: the terminal failure (1st, 2nd, 4th, ...), with what was really asked last.
            static std::atomic<u64> terminal{0};
            const u64 k = ++terminal;
            if ((k & (k - 1)) == 0) {
                std::fprintf(stderr, "[jit] no code memory: %s space wanted %zu KB (block needs %zu KB) after reclaim and halving; failure %llu\n",
                             reclaimable ? "task" : "shared", n >> 10, min_size >> 10, (unsigned long long)k);
            }
            return false;
        }
    }
    tail_bytes += GetRemainingSize();
    reserved_bytes += n;
    if (!std::getenv("IOSUSER_JIT_NO_EH")) {
        chunk->eh.Register(chunk->mem, n);
        chunk->eh.SetFastmemCallback([this](u64 host_pc) {
            return FastmemCallback(host_pc);
        });
    }
    code.~CodeGenerator();
    new (&code) oaknut::CodeGenerator(chunk->mem.wptr(), chunk->mem.ptr());
    cur_chunk_size = n;
    const u64 b = mcl::bit_cast<u64>(chunk->mem.ptr());
    // Reuse helpers already within B/BL range of the whole new chunk (usual with nearest-slice placement).
    const auto reaches = [&](const ChunkRef& r) {
        return std::max(b + n, r.helpers_hi) - std::min(b, r.helpers_lo) < static_cast<u64>(kBranchReach);
    };
    const PreludeInfo* helpers;
    u64 helpers_lo, helpers_hi;
    const ChunkRef& chunk0 = chunk_index.at(mcl::bit_cast<u64>(mem.ptr()));
    if (reaches(cur_ref)) {
        helpers = cur_ref.helpers, helpers_lo = cur_ref.helpers_lo, helpers_hi = cur_ref.helpers_hi;
    } else if (reaches(chunk0)) {
        helpers = chunk0.helpers, helpers_lo = chunk0.helpers_lo, helpers_hi = chunk0.helpers_hi;
    } else {
        EmitChunkHelpers(chunk->helpers);
        chunk->helpers.end_of_prelude = code.offset();
        chunk->mem.invalidate(chunk->mem.ptr(), static_cast<size_t>(code.offset()));
        helpers = &chunk->helpers, helpers_lo = b, helpers_hi = b + static_cast<u64>(code.offset());
        static std::atomic<u64> copies{0};
        const u64 c = ++copies;
        if (JitStatsOn() && (c & (c - 1)) == 0) {
            std::fprintf(stderr, "[jit] helper copies: %llu (%zu bytes each; chunk 0 prelude %zu bytes)\n", (unsigned long long)c, (size_t)code.offset(), (size_t)prelude_info.end_of_prelude);
        }
    }
    cur_ref = ChunkRef{b, chunk->mem.wptr(), n, helpers, helpers_lo, helpers_hi};
    chunk_index.emplace(cur_ref.rx, cur_ref);
    extra_chunks.push_back(std::move(chunk));
    return true;
}

void AddressSpace::RegisterSpace() {
    std::lock_guard<std::mutex> g(g_spaces_mu);
    g_spaces.push_back(this);
}

void AddressSpace::UnregisterSpace() {
    std::lock_guard<std::mutex> g(g_spaces_mu);
    g_spaces.erase(std::remove(g_spaces.begin(), g_spaces.end(), this), g_spaces.end());
}

void AddressSpace::EnterActive() {
#ifdef __APPLE__
    last_active.store((long long)clock_gettime_nsec_np(CLOCK_UPTIME_RAW_APPROX), std::memory_order_relaxed);   // commpage read, no syscall
#else
    last_active.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
#endif
    for (;;) {
        active_threads.fetch_add(1, std::memory_order_seq_cst);
        if (!reclaiming.load(std::memory_order_seq_cst)) {
            return;
        }
        // A reclaim is emptying this space (it holds space_mutex throughout): wait for it, then retry.
        active_threads.fetch_sub(1, std::memory_order_seq_cst);
        std::lock_guard<std::recursive_mutex> g(space_mutex);
    }
}

bool AddressSpace::TryReclaim() {
    if (!reclaimable) {
        return false;
    }
    std::unique_lock<std::recursive_mutex> lk(space_mutex, std::try_to_lock);
    if (!lk.owns_lock() || extra_chunks.empty()) {
        return false;
    }
    if (dynarmic_perf_hook) {
        perf_holder.store(3, std::memory_order_relaxed);
    }
    // Dekker with EnterActive (both seq_cst): either this sees the thread's increment, or the thread
    // sees `reclaiming` and waits on space_mutex.
    reclaiming.store(true, std::memory_order_seq_cst);
    if (active_threads.load(std::memory_order_seq_cst) != 0) {
        reclaiming.store(false, std::memory_order_seq_cst);
        return false;
    }
    // Lookup caches of parked / idle Jits may hold pointers into the chunks freed below: they miss from here
    // on (seq_cst, before reclaiming = false, so a thread that gets back in via EnterActive sees it).
    BumpEmitEpoch();
    BumpLookupGen();
    {
        std::unique_lock<JitTableMutex> table_lock(table_mu);
        blocks.clear();
        block_count = 0;
        BumpLookupGen();
    }
    link_sites.clear();
    fastmem_patches.clear();
    extra_chunks.clear();  // back to the pool
    chunk_index.clear();
    code.~CodeGenerator();
    new (&code) oaknut::CodeGenerator(mem.wptr(), mem.ptr());
    code.set_offset(prelude_info.end_of_prelude);
    cur_chunk_size = code_cache_size;
    cur_ref = ChunkRef{mcl::bit_cast<u64>(mem.ptr()), mem.wptr(), code_cache_size, &prelude_info, mcl::bit_cast<u64>(mem.ptr()), mcl::bit_cast<u64>(mem.ptr()) + static_cast<u64>(prelude_info.end_of_prelude)};
    chunk_index.emplace(cur_ref.rx, cur_ref);
    OnReclaim();
    reserved_bytes = code_cache_size;
    tail_bytes = 0;
    reclaim_gen.fetch_add(1, std::memory_order_seq_cst);
    reclaiming.store(false, std::memory_order_seq_cst);
    return true;
}

size_t AddressSpace::ReclaimIdleSpaces(size_t want, const AddressSpace* except) {
    std::lock_guard<std::mutex> g(g_spaces_mu);
    struct Cand { size_t r; long long t; AddressSpace* a; };
    std::vector<Cand> cand;
    for (AddressSpace* a : g_spaces) {
        const size_t r = a->reserved_bytes.load();
        if (a != except && a->reclaimable && r > a->code_cache_size && a->active_threads.load() == 0) {
            cand.push_back({r, a->last_active.load(std::memory_order_relaxed), a});
        }
    }
    // Idle longest first (its code is the least likely to be needed soon), then biggest.
    std::sort(cand.begin(), cand.end(), [](const Cand& x, const Cand& y) { return x.t != y.t ? x.t < y.t : x.r > y.r; });
    size_t freed = 0;
    size_t n = 0;
    for (auto& [r, t, a] : cand) {
        (void)t;
        if (freed >= want) {
            break;
        }
        if (a->TryReclaim()) {
            freed += r - a->code_cache_size;
            n++;
        }
    }
    g_reclaims += n;
    g_reclaimed_bytes += freed;
    if (JitStatsOn() && n) {
        std::fprintf(stderr, "[jit] pool pressure: emptied %zu idle task spaces, %zu KB freed (asked %zu KB; %zu candidates)\n", n, freed >> 10, want >> 10, cand.size());
    }
    return freed;
}

oaknut::CodeGenerator AddressSpace::MakeCodeGeneratorAt(CodePtr xp) {
    const ChunkRef& ch = FindChunk(xp);
    oaknut::CodeGenerator c{ch.rw, reinterpret_cast<u32*>(ch.rx)};
    c.set_xptr(reinterpret_cast<u32*>(xp));
    return c;
}

EmittedBlockInfo AddressSpace::Emit(IR::Block block) {
    // Room needed: a generous bound for this block (EmitArm64 does not bounds-check; inside a pool
    // an overrun would hit the next slice, so the post-emit check below is fatal). Observed on an
    // iOS 6 boot: ~150 bytes for tiny blocks, ~15-65 bytes per IR inst for big ones, at most ~50%
    // of this bound (IOSUSER_JIT_STATS prints the worst ratio).
    const size_t n_inst = block.size();
    const size_t estimate = n_inst * 128 + 2048;
    // (The old fixed margin, cache/4 or 1 MB, left up to a quarter of every chunk unused.)
    if (GetRemainingSize() < estimate) {
#ifdef OAKNUT_DUAL_MAP
        // Never clear here: other threads may have return addresses in the cache (idle spaces are
        // reclaimed instead, see TryReclaim). No code memory: emit nothing, the caller leaves Run().
        const size_t tail = GetRemainingSize();
        if (!AddChunk(estimate + 8192)) {
            return EmittedBlockInfo{};
        }
        g_tail_waste += tail;
#else
        ClearCache();
#endif
    }

    UnprotectCodeMemory();

    if (role64 || (role32 && (dynarmic_pcache_record || dynarmic_pcache_find))) {
        // Purplish pcache: A64 code-space blocks start 16-byte aligned, so a cached block (emission depends on the
        // entry address mod 8, MoveToScratch1 literals) always matches and verifies against a fresh translation.
        // A32 spaces pad only while the cache is on, so their code layout is unchanged without it.
        while (code.xptr<std::uintptr_t>() & 15) {
            code.NOP();
        }
    }
    const u64 pc_desc = block.Location().Value();
    const u64 pc_end_desc = block.EndLocation().Value();
    const IR::Terminal pc_term = block.GetTerminal();
    const bool pc_interp = (boost::get<IR::Term::Interpret>(&pc_term) != nullptr);
    const size_t start_off = static_cast<size_t>(code.offset());
    // Purplish profiling (IOSUSER_JIT_BLOCKMAP=<file>): one line per emitted block, "host size guest_desc ir_insts",
    // to map sampled host PCs back to guest code. IOSUSER_JIT_DUMPPC=<hex pc>[,<hex pc>...]: those blocks' IR and
    // host code on stderr.
    static FILE* blockmap = [] { const char* e = std::getenv("IOSUSER_JIT_BLOCKMAP"); return e ? std::fopen(e, "w") : nullptr; }();
    static const std::vector<u32> dump_pcs = [] {
        std::vector<u32> v;
        if (const char* e = std::getenv("IOSUSER_JIT_DUMPPC")) for (char* q = const_cast<char*>(e); *q;) { v.push_back((u32)std::strtoul(q, &q, 16)); while (*q == ',') q++; }
        return v;
    }();
    const bool dump_this = !dump_pcs.empty() && std::find(dump_pcs.begin(), dump_pcs.end(), static_cast<u32>(pc_desc)) != dump_pcs.end();
    if (dump_this) std::fprintf(stderr, "[jitdump] block %08x (desc %llx)\n%s\n", (u32)pc_desc, (unsigned long long)pc_desc, IR::DumpBlock(block).c_str());
    EmittedBlockInfo block_info = EmitArm64(code, std::move(block), GetEmitConfig(), fastmem_manager);
    const size_t used = static_cast<size_t>(code.offset()) - start_off;
    if (blockmap) {
        static std::mutex bm_mu;
        std::lock_guard<std::mutex> g(bm_mu);
        std::fprintf(blockmap, "%llx %zx %llx %zu\n", (unsigned long long)reinterpret_cast<u64>(block_info.entry_point), used, (unsigned long long)pc_desc, n_inst);
        std::fflush(blockmap);
    }
    if (dump_this) {
        const u32* w = reinterpret_cast<const u32*>(block_info.entry_point);
        for (size_t i = 0; i < used / 4; i++) std::fprintf(stderr, "[jitdump] %08x %s\n", w[i], Common::DisassembleAArch64(w[i], reinterpret_cast<u64>(w + i)).c_str());
    }
    if (static_cast<size_t>(code.offset()) > cur_chunk_size) {
        std::fprintf(stderr, "[jit] block of %zu bytes (%zu IR insts) overran its chunk (offset %zx > %zx)\n", used, n_inst, (size_t)code.offset(), cur_chunk_size);
        ASSERT_FALSE("JIT block overran its chunk");
    }
    if (used > g_max_block_bytes.load(std::memory_order_relaxed)) {
        g_max_block_bytes = used;
        if (JitStatsOn() && used >= 65536) {
            std::fprintf(stderr, "[jit] largest block so far: %zu bytes (%zu IR insts)\n", used, n_inst);
        }
    }
    const size_t pct = used * 100 / estimate;
    if (pct > g_max_fill_pct.load(std::memory_order_relaxed)) {
        g_max_fill_pct = pct;
        if (JitStatsOn() && pct >= 20) {
            std::fprintf(stderr, "[jit] worst block size / estimate so far: %zu%% (%zu bytes, %zu IR insts); chunk tails left unused %zu KB\n", pct, used, n_inst, (size_t)(g_tail_waste.load() >> 10));
        }
    }

    {
        static std::atomic<u64> total_blocks{0};
        const u64 nb = ++total_blocks;
        if (JitStatsOn() && (nb & 0xffff) == 0) {
            std::fprintf(stderr, "[jit] blocks emitted (all spaces): %llu; this space %zu blocks, %zu keys / %zu buckets, %zu link sites\n",
                         (unsigned long long)nb, block_count, blocks.size(), blocks.bucket_count(), link_sites.size());
        }
    }

    for (const auto& [offset, patch] : block_info.fastmem_patch_info) {
        fastmem_patches.insert_or_assign(block_info.entry_point + offset, patch);
    }
    FinishBlock(block_info, block.Location());

    RegisterNewBasicBlock(block, block_info);

    if (auto* const rec = dynarmic_pcache_record; rec && PcacheRole() && block_info.pcache_ok && !pc_interp && block_info.fastmem_patch_info.empty()) {
        // Purplish pcache: offer the block (bytes as linked; the loader re-links every relocation and link site).
        if (const u64 h = GuestHash(pc_desc, pc_end_desc)) {
            std::vector<DynarmicPcacheReloc> rel;
            std::vector<DynarmicPcacheLink> lnk;
            rel.reserve(block_info.relocations.size());
            lnk.reserve(block_info.block_relocations.size());
            for (const auto& r : block_info.relocations) {
                rel.push_back({static_cast<u32>(r.code_offset), static_cast<u32>(r.target)});
            }
            for (const auto& l : block_info.block_relocations) {
                lnk.push_back({l.target.Value(), l.code_offset, static_cast<u32>(l.type)});
            }
            const DynarmicPcacheBlock b{pc_desc, pc_end_desc, h, reinterpret_cast<const uint8_t*>(block_info.entry_point),
                                        static_cast<u32>(block_info.size), static_cast<u32>(reinterpret_cast<u64>(block_info.entry_point) & 15),
                                        rel.data(), static_cast<u32>(rel.size()), lnk.data(), static_cast<u32>(lnk.size())};
            rec(PcacheRole(), &b);
        }
    }

    return block_info;
}

void AddressSpace::FinishBlock(EmittedBlockInfo& block_info, IR::LocationDescriptor location, std::vector<CodePtr>* defer_sites) {
    Link(block_info);
    // Purplish (S1): flush the new block from the icache before any other block can branch to it.
    // RelinkForDescriptor patches live blocks that other threads of a shared space may be running;
    // flushing only afterwards let such a thread jump into stale icache lines (e.g. zeros prefetched
    // past the previous block's end) -> SIGILL on a valid instruction.
    mem.invalidate(reinterpret_cast<u32*>(block_info.entry_point), block_info.size);
    {
        // Purplish: published only now (GetOrEmit's hit path takes no space_mutex). Self-references Link left
        // unlinked are patched by the relink below.
        std::unique_lock<JitTableMutex> table_lock(table_mu);
        auto [it, inserted] = blocks.try_emplace(location, BlockSlot{nullptr, kNoSite});
        ASSERT(!it->second.code);
        it.value().code = block_info.entry_point;
        block_count++;
    }
    RelinkForDescriptor(location, block_info.entry_point, defer_sites);
    ProtectCodeMemory();
}

int AddressSpace::ParEmitMode() {
    // Read on first use (a guest thread: after the iPhone app has applied purplish.env).
    static const int mode = [] {
        const char* e = std::getenv("PURPLISH_JIT_PAR_EMIT");
        if (!e) e = std::getenv("IOSUSER_JIT_PAR_EMIT");
        return e ? std::atoi(e) : 0;  // off by default: ios6 boot CPU 21.6 -> 19.8 s (-8%) off; on only cuts cold-start wall time
    }();
    return mode;
}

AddressSpace::ParBlock::~ParBlock() {
    if (buf) {
        ScratchPut(buf);
    }
}

// Purplish parallel translation, first half (no lock held). The translation reads guest code (GenerateIR: code words,
// constant memory) exactly as under the lock; what the lock gave the locked path is that no invalidation of this
// space could complete between that read and the block's registration (InvalidateBasicBlocks needs space_mutex, and
// a later one finds the block in block_ranges). Here the space's emit_epoch, read (acquire) before the first guest
// code read, stands in for it: every invalidation bumps it under space_mutex, and ParInstall installs only if it is
// unchanged, so an invalidation either precedes the read (its code change is visible to it) or follows the
// registration (it drops the block). Hooked pages change emit_epoch too (MarkHookedPage), so StopBeforeHookedPage's
// cut and the requester's TaskPagePrivate route are re-checked under the lock as well.
// The emitter is position-independent apart from relocations and link sites (filled by Link at the destination)
// and literal / slot alignment (EmitBlockLinkRelocation pads on xptr mod 8, code.align on the offset): the scratch
// buffer is 16-byte aligned with the block at offset `align`, and ParInstall starts it at the same address mod 16.
void AddressSpace::ParTranslate(IR::LocationDescriptor descriptor, ParBlock& par) {
    const u32 pc = static_cast<u32>(descriptor.Value());
    if (AnyHookedPages() && tls_private && tls_private != this && tls_private->sc_space == this && tls_private->TaskPagePrivate(pc)) {
        return;  // the locked path refuses it (Resolve retries in the task's own space)
    }
    par.epoch = emit_epoch.load(std::memory_order_acquire);
    IR::Block ir_block = GenerateIR(descriptor);
    const size_t estimate = ir_block.size() * 128 + 2048;  // Emit's bound (EmitArm64 does not bounds-check)
    if (estimate + 16 > kScratchBytes) {
        ++g_par_big;
        return;
    }
    const IR::Terminal term = ir_block.GetTerminal();
    if (boost::get<IR::Term::Interpret>(&term)) {
        ++g_par_other;
        return;
    }
    par.desc = ir_block.Location().Value();
    par.end_desc = ir_block.EndLocation().Value();
    // Emit pads every block to 16 while the precompiled cache records (A32) or always (A64); else start where the
    // next block will most likely go (no padding unless another block got there first).
    const bool pad16 = role64 || (role32 && (dynarmic_pcache_record || dynarmic_pcache_find));
    par.align = pad16 ? 0 : (next_align.load(std::memory_order_relaxed) & 15);
    if (dynarmic_pcache_record && PcacheRole()) {
        par.hash = GuestHash(par.desc, par.end_desc);
    }
    par.buf = ScratchGet();
    oaknut::CodeGenerator sc{par.buf, par.buf};
    sc.set_offset(par.align);
    par.ebi = EmitArm64(sc, std::move(ir_block), GetEmitConfig(), fastmem_manager);
    if (static_cast<size_t>(sc.offset()) > kScratchBytes) {
        std::fprintf(stderr, "[jit] block of %zu bytes overran the %zu-byte scratch buffer\n", par.ebi.size, kScratchBytes);
        ASSERT_FALSE("JIT block overran its scratch buffer");
    }
    if (!par.ebi.fastmem_patch_info.empty()) {
        ++g_par_other;
        ScratchPut(par.buf);
        par.buf = nullptr;
    }
}

// Second half, under space_mutex (GetOrEmit has re-checked Get, may_emit and the requester's TaskPagePrivate, and
// holds a JitWriteScope). Same checks and install as InstallCached plus the epoch; FinishBlock links it exactly like
// a fresh block (helper relocations, outgoing links, icache flush before it is published, incoming relinks).
CodePtr AddressSpace::ParInstall(IR::LocationDescriptor descriptor, ParBlock& par, bool* no_mem) {
    if (emit_epoch.load(std::memory_order_relaxed) != par.epoch) {
        ++g_par_stale;
        return nullptr;
    }
    const u32 pc = static_cast<u32>(par.desc);
    if (SpansIntoHooked(pc, static_cast<u32>(par.end_desc))) {
        ++g_par_hooked;  // (an epoch change covers this; belt and braces)
        return nullptr;
    }
    const size_t size = par.ebi.size;
    const size_t need = size + 16;
    if (GetRemainingSize() < need) {
#ifdef OAKNUT_DUAL_MAP
        const size_t tail = GetRemainingSize();
        if (!AddChunk(need + 8192)) {
            *no_mem = true;  // as Emit: no code memory (or the shared space at its cap)
            return nullptr;
        }
        g_tail_waste += tail;
#else
        return nullptr;  // the locked path clears the cache
#endif
    }

    UnprotectCodeMemory();
    while ((code.xptr<std::uintptr_t>() & 15) != par.align) {
        code.NOP();
    }
    EmittedBlockInfo block_info;
    block_info.entry_point = code.xptr<CodePtr>();
    block_info.size = size;
    const u32* const src = reinterpret_cast<const u32*>(reinterpret_cast<const std::byte*>(par.buf) + par.align);

    if (ParEmitMode() == 2) {
        // Verify: translate again here, as the locked path would (at this very address), and compare before linking.
        IR::Block again = GenerateIR(descriptor);
        if (again.size() * 128 + 2048 + 16 <= kScratchBytes) {
            u32* const vb = ScratchGet();
            oaknut::CodeGenerator vc{vb, reinterpret_cast<u32*>(block_info.entry_point - par.align)};
            vc.set_offset(par.align);
            const EmittedBlockInfo e2 = EmitArm64(vc, std::move(again), GetEmitConfig(), fastmem_manager);
            bool same = e2.size == size && std::memcmp(reinterpret_cast<const std::byte*>(vb) + par.align, src, size) == 0 &&
                        e2.relocations.size() == par.ebi.relocations.size() && e2.block_relocations.size() == par.ebi.block_relocations.size();
            for (size_t i = 0; same && i < e2.relocations.size(); i++) {
                same = e2.relocations[i].code_offset == par.ebi.relocations[i].code_offset && e2.relocations[i].target == par.ebi.relocations[i].target;
            }
            for (size_t i = 0; same && i < e2.block_relocations.size(); i++) {
                const auto& a = e2.block_relocations[i];
                const auto& b = par.ebi.block_relocations[i];
                same = a.target == b.target && a.code_offset == b.code_offset && a.type == b.type;
            }
            same = same && e2.pcache_ok == par.ebi.pcache_ok && e2.fastmem_patch_info.empty();
            const unsigned long long n = same ? ++g_par_vsame : ++g_par_vdiff;
            if (!same && n <= 20) {
                std::fprintf(stderr, "[jit] par-emit verify: block %llx DIFFERENT (size %zu vs %zu, align %u, at %p)\n",
                             (unsigned long long)par.desc, e2.size, size, par.align, (void*)block_info.entry_point);
            }
            if (((g_par_vsame + g_par_vdiff) & 0xffff) == 0) {
                std::fprintf(stderr, "[jit] par-emit verify: %llu same, %llu DIFFERENT\n", g_par_vsame.load(), g_par_vdiff.load());
            }
            ScratchPut(vb);
        }
    }

    std::memcpy(code.wptr<u32*>(), src, size);
    code.set_offset(code.offset() + static_cast<std::ptrdiff_t>(size));
    next_align.store(static_cast<u32>(code.xptr<std::uintptr_t>() & 15), std::memory_order_relaxed);
    block_info.relocations = std::move(par.ebi.relocations);
    block_info.block_relocations = std::move(par.ebi.block_relocations);
    block_info.pcache_ok = par.ebi.pcache_ok;
    FinishBlock(block_info, descriptor, &t_defer_sites);
    RegisterCachedBlock(par.desc, par.end_desc);  // A32: block_ranges, as RegisterNewBasicBlock

    if (auto* const rec = dynarmic_pcache_record; rec && par.hash && block_info.pcache_ok) {
        std::vector<DynarmicPcacheReloc> rel;
        std::vector<DynarmicPcacheLink> lnk;
        rel.reserve(block_info.relocations.size());
        lnk.reserve(block_info.block_relocations.size());
        for (const auto& r : block_info.relocations) {
            rel.push_back({static_cast<u32>(r.code_offset), static_cast<u32>(r.target)});
        }
        for (const auto& l : block_info.block_relocations) {
            lnk.push_back({l.target.Value(), l.code_offset, static_cast<u32>(l.type)});
        }
        const DynarmicPcacheBlock b{par.desc, par.end_desc, par.hash, reinterpret_cast<const uint8_t*>(block_info.entry_point),
                                    static_cast<u32>(block_info.size), static_cast<u32>(reinterpret_cast<u64>(block_info.entry_point) & 15),
                                    rel.data(), static_cast<u32>(rel.size()), lnk.data(), static_cast<u32>(lnk.size())};
        rec(PcacheRole(), &b);
    }
    const unsigned long long n = ++g_par_installs;
    if (JitStatsOn() && (n & 0xffff) == 0) {
        std::fprintf(stderr, "[jit] par emit: %llu installed, %llu dropped (dup), %llu waits, %llu retranslated (epoch %llu, hooked %llu), locked path: %llu big, %llu other; %zu scratch buffers\n",
                     n, g_par_dup.load(), g_par_waits.load(), g_par_stale.load() + g_par_hooked.load(), g_par_stale.load(), g_par_hooked.load(), g_par_big.load(), g_par_other.load(), g_scratch_count.load());
    }
    return block_info.entry_point;
}

// Purplish pcache: a cached block (dynarmic_pcache_find, guest code verified by hash) copied in at the same
// alignment mod 16 and linked like a fresh one. nullptr: none, or no code memory (the caller translates).
CodePtr AddressSpace::InstallCached(IR::LocationDescriptor descriptor) {
    const DynarmicPcacheBlock* b = dynarmic_pcache_find(
        PcacheRole(), descriptor.Value(),
        [](void* ctx, uint64_t d, uint64_t e) -> uint64_t { return static_cast<AddressSpace*>(ctx)->GuestHash(d, e); }, this);
    if (!b || (b->code_size & 3) || b->align >= 16 || (b->align & 3)) {
        return nullptr;
    }
    if (SpansIntoHooked(static_cast<u32>(descriptor.Value()), static_cast<u32>(b->end_desc))) {
        return nullptr;  // Purplish: runs on into a hooked page (shared space): translate it fresh, cut at the page
    }
    const size_t need = b->code_size + 64;
    if (GetRemainingSize() < need) {
#ifdef OAKNUT_DUAL_MAP
        const size_t tail = GetRemainingSize();
        if (!AddChunk(need + 8192)) {
            return nullptr;
        }
        g_tail_waste += tail;
#else
        return nullptr;
#endif
    }

    UnprotectCodeMemory();
    while ((code.xptr<std::uintptr_t>() & 15) != b->align) {
        code.NOP();
    }
    EmittedBlockInfo block_info;
    block_info.entry_point = code.xptr<CodePtr>();
    block_info.size = b->code_size;
    const u32* w = reinterpret_cast<const u32*>(b->code);
    for (u32 i = 0; i < b->code_size / 4; ++i) {
        code.dw(w[i]);
    }
    block_info.relocations.reserve(b->n_relocs);
    for (u32 i = 0; i < b->n_relocs; ++i) {
        block_info.relocations.push_back(Relocation{static_cast<std::ptrdiff_t>(b->relocs[i].offset), static_cast<LinkTarget>(b->relocs[i].target)});
    }
    block_info.block_relocations.reserve(b->n_links);
    for (u32 i = 0; i < b->n_links; ++i) {
        block_info.block_relocations.push_back(BlockRelocation{IR::LocationDescriptor{b->links[i].target}, b->links[i].offset, static_cast<BlockRelocationType>(b->links[i].type)});
    }
    const u64 end_desc = b->end_desc;
    FinishBlock(block_info, descriptor);
    RegisterCachedBlock(descriptor.Value(), end_desc);
    return block_info.entry_point;
}

void AddressSpace::Link(EmittedBlockInfo& block_info) {
    using namespace oaknut;
    using namespace oaknut::util;

    // Helpers of the chunk this block lives in (each chunk has its own copy, within B/BL range).
    const PreludeInfo& prelude_info = *FindChunk(block_info.entry_point).helpers;

    for (auto [ptr_offset, target] : block_info.relocations) {
        auto c = MakeCodeGeneratorAt(block_info.entry_point + ptr_offset);

        switch (target) {
        case LinkTarget::ReturnToDispatcher:
            c.B(prelude_info.return_to_dispatcher);
            break;
        case LinkTarget::ReturnFromRunCode:
            c.B(prelude_info.return_from_run_code);
            break;
        case LinkTarget::PageTableSlowPath:
            ASSERT(prelude_info.page_table_slow_path);
            c.BL(prelude_info.page_table_slow_path);
            break;
        case LinkTarget::ExclusiveSlowPath:
            ASSERT(prelude_info.exclusive_slow_path);
            c.BL(prelude_info.exclusive_slow_path);
            break;
        case LinkTarget::ReturnToDispatcherSetPC:
            ASSERT(prelude_info.return_to_dispatcher_set_pc);
            c.BL(prelude_info.return_to_dispatcher_set_pc);
            break;
        case LinkTarget::ReadMemory8:
            c.BL(prelude_info.read_memory_8);
            break;
        case LinkTarget::ReadMemory16:
            c.BL(prelude_info.read_memory_16);
            break;
        case LinkTarget::ReadMemory32:
            c.BL(prelude_info.read_memory_32);
            break;
        case LinkTarget::ReadMemory64:
            c.BL(prelude_info.read_memory_64);
            break;
        case LinkTarget::ReadMemory128:
            c.BL(prelude_info.read_memory_128);
            break;
        case LinkTarget::WrappedReadMemory8:
            c.BL(prelude_info.wrapped_read_memory_8);
            break;
        case LinkTarget::WrappedReadMemory16:
            c.BL(prelude_info.wrapped_read_memory_16);
            break;
        case LinkTarget::WrappedReadMemory32:
            c.BL(prelude_info.wrapped_read_memory_32);
            break;
        case LinkTarget::WrappedReadMemory64:
            c.BL(prelude_info.wrapped_read_memory_64);
            break;
        case LinkTarget::WrappedReadMemory128:
            c.BL(prelude_info.wrapped_read_memory_128);
            break;
        case LinkTarget::ExclusiveReadMemory8:
            c.BL(prelude_info.exclusive_read_memory_8);
            break;
        case LinkTarget::ExclusiveReadMemory16:
            c.BL(prelude_info.exclusive_read_memory_16);
            break;
        case LinkTarget::ExclusiveReadMemory32:
            c.BL(prelude_info.exclusive_read_memory_32);
            break;
        case LinkTarget::ExclusiveReadMemory64:
            c.BL(prelude_info.exclusive_read_memory_64);
            break;
        case LinkTarget::ExclusiveReadMemory128:
            c.BL(prelude_info.exclusive_read_memory_128);
            break;
        case LinkTarget::WriteMemory8:
            c.BL(prelude_info.write_memory_8);
            break;
        case LinkTarget::WriteMemory16:
            c.BL(prelude_info.write_memory_16);
            break;
        case LinkTarget::WriteMemory32:
            c.BL(prelude_info.write_memory_32);
            break;
        case LinkTarget::WriteMemory64:
            c.BL(prelude_info.write_memory_64);
            break;
        case LinkTarget::WriteMemory128:
            c.BL(prelude_info.write_memory_128);
            break;
        case LinkTarget::WrappedWriteMemory8:
            c.BL(prelude_info.wrapped_write_memory_8);
            break;
        case LinkTarget::WrappedWriteMemory16:
            c.BL(prelude_info.wrapped_write_memory_16);
            break;
        case LinkTarget::WrappedWriteMemory32:
            c.BL(prelude_info.wrapped_write_memory_32);
            break;
        case LinkTarget::WrappedWriteMemory64:
            c.BL(prelude_info.wrapped_write_memory_64);
            break;
        case LinkTarget::WrappedWriteMemory128:
            c.BL(prelude_info.wrapped_write_memory_128);
            break;
        case LinkTarget::ExclusiveWriteMemory8:
            c.BL(prelude_info.exclusive_write_memory_8);
            break;
        case LinkTarget::ExclusiveWriteMemory16:
            c.BL(prelude_info.exclusive_write_memory_16);
            break;
        case LinkTarget::ExclusiveWriteMemory32:
            c.BL(prelude_info.exclusive_write_memory_32);
            break;
        case LinkTarget::ExclusiveWriteMemory64:
            c.BL(prelude_info.exclusive_write_memory_64);
            break;
        case LinkTarget::ExclusiveWriteMemory128:
            c.BL(prelude_info.exclusive_write_memory_128);
            break;
        case LinkTarget::CallSVC:
            c.BL(prelude_info.call_svc);
            break;
        case LinkTarget::ExceptionRaised:
            c.BL(prelude_info.exception_raised);
            break;
        case LinkTarget::InstructionSynchronizationBarrierRaised:
            c.BL(prelude_info.isb_raised);
            break;
        case LinkTarget::InstructionCacheOperationRaised:
            c.BL(prelude_info.ic_raised);
            break;
        case LinkTarget::DataCacheOperationRaised:
            c.BL(prelude_info.dc_raised);
            break;
        case LinkTarget::GetCNTPCT:
            c.BL(prelude_info.get_cntpct);
            break;
        case LinkTarget::AddTicks:
            c.BL(prelude_info.add_ticks);
            break;
        case LinkTarget::GetTicksRemaining:
            c.BL(prelude_info.get_ticks_remaining);
            break;
        case LinkTarget::FastDispatchFill:
            ASSERT(prelude_info.fast_dispatch_fill);
            c.B(prelude_info.fast_dispatch_fill);
            break;
        default:
            ASSERT_FALSE("Invalid relocation target");
        }
    }

    if (!block_info.block_relocations.empty()) {
        // Sites first, under one exclusive table lock (an insert may rehash `blocks` under the hit path).
        std::unique_lock<JitTableMutex> table_lock(table_mu);
        for (const auto& [target_descriptor, code_offset, type] : block_info.block_relocations) {
            auto [ref, inserted] = blocks.try_emplace(target_descriptor, BlockSlot{nullptr, kNoSite});
            link_sites.push_back(LinkSite{block_info.entry_point + code_offset, ref->second.sites, type});
            ref.value().sites = static_cast<u32>(link_sites.size() - 1);
        }
    }
    for (const auto& [target_descriptor, code_offset, type] : block_info.block_relocations) {
        const CodePtr site = block_info.entry_point + code_offset;
        // Purplish: never a direct link into a hooked page (shared space): a task that patched it must reach it
        // through Resolve (its own translation), so these sites stay on the dispatcher path.
        CodePtr target_ptr = LinkAllowed(target_descriptor) ? Get(target_descriptor) : nullptr;
        static const bool xlink = [] { const char* e = std::getenv("IOSUSER_JIT_XLINK"); return e && std::atoi(e) != 0; }();
        if (!target_ptr && sc_space && xlink) {
            // Direct link into the cross-task shared space (translated now if needed; never invalidated).
            const u32 pc = static_cast<u32>(target_descriptor.Value());
            if (InSharedRange(pc) && !TaskPagePrivate(pc)) {  // a page this task patched: its own translation
                CodePtr t = sc_space->GetOrEmit(target_descriptor);
                const auto d = t ? Distance(block_info.entry_point, t) : kBranchReach;
                if (t && d > -kBranchReach && d < kBranchReach) {
                    target_ptr = t;
                } else {
                    CountFarLink("xlink");
                }
            }
        }
        LinkBlockLink(site, target_ptr, type);
    }
}

void AddressSpace::LinkBlockLink(const CodePtr site, const CodePtr target_ptr, const BlockRelocationType type) {
    using namespace oaknut;
    using namespace oaknut::util;

    {
        auto c = MakeCodeGeneratorAt(site);

        switch (type) {
        case BlockRelocationType::Branch:
            if (target_ptr) {
                const s64 d = Distance(site, target_ptr);
                if (d > -kBranchReach && d < kBranchReach) {
                    c.B((void*)target_ptr);
                } else {
                    CountFarLink("branch");
                    c.NOP();  // unlinked form: falls through to the dispatcher path
                }
            } else {
                c.NOP();
            }
            break;
        case BlockRelocationType::MoveToScratch1: {
            // LDR Xscratch1, literal at site + 8 (see EmitBlockLinkRelocation): store the literal atomically.
            const ChunkRef& ch = FindChunk(site);
            const void* t = target_ptr ? (const void*)target_ptr : (const void*)ch.helpers->return_to_dispatcher;
            auto* slot = reinterpret_cast<std::atomic<u64>*>(reinterpret_cast<std::byte*>(ch.rw) + (reinterpret_cast<u64>(site) + 8 - ch.rx));
            slot->store(reinterpret_cast<u64>(t), std::memory_order_release);
            break;
        }
        case BlockRelocationType::DispatchSite: {
            // Purplish: FastDispatchHint site cache: only its ptr literal (site + 8) changes, one atomic data
            // store; its desc (site + 0) stays the target's descriptor. Unlinked = the dispatcher (any chunk's:
            // the site jumps there with BR), which resolves from the guest state as before.
            const ChunkRef& ch = FindChunk(site);
            const void* t = target_ptr ? (const void*)target_ptr : (const void*)ch.helpers->return_to_dispatcher;
            auto* slot = reinterpret_cast<std::atomic<u64>*>(reinterpret_cast<std::byte*>(ch.rw) + (reinterpret_cast<u64>(site) + 8 - ch.rx));
            slot->store(reinterpret_cast<u64>(t), std::memory_order_release);
            ++(target_ptr ? g_site_relinks : g_site_unlinks);
            break;
        }
        default:
            ASSERT_FALSE("Invalid BlockRelocationType");
        }
    }
}

void AddressSpace::RelinkForDescriptor(IR::LocationDescriptor target_descriptor, CodePtr target_ptr, std::vector<CodePtr>* defer_sites) {
    if (target_ptr && !LinkAllowed(target_descriptor)) {
        return;  // Purplish: a hooked page (shared space): its sites stay unlinked (MarkHookedPage unlinked them)
    }
    const auto ref = blocks.find(target_descriptor);
    if (ref == blocks.end()) {
        return;
    }
    for (u32 i = ref->second.sites; i != kNoSite; i = link_sites[i].next) {
        const LinkSite& s = link_sites[i];
        LinkBlockLink(s.site, target_ptr, s.type);
        // Purplish: MoveToScratch1 only rewrites the data literal its LDR reads (data side, release
        // store): no instruction bytes change, so no icache flush. Only a Branch site needs one.
        if (s.type == BlockRelocationType::Branch) {
            if (defer_sites && target_ptr) {
                defer_sites->push_back(s.site);  // NOP -> B new block: the NOP form stays correct until flushed
            } else {
                mem.invalidate(reinterpret_cast<u32*>(s.site), 4);
            }
        }
    }
}

FakeCall AddressSpace::FastmemCallback(u64 host_pc) {
    std::lock_guard<std::recursive_mutex> space_lock(space_mutex);
    {
        const auto host_ptr = mcl::bit_cast<CodePtr>(host_pc);

        const auto patch_entry = fastmem_patches.find(host_ptr);
        if (patch_entry == fastmem_patches.end()) {
            goto fail;
        }

        const auto fc = patch_entry->second.fc;

        if (auto* const hook = dynarmic_perf_hook) {
            hook(4, 0, 0, 0);
        }
        if (patch_entry->second.recompile) {
            const auto marker = patch_entry->second.marker;
            fastmem_manager.MarkDoNotFastmem(marker);
            InvalidateBasicBlocks({std::get<0>(marker)});
        }

        return fc;
    }

fail:
    fmt::print("dynarmic: Segfault happened within JITted code at host_pc = {:016x}\n", host_pc);
    fmt::print("Segfault wasn't at a fastmem patch location!\n");
    ASSERT_FALSE("segfault");
}

bool JitTableMutex::Rw() {
    static const bool on = [] {
        const char* e = std::getenv("PURPLISH_JIT_RWLOCK");
        if (!e) e = std::getenv("IOSUSER_JIT_RWLOCK");
        return !e || std::atoi(e) != 0;
    }();
    return on;
}

}  // namespace Dynarmic::Backend::Arm64

// Purplish pcprof: host code address -> guest block. For each of the n host PCs, the block whose code starts
// closest below it in any live space: desc_out = its LocationDescriptor value (0 if none), off_out = pc - block
// start, shared_out bit 0 = shared-cache space, bit 1 = A64 space (A32 spaces have role32 set; A64 spaces are never
// reclaimable, so for them "shared" is role64 == 1). Takes every space's table lock in turn (shared): a debug tool.
extern "C" void dynarmic_jit_resolve_pcs(const uintptr_t* pcs, size_t n, unsigned long long* desc_out, unsigned* off_out,
                                         unsigned char* shared_out) {
    using namespace Dynarmic::Backend::Arm64;
    struct B { uintptr_t code; u64 desc; unsigned char flags; };
    std::vector<B> all;
    {
        std::lock_guard<std::mutex> g(g_spaces_mu);
        for (AddressSpace* a : g_spaces) {
            const bool a64 = a->role32 == 0;
            const unsigned char fl = (unsigned char)((a64 ? a->role64 == 1 : !a->IsReclaimable()) | (a64 ? 2 : 0));
            a->ForEachBlock([&](u64 desc, const void* code) { all.push_back({(uintptr_t)code, desc, fl}); });
            // Helpers (dispatcher, memory trampolines): desc = bit 63 | PreludeInfo index from run_code
            a->ForEachHelper([&](size_t i, const void* code) { all.push_back({(uintptr_t)code, (1ull << 63) | i, fl}); });
        }
    }
    std::sort(all.begin(), all.end(), [](const B& x, const B& y) { return x.code < y.code; });
    for (size_t i = 0; i < n; i++) {
        auto it = std::upper_bound(all.begin(), all.end(), pcs[i], [](uintptr_t pc, const B& b) { return pc < b.code; });
        if (it == all.begin() || pcs[i] - (it - 1)->code > (1u << 20)) { desc_out[i] = 0; off_out[i] = 0; shared_out[i] = 0; continue; }
        --it;
        desc_out[i] = it->desc; off_out[i] = (unsigned)(pcs[i] - it->code); shared_out[i] = it->flags;
    }
}
