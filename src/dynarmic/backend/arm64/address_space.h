/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <map>
#include <deque>
#include <atomic>
#include <memory>
#include <vector>
#include <mutex>
#include <shared_mutex>
#include <pthread.h>
#include <optional>

#include <mcl/stdint.hpp>
#include <oaknut/code_block.hpp>
#include <oaknut/oaknut.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/fastmem.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/location_descriptor.h"

// Purplish perf hook (address_space.cpp; null unless the host turns it on).
extern "C" void (*dynarmic_perf_hook)(int kind, unsigned long long ns, unsigned long long a, unsigned long long b);

namespace Dynarmic::Backend::Arm64 {

// Purplish: per-Jit dispatcher lookup cache (lock-free hit path of Resolve). Direct-mapped, descriptor ->
// host code pointer. Owned by one Jit (allocated on its first miss) and only touched by the thread running
// that Jit. Each entry carries the lookup_gen of the space it came from; generations are unique across
// all spaces (one global source), so a tag that equals the target space's current generation proves the
// entry came from that space after its last drop. PURPLISH_JIT_LOOKUP_CACHE / IOSUSER_JIT_LOOKUP_CACHE:
// 0 = always take the space lock (old path), 1 = cache (default).
// Purplish: sized per Jit. A new cache has 2^kMinBits entries (8 KB) and doubles, up to 2^kMaxBits (64 KB),
// each time this Jit's lookups have evicted a live entry as many times as it has slots: most threads sit
// blocked and do few lookups, so they stay small. Owned by one Jit and touched only by the thread running it
// (Resolve replaces it on that thread); Create / Destroy, not new / delete.
struct LookupCache {
    static constexpr unsigned kMinBits = 8;
    static constexpr unsigned kMaxBits = 11;
    static constexpr u64 kHashMul = 0x9E3779B97F4A7C15ull;
    struct Entry {
        u64 desc;
        CodePtr ptr;
        u64 gen;                        // 0 = empty (generations start at 1)
        const std::atomic<u64>* genp;   // lookup_gen of the space ptr came from; &kNever = always miss
    };
    // Holds ~0, which no generation reaches: empty entries (and entries Resolve wants to see again,
    // for hit counting) point here so the dispatcher's inline probe misses them.
    static const std::atomic<u64> kNever;
    // Header (32 bytes, EmitLookupProbe reads `shift` at +0 and the entries from +32).
    u64 shift;          // 64 - bits
    u32 bits;
    u32 evictions = 0;  // live entries replaced since this size was set
    u64 pad[2] = {};
    Entry* e() { return reinterpret_cast<Entry*>(this + 1); }
    size_t Index(u64 desc) const { return static_cast<size_t>((desc * kHashMul) >> shift); }
    static LookupCache* Create(unsigned bits);
    static void Destroy(LookupCache* c) { std::free(c); }
    // The slot for desc, after growing the cache when it has been evicting a lot (may replace *cache).
    // min_bits: size of a new cache.
    static Entry& SlotFor(LookupCache** cache, u64 desc, unsigned min_bits = kMinBits);
    // Size of a new A64 cache: kMinBits (grows like A32). PURPLISH_JIT_A64_LC_SMALL / IOSUSER_JIT_A64_LC_SMALL=0:
    // kMaxBits (old: full size from the start; on 12-15 small caches made iOS 7 boot +10% CPU, before the
    // rwlock block table and A64 code-page tracking).
    static unsigned A64MinBits();
    void Flush();
};
static_assert(sizeof(LookupCache::Entry) == 32);  // EmitLookupProbe indexes with LSL 5
static_assert(sizeof(LookupCache) == 32);         // EmitLookupProbe: entries at +32

// Dispatcher fast path: probes the running Jit's LookupCache inline (the same hit rule as Resolve /
// Route: desc equal and entry gen equal to the source space's current lookup_gen, acquire). Expects the
// descriptor key in X0; branches to the block on a hit, falls through on a miss (key still in X0).
// cache_offset: offsetof(JitState, lookup_cache). Clobbers X1-X3 and Xscratch0.
void EmitLookupProbe(oaknut::CodeGenerator& code, size_t cache_offset);

// Purplish: the block table's reader-writer lock (AddressSpace::table_mu). libc++ std::shared_mutex takes one internal
// mutex for every lock_shared, so readers on many threads (GetOrEmit's hit path) queue and kernel-spin on it even with
// no writer; pthread_rwlock_t admits a reader with one atomic. PURPLISH_JIT_RWLOCK / IOSUSER_JIT_RWLOCK=0: the old
// std::shared_mutex (A/B). The choice is read once, before the first lock.
class JitTableMutex {
public:
    JitTableMutex() = default;
    ~JitTableMutex() { pthread_rwlock_destroy(&rw_); }
    JitTableMutex(const JitTableMutex&) = delete;
    JitTableMutex& operator=(const JitTableMutex&) = delete;
    void lock() { Rw() ? (void)pthread_rwlock_wrlock(&rw_) : sm_.lock(); }
    bool try_lock() { return Rw() ? pthread_rwlock_trywrlock(&rw_) == 0 : sm_.try_lock(); }
    void unlock() { Rw() ? (void)pthread_rwlock_unlock(&rw_) : sm_.unlock(); }
    void lock_shared() { Rw() ? (void)pthread_rwlock_rdlock(&rw_) : sm_.lock_shared(); }
    bool try_lock_shared() { return Rw() ? pthread_rwlock_tryrdlock(&rw_) == 0 : sm_.try_lock_shared(); }
    void unlock_shared() { Rw() ? (void)pthread_rwlock_unlock(&rw_) : sm_.unlock_shared(); }
    static bool Rw();

private:
    pthread_rwlock_t rw_ = PTHREAD_RWLOCK_INITIALIZER;
    std::shared_mutex sm_;
};

class AddressSpace {
public:
    explicit AddressSpace(size_t code_cache_size);
    virtual ~AddressSpace();

    virtual IR::Block GenerateIR(IR::LocationDescriptor) const = 0;

    CodePtr Get(IR::LocationDescriptor descriptor);

    // gen_out (optional): lookup_gen read under space_mutex, valid for the returned pointer.
    // may_emit false: lookup only (nullptr on a miss).
    CodePtr GetOrEmit(IR::LocationDescriptor descriptor, u64* gen_out = nullptr, bool may_emit = true);
    // Purplish: the A32 cross-task shared-cache space stops growing at this many reserved bytes (0 = no cap); past
    // it, shared-cache code it does not hold yet is translated in the running task's own (reclaimable) space.
    static std::atomic<size_t> sc_cap_bytes;
    std::atomic<bool> sc_capped{false};  // AddChunk refused a chunk that would pass the cap
    std::atomic<bool> table_full{false};  // the block table could not grow (host memory out): emit no more here
    bool AtSharedCap() const;
    // Under space_mutex, before a new block records anything: room in `blocks` for its keys (growing it now, while
    // a failed allocation can still refuse the block). False: no room (table_full set for the shared space).
    bool ReserveBlockHeadroom();

    // Cross-task code sharing: PCs in [sc_lo, sc_hi) are translated into sc_space (shared by every task),
    // everything else into the space of the task running on this host thread (tls_private).
    // cache: the calling Jit's lookup cache slot (A32JitState::lookup_cache), or nullptr.
    CodePtr Resolve(IR::LocationDescriptor descriptor, LookupCache** cache = nullptr);
    // Purplish: first miss of an A32 FastDispatchHint site cache (helper fast_dispatch_fill; this = the space whose
    // code holds the site, lit = the executable address of its {desc, ptr} literal pair, emit_arm64.h). Resolves
    // descriptor exactly like the dispatcher, then, if the site is still empty, fills it with that block when this
    // space may link to it (its own block, LinkAllowed), else marks it kDispatchSiteNever. Returns the code to run.
    CodePtr FillDispatchSite(IR::LocationDescriptor descriptor, LookupCache** cache, CodePtr lit);
    // Test only (IOSUSER_JIT_STRESS_SITEDROP): drop one of the blocks sites were recently filled with.
    static unsigned StressSiteDropEvery();
    void StressSiteDrop(unsigned pick);
    // Test only (IOSUSER_JIT_STRESS_HOOK=n): every n-th dispatcher lookup on a thread marks the next guest page hooked
    // in the shared-cache space (A32 MarkHookedPage; no task's page goes private, so guest behaviour is unchanged):
    // races hooked pages with translations in flight.
    static unsigned StressHookEvery();
    virtual void StressMarkHooked(u32 /*addr*/) {}
    std::array<u64, 64> recent_site_targets{};  // under space_mutex
    size_t recent_site_n = 0;
    // Perf hook: report this thread's pending lookup counts (hook kind 6) if at least `min` lookups.
    static void FlushLookupCounts(u32 min);
    static bool LookupCacheOn();
    // Purplish: parallel translation (PURPLISH_JIT_PAR_EMIT / IOSUSER_JIT_PAR_EMIT): 0 = off (every miss translates
    // under space_mutex), 1 = on (default), 2 = on and verify each block against a fresh translation at its address.
    static int ParEmitMode();
    AddressSpace* sc_space = nullptr;
    u32 sc_lo = 0;
    u32 sc_hi = 0;
    u32 sc_lo2 = 0;  // second shared range (A32: dyld's text), empty when 0
    u32 sc_hi2 = 0;
    bool InSharedRange(u32 pc) const { return (pc >= sc_lo && pc < sc_hi) || (pc >= sc_lo2 && pc < sc_hi2); }
    static thread_local AddressSpace* tls_private;

    // Purplish per-page shared-cache privatisation (a task that patched shared-cache code, Substrate hooks).
    // Task side (a per-task space): host-owned bitmap of the guest 4K pages in [task_pages_lo, +task_pages_n
    // pages) this task stored into. Resolve translates those pages in the task's own space; every other page
    // of the shared range keeps using sc_space. The bitmap pointer is published late (atomic; null = none).
    const std::atomic<std::atomic<u64>*>* task_pages = nullptr;
    u32 task_pages_lo = 0;
    u32 task_pages_n = 0;
    // Set by the first Jit of the task, before any thread runs in this space; later calls (the same values) are no-ops.
    void SetTaskPages(const std::atomic<std::atomic<u64>*>* bits, u32 lo, u32 npages) {
        std::lock_guard<std::recursive_mutex> lk(space_mutex);
        if (task_pages == bits && task_pages_lo == lo && task_pages_n == npages) {
            return;
        }
        task_pages_lo = lo;
        task_pages_n = npages;
        task_pages = bits;
    }
    // True if the 4 bytes at pc (a T32 instruction may straddle a page end) touch a page this task made private.
    bool TaskPagePrivate(u32 pc) const {
        if (!task_pages) {
            return false;
        }
        const std::atomic<u64>* b = task_pages->load(std::memory_order_acquire);
        if (!b) {
            return false;
        }
        const auto test = [&](u32 a) {
            const u32 i = (a - task_pages_lo) >> 12;
            return a >= task_pages_lo && i < task_pages_n && ((b[i >> 6].load(std::memory_order_relaxed) >> (i & 63)) & 1);
        };
        return test(pc) || ((pc >> 12) != ((pc + 3) >> 12) && test(pc + 3));
    }
    // Shared side (the cross-task space): every page some task made private ("hooked", never shrinks). This space
    // never links into a hooked page and never translates a block that runs on into one past its first page, so a
    // task that routes its private pages elsewhere (TaskPagePrivate) never reaches their shared translations.
    // 1M bits (one per guest 4K page), allocated on the first hooked page.
    static constexpr size_t kHookedWords = (size_t(1) << 20) / 64;
    std::atomic<std::atomic<u64>*> hooked_pages{nullptr};
    bool PageHooked(u32 page) const {
        const std::atomic<u64>* b = hooked_pages.load(std::memory_order_acquire);
        return b && ((b[page >> 6].load(std::memory_order_acquire) >> (page & 63)) & 1);
    }
    bool AnyHookedPages() const { return hooked_pages.load(std::memory_order_acquire) != nullptr; }
    // This space may link a branch to (or install a block for) target: not into a hooked page.
    bool LinkAllowed(IR::LocationDescriptor target) const { return !PageHooked(static_cast<u32>(target.Value()) >> 12); }
    // [pc, end_pc) runs on past its first page into a hooked one.
    bool SpansIntoHooked(u32 pc, u32 end_pc) const;

    void InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& descriptors);

    // Purplish parallel translation: bumped (under space_mutex) by every event that may change what a translation
    // of this space would read or may reuse its code memory: InvalidateBasicBlocks (every guest code invalidation,
    // even one that drops nothing), MarkHookedPage, ClearCache, TryReclaim. A block translated outside space_mutex
    // is installed only if the epoch it read before its first guest code read is still current.
    std::atomic<u64> emit_epoch{0};
    void BumpEmitEpoch() { emit_epoch.fetch_add(1, std::memory_order_seq_cst); }

    void ClearCache();
    size_t UsedBytes() const;
    size_t BlockCount() const { return block_count; }
    // Purplish pcprof (dynarmic_jit_resolve_pcs): every block's descriptor and entry point, under table_mu shared.
    template<typename F>
    void ForEachBlock(F&& f) {
        std::shared_lock<JitTableMutex> lk(table_mu);
        for (const auto& [d, slot] : blocks) {
            if (slot.code) f(d.Value(), (const void*)slot.code);
        }
    }
    bool IsReclaimable() const { return reclaimable; }
    // Purplish pcprof: each chunk's helper entry points (index into PreludeInfo from run_code on).
    template<typename F>
    void ForEachHelper(F&& f) {
        std::shared_lock<JitTableMutex> lk(table_mu);
        for (const auto& [base, ref] : chunk_index) {
            if (!ref.helpers) continue;
            const void* const* p = reinterpret_cast<const void* const*>(&ref.helpers->run_code);
            const size_t n = (sizeof(PreludeInfo) - offsetof(PreludeInfo, run_code)) / sizeof(void*);
            for (size_t i = 0; i < n; i++) if (p[i]) f(i, p[i]);
        }
    }

    // --- Code pool pressure (growth chunks come from a fixed pool, cpu/dual_map.cpp) ---
    // A per-task space can be emptied (growth chunks back to the pool, tables cleared, chunk 0 reset to
    // its prelude) only while no thread can come back into its code. A thread counts as active from
    // Run() entry to exit, except while it is parked: inside a callback (SVC) called from shared-cache
    // code, where the host stack holds no return address into this space; its RSB entries (which may
    // point into this space) are scrubbed on unpark if the space was emptied meanwhile.
    bool reclaimable = true;  // false for the cross-task shared-cache space
    unsigned char role64 = 0;  // A64 (stats only): 0 per-thread, 1 shared-cache space, 2 per-task space
    // Purplish pcache role of an A32 space (pcache.h): 3 for every A32 space (A32AddressSpace sets it), 0 = never cached.
    unsigned char role32 = 0;
    // pcache.h role: the A64 role, else the A32 one; 0 = this space neither records nor installs cached blocks.
    int PcacheRole() const { return role64 ? role64 : role32; }
    std::atomic<int> active_threads{0};
    // Purplish: time (ns, coarse) of the last EnterActive (relaxed): ReclaimIdleSpaces empties the space idle
    // longest first (a suspended app's space before one that ran a moment ago).
    std::atomic<long long> last_active{0};
    std::atomic<bool> reclaiming{false};
    std::atomic<u64> reclaim_gen{0};
    std::atomic<size_t> reserved_bytes{0};  // chunk 0 + growth chunks
    std::atomic<size_t> tail_bytes{0};      // unused ends of retired chunks
    void EnterActive();
    void LeaveActive() { active_threads.fetch_sub(1, std::memory_order_seq_cst); }
    // Empties this space if no thread is active in it (try-lock; false if busy, active or empty).
    bool TryReclaim();
    // Empties idle per-task spaces, largest first, until about `want` bytes are back in the pool.
    // Returns the bytes freed.
    static size_t ReclaimIdleSpaces(size_t want, const AddressSpace* except);
    // Halt word of the Jit running on this host thread (set with tls_private), for CodeMemoryLow.
    static thread_local volatile u32* tls_halt;
    const void* ReturnToDispatcher() const { return prelude_info.return_to_dispatcher; }

    void DumpDisassembly() const;

protected:
    virtual EmitConfig GetEmitConfig() = 0;
    virtual void RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo& block_info) = 0;

    void ProtectCodeMemory() {
#if defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) || defined(__APPLE__) || defined(__OpenBSD__)
        mem.protect();
#endif
    }

    void UnprotectCodeMemory() {
#if defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) || defined(__APPLE__) || defined(__OpenBSD__)
        mem.unprotect();
#endif
    }

    size_t GetRemainingSize();
    // Opens a new chunk of at least min_size bytes (helpers included); helpers (memory trampolines,
    // dispatcher, ...) are re-emitted at its head so every call from a block stays within B/BL range.
    // When the pool cannot supply it: reclaims idle per-task spaces, then tries smaller chunks down to
    // min_size; false (nothing changed) if even that fails.
    bool AddChunk(size_t min_size = 0);
    void RegisterSpace();    // in the pool-pressure registry (called by the final class, constructed)
    void UnregisterSpace();  // before the final class's members go
    virtual void OnReclaim() {}
    // CodeGenerator writing through the writable view of the chunk that contains executable address xp.
    oaknut::CodeGenerator MakeCodeGeneratorAt(CodePtr xp);
    EmittedBlockInfo Emit(IR::Block ir_block);
    // Purplish parallel translation (GetOrEmit): GenerateIR + EmitArm64 into a scratch buffer outside space_mutex,
    // then (under it) copied in at the same alignment mod 16, relocated and linked like an InstallCached block.
    // Only spaces whose blocks need nothing but the copy (A32 without fastmem) take this path.
    virtual bool ParEmitAllowed() const { return false; }
    struct ParBlock {
        u32* buf = nullptr;  // scratch (ScratchGet), 16-byte aligned; the code starts at byte `align`
        u32 align = 0;
        u64 epoch = 0;
        u64 desc = 0, end_desc = 0;
        u64 hash = 0;  // pcache record: GuestHash taken right after GenerateIR (0 = none)
        bool interp = false;
        EmittedBlockInfo ebi;  // entry_point in the scratch buffer
        ~ParBlock();
    };
    // Outside space_mutex. Leaves par.buf null when the block must take the locked path.
    void ParTranslate(IR::LocationDescriptor descriptor, ParBlock& par);
    // Under space_mutex (and a JitWriteScope). nullptr: take the locked path, or (*no_mem) no code memory.
    CodePtr ParInstall(IR::LocationDescriptor descriptor, ParBlock& par, bool* no_mem);
    std::atomic<u32> next_align{0};  // where the next block will start mod 16 (a guess for ParTranslate)
    // Blocks being translated outside the lock (descriptor + 1, 0 = free), so a second thread that misses the same
    // block waits for it instead of translating it again. A slot taken by another block is no reason to wait.
    static constexpr unsigned kInflightBits = 6;
    std::array<std::atomic<u64>, size_t(1) << kInflightBits> inflight{};
    // Purplish persistent block cache (pcache.h): shared tail of Emit and InstallCached (tables, links, icache).
    // defer_sites (Purplish parallel translation): Branch sites relinked to the new block are appended there for
    // the caller to flush from the icache after releasing space_mutex (the unlinked form is still valid).
    void FinishBlock(EmittedBlockInfo& block_info, IR::LocationDescriptor location, std::vector<CodePtr>* defer_sites = nullptr);
    // A cached block for descriptor (hook dynarmic_pcache_find) copied in and linked; nullptr if none / no room.
    CodePtr InstallCached(IR::LocationDescriptor descriptor);
    // Hash of the guest code a block [desc, end_desc) was translated from; 0 = this space does not cache.
    virtual u64 GuestHash(u64 /*desc*/, u64 /*end_desc*/) { return 0; }
    virtual void RegisterCachedBlock(u64 /*desc*/, u64 /*end_desc*/) {}
    void Link(EmittedBlockInfo& block);
    void LinkBlockLink(CodePtr site, CodePtr target_ptr, BlockRelocationType type);
    void RelinkForDescriptor(IR::LocationDescriptor target_descriptor, CodePtr target_ptr, std::vector<CodePtr>* defer_sites = nullptr);

    FakeCall FastmemCallback(u64 host_pc);

    const size_t code_cache_size;
    // Guards block tables and code patching when several Jits share this space.
    std::recursive_mutex space_mutex;
    // Purplish: `blocks` changes take this exclusively (while holding space_mutex), so GetOrEmit's hit path
    // can look up under a shared lock without space_mutex. An entry is inserted only after its code is flushed.
    JitTableMutex table_mu;
    // Perf hook only (written when dynarmic_perf_hook is set): what the space_mutex holder is doing, read
    // by a thread that has to wait for it. 0 lookup, 1 compile, 2 invalidate/clear, 3 other (reclaim).
    std::atomic<u8> perf_holder{0};
    // Perf hook: take space_mutex, timing the wait; returns hook kind-0/1/5 `a` (shared-cache bit | cause << 1).
    unsigned long long PerfLock(std::unique_lock<std::recursive_mutex>& lk, unsigned long long& wait_ns, u8 doing);
    // Lookup cache validity (see LookupCache). Bumped under space_mutex, before the tables change, whenever
    // blocks are dropped or code memory may be reused: InvalidateBasicBlocks (if it drops any), ClearCache,
    // TryReclaim. Own cache line: read by every thread's hit path, written rarely.
    alignas(64) std::atomic<u64> lookup_gen;
    void BumpLookupGen();
    char lookup_gen_pad[64 - sizeof(std::atomic<u64>)];

    // Second-level lookup table shared by every Jit of this space, read without a lock (seqlock per entry),
    // in front of table_mu + blocks. Filled from GetOrEmit's table hit; an entry is used only if its
    // gen equals lookup_gen (the rule LookupCache uses), so dropped blocks are never returned.
    struct L2Entry {
        std::atomic<u64> seq{0};  // odd while a writer fills it
        std::atomic<u64> desc{0};
        std::atomic<CodePtr> ptr{nullptr};
        std::atomic<u64> gen{0};  // 0 = empty
    };
    static constexpr unsigned kL2Bits = 10;  // 1024 entries, 32 KB per space
    std::unique_ptr<L2Entry[]> l2{new L2Entry[size_t(1) << kL2Bits]};
    static size_t L2Index(u64 desc) { return static_cast<size_t>((desc * LookupCache::kHashMul) >> (64 - kL2Bits)); }

public:
    // Number of Jits attached to this space (set by the Jit interface).
    std::atomic<int> shared_space_users{0};

protected:
    oaknut::CodeBlock mem;
    oaknut::CodeGenerator code;

    struct PreludeInfo;
    // Emits the per-chunk helpers (trampolines, return_to_dispatcher, return_from_run_code) at `code`.
    virtual void EmitChunkHelpers(PreludeInfo& pi);

    // Growth chunks (code cache that grows instead of being cleared). Each chunk carries its own copy
    // of the helpers, or reuses those of an earlier chunk when they are within B/BL range of all of it,
    // so chunks need not be within B/BL range of each other or of chunk 0; block links
    // between far chunks fall back to the dispatcher (LinkBlockLinks).
    struct Chunk;
    struct ChunkRef {
        u64 rx;
        u32* rw;
        size_t size;
        const PreludeInfo* helpers;
        u64 helpers_lo, helpers_hi;  // executable range of those helpers (may be in another chunk)
    };
    const ChunkRef& FindChunk(CodePtr xp) const;
    std::vector<std::unique_ptr<Chunk>> extra_chunks;
    std::map<u64, ChunkRef> chunk_index;  // by executable base; includes chunk 0
    ChunkRef cur_ref;                     // chunk `code` currently emits into
    size_t cur_chunk_size;

    // Block tables, kept small: a space can hold hundreds of thousands of blocks (shared-cache space).
    // Keys are 2/4-aligned guest PCs (plus mode bits); std::hash is identity, so mix before masking.
    struct DescriptorHash {
        size_t operator()(const IR::LocationDescriptor& d) const noexcept {
            u64 x = d.Value();
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdull;
            x ^= x >> 33;
            return static_cast<size_t>(x);
        }
    };

    // Purplish: one table per space for both block entry points and link-site chains (was block_entries +
    // block_references: two robin maps of 24-byte buckets; the shared-cache space reaches ~500k keys, 1M buckets
    // each). A key has code == nullptr while only links point at it (not translated yet, or invalidated: sites of
    // invalidated blocks stay, their code may still be running). Inserts and code changes take table_mu
    // exclusively while holding space_mutex; GetOrEmit's hit path reads under table_mu shared.
    static constexpr u32 kNoSite = ~u32(0);
    struct BlockSlot {
        CodePtr code;
        u32 sites;  // newest link site targeting this descriptor (index into link_sites), or kNoSite
    };
    tsl::robin_map<IR::LocationDescriptor, BlockSlot, DescriptorHash> blocks;
    size_t block_count = 0;  // keys with code

    // Every block-link site ever emitted, chained per target descriptor (BlockSlot::sites is the newest).
    // Append-only until ClearCache.
    struct LinkSite {
        CodePtr site;
        u32 next;
        BlockRelocationType type;
    };
    std::deque<LinkSite> link_sites;

    // Fastmem patch points by absolute host PC (empty in page-table mode).
    tsl::robin_map<CodePtr, FastmemPatchInfo> fastmem_patches;

public:
    // Pre-size the block tables for a space expected to hold about `blocks` blocks (avoids rehash
    // peaks: during a rehash the old and new bucket arrays coexist).
    void ReserveBlockTables(size_t blocks);

protected:

    ExceptionHandler exception_handler;
    FastmemManager fastmem_manager;

    struct PreludeInfo {
        std::ptrdiff_t end_of_prelude;

        using RunCodeFuncType = HaltReason (*)(CodePtr entry_point, void* jit_state, volatile u32* halt_reason);
        RunCodeFuncType run_code;
        RunCodeFuncType step_code;
        void* return_to_dispatcher;
        void* return_from_run_code;

        void* read_memory_8;
        void* read_memory_16;
        void* read_memory_32;
        void* read_memory_64;
        void* read_memory_128;
        void* wrapped_read_memory_8;
        void* wrapped_read_memory_16;
        void* wrapped_read_memory_32;
        void* wrapped_read_memory_64;
        void* wrapped_read_memory_128;
        void* exclusive_read_memory_8;
        void* exclusive_read_memory_16;
        void* exclusive_read_memory_32;
        void* exclusive_read_memory_64;
        void* exclusive_read_memory_128;
        void* write_memory_8;
        void* write_memory_16;
        void* write_memory_32;
        void* write_memory_64;
        void* write_memory_128;
        void* wrapped_write_memory_8;
        void* wrapped_write_memory_16;
        void* wrapped_write_memory_32;
        void* wrapped_write_memory_64;
        void* wrapped_write_memory_128;
        void* exclusive_write_memory_8;
        void* exclusive_write_memory_16;
        void* exclusive_write_memory_32;
        void* exclusive_write_memory_64;
        void* exclusive_write_memory_128;

        void* call_svc;
        void* exception_raised;
        void* dc_raised;
        void* ic_raised;
        void* isb_raised;

        void* get_cntpct;
        void* add_ticks;
        void* get_ticks_remaining;

        // Purplish compact stubs (A32 only; null elsewhere).
        void* page_table_slow_path = nullptr;
        void* return_to_dispatcher_set_pc = nullptr;
        void* fast_dispatch_fill = nullptr;  // Purplish: A32 only (FillDispatchSite)
        void* exclusive_slow_path = nullptr;  // Purplish: A32 inline exclusives' call-out
    } prelude_info;

    struct Chunk {
        Chunk(size_t n, const void* near_hint)
#ifdef OAKNUT_DUAL_MAP
                : mem(n, near_hint)
#else
                : mem(n)
#endif
                , size(n) {
            (void)near_hint;
        }
        oaknut::CodeBlock mem;
        size_t size;
        PreludeInfo helpers{};
        ExceptionHandler eh;
    };
};

}  // namespace Dynarmic::Backend::Arm64
