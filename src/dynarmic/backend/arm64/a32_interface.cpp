/* This file is part of the dynarmic project.
 * Copyright (c) 2021 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <memory>
#include <mutex>

#include <boost/icl/interval_set.hpp>
#include <mcl/assert.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/arm64/a32_address_space.h"
#include "dynarmic/backend/arm64/a32_core.h"
#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/interface/A32/a32.h"
#include "dynarmic/interface/exclusive_monitor.h"

#include <cstdlib>
static bool SharedXlink() {
    static const bool on = [] { const char* e = std::getenv("IOSUSER_JIT_XLINK"); return e && std::atoi(e) != 0; }();
    return on;
}
static bool LookupFlushOnRange() {
    static const bool on = [] { const char* e = std::getenv("IOSUSER_JIT_LOOKUP_FLUSH"); return e && std::atoi(e) != 0; }();
    return on;
}

namespace Dynarmic::A32 {

using namespace Backend::Arm64;

struct Jit::SharedSpace final {
    explicit SharedSpace(const A32::UserConfig& conf)
            : space(conf) {}
    A32AddressSpace space;
};

struct Jit::Impl final {
    Impl(Jit* jit_interface, A32::UserConfig conf, std::shared_ptr<SharedSpace> shared_in)
            : jit_interface(jit_interface)
            , conf(conf)
            , shared(shared_in ? std::move(shared_in) : std::make_shared<SharedSpace>(conf))
            , current_address_space(shared->space)
            , core(conf) {
        current_address_space.shared_space_users++;
        current_state.page_table = conf.page_table;
        SetupInlineExclusives();
    }

    // Purplish: the state fields the inline LDREX/STREX read (A32AddressSpace::InlineExclusives decides whether
    // they are emitted; with them off the fields are unused).
    void SetupInlineExclusives() {
        if (!conf.global_monitor || !conf.global_monitor->IsFast()) {
            return;
        }
        current_state.excl_res = conf.global_monitor->ReservationOf(conf.processor_id);
        current_state.excl_buckets = conf.global_monitor->BucketBase();
        current_state.excl_hash_mul = ExclusiveMonitor::BUCKET_HASH_MUL;
    }

    ~Impl() {
        current_address_space.shared_space_users--;
        LookupCache::Destroy(current_state.lookup_cache);
    }

    // For one Run()/Step(): this host thread's private space and halt word, and the thread counted
    // active in that space (pool reclaim must not empty it under the thread).
    struct CurSpace {
        CurSpace(AddressSpace* s, volatile u32* halt)
                : space(s), old(AddressSpace::tls_private), old_halt(AddressSpace::tls_halt) {
            s->EnterActive();
            AddressSpace::tls_private = s;
            AddressSpace::tls_halt = halt;
        }
        ~CurSpace() {
            AddressSpace::tls_private = old;
            AddressSpace::tls_halt = old_halt;
            space->LeaveActive();
        }
        AddressSpace* space;
        AddressSpace* old;
        volatile u32* old_halt;
    };

    void Park() {
        parked_gen = current_address_space.reclaim_gen.load(std::memory_order_seq_cst);
        current_address_space.LeaveActive();
    }

    void Unpark() {
        current_address_space.EnterActive();
        // Also scrub when a page of this task went private meanwhile (FlushSharedLookups): the RSB may hold
        // shared translations of it, and the shared code this thread returns into can pop them before halting.
        if ((current_address_space.reclaim_gen.load(std::memory_order_seq_cst) == parked_gen && !flush_lookups.load(std::memory_order_acquire)) || !current_state.run_sp) {
            return;
        }
        // The space was emptied while this thread was parked: its RSB (in the live run_code frame) may
        // hold code pointers into freed chunks. Make every entry miss (back through the dispatcher).
        auto* sl = reinterpret_cast<StackLayout*>(current_state.run_sp);
        const u64 disp = mcl::bit_cast<u64>(current_address_space.ReturnToDispatcher());
        for (auto& e : sl->rsb) {
            e.target = ~u64(0);
            e.code_ptr = disp;
        }
    }

    std::pair<size_t, size_t> CodeStats() {
        return {current_address_space.UsedBytes(), current_address_space.BlockCount()};
    }

    void ReserveBlockTables(size_t blocks) {
        current_address_space.ReserveBlockTables(blocks);
    }

    void SetSharedCodeRange(std::shared_ptr<SharedSpace> sc, std::uint32_t lo, std::uint32_t hi, std::uint32_t lo2, std::uint32_t hi2) {
        sc_keepalive = sc;
        sc->space.reclaimable = false;  // threads of every task run in it: never idle
        current_address_space.sc_space = &sc->space;
        current_address_space.sc_lo = lo;
        current_address_space.sc_hi = hi;
        current_address_space.sc_lo2 = lo2;
        current_address_space.sc_hi2 = hi2;
    }

    void SetPrivateSharedPages(const std::atomic<std::atomic<u64>*>* bits, u32 lo, u32 npages) {
        current_address_space.SetTaskPages(bits, lo, npages);
    }

    void MarkSharedPageHooked(u32 addr) {
        current_address_space.MarkHookedPage(addr);
    }

    void FlushSharedLookups() {
        std::unique_lock lock{invalidation_mutex};
        flush_lookups.store(true, std::memory_order_relaxed);
        if (SharedXlink()) {
            invalidate_entire_cache = true;  // private blocks may link straight into the page's shared blocks
        }
        HaltExecution(HaltReason::CacheInvalidation);
    }

    HaltReason Run() {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));

        jit_interface->is_executing = true;
        SCOPE_EXIT {
            jit_interface->is_executing = false;
        };

        CurSpace cur{&current_address_space, &halt_reason};
        HaltReason hr = core.Run(current_address_space, current_state, &halt_reason);
        if (dynarmic_perf_hook) {
            AddressSpace::FlushLookupCounts(64);
        }

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    HaltReason Step() {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));

        jit_interface->is_executing = true;
        SCOPE_EXIT {
            jit_interface->is_executing = false;
        };

        CurSpace cur{&current_address_space, &halt_reason};
        HaltReason hr = core.Step(current_address_space, current_state, &halt_reason);

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    void ClearCache() {
        std::unique_lock lock{invalidation_mutex};
        invalidate_entire_cache = true;
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void InvalidateCacheRange(std::uint32_t start_address, std::size_t length) {
        std::unique_lock lock{invalidation_mutex};
        invalid_cache_ranges.add(boost::icl::discrete_interval<u32>::closed(start_address, static_cast<u32>(start_address + length - 1)));
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void Reset() {
        LookupCache* const lc = current_state.lookup_cache;  // owned here, survives the reset
        current_state = {};
        current_state.lookup_cache = lc;
        SetupInlineExclusives();
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&halt_reason, static_cast<u32>(hr));
        Atomic::Barrier();
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&halt_reason, ~static_cast<u32>(hr));
        Atomic::Barrier();
    }

    std::array<std::uint32_t, 16>& Regs() {
        return current_state.regs;
    }

    const std::array<std::uint32_t, 16>& Regs() const {
        return current_state.regs;
    }

    std::array<std::uint32_t, 64>& ExtRegs() {
        return current_state.ext_regs;
    }

    const std::array<std::uint32_t, 64>& ExtRegs() const {
        return current_state.ext_regs;
    }

    std::uint32_t Cpsr() const {
        return current_state.Cpsr();
    }

    std::uint32_t& Tpidrro() {
        return current_state.cp15_tpidrro;
    }

    std::uint32_t& Tpidrrw() {
        return current_state.cp15_tpidrrw;
    }

    void SetPageTable(void* pt) {
        current_state.page_table = pt;
    }

    std::shared_ptr<SharedSpace> GetShared() {
        return shared;
    }

    void SetCpsr(std::uint32_t value) {
        current_state.SetCpsr(value);
    }

    std::uint32_t Fpscr() const {
        return current_state.Fpscr();
    }

    void SetFpscr(std::uint32_t value) {
        current_state.SetFpscr(value);
    }

    void ClearExclusiveState() {
        current_state.exclusive_state = false;
    }

    void DumpDisassembly() const {
        ASSERT_FALSE("Unimplemented");
    }

private:
    void PerformRequestedCacheInvalidation(HaltReason hr) {
        if (Has(hr, HaltReason::CacheInvalidation)) {
            std::unique_lock lock{invalidation_mutex};

            ClearHalt(HaltReason::CacheInvalidation);

            if (flush_lookups.exchange(false, std::memory_order_acq_rel) && current_state.lookup_cache) {
                current_state.lookup_cache->Flush();  // Purplish: a page of this task went private (FlushSharedLookups)
            }

            if (!invalidate_entire_cache && LookupFlushOnRange() && current_state.lookup_cache) {
                current_state.lookup_cache->Flush();   // IOSUSER_JIT_LOOKUP_FLUSH=1: the old flush on every invalidation (A/B)
            }
            if (invalidate_entire_cache) {
                // Owning thread, outside Run(). A full clear may follow a shared-range change or a space
                // swap (entries' genp could then name a space this Jit no longer routes to), so drop the
                // lookup cache here. Range invalidations need no flush: every drop bumps the space's
                // lookup_gen (unique across spaces), so stale entries already miss.
                if (current_state.lookup_cache) {
                    current_state.lookup_cache->Flush();
                }
                current_address_space.ClearCache();

                invalidate_entire_cache = false;
                invalid_cache_ranges.clear();
                return;
            }

            if (!invalid_cache_ranges.empty()) {
                current_address_space.InvalidateCacheRanges(invalid_cache_ranges);

                invalid_cache_ranges.clear();
                return;
            }
        }
    }

    Jit* jit_interface;
    A32::UserConfig conf;
    A32JitState current_state{};
    std::shared_ptr<SharedSpace> shared;
    std::shared_ptr<SharedSpace> sc_keepalive;
    A32AddressSpace& current_address_space;
    A32Core core;

    volatile u32 halt_reason = 0;
    u64 parked_gen = 0;

    std::mutex invalidation_mutex;
    boost::icl::interval_set<u32> invalid_cache_ranges;
    bool invalidate_entire_cache = false;
    std::atomic<bool> flush_lookups{false};
};

Jit::Jit(UserConfig conf)
        : impl(std::make_unique<Impl>(this, conf, nullptr)) {}

Jit::Jit(UserConfig conf, std::shared_ptr<SharedSpace> shared)
        : impl(std::make_unique<Impl>(this, conf, std::move(shared))) {}

std::shared_ptr<Jit::SharedSpace> Jit::GetSharedSpace() {
    return impl->GetShared();
}

void Jit::SetSharedCodeRange(std::shared_ptr<SharedSpace> sc, std::uint32_t lo, std::uint32_t hi, std::uint32_t lo2, std::uint32_t hi2) {
    impl->SetSharedCodeRange(std::move(sc), lo, hi, lo2, hi2);
}

std::pair<size_t, size_t> Jit::CodeStats() {
    return impl->CodeStats();
}

void Jit::ReserveBlockTables(size_t blocks) {
    impl->ReserveBlockTables(blocks);
}

void Jit::SetPageTable(void* pt) {
    impl->SetPageTable(pt);
}

void Jit::SetPrivateSharedPages(const std::atomic<std::atomic<std::uint64_t>*>* bits, std::uint32_t lo, std::uint32_t npages) {
    impl->SetPrivateSharedPages(bits, lo, npages);
}

void Jit::MarkSharedPageHooked(std::uint32_t addr) {
    impl->MarkSharedPageHooked(addr);
}

void Jit::FlushSharedLookups() {
    impl->FlushSharedLookups();
}

void Jit::ParkInSharedCode() {
    impl->Park();
}

void Jit::UnparkFromSharedCode() {
    impl->Unpark();
}

std::uint32_t& Jit::Tpidrro() {
    return impl->Tpidrro();
}

std::uint32_t& Jit::Tpidrrw() {
    return impl->Tpidrrw();
}

Jit::~Jit() = default;

HaltReason Jit::Run() {
    return impl->Run();
}

HaltReason Jit::Step() {
    return impl->Step();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::InvalidateCacheRange(std::uint32_t start_address, std::size_t length) {
    impl->InvalidateCacheRange(start_address, length);
}

void Jit::Reset() {
    impl->Reset();
}

void Jit::HaltExecution(HaltReason hr) {
    impl->HaltExecution(hr);
}

void Jit::ClearHalt(HaltReason hr) {
    impl->ClearHalt(hr);
}

std::array<std::uint32_t, 16>& Jit::Regs() {
    return impl->Regs();
}

const std::array<std::uint32_t, 16>& Jit::Regs() const {
    return impl->Regs();
}

std::array<std::uint32_t, 64>& Jit::ExtRegs() {
    return impl->ExtRegs();
}

const std::array<std::uint32_t, 64>& Jit::ExtRegs() const {
    return impl->ExtRegs();
}

std::uint32_t Jit::Cpsr() const {
    return impl->Cpsr();
}

void Jit::SetCpsr(std::uint32_t value) {
    impl->SetCpsr(value);
}

std::uint32_t Jit::Fpscr() const {
    return impl->Fpscr();
}

void Jit::SetFpscr(std::uint32_t value) {
    impl->SetFpscr(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

void Jit::DumpDisassembly() const {
    impl->DumpDisassembly();
}

}  // namespace Dynarmic::A32

// Purplish pcprof: guest PC / LR / upper descriptor from an A32JitState pointer (X28 while in JIT code).
extern "C" void dynarmic_a32_state_peek(const void* state, unsigned* pc, unsigned* lr, unsigned* upper) {
    const auto* s = static_cast<const Dynarmic::Backend::Arm64::A32JitState*>(state);
    *pc = s->regs[15];
    *lr = s->regs[14];
    *upper = s->upper_location_descriptor;
}
