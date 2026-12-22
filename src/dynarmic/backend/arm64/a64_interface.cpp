/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <memory>
#include <mutex>

#include <boost/icl/interval_set.hpp>
#include <mcl/assert.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/arm64/a64_address_space.h"
#include "dynarmic/backend/arm64/address_space.h"
#include "dynarmic/backend/arm64/a64_core.h"
#include "dynarmic/backend/arm64/a64_jitstate.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"

#include <cstdlib>
static bool LookupFlushOnRange() {
    static const bool on = [] { const char* e = std::getenv("IOSUSER_JIT_LOOKUP_FLUSH"); return e && std::atoi(e) != 0; }();
    return on;
}

namespace Dynarmic::A64 {

using namespace Backend::Arm64;

struct Jit::Impl final {
    Impl(Jit*, A64::UserConfig conf)
            : conf(conf)
            , current_address_space(conf)
            , core(conf) {
        current_state.tpidr_el0 = conf.tpidr_el0;
        current_state.tpidrro_el0 = conf.tpidrro_el0;
        current_state.page_table = conf.page_table;
    }

    // For one Run()/Step(): this thread's own space, whichever space's dispatcher runs (A64AddressSpace::Route).
    struct CurSpace {
        explicit CurSpace(AddressSpace* s)
                : old(AddressSpace::tls_private), old_halt(AddressSpace::tls_halt) {
            AddressSpace::tls_private = s;
            AddressSpace::tls_halt = nullptr;
        }
        ~CurSpace() {
            AddressSpace::tls_private = old;
            AddressSpace::tls_halt = old_halt;
        }
        AddressSpace* old;
        volatile u32* old_halt;
    };

    ~Impl() {
        LookupCache::Destroy(current_state.lookup_cache);
    }

    void SetTaskSpace(Impl* owner) {
        current_address_space.task64 = owner ? &owner->current_address_space : nullptr;
        if (owner) {
            owner->current_address_space.reclaimable = false;
            owner->current_address_space.role64 = 2;
        }
        if (current_state.lookup_cache) {
            current_state.lookup_cache->Flush();
        }
    }

    void SetSharedCodeRange(Impl& owner, std::uint64_t lo, std::uint64_t hi, std::uint64_t lo2, std::uint64_t hi2) {
        current_address_space.sc_lo64b = lo2;
        current_address_space.sc_hi64b = hi2;
        owner.current_address_space.reclaimable = false;
        owner.current_address_space.role64 = 1;
        current_address_space.sc64 = &owner.current_address_space;
        current_address_space.sc_lo64 = lo;
        current_address_space.sc_hi64 = hi;
    }

    HaltReason Run() {
        ASSERT(!is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));

        is_executing = true;
        SCOPE_EXIT {
            is_executing = false;
        };

        CurSpace cur{&current_address_space};
        HaltReason hr = core.Run(current_address_space, current_state, &halt_reason);

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    HaltReason Step() {
        ASSERT(!is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));

        is_executing = true;
        SCOPE_EXIT {
            is_executing = false;
        };

        CurSpace cur{&current_address_space};
        HaltReason hr = core.Step(current_address_space, current_state, &halt_reason);

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    void ClearCache() {
        std::unique_lock lock{invalidation_mutex};
        invalidate_entire_cache = true;
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void InvalidateCacheRange(std::uint64_t start_address, std::size_t length) {
        std::unique_lock lock{invalidation_mutex};
        invalid_cache_ranges.add(boost::icl::discrete_interval<u64>::closed(start_address, start_address + length - 1));
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void Reset() {
        LookupCache* const lc = current_state.lookup_cache;  // owned here, survives the reset
        current_state = {};
        current_state.lookup_cache = lc;
        current_state.tpidr_el0 = conf.tpidr_el0;
        current_state.tpidrro_el0 = conf.tpidrro_el0;
        current_state.page_table = conf.page_table;
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&halt_reason, static_cast<u32>(hr));
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&halt_reason, ~static_cast<u32>(hr));
    }

    std::uint64_t PC() const {
        return current_state.pc;
    }

    void SetPC(std::uint64_t value) {
        current_state.pc = value;
    }

    std::uint64_t SP() const {
        return current_state.sp;
    }

    void SetSP(std::uint64_t value) {
        current_state.sp = value;
    }

    std::array<std::uint64_t, 31>& Regs() {
        return current_state.reg;
    }

    const std::array<std::uint64_t, 31>& Regs() const {
        return current_state.reg;
    }

    std::array<std::uint64_t, 64>& VecRegs() {
        return current_state.vec;
    }

    const std::array<std::uint64_t, 64>& VecRegs() const {
        return current_state.vec;
    }

    std::uint32_t Fpcr() const {
        return current_state.fpcr;
    }

    void SetFpcr(std::uint32_t value) {
        current_state.fpcr = value;
    }

    std::uint32_t Fpsr() const {
        return current_state.fpsr;
    }

    void SetFpsr(std::uint32_t value) {
        current_state.fpsr = value;
    }

    std::uint32_t Pstate() const {
        return current_state.cpsr_nzcv;
    }

    void SetPstate(std::uint32_t value) {
        current_state.cpsr_nzcv = value;
    }

    void ClearExclusiveState() {
        current_state.exclusive_state = false;
    }

    bool IsExecuting() const {
        return is_executing;
    }

    void DumpDisassembly() const {
        current_address_space.DumpDisassembly();
    }

    std::vector<std::string> Disassemble() const {
        ASSERT_FALSE("Unimplemented");
    }

private:
    void PerformRequestedCacheInvalidation(HaltReason hr) {
        if (Has(hr, HaltReason::CacheInvalidation)) {
            std::unique_lock lock{invalidation_mutex};

            ClearHalt(HaltReason::CacheInvalidation);

            if (!invalidate_entire_cache && LookupFlushOnRange() && current_state.lookup_cache) {
                current_state.lookup_cache->Flush();   // IOSUSER_JIT_LOOKUP_FLUSH=1: the old flush on every invalidation (A/B)
            }
            if (invalidate_entire_cache) {
                // Range invalidations need no lookup-cache flush (drops bump lookup_gen); a full clear does.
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
                if (current_address_space.task64) {
                    current_address_space.task64->InvalidateCacheRanges(invalid_cache_ranges);
                }

                invalid_cache_ranges.clear();
                return;
            }
        }
    }

    A64::UserConfig conf;
    A64JitState current_state{};
    A64AddressSpace current_address_space;
    A64Core core;

    volatile u32 halt_reason = 0;

    std::mutex invalidation_mutex;
    boost::icl::interval_set<u64> invalid_cache_ranges;
    bool invalidate_entire_cache = false;
    bool is_executing = false;
};

Jit::Jit(UserConfig conf)
        : impl{std::make_unique<Jit::Impl>(this, conf)} {
}

Jit::~Jit() = default;

void Jit::SetTaskSpace(Jit* owner) {
    impl->SetTaskSpace(owner ? owner->impl.get() : nullptr);
}

void Jit::SetSharedCodeRange(Jit& owner, std::uint64_t lo, std::uint64_t hi, std::uint64_t lo2, std::uint64_t hi2) {
    impl->SetSharedCodeRange(*owner.impl, lo, hi, lo2, hi2);
}

HaltReason Jit::Run() {
    return impl->Run();
}

HaltReason Jit::Step() {
    return impl->Step();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::InvalidateCacheRange(std::uint64_t start_address, std::size_t length) {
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

std::uint64_t Jit::GetSP() const {
    return impl->SP();
}

void Jit::SetSP(std::uint64_t value) {
    impl->SetSP(value);
}

std::uint64_t Jit::GetPC() const {
    return impl->PC();
}

void Jit::SetPC(std::uint64_t value) {
    impl->SetPC(value);
}

std::uint64_t Jit::GetRegister(std::size_t index) const {
    return impl->Regs()[index];
}

void Jit::SetRegister(size_t index, std::uint64_t value) {
    impl->Regs()[index] = value;
}

std::array<std::uint64_t, 31> Jit::GetRegisters() const {
    return impl->Regs();
}

void Jit::SetRegisters(const std::array<std::uint64_t, 31>& value) {
    impl->Regs() = value;
}

Vector Jit::GetVector(std::size_t index) const {
    auto& vec = impl->VecRegs();
    return {vec[index * 2], vec[index * 2 + 1]};
}

void Jit::SetVector(std::size_t index, Vector value) {
    auto& vec = impl->VecRegs();
    vec[index * 2] = value[0];
    vec[index * 2 + 1] = value[1];
}

std::array<Vector, 32> Jit::GetVectors() const {
    std::array<Vector, 32> ret;
    std::memcpy(ret.data(), impl->VecRegs().data(), sizeof(ret));
    return ret;
}

void Jit::SetVectors(const std::array<Vector, 32>& value) {
    std::memcpy(impl->VecRegs().data(), value.data(), sizeof(value));
}

std::uint32_t Jit::GetFpcr() const {
    return impl->Fpcr();
}

void Jit::SetFpcr(std::uint32_t value) {
    impl->SetFpcr(value);
}

std::uint32_t Jit::GetFpsr() const {
    return impl->Fpsr();
}

void Jit::SetFpsr(std::uint32_t value) {
    impl->SetFpsr(value);
}

std::uint32_t Jit::GetPstate() const {
    return impl->Pstate();
}

void Jit::SetPstate(std::uint32_t value) {
    impl->SetPstate(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

bool Jit::IsExecuting() const {
    return impl->IsExecuting();
}

void Jit::DumpDisassembly() const {
    impl->DumpDisassembly();
}

std::vector<std::string> Jit::Disassemble() const {
    return impl->Disassemble();
}

}  // namespace Dynarmic::A64

// Purplish pcprof: guest PC / LR (X30) from an A64JitState pointer (X28 while in JIT code).
extern "C" void dynarmic_a64_state_peek(const void* state, unsigned long long* pc, unsigned long long* lr) {
    const auto* s = static_cast<const Dynarmic::Backend::Arm64::A64JitState*>(state);
    *pc = s->pc;
    *lr = s->reg[30];
}
