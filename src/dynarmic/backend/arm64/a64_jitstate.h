/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"

namespace Dynarmic::Backend::Arm64 {

struct LookupCache;

struct A64JitState {
    std::array<u64, 31> reg{};
    u64 sp = 0;
    u64 pc = 0;

    u32 cpsr_nzcv = 0;

    alignas(16) std::array<u64, 64> vec{};

    u32 exclusive_state = 0;

    u32 fpsr = 0;
    u32 fpcr = 0;

    // TPIDR_EL0 / TPIDRRO_EL0 storage of this Jit (from its UserConfig): emitted code loads them through the
    // state, so code is thread-agnostic (shared code space).
    u64* tpidr_el0 = nullptr;
    const u64* tpidrro_el0 = nullptr;

    // Guest page table of the running task (loaded into Xpagetable on entry; lets code be shared across tasks).
    void* page_table = nullptr;

    // Dispatcher lookup cache of this Jit (owned by Jit::Impl; null until the first miss). Only the dispatcher's
    // inline probe reads it (EmitLookupProbe), never block code.
    LookupCache* lookup_cache = nullptr;

    IR::LocationDescriptor GetLocationDescriptor() const {
        const u64 fpcr_u64 = static_cast<u64>(fpcr & A64::LocationDescriptor::fpcr_mask) << A64::LocationDescriptor::fpcr_shift;
        const u64 pc_u64 = pc & A64::LocationDescriptor::pc_mask;
        return IR::LocationDescriptor{pc_u64 | fpcr_u64};
    }
};

}  // namespace Dynarmic::Backend::Arm64
