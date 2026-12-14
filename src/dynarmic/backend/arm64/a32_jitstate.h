/* This file is part of the dynarmic project.
 * Copyright (c) 2021 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend::Arm64 {

struct LookupCache;

struct A32JitState {
    u32 cpsr_nzcv = 0;
    u32 cpsr_q = 0;
    u32 cpsr_jaifm = 0;
    u32 cpsr_ge = 0;

    u32 fpsr = 0;
    u32 fpsr_nzcv = 0;

    std::array<u32, 16> regs{};

    u32 upper_location_descriptor;

    alignas(16) std::array<u32, 64> ext_regs{};

    u32 exclusive_state = 0;

    // cp15 thread registers live in the state so emitted code is thread-agnostic (shared code cache).
    u32 cp15_tpidrro = 0;
    u32 cp15_tpidrrw = 0;

    // Guest page table of the running task (loaded into Xpagetable on entry; lets code be shared across tasks).
    alignas(8) void* page_table = nullptr;

    // Host SP of the running run_code/step_code frame (its StackLayout), so the host can scrub the RSB.
    u64 run_sp = 0;

    // Dispatcher lookup cache of this Jit (owned by Jit::Impl; null until the first miss). Last member, so no
    // offsetof above moves; only the dispatcher's inline probe reads it (EmitLookupProbe), never block code.
    LookupCache* lookup_cache = nullptr;

    u32 Cpsr() const;
    void SetCpsr(u32 cpsr);

    u32 Fpscr() const;
    void SetFpscr(u32 fpscr);

    IR::LocationDescriptor GetLocationDescriptor() const {
        return IR::LocationDescriptor{regs[15] | (static_cast<u64>(upper_location_descriptor) << 32)};
    }
};

}  // namespace Dynarmic::Backend::Arm64
