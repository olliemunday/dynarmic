/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/ir/basic_block.h"

namespace Dynarmic::IR {
class Block;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::Arm64 {

struct EmitConfig;
class FastmemManager;
class FpsrManager;

using SharedLabel = std::shared_ptr<oaknut::Label>;

inline SharedLabel GenSharedLabel() {
    return std::make_shared<oaknut::Label>();
}

// Purplish memory groups (EmitConfig::mem_group_reuse, PlanMemGroups): a plain load/store that is part of a group.
// The head (first member) checks guest range [W(addr) + head_delta, + span) lies in one page with a writable entry
// and sets Xgroup to its host address (0 if not); each member then accesses [Xgroup + k] while Xgroup != 0.
struct MemGroupMember {
    s32 k = 0;           // member address - group low address (0 <= k, k + size <= span)
    s32 head_delta = 0;  // head only: group low address - head's address
    u32 span = 0;        // head only: bytes covered
    bool head = false;
    u32 id = 0;          // group number in the block (1-based)
    u8 reg = 0;          // 0: Xgroup (x25), 1: Xgroup2 (x23)
};

struct EmitContext {
    IR::Block& block;
    RegAlloc& reg_alloc;
    const EmitConfig& conf;
    EmittedBlockInfo& ebi;
    FpsrManager& fpsr;
    FastmemManager& fastmem;

    std::vector<std::function<void()>> deferred_emits;
    // Purplish: a pending deferred emit is the target of a TBZ/TBNZ (+-32 KB). EmitArm64 then flushes the deferred
    // code early enough to keep every such target in range.
    bool short_deferred_pending = false;
    std::unordered_map<const IR::Inst*, MemGroupMember> mem_group;   // Purplish memory groups (PlanMemGroups)
    u32 mem_group_live[2] = {0, 0};   // per group register: id of the group whose head was emitted last

    FP::FPCR FPCR(bool fpcr_controlled = true) const {
        const FP::FPCR fpcr = conf.descriptor_to_fpcr(block.Location());
        return fpcr_controlled ? fpcr : fpcr.ASIMDStandardValue();
    }
};

// Purplish: fills ctx.mem_group for the block (EmitConfig::mem_group_reuse).
void PlanMemGroups(EmitContext& ctx);

}  // namespace Dynarmic::Backend::Arm64
