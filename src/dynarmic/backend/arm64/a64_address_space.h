/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include "dynarmic/backend/arm64/address_space.h"
#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/interface/A64/config.h"

namespace Dynarmic::Backend::Arm64 {

struct EmittedBlockInfo;

class A64AddressSpace final : public AddressSpace {
public:
    explicit A64AddressSpace(const A64::UserConfig& conf);
    ~A64AddressSpace() override;

    IR::Block GenerateIR(IR::LocationDescriptor) const override;

    void InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges);

    // Block for `descriptor` from the space that owns its PC (the shared code space for [sc_lo64, sc_hi64), else
    // the task space if set, else this one), emitted if needed; nullptr when there is no code memory.
    // cache: the calling Jit's lookup cache slot (A64JitState::lookup_cache), or nullptr.
    CodePtr Route(IR::LocationDescriptor descriptor, LookupCache** cache = nullptr);

    A64AddressSpace* sc64 = nullptr;
    u64 sc_lo64 = 0, sc_hi64 = 0;
    u64 sc_lo64b = 0, sc_hi64b = 0;  // second range of the shared space (dyld)
    A64AddressSpace* task64 = nullptr;  // code space shared by the threads of one guest task

protected:
    friend class A64Core;

    void EmitPrelude();
    void EmitHelpers(PreludeInfo& pi, oaknut::Label& return_from_run_code);
    void EmitChunkHelpers(PreludeInfo& pi) override;
    EmitConfig GetEmitConfig() override;
    void RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo& block_info) override;
    u64 GuestHash(u64 desc, u64 end_desc) override;
    void RegisterCachedBlock(u64 desc, u64 end_desc) override;

    const A64::UserConfig conf;
    BlockRangeInformation<u64> block_ranges;
};

}  // namespace Dynarmic::Backend::Arm64
