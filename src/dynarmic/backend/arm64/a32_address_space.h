/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include "dynarmic/interface/exclusive_monitor.h"

#include "dynarmic/backend/arm64/address_space.h"
#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/interface/A32/config.h"

namespace Dynarmic::Backend::Arm64 {

struct EmittedBlockInfo;

class A32AddressSpace final : public AddressSpace {
public:
    explicit A32AddressSpace(const A32::UserConfig& conf);
    ~A32AddressSpace() override;

    IR::Block GenerateIR(IR::LocationDescriptor) const override;

    void InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges);

    // Purplish (cross-task shared-cache space): the guest 4K page at addr joins the hooked set (a task made it
    // private). Every block of this space that touches the page leaves the lookup tables and its incoming
    // links are unlinked (the code stays: other tasks' threads may be running it). Later blocks stop before
    // the page and no branch links into it (AddressSpace::hooked_pages). Idempotent; takes space_mutex even
    // when the page is already hooked (ordering with a translation in flight: see GetOrEmit).
    void MarkHookedPage(u32 addr);
    void StressMarkHooked(u32 addr) override { MarkHookedPage(addr); }

protected:
    friend class A32Core;

    void EmitPrelude();
    void EmitHelpers(PreludeInfo& pi, oaknut::Label& return_from_run_code);
    void EmitChunkHelpers(PreludeInfo& pi) override;
    EmitConfig GetEmitConfig() override;
    void RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo& block_info) override;
    void OnReclaim() override { block_ranges.ClearCache(); }
    u64 GuestHash(u64 desc, u64 end_desc) override;
    void RegisterCachedBlock(u64 desc, u64 end_desc) override;
    // Purplish parallel translation: fastmem blocks carry absolute patch sites (and FastmemCallback changes the
    // manager the emitter reads), so they translate under space_mutex.
    bool ParEmitAllowed() const override { return !conf.fastmem_pointer; }

    // Purplish: LDREX/STREX inline (UserConfig::inline_exclusive_access, page-table mode, fast monitor).
    bool InlineExclusives() const {
        return conf.inline_exclusive_access && conf.page_table && conf.global_monitor && conf.global_monitor->IsFast();
    }

    const A32::UserConfig conf;
    BlockRangeInformation<u32> block_ranges;
};

}  // namespace Dynarmic::Backend::Arm64
