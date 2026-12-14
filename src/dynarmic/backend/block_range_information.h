/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <deque>

#include <boost/icl/interval_set.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend {

// Guest code range of every block, bucketed by 4 KB guest page: each page holds a chain of
// (first, last, descriptor) records for the blocks overlapping it (a block spanning pages has one
// record per page). Invalidation filters records by exact overlap and drops them.
template<typename ProgramCounterType>
class BlockRangeInformation {
public:
    void AddRange(boost::icl::discrete_interval<ProgramCounterType> range, IR::LocationDescriptor location);
    void ClearCache();
    tsl::robin_set<IR::LocationDescriptor> InvalidateRanges(const boost::icl::interval_set<ProgramCounterType>& ranges);

private:
    static constexpr unsigned kPageBits = 12;
    static constexpr u32 kNone = ~u32(0);
    struct Node {
        u32 desc_lo, desc_hi;  // split so the node packs to 20 bytes for 32-bit PCs
        ProgramCounterType first, last;
        u32 next;
    };
    void InvalidatePage(ProgramCounterType page, ProgramCounterType lo, ProgramCounterType hi, tsl::robin_set<IR::LocationDescriptor>& out);

    std::deque<Node> nodes;
    u32 free_head = kNone;
    tsl::robin_map<ProgramCounterType, u32> pages;  // guest page number -> first node
};

}  // namespace Dynarmic::Backend
