/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/block_range_information.h"

#include <vector>

#include <boost/icl/interval_set.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_set.h>

namespace Dynarmic::Backend {

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::AddRange(boost::icl::discrete_interval<ProgramCounterType> range, IR::LocationDescriptor location) {
    if (boost::icl::is_empty(range)) {
        return;
    }
    const ProgramCounterType first = boost::icl::first(range);
    const ProgramCounterType last = boost::icl::last(range);
    const u64 v = location.Value();
    for (ProgramCounterType page = first >> kPageBits;; page++) {
        u32 idx;
        if (free_head != kNone) {
            idx = free_head;
            free_head = nodes[idx].next;
        } else {
            idx = static_cast<u32>(nodes.size());
            nodes.emplace_back();
        }
        auto [it, inserted] = pages.try_emplace(page, kNone);
        nodes[idx] = Node{static_cast<u32>(v), static_cast<u32>(v >> 32), first, last, it->second};
        it.value() = idx;
        if (page == (last >> kPageBits)) {
            break;
        }
    }
}

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::ClearCache() {
    pages.clear();
    nodes.clear();
    free_head = kNone;
}

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::InvalidatePage(ProgramCounterType page, ProgramCounterType lo, ProgramCounterType hi, tsl::robin_set<IR::LocationDescriptor>& out) {
    auto it = pages.find(page);
    if (it == pages.end()) {
        return;
    }
    u32 head = it->second;
    u32* link = &head;
    while (*link != kNone) {
        const u32 idx = *link;
        Node& n = nodes[idx];
        if (n.first <= hi && n.last >= lo) {
            out.insert(IR::LocationDescriptor{u64(n.desc_lo) | (u64(n.desc_hi) << 32)});
            *link = n.next;
            n.next = free_head;
            free_head = idx;
        } else {
            link = &n.next;
        }
    }
    if (head == kNone) {
        pages.erase(it);
    } else {
        it.value() = head;
    }
}

template<typename ProgramCounterType>
tsl::robin_set<IR::LocationDescriptor> BlockRangeInformation<ProgramCounterType>::InvalidateRanges(const boost::icl::interval_set<ProgramCounterType>& ranges) {
    tsl::robin_set<IR::LocationDescriptor> erase_locations;
    for (const auto& iv : ranges) {
        if (boost::icl::is_empty(iv)) {
            continue;
        }
        const ProgramCounterType lo = boost::icl::first(iv);
        const ProgramCounterType hi = boost::icl::last(iv);
        const ProgramCounterType p0 = lo >> kPageBits, p1 = hi >> kPageBits;
        if (static_cast<u64>(p1 - p0) >= pages.size()) {
            // Range spans more pages than are populated: walk the populated ones.
            std::vector<ProgramCounterType> hit;
            for (const auto& [page, head] : pages) {
                if (page >= p0 && page <= p1) {
                    hit.push_back(page);
                }
            }
            for (const ProgramCounterType page : hit) {
                InvalidatePage(page, lo, hi, erase_locations);
            }
        } else {
            for (ProgramCounterType page = p0;; page++) {
                InvalidatePage(page, lo, hi, erase_locations);
                if (page == p1) {
                    break;
                }
            }
        }
    }
    return erase_locations;
}

template class BlockRangeInformation<u32>;
template class BlockRangeInformation<u64>;

}  // namespace Dynarmic::Backend
