/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/interface/exclusive_monitor.h"

#include <algorithm>
#include <cstdlib>

#include <mcl/assert.hpp>

namespace Dynarmic {

static bool FastMonitorEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("PURPLISH_EXCL_FAST");
        if (!e) e = std::getenv("IOSUSER_EXCL_FAST");
        return !e || std::atoi(e) != 0;
    }();
    return on;
}

ExclusiveMonitor::ExclusiveMonitor(size_t processor_count)
        : exclusive_addresses(processor_count, INVALID_EXCLUSIVE_ADDRESS), exclusive_values(processor_count), fast(FastMonitorEnabled()) {
    if (fast) {
        reservations.resize(processor_count);
        buckets = std::make_unique<Bucket[]>(size_t(1) << BUCKET_BITS);
    }
}

size_t ExclusiveMonitor::GetProcessorCount() const {
    return exclusive_addresses.size();
}

void ExclusiveMonitor::Lock() {
    lock.Lock();
}

void ExclusiveMonitor::Unlock() {
    lock.Unlock();
}

bool ExclusiveMonitor::CheckAndClear(size_t processor_id, VAddr address) {
    const VAddr masked_address = address & RESERVATION_GRANULE_MASK;

    Lock();
    if (exclusive_addresses[processor_id] != masked_address) {
        Unlock();
        return false;
    }

    for (VAddr& other_address : exclusive_addresses) {
        if (other_address == masked_address) {
            other_address = INVALID_EXCLUSIVE_ADDRESS;
        }
    }
    return true;
}

void ExclusiveMonitor::Clear() {
    if (fast) {
        // Rare: invalidate every reservation by moving every free bucket on (held ones move on release).
        for (size_t i = 0; i < (size_t(1) << BUCKET_BITS); i++) {
            std::uint64_t v = buckets[i].version.load(std::memory_order_relaxed);
            while (!(v & 1) && !buckets[i].version.compare_exchange_weak(v, v + 2, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            }
        }
        return;
    }
    Lock();
    std::fill(exclusive_addresses.begin(), exclusive_addresses.end(), INVALID_EXCLUSIVE_ADDRESS);
    Unlock();
}

void ExclusiveMonitor::ClearProcessor(size_t processor_id) {
    if (fast) {
        reservations[processor_id].address = INVALID_EXCLUSIVE_ADDRESS;
        return;
    }
    Lock();
    exclusive_addresses[processor_id] = INVALID_EXCLUSIVE_ADDRESS;
    Unlock();
}

}  // namespace Dynarmic
