/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <dynarmic/common/spin_lock.h>

namespace Dynarmic {

using VAddr = std::uint64_t;
using Vector = std::array<std::uint64_t, 2>;

class ExclusiveMonitor {
public:
    static constexpr VAddr RESERVATION_GRANULE_MASK = 0xFFFF'FFFF'FFFF'FFFFull;
    static constexpr VAddr INVALID_EXCLUSIVE_ADDRESS = 0xDEAD'DEAD'DEAD'DEADull;

    /// @param processor_count Maximum number of processors using this global
    ///                        exclusive monitor. Each processor must have a
    ///                        unique id.
    explicit ExclusiveMonitor(size_t processor_count);

    size_t GetProcessorCount() const;

    /// Marks a region containing [address, address+size) to be exclusive to
    /// processor processor_id.
    template<typename T, typename Function>
    T ReadAndMark(size_t processor_id, VAddr address, Function op) {
        static_assert(std::is_trivially_copyable_v<T>);
        const VAddr masked_address = address & RESERVATION_GRANULE_MASK;

        if (fast) {
            return ReadAndMarkAt<T>(reservations[processor_id], address, op);
        }

        Lock();
        exclusive_addresses[processor_id] = masked_address;
        const T value = op();
        std::memcpy(exclusive_values[processor_id].data(), &value, sizeof(T));
        Unlock();
        return value;
    }

    /// Checks to see if processor processor_id has exclusive access to the
    /// specified region. If it does, executes the operation then clears
    /// the exclusive state for processors if their exclusive region(s)
    /// contain [address, address+size).
    template<typename T, typename Function>
    bool DoExclusiveOperation(size_t processor_id, VAddr address, Function op) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (fast) {
            return DoExclusiveOperationAt<T>(reservations[processor_id], address, op);
        }

        if (!CheckAndClear(processor_id, address)) {
            return false;
        }

        T saved_value;
        std::memcpy(&saved_value, exclusive_values[processor_id].data(), sizeof(T));
        const bool result = op(saved_value);

        Unlock();
        return result;
    }

    // Purplish O(1) monitor (PURPLISH_EXCL_FAST / IOSUSER_EXCL_FAST, default 1; 0 = the scan below).
    // Buckets hashed by address, each a version counter (odd while a STREX holds it). A reservation is
    // touched only by its own processor's thread (and ClearProcessor), so it needs no lock. The JIT's inline
    // LDREX/STREX (arm64 backend, A32JitState::excl_res) use the same reservation and buckets: the layout
    // below is read by emitted code.
    struct alignas(64) Reservation {
        VAddr address = INVALID_EXCLUSIVE_ADDRESS;  // +0
        std::uint64_t version = 0;                  // +8: bucket version at the LDREX
        std::atomic<std::uint64_t>* bucket = nullptr;  // +16: BucketFor(address) at the LDREX
        std::uint64_t value = 0;                    // +24: value read, zero-extended
        std::uint64_t value_hi = 0;                 // +32: upper half of a 128-bit value (A64)
    };
    struct alignas(64) Bucket {
        std::atomic<std::uint64_t> version{0};
    };
    static constexpr size_t BUCKET_BITS = 12;  // 4096 buckets, one cache line each
    static constexpr std::uint64_t BUCKET_HASH_MUL = 0x9E37'79B9'7F4A'7C15ull;
    std::atomic<std::uint64_t>& BucketFor(VAddr address) {
        const std::uint64_t h = (address >> 2) * BUCKET_HASH_MUL;
        return buckets[h >> (64 - BUCKET_BITS)].version;
    }

    /// Purplish: true with the O(1) monitor (the only one the JIT's inline exclusives support).
    bool IsFast() const { return fast; }
    /// Purplish: processor_id's reservation (fast monitor only, else null) and the bucket array, for emitted code.
    Reservation* ReservationOf(size_t processor_id) { return fast ? &reservations[processor_id] : nullptr; }
    Bucket* BucketBase() { return buckets.get(); }

    /// Purplish: ReadAndMark / DoExclusiveOperation on a given reservation (fast monitor only).
    /// Record the bucket version before the read; any STREX that lands in the bucket afterwards (or is in
    /// flight now: odd version) makes ours fail. A STREX holds its bucket only for one store, so wait a
    /// little for an odd version to clear first.
    template<typename T, typename Function>
    T ReadAndMarkAt(Reservation& r, VAddr address, Function op) {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 16);
        const VAddr masked_address = address & RESERVATION_GRANULE_MASK;
        std::atomic<std::uint64_t>& bucket = BucketFor(masked_address);
        std::uint64_t v = bucket.load(std::memory_order_acquire);
        for (int spin = 0; (v & 1) && spin < 128; spin++) {
            v = bucket.load(std::memory_order_acquire);
        }
        r.version = v;
        r.address = masked_address;
        r.bucket = &bucket;
        const T value = op();
        std::uint64_t w[2] = {0, 0};
        std::memcpy(w, &value, sizeof(T));
        r.value = w[0];
        r.value_hi = w[1];
        return value;
    }
    /// Own the reservation's bucket (version v -> v+1, odd = held) only if nothing stored to it since our
    /// LDREX; write while holding it, release as v+2. Every other reservation in the bucket (same address or
    /// a hash collision) then fails its STREX.
    template<typename T, typename Function>
    bool DoExclusiveOperationAt(Reservation& r, VAddr address, Function op) {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 16);
        const VAddr masked_address = address & RESERVATION_GRANULE_MASK;
        const bool match = r.address == masked_address;
        std::uint64_t v = r.version;
        r.address = INVALID_EXCLUSIVE_ADDRESS;
        if (!match || (v & 1)) {
            return false;
        }
        std::atomic<std::uint64_t>& bucket = *r.bucket;
        if (!bucket.compare_exchange_strong(v, v + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return false;
        }
        T saved_value;
        const std::uint64_t w[2] = {r.value, r.value_hi};
        std::memcpy(&saved_value, w, sizeof(T));
        const bool result = op(saved_value);
        bucket.store(v + 2, std::memory_order_release);
        return result;
    }

    /// Unmark everything.
    void Clear();
    /// Unmark processor id
    void ClearProcessor(size_t processor_id);

private:
    bool CheckAndClear(size_t processor_id, VAddr address);

    void Lock();
    void Unlock();

    friend volatile int* GetExclusiveMonitorLockPointer(ExclusiveMonitor*);
    friend size_t GetExclusiveMonitorProcessorCount(ExclusiveMonitor*);
    friend VAddr* GetExclusiveMonitorAddressPointer(ExclusiveMonitor*, size_t index);
    friend Vector* GetExclusiveMonitorValuePointer(ExclusiveMonitor*, size_t index);

    SpinLock lock;
    std::vector<VAddr> exclusive_addresses;
    std::vector<Vector> exclusive_values;

    bool fast = false;
    std::vector<Reservation> reservations;
    std::unique_ptr<Bucket[]> buckets;
};

}  // namespace Dynarmic
