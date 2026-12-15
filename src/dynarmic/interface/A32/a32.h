/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/halt_reason.h"

namespace Dynarmic {
namespace A32 {

class Jit final {
public:
    explicit Jit(UserConfig conf);
    ~Jit();

    /// Code cache + block tables that several Jits (threads of one task) can share.
    /// The shared UserConfig's callbacks/coprocessors/processor_id_fn must be thread-agnostic.
    struct SharedSpace;
    explicit Jit(UserConfig conf, std::shared_ptr<SharedSpace> shared);
    std::shared_ptr<SharedSpace> GetSharedSpace();

    /// cp15 TPIDRURO / TPIDRURW of this Jit (stored in its state; coprocessor pointer actions 1 and 2).
    std::uint32_t& Tpidrro();
    std::uint32_t& Tpidrrw();

    /// Per-Jit guest page table pointer (page-table mode); overrides UserConfig::page_table at runtime.
    void SetPageTable(void* pt);

    /// {code bytes used, block count} of this Jit's (possibly shared) space.
    std::pair<size_t, size_t> CodeStats();

    /// Pre-size this Jit's space's block tables for about `blocks` blocks (no rehash peaks while it fills).
    void ReserveBlockTables(size_t blocks);

    /// Translate PCs in [lo, hi) into `sc` (a space shared by all tasks; its code must be identical in every task).
    void SetSharedCodeRange(std::shared_ptr<SharedSpace> sc, std::uint32_t lo, std::uint32_t hi, std::uint32_t lo2 = 0, std::uint32_t hi2 = 0);

    /// Purplish per-page privatisation of shared code. `bits` (host-owned, outlives this Jit; the pointer it holds
    /// may be published later) marks the guest 4K pages in [lo, lo + npages * 4K) this task stored into: they
    /// are translated in this Jit's own space, the rest of the shared range keeps using the shared space.
    /// Set on the task's space (every Jit sharing it sees it).
    void SetPrivateSharedPages(const std::atomic<std::atomic<std::uint64_t>*>* bits, std::uint32_t lo, std::uint32_t npages);
    /// Call on the Jit that owns the shared space (any thread), after the task's page bit is set and before its
    /// store into the page lands: the shared space stops reaching into the page (see A32AddressSpace::MarkHookedPage).
    void MarkSharedPageHooked(std::uint32_t addr);
    /// A page of this task went private: drop this Jit's lookup cache (it may hold shared translations of the
    /// page) at its next cache-invalidation point. Safe from any thread (halts the Jit like ClearCache).
    void FlushSharedLookups();

    /// Code pool pressure: call from a callback (e.g. CallSVC) made by code of the shared space set with
    /// SetSharedCodeRange, around host work that may block. While parked, this Jit's private space can
    /// be emptied by a reclaim (no return address into it on the host stack); Unpark waits for a running
    /// reclaim and, if one happened, scrubs the return stack buffer. Must be paired, on the same thread.
    void ParkInSharedCode();
    void UnparkFromSharedCode();

    /**
     * Runs the emulated CPU.
     * Cannot be recursively called.
     */
    HaltReason Run();

    /**
     * Steps the emulated CPU.
     * Cannot be recursively called.
     */
    HaltReason Step();

    /**
     * Clears the code cache of all compiled code.
     * Can be called at any time. Halts execution if called within a callback.
     */
    void ClearCache();

    /**
     * Invalidate the code cache at a range of addresses.
     * @param start_address The starting address of the range to invalidate.
     * @param length The length (in bytes) of the range to invalidate.
     */
    void InvalidateCacheRange(std::uint32_t start_address, std::size_t length);

    /**
     * Reset CPU state to state at startup. Does not clear code cache.
     * Cannot be called from a callback.
     */
    void Reset();

    /**
     * Stops execution in Jit::Run.
     */
    void HaltExecution(HaltReason hr = HaltReason::UserDefined1);

    /**
     * Clears a halt reason from flags.
     * Warning: Only use this if you're sure this won't introduce races.
     */
    void ClearHalt(HaltReason hr = HaltReason::UserDefined1);

    /// View and modify registers.
    std::array<std::uint32_t, 16>& Regs();
    const std::array<std::uint32_t, 16>& Regs() const;
    std::array<std::uint32_t, 64>& ExtRegs();
    const std::array<std::uint32_t, 64>& ExtRegs() const;

    /// View and modify CPSR.
    std::uint32_t Cpsr() const;
    void SetCpsr(std::uint32_t value);

    /// View and modify FPSCR.
    std::uint32_t Fpscr() const;
    void SetFpscr(std::uint32_t value);

    /// Clears exclusive state for this core.
    void ClearExclusiveState();

    /**
     * Returns true if Jit::Run was called but hasn't returned yet.
     * i.e.: We're in a callback.
     */
    bool IsExecuting() const {
        return is_executing;
    }

    /// Debugging: Dump a disassembly all compiled code to the console.
    void DumpDisassembly() const;

    /**
     * Disassemble the instructions following the current pc and return
     * the resulting instructions as a vector of their string representations.
     */
    std::vector<std::string> Disassemble() const;

private:
    bool is_executing = false;

    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace A32
}  // namespace Dynarmic
