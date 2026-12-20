/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>

#include "dynarmic/backend/arm64/fastmem.h"
#include "dynarmic/interface/A32/coprocessor.h"
#include "dynarmic/interface/optimization_flags.h"
#include "dynarmic/ir/location_descriptor.h"

namespace oaknut {
struct CodeGenerator;
struct Label;
}  // namespace oaknut

namespace Dynarmic::FP {
class FPCR;
}  // namespace Dynarmic::FP

namespace Dynarmic::IR {
class Block;
class Inst;
enum class Cond;
enum class Opcode;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::Arm64 {

struct EmitContext;

using CodePtr = std::byte*;

enum class LinkTarget {
    ReturnToDispatcher,
    ReturnFromRunCode,
    ReadMemory8,
    ReadMemory16,
    ReadMemory32,
    ReadMemory64,
    ReadMemory128,
    WrappedReadMemory8,
    WrappedReadMemory16,
    WrappedReadMemory32,
    WrappedReadMemory64,
    WrappedReadMemory128,
    ExclusiveReadMemory8,
    ExclusiveReadMemory16,
    ExclusiveReadMemory32,
    ExclusiveReadMemory64,
    ExclusiveReadMemory128,
    WriteMemory8,
    WriteMemory16,
    WriteMemory32,
    WriteMemory64,
    WriteMemory128,
    WrappedWriteMemory8,
    WrappedWriteMemory16,
    WrappedWriteMemory32,
    WrappedWriteMemory64,
    WrappedWriteMemory128,
    ExclusiveWriteMemory8,
    ExclusiveWriteMemory16,
    ExclusiveWriteMemory32,
    ExclusiveWriteMemory64,
    ExclusiveWriteMemory128,
    CallSVC,
    ExceptionRaised,
    InstructionSynchronizationBarrierRaised,
    InstructionCacheOperationRaised,
    DataCacheOperationRaised,
    GetCNTPCT,
    AddTicks,
    GetTicksRemaining,
    // Purplish compact stubs (A32): BL + one data word each, see A32AddressSpace::EmitHelpers.
    PageTableSlowPath,
    ReturnToDispatcherSetPC,
    FastDispatchFill,  // Purplish: A32 FastDispatchHint site cache, first miss (fills the site)
    ExclusiveSlowPath,  // Purplish: `BL exclusive_slow_path; .word sel` (inline exclusives' call-out)
};

struct Relocation {
    std::ptrdiff_t code_offset;
    LinkTarget target;
};

enum class BlockRelocationType {
    Branch,
    MoveToScratch1,
    DispatchSite,  // Purplish: an A32 FastDispatchHint site cache; `site` is its {desc, ptr} literal pair
};

// Purplish: A32 FastDispatchHint site cache (emit_arm64_a32.cpp, AddressSpace::FillDispatchSite). Each site
// has an 8-byte aligned literal pair {desc, ptr}. desc starts kDispatchSiteEmpty, is written once (to the
// target's descriptor, or kDispatchSiteNever if the site may not cache) and never changes after that; only
// ptr is rewritten, like a block link (registered in link_sites under desc). Both sentinels have the
// single-stepping bit (bit 2 of the upper word) set, which no running Jit's state key has.
constexpr u64 kDispatchSiteEmpty = u64(4) << 32;
constexpr u64 kDispatchSiteNever = (u64(4) << 32) | 1;

// Purplish pcache: which A32 FastDispatchHint code variant this process emits (PURPLISH_JIT_FASTDISP mode and
// PURPLISH_JIT_LOOKUP_CACHE, as EmitA32Terminal picks it): 0 = plain dispatcher jump (upstream), 1 = inline probe,
// 2 = site cache + probe, 3 = site cache only. Mixed into A32AddressSpace::GuestHash.
int A32FastDispatchVariant(bool block_linking);

// One block-link site: the instruction(s) at code_offset get patched to reach `target`.
struct BlockRelocation {
    IR::LocationDescriptor target;
    u32 code_offset;
    BlockRelocationType type;
};

// Result of emitting one block. Only used while the block is linked (AddressSpace::Emit); the
// address space keeps no per-block copy of it (link sites and fastmem patches go to flat tables).
struct EmittedBlockInfo {
    CodePtr entry_point;
    size_t size;
    std::vector<Relocation> relocations;
    std::vector<BlockRelocation> block_relocations;
    tsl::robin_map<std::ptrdiff_t, FastmemPatchInfo> fastmem_patch_info;
    bool pcache_ok = true;  // Purplish: false if the code embeds an absolute host address (not cacheable)
};

struct EmitConfig {
    OptimizationFlag optimizations;
    bool HasOptimization(OptimizationFlag f) const { return (f & optimizations) != no_optimizations; }

    bool hook_isb;

    // System registers
    u64 cntfreq_el0;
    u32 ctr_el0;
    u32 dczid_el0;
    const u64* tpidrro_el0;
    u64* tpidr_el0;

    // Memory
    bool check_halt_on_memory_access;

    // Page table
    u64 page_table_pointer;
    size_t page_table_address_space_bits;
    int page_table_pointer_mask_bits;
    bool silently_mirror_page_table;
    bool absolute_offset_page_table;
    u8 detect_misaligned_access_via_page_table;
    bool only_detect_misalignment_via_page_table_on_page_boundary;
    // Purplish tagged offset page table (UserConfig::tagged_offset_page_table): offset entries, bit 63 = no direct store.
    bool tagged_offset_page_table = false;
    // Purplish memory groups (UserConfig::mem_group_reuse): one lookup per group, host pointer in Xgroup (x25).
    bool mem_group_reuse = false;
    bool mem_group_second_reg = false;   // A64: x23 as a second group register (not allocated then)

    // Fastmem
    std::optional<u64> fastmem_pointer;
    bool recompile_on_fastmem_failure;
    size_t fastmem_address_space_bits;
    bool silently_mirror_fastmem;

    // Timing
    bool wall_clock_cntpct;
    bool enable_cycle_counting;

    // Endianness
    bool always_little_endian;

    // Frontend specific callbacks
    FP::FPCR (*descriptor_to_fpcr)(const IR::LocationDescriptor& descriptor);
    oaknut::Label (*emit_cond)(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond);
    void (*emit_condition_failed_terminal)(oaknut::CodeGenerator& code, EmitContext& ctx);
    void (*emit_terminal)(oaknut::CodeGenerator& code, EmitContext& ctx);
    void (*emit_check_memory_abort)(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end);

    // State offsets
    size_t state_nzcv_offset;
    size_t state_fpsr_offset;
    size_t state_exclusive_state_offset;

    // A32 specific
    std::array<std::shared_ptr<A32::Coprocessor>, 16> coprocessors{};

    // Debugging
    bool very_verbose_debugging_output;

    // Purplish: the frontend has the page_table_slow_path / return_to_dispatcher_set_pc helpers (compact stubs).
    bool compact_stubs = false;

    // Purplish inline exclusives (A32, page-table mode): offset of A32JitState::excl_res (excl_buckets at +8,
    // excl_hash_mul at +16), 0 = off (callback path). excl_lse: CASAL, else LDAXR/STLXR loops.
    size_t state_excl_offset = 0;
    bool excl_lse = false;
};

EmittedBlockInfo EmitArm64(oaknut::CodeGenerator& code, IR::Block block, const EmitConfig& emit_conf, FastmemManager& fastmem_manager);

template<IR::Opcode op>
void EmitIR(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
void EmitRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, LinkTarget link_target);
void EmitBlockLinkRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, const IR::LocationDescriptor& descriptor, BlockRelocationType type);
oaknut::Label EmitA32Cond(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond);
oaknut::Label EmitA64Cond(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond);
void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA64Terminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA32ConditionFailedTerminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA64ConditionFailedTerminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA32CheckMemoryAbort(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end);
void EmitA64CheckMemoryAbort(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end);

}  // namespace Dynarmic::Backend::Arm64
