/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/emit_arm64_memory.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <atomic>
#include <memory>
#include <optional>
#include <utility>

#include <mcl/bit_cast.hpp>
#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/emit_context.h"
#include "dynarmic/backend/arm64/fastmem.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

namespace {

bool IsOrdered(IR::AccType acctype) {
    return acctype == IR::AccType::ORDERED || acctype == IR::AccType::ORDEREDRW || acctype == IR::AccType::LIMITEDORDERED;
}

LinkTarget ReadMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::ReadMemory8;
    case 16:
        return LinkTarget::ReadMemory16;
    case 32:
        return LinkTarget::ReadMemory32;
    case 64:
        return LinkTarget::ReadMemory64;
    case 128:
        return LinkTarget::ReadMemory128;
    }
    UNREACHABLE();
}

LinkTarget WriteMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::WriteMemory8;
    case 16:
        return LinkTarget::WriteMemory16;
    case 32:
        return LinkTarget::WriteMemory32;
    case 64:
        return LinkTarget::WriteMemory64;
    case 128:
        return LinkTarget::WriteMemory128;
    }
    UNREACHABLE();
}

LinkTarget WrappedReadMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::WrappedReadMemory8;
    case 16:
        return LinkTarget::WrappedReadMemory16;
    case 32:
        return LinkTarget::WrappedReadMemory32;
    case 64:
        return LinkTarget::WrappedReadMemory64;
    case 128:
        return LinkTarget::WrappedReadMemory128;
    }
    UNREACHABLE();
}

LinkTarget WrappedWriteMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::WrappedWriteMemory8;
    case 16:
        return LinkTarget::WrappedWriteMemory16;
    case 32:
        return LinkTarget::WrappedWriteMemory32;
    case 64:
        return LinkTarget::WrappedWriteMemory64;
    case 128:
        return LinkTarget::WrappedWriteMemory128;
    }
    UNREACHABLE();
}

LinkTarget ExclusiveReadMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::ExclusiveReadMemory8;
    case 16:
        return LinkTarget::ExclusiveReadMemory16;
    case 32:
        return LinkTarget::ExclusiveReadMemory32;
    case 64:
        return LinkTarget::ExclusiveReadMemory64;
    case 128:
        return LinkTarget::ExclusiveReadMemory128;
    }
    UNREACHABLE();
}

LinkTarget ExclusiveWriteMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::ExclusiveWriteMemory8;
    case 16:
        return LinkTarget::ExclusiveWriteMemory16;
    case 32:
        return LinkTarget::ExclusiveWriteMemory32;
    case 64:
        return LinkTarget::ExclusiveWriteMemory64;
    case 128:
        return LinkTarget::ExclusiveWriteMemory128;
    }
    UNREACHABLE();
}

template<size_t bitsize>
void CallbackOnlyEmitReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall({}, args[1]);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());

    EmitRelocation(code, ctx, ReadMemoryLinkTarget(bitsize));
    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }

    if constexpr (bitsize == 128) {
        code.MOV(Q8.B16(), Q0.B16());
        ctx.reg_alloc.DefineAsRegister(inst, Q8);
    } else {
        ctx.reg_alloc.DefineAsRegister(inst, X0);
    }
}

template<size_t bitsize>
void CallbackOnlyEmitExclusiveReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall({}, args[1]);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());

    code.MOV(Wscratch0, 1);
    code.STRB(Wscratch0, Xstate, ctx.conf.state_exclusive_state_offset);
    EmitRelocation(code, ctx, ExclusiveReadMemoryLinkTarget(bitsize));
    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }

    if constexpr (bitsize == 128) {
        code.MOV(Q8.B16(), Q0.B16());
        ctx.reg_alloc.DefineAsRegister(inst, Q8);
    } else {
        ctx.reg_alloc.DefineAsRegister(inst, X0);
    }
}

template<size_t bitsize>
void CallbackOnlyEmitWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall({}, args[1], args[2]);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());

    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
    EmitRelocation(code, ctx, WriteMemoryLinkTarget(bitsize));
    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
}

template<size_t bitsize>
void CallbackOnlyEmitExclusiveWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall({}, args[1], args[2]);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());

    oaknut::Label end;

    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
    code.MOV(W0, 1);
    code.LDRB(Wscratch0, Xstate, ctx.conf.state_exclusive_state_offset);
    code.CBZ(Wscratch0, end);
    code.STRB(WZR, Xstate, ctx.conf.state_exclusive_state_offset);
    EmitRelocation(code, ctx, ExclusiveWriteMemoryLinkTarget(bitsize));
    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
    code.l(end);
    ctx.reg_alloc.DefineAsRegister(inst, X0);
}

constexpr size_t page_bits = 12;
constexpr size_t page_size = 1 << page_bits;
constexpr size_t page_mask = (1 << page_bits) - 1;

// This function may use Xscratch0 as a scratch register (Xscratch1 instead when offset_out is given)
// Trashes NZCV
// Purplish: with offset_out, the page-boundary form computes Xaddr & page_mask into Xscratch1 and sets *offset_out, so
// the lookup reuses it as the in-page offset instead of masking the address a second time.
template<size_t bitsize>
void EmitDetectMisalignedVAddr(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xaddr, const SharedLabel& fallback, bool* offset_out = nullptr) {
    static_assert(bitsize == 8 || bitsize == 16 || bitsize == 32 || bitsize == 64 || bitsize == 128);

    if (bitsize == 8 || (ctx.conf.detect_misaligned_access_via_page_table & bitsize) == 0) {
        return;
    }

    if (!ctx.conf.only_detect_misalignment_via_page_table_on_page_boundary) {
        const u64 align_mask = []() -> u64 {
            switch (bitsize) {
            case 16:
                return 0b1;
            case 32:
                return 0b11;
            case 64:
                return 0b111;
            case 128:
                return 0b1111;
            default:
                UNREACHABLE();
            }
        }();

        code.TST(Xaddr, align_mask);
        code.B(NE, *fallback);
    } else {
        // If (addr & page_mask) > page_size - byte_size, use fallback.
        const oaknut::XReg Xtmp = offset_out ? Xscratch1 : Xscratch0;
        code.AND(Xtmp, Xaddr, page_mask);
        code.CMP(Xtmp, page_size - bitsize / 8);
        code.B(HI, *fallback);
        if (offset_out) {
            *offset_out = true;
        }
    }
}

// Outputs Xscratch0 = page_table[addr >> page_bits]
// May use Xscratch1 as scratch register
// Address to read/write = [ret0 + ret1], ret0 is always Xscratch0 and ret1 is either Xaddr or Xscratch1
// Trashes NZCV
// Purplish: a store's NOWRITE test (entry bit 0) is one TBNZ to the fallback; EmitArm64 keeps that target in range
// (EmitContext::short_deferred_pending).
// Purplish tagged offset page table (EmitConfig::tagged_offset_page_table): entry = (host page - guest page) | tag,
// 0 = slow path; bit 63 of the tag = no direct store. Xscratch0 = the entry of Xaddr's page (32-bit indexed, mirrored:
// A32; A64 with page_table_address_space_bits = 32). The access address carries the tag, which TBI ignores.
static void EmitOffsetEntryLookup(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xaddr, const SharedLabel& fallback, bool is_store) {
    ASSERT(ctx.conf.page_table_address_space_bits == 32 && ctx.conf.silently_mirror_page_table);
    code.UBFX(Xscratch0, Xaddr, page_bits, 32 - page_bits);
    code.LDR(Xscratch0, Xpagetable, Xscratch0, LSL, 3);
    if (is_store) {
        code.TBNZ(Xscratch0, 63, *fallback);
        ctx.short_deferred_pending = true;   // TBNZ range: keep the fallback near
    }
    code.CBZ(Xscratch0, *fallback);
}

// The access is [entry + UXTW(Waddr)]: no mask of the entry and no in-page offset (`*extend32_out` is set).
template<size_t bitsize>
std::pair<oaknut::XReg, oaknut::XReg> InlineOffsetTableEmitVAddrLookup(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xaddr, const SharedLabel& fallback, bool is_store) {
    EmitDetectMisalignedVAddr<bitsize>(code, ctx, Xaddr, fallback);
    EmitOffsetEntryLookup(code, ctx, Xaddr, fallback, is_store);
    return std::make_pair(Xscratch0, Xaddr);
}

template<size_t bitsize>
std::pair<oaknut::XReg, oaknut::XReg> InlinePageTableEmitVAddrLookup(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xaddr, const SharedLabel& fallback, bool is_store = false, bool* extend32_out = nullptr) {
    if (ctx.conf.tagged_offset_page_table) {
        ASSERT(extend32_out);
        *extend32_out = true;
        return InlineOffsetTableEmitVAddrLookup<bitsize>(code, ctx, Xaddr, fallback, is_store);
    }
    const size_t valid_page_index_bits = ctx.conf.page_table_address_space_bits - page_bits;
    const size_t unused_top_bits = 64 - ctx.conf.page_table_address_space_bits;

    bool offset_ready = false;
    EmitDetectMisalignedVAddr<bitsize>(code, ctx, Xaddr, fallback, ctx.conf.absolute_offset_page_table ? nullptr : &offset_ready);

    if (ctx.conf.silently_mirror_page_table || unused_top_bits == 0) {
        code.UBFX(Xscratch0, Xaddr, page_bits, valid_page_index_bits);
    } else {
        code.LSR(Xscratch0, Xaddr, page_bits);
        code.TST(Xscratch0, u64(~u64(0)) << valid_page_index_bits);
        code.B(NE, *fallback);
    }

    code.LDR(Xscratch0, Xpagetable, Xscratch0, LSL, 3);

    if (is_store && ctx.conf.page_table_pointer_mask_bits != 0) {
        // Purplish soft-table memory: bit 0 of an entry = copy-on-write / no-write; stores take the slow path.
        code.TBNZ(Xscratch0, 0, *fallback);
        ctx.short_deferred_pending = true;
    }

    if (ctx.conf.page_table_pointer_mask_bits != 0) {
        const u64 mask = u64(~u64(0)) << ctx.conf.page_table_pointer_mask_bits;
        code.AND(Xscratch0, Xscratch0, mask);
    }

    code.CBZ(Xscratch0, *fallback);

    if (ctx.conf.absolute_offset_page_table) {
        return std::make_pair(Xscratch0, Xaddr);
    }
    if (!offset_ready) {
        code.AND(Xscratch1, Xaddr, page_mask);
    }
    return std::make_pair(Xscratch0, Xscratch1);
}

template<std::size_t bitsize>
CodePtr EmitMemoryLdr(oaknut::CodeGenerator& code, int value_idx, oaknut::XReg Xbase, oaknut::XReg Xoffset, bool ordered, bool extend32 = false) {
    const auto index_ext = extend32 ? oaknut::IndexExt::UXTW : oaknut::IndexExt::LSL;
    const auto add_ext = extend32 ? oaknut::AddSubExt::UXTW : oaknut::AddSubExt::LSL;
    const auto Roffset = extend32 ? oaknut::RReg{Xoffset.toW()} : oaknut::RReg{Xoffset};

    CodePtr fastmem_location = code.xptr<CodePtr>();

    if (ordered) {
        code.ADD(Xscratch0, Xbase, Roffset, add_ext);

        fastmem_location = code.xptr<CodePtr>();

        switch (bitsize) {
        case 8:
            code.LDARB(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 16:
            code.LDARH(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 32:
            code.LDAR(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 64:
            code.LDAR(oaknut::XReg{value_idx}, Xscratch0);
            break;
        case 128:
            code.LDR(oaknut::QReg{value_idx}, Xscratch0);
            code.DMB(oaknut::BarrierOp::ISH);
            break;
        default:
            ASSERT_FALSE("Invalid bitsize");
        }
    } else {
        fastmem_location = code.xptr<CodePtr>();

        switch (bitsize) {
        case 8:
            code.LDRB(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 16:
            code.LDRH(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 32:
            code.LDR(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 64:
            code.LDR(oaknut::XReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 128:
            code.LDR(oaknut::QReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        default:
            ASSERT_FALSE("Invalid bitsize");
        }
    }

    return fastmem_location;
}

template<std::size_t bitsize>
CodePtr EmitMemoryStr(oaknut::CodeGenerator& code, int value_idx, oaknut::XReg Xbase, oaknut::XReg Xoffset, bool ordered, bool extend32 = false) {
    const auto index_ext = extend32 ? oaknut::IndexExt::UXTW : oaknut::IndexExt::LSL;
    const auto add_ext = extend32 ? oaknut::AddSubExt::UXTW : oaknut::AddSubExt::LSL;
    const auto Roffset = extend32 ? oaknut::RReg{Xoffset.toW()} : oaknut::RReg{Xoffset};

    CodePtr fastmem_location;

    if (ordered) {
        code.ADD(Xscratch0, Xbase, Roffset, add_ext);

        fastmem_location = code.xptr<CodePtr>();

        switch (bitsize) {
        case 8:
            code.STLRB(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 16:
            code.STLRH(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 32:
            code.STLR(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 64:
            code.STLR(oaknut::XReg{value_idx}, Xscratch0);
            break;
        case 128:
            code.DMB(oaknut::BarrierOp::ISH);
            code.STR(oaknut::QReg{value_idx}, Xscratch0);
            code.DMB(oaknut::BarrierOp::ISH);
            break;
        default:
            ASSERT_FALSE("Invalid bitsize");
        }
    } else {
        fastmem_location = code.xptr<CodePtr>();

        switch (bitsize) {
        case 8:
            code.STRB(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 16:
            code.STRH(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 32:
            code.STR(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 64:
            code.STR(oaknut::XReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 128:
            code.STR(oaknut::QReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        default:
            ASSERT_FALSE("Invalid bitsize");
        }
    }

    return fastmem_location;
}

// Purplish (FpsrManager::LazyOn): the inline page-table paths keep FPSR live across the access and spill it only on
// the slow path, around the host call; the lazy standard FPCR is switched back to the guest value there too. The
// state is captured when the access is emitted: deferred code runs after the rest of the block.
struct SlowPathFpState {
    bool fpsr_live = false, fpcr_standard = false;
    u32 guest_fpcr = 0, standard_fpcr = 0;
    size_t fpsr_offset = 0;
};

static SlowPathFpState CaptureSlowPathFp(EmitContext& ctx) {
    SlowPathFpState st;
    if (!FpsrManager::LazyOn()) {
        ctx.fpsr.Spill();
        return st;
    }
    st.fpsr_live = ctx.fpsr.IsLoaded();
    st.fpcr_standard = ctx.fpsr.StandardActive();
    st.guest_fpcr = ctx.FPCR().Value();
    st.standard_fpcr = ctx.FPCR(false).Value();
    st.fpsr_offset = ctx.conf.state_fpsr_offset;
    return st;
}

static void SlowPathFpBeforeCall(oaknut::CodeGenerator& code, const SlowPathFpState& st) {
    if (st.fpsr_live) {
        code.LDR(Wscratch0, Xstate, st.fpsr_offset);
        code.MRS(Xscratch1, oaknut::SystemReg::FPSR);
        code.ORR(Wscratch0, Wscratch0, Wscratch1);
        code.STR(Wscratch0, Xstate, st.fpsr_offset);
    }
    if (st.fpcr_standard) {
        code.MOV(Wscratch0, st.guest_fpcr);
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
    }
}

// After the call and after the result has left Xscratch0. A memory abort exit that follows returns through
// ReturnFromRunCode, which restores the host FPCR; the cumulative flags are already in the state.
static void SlowPathFpAfterCall(oaknut::CodeGenerator& code, const SlowPathFpState& st) {
    if (st.fpcr_standard) {
        code.MOV(Wscratch0, st.standard_fpcr);
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
    }
    if (st.fpsr_live) {
        code.MSR(oaknut::SystemReg::FPSR, XZR);
    }
}

// Purplish compact slow path: `BL page_table_slow_path; .word desc` (A32AddressSpace::EmitHelpers) in place of
// MOV/BL/MOV/B, for the common case: no live FPSR or standard FPCR to switch around the call, not ordered, at most
// 64 bits, no memory-abort check.
template<size_t bitsize>
bool UseCompactSlowPath(EmitContext& ctx, bool ordered, const SlowPathFpState& fp) {
    return ctx.conf.compact_stubs && bitsize <= 64 && !ordered && !fp.fpsr_live && !fp.fpcr_standard && !ctx.conf.check_halt_on_memory_access;
}

template<size_t bitsize>
void EmitCompactSlowPath(oaknut::CodeGenerator& code, EmitContext& ctx, int addr_idx, int value_idx, bool is_store, CodePtr resume) {
    const auto gpr_ok = [](int i) { return (i >= 0 && i <= 15) || (i >= 19 && i <= 23); };
    ASSERT(gpr_ok(addr_idx) && gpr_ok(value_idx));
    const u32 log2_bytes = bitsize == 8 ? 0 : bitsize == 16 ? 1 : bitsize == 32 ? 2 : 3;
    EmitRelocation(code, ctx, LinkTarget::PageTableSlowPath);
    // desc: bits 0-4 address register, 5-9 value register, 10 store, 11-12 log2(bytes), 13-24 and 29-30 the signed
    // word offset from this word to the resume point (14 bits: the deferred code stays within +-32 KB of it, as for
    // TBNZ, short_deferred_pending). Bits 25-28 and 31 stay zero: the word is a permanently undefined encoding.
    const std::ptrdiff_t off = (resume - code.xptr<CodePtr>()) / 4;
    ASSERT(off >= -(1 << 13) && off < (1 << 13));
    const u32 uoff = static_cast<u32>(off) & 0x3fff;
    code.dw(static_cast<u32>(addr_idx) | (static_cast<u32>(value_idx) << 5) | (is_store ? 1u << 10 : 0u) | (log2_bytes << 11) |
            ((uoff & 0xfff) << 13) | ((uoff >> 12) << 29));
}

// Purplish memory groups (EmitConfig::mem_group_reuse, PlanMemGroups). Head: Xgroup = host address of the group's low
// guest address when [low, low + span) lies in one page whose entry is mapped and writable (bit 63 clear), else 0.
// Writable only: a NOWRITE entry (zero page, COW, file page) is replaced by the first store to the page, also by this
// thread's own slow path, which would leave Xgroup on the old frame. A writable entry changes only by munmap /
// MAP_FIXED / fork in another thread (the host defers freeing such frames past a block boundary) or by this thread's
// svc, which ends every group.
static oaknut::XReg GroupReg(const MemGroupMember& g) { return g.reg ? Xgroup2 : Xgroup; }

static void EmitGroupHead(oaknut::CodeGenerator& code, const MemGroupMember& g, oaknut::XReg Xaddr) {
    const oaknut::XReg Xg = GroupReg(g);
    const oaknut::WReg Waddr = Xaddr.toW();
    if (g.head_delta < 0) {
        code.SUB(Wscratch0, Waddr, static_cast<u32>(-g.head_delta));
    } else if (g.head_delta > 0) {
        code.ADD(Wscratch0, Waddr, static_cast<u32>(g.head_delta));
    } else {
        code.MOV(Wscratch0, Waddr);
    }
    oaknut::Label skip;
    code.MOV(Xg, XZR);
    code.AND(Wscratch1, Wscratch0, 0xfff);
    code.CMP(Wscratch1, 4096 - g.span);
    code.B(HI, skip);
    code.UBFX(Xscratch1, Xscratch0, page_bits, 32 - page_bits);
    code.LDR(Xscratch1, Xpagetable, Xscratch1, LSL, 3);
    code.TBNZ(Xscratch1, 63, skip);
    code.CBZ(Xscratch1, skip);
    code.ADD(Xg, Xscratch1, oaknut::RReg{Wscratch0}, oaknut::AddSubExt::UXTW);
    code.l(skip);
}

template<size_t bitsize>
static void EmitGroupAccess(oaknut::CodeGenerator& code, oaknut::XReg Xg, bool is_store, int value_idx, s32 k) {
    constexpr s32 bytes = static_cast<s32>(bitsize / 8);
    const oaknut::WReg W{value_idx};
    const oaknut::XReg X{value_idx};
    if (k % bytes == 0) {
        const u32 u = static_cast<u32>(k);
        if constexpr (bitsize == 8) is_store ? code.STRB(W, Xg, u) : code.LDRB(W, Xg, u);
        if constexpr (bitsize == 16) is_store ? code.STRH(W, Xg, u) : code.LDRH(W, Xg, u);
        if constexpr (bitsize == 32) is_store ? code.STR(W, Xg, u) : code.LDR(W, Xg, u);
        if constexpr (bitsize == 64) is_store ? code.STR(X, Xg, u) : code.LDR(X, Xg, u);
    } else {
        ASSERT(k < 256);
        if constexpr (bitsize == 8) is_store ? code.STURB(W, Xg, k) : code.LDURB(W, Xg, k);
        if constexpr (bitsize == 16) is_store ? code.STURH(W, Xg, k) : code.LDURH(W, Xg, k);
        if constexpr (bitsize == 32) is_store ? code.STUR(W, Xg, k) : code.LDUR(W, Xg, k);
        if constexpr (bitsize == 64) is_store ? code.STUR(X, Xg, k) : code.LDUR(X, Xg, k);
    }
}

// A member (head included): CBZ Xgroup -> today's lookup + access + slow path, emitted out of line; else one
// LDR/STR [Xgroup, #k]. The slow path is the compact stub when UseCompactSlowPath, else the full call (A64).
template<size_t bitsize>
static void EmitGroupMember(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, const MemGroupMember& g, oaknut::XReg Xaddr, int value_idx, bool is_store, bool compact, const SlowPathFpState& fp) {
    SharedLabel slow = GenSharedLabel(), end = GenSharedLabel();
    code.CBZ(GroupReg(g), *slow);
    EmitGroupAccess<bitsize>(code, GroupReg(g), is_store, value_idx, g.k);
    code.l(*end);
    auto resume = std::make_shared<CodePtr>(code.xptr<CodePtr>());
    ctx.short_deferred_pending = true;
    if (!compact) {
        ctx.deferred_emits.emplace_back([&code, &ctx, inst, Xaddr, value_idx, is_store, slow, end, fp] {
            code.l(*slow);
            SharedLabel fallback = GenSharedLabel();
            bool extend32 = false;
            const auto [Xbase, Xoffset] = InlinePageTableEmitVAddrLookup<bitsize>(code, ctx, Xaddr, fallback, is_store, &extend32);
            if (is_store) {
                EmitMemoryStr<bitsize>(code, value_idx, Xbase, Xoffset, false, extend32);
            } else {
                EmitMemoryLdr<bitsize>(code, value_idx, Xbase, Xoffset, false, extend32);
            }
            code.B(*end);
            code.l(*fallback);
            SlowPathFpBeforeCall(code, fp);
            code.MOV(Xscratch0, Xaddr);
            if (is_store) {
                code.MOV(Xscratch1, oaknut::XReg{value_idx});
                EmitRelocation(code, ctx, WrappedWriteMemoryLinkTarget(bitsize));
            } else {
                EmitRelocation(code, ctx, WrappedReadMemoryLinkTarget(bitsize));
                code.MOV(oaknut::XReg{value_idx}, Xscratch0);
            }
            SlowPathFpAfterCall(code, fp);
            ctx.conf.emit_check_memory_abort(code, ctx, inst, *end);
            code.B(*end);
        });
        return;
    }
    ctx.deferred_emits.emplace_back([&code, &ctx, Xaddr, value_idx, is_store, slow, resume] {
        code.l(*slow);
        SharedLabel fallback = GenSharedLabel();
        bool extend32 = false;
        const auto [Xbase, Xoffset] = InlinePageTableEmitVAddrLookup<bitsize>(code, ctx, Xaddr, fallback, is_store, &extend32);
        if (is_store) {
            EmitMemoryStr<bitsize>(code, value_idx, Xbase, Xoffset, false, extend32);
        } else {
            EmitMemoryLdr<bitsize>(code, value_idx, Xbase, Xoffset, false, extend32);
        }
        code.B(*resume);
        code.l(*fallback);
        EmitCompactSlowPath<bitsize>(code, ctx, Xaddr.index(), value_idx, is_store, *resume);
    });
}

// Returns true when the access was emitted as a group member.
template<size_t bitsize>
static bool TryEmitGroupMember(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::XReg Xaddr, int value_idx, bool is_store, bool ordered, const SlowPathFpState& fp) {
    if constexpr (bitsize > 64) {
        return false;
    } else {
        if (ctx.mem_group.empty()) return false;
        const auto it = ctx.mem_group.find(inst);
        if (it == ctx.mem_group.end()) return false;
        if (it->second.head) {
            EmitGroupHead(code, it->second, Xaddr);
            ctx.mem_group_live[it->second.reg] = it->second.id;
        }
        if (ctx.mem_group_live[it->second.reg] != it->second.id) return false;   // head not emitted as one: Xgroup is not ours
        if (ordered) return false;   // plain access
        EmitGroupMember<bitsize>(code, ctx, inst, it->second, Xaddr, value_idx, is_store, UseCompactSlowPath<bitsize>(ctx, ordered, fp), fp);
        return true;
    }
}

template<size_t bitsize>
void InlinePageTableEmitReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rvalue = [&] {
        if constexpr (bitsize == 128) {
            return ctx.reg_alloc.WriteQ(inst);
        } else {
            return ctx.reg_alloc.WriteReg<std::max<std::size_t>(bitsize, 32)>(inst);
        }
    }();
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    const SlowPathFpState fp = CaptureSlowPathFp(ctx);
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);

    if (TryEmitGroupMember<bitsize>(code, ctx, inst, *Xaddr, Rvalue->index(), false, ordered, fp)) return;

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    bool extend32 = false;
    const auto [Xbase, Xoffset] = InlinePageTableEmitVAddrLookup<bitsize>(code, ctx, Xaddr, fallback, false, &extend32);
    EmitMemoryLdr<bitsize>(code, Rvalue->index(), Xbase, Xoffset, ordered, extend32);

    if (UseCompactSlowPath<bitsize>(ctx, ordered, fp)) {
        ctx.short_deferred_pending = true;
        auto resume = std::make_shared<CodePtr>(nullptr);
        ctx.deferred_emits.emplace_back([&code, &ctx, addr_idx = Xaddr->index(), value_idx = Rvalue->index(), fallback, resume] {
            code.l(*fallback);
            EmitCompactSlowPath<bitsize>(code, ctx, addr_idx, value_idx, false, *resume);
        });
        code.l(*end);
        *resume = code.xptr<CodePtr>();
        return;
    }

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, Xaddr = *Xaddr, Rvalue = *Rvalue, ordered, fallback, end, fp] {
        code.l(*fallback);
        SlowPathFpBeforeCall(code, fp);
        code.MOV(Xscratch0, Xaddr);
        EmitRelocation(code, ctx, WrappedReadMemoryLinkTarget(bitsize));
        if (ordered) {
            code.DMB(oaknut::BarrierOp::ISH);
        }
        if constexpr (bitsize == 128) {
            code.MOV(Rvalue.B16(), Q0.B16());
        } else {
            code.MOV(Rvalue.toX(), Xscratch0);
        }
        SlowPathFpAfterCall(code, fp);
        ctx.conf.emit_check_memory_abort(code, ctx, inst, *end);
        code.B(*end);
    });

    code.l(*end);
}

template<size_t bitsize>
void InlinePageTableEmitWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rvalue = [&] {
        if constexpr (bitsize == 128) {
            return ctx.reg_alloc.ReadQ(args[2]);
        } else {
            return ctx.reg_alloc.ReadReg<std::max<std::size_t>(bitsize, 32)>(args[2]);
        }
    }();
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    const SlowPathFpState fp = CaptureSlowPathFp(ctx);
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);

    if (TryEmitGroupMember<bitsize>(code, ctx, inst, *Xaddr, Rvalue->index(), true, ordered, fp)) return;

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    bool extend32 = false;
    const auto [Xbase, Xoffset] = InlinePageTableEmitVAddrLookup<bitsize>(code, ctx, Xaddr, fallback, true, &extend32);
    EmitMemoryStr<bitsize>(code, Rvalue->index(), Xbase, Xoffset, ordered, extend32);

    if (UseCompactSlowPath<bitsize>(ctx, ordered, fp)) {
        ctx.short_deferred_pending = true;
        auto resume = std::make_shared<CodePtr>(nullptr);
        ctx.deferred_emits.emplace_back([&code, &ctx, addr_idx = Xaddr->index(), value_idx = Rvalue->index(), fallback, resume] {
            code.l(*fallback);
            EmitCompactSlowPath<bitsize>(code, ctx, addr_idx, value_idx, true, *resume);
        });
        code.l(*end);
        *resume = code.xptr<CodePtr>();
        return;
    }

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, Xaddr = *Xaddr, Rvalue = *Rvalue, ordered, fallback, end, fp] {
        code.l(*fallback);
        SlowPathFpBeforeCall(code, fp);
        if constexpr (bitsize == 128) {
            code.MOV(Xscratch0, Xaddr);
            code.MOV(Q0.B16(), Rvalue.B16());
        } else {
            code.MOV(Xscratch0, Xaddr);
            code.MOV(Xscratch1, Rvalue.toX());
        }
        if (ordered) {
            code.DMB(oaknut::BarrierOp::ISH);
        }
        EmitRelocation(code, ctx, WrappedWriteMemoryLinkTarget(bitsize));
        if (ordered) {
            code.DMB(oaknut::BarrierOp::ISH);
        }
        SlowPathFpAfterCall(code, fp);
        ctx.conf.emit_check_memory_abort(code, ctx, inst, *end);
        code.B(*end);
    });

    code.l(*end);
}

// Purplish inline exclusives (EmitConfig::state_excl_offset; A32, page-table mode, fast ExclusiveMonitor). Same
// protocol as ExclusiveMonitor::ReadAndMarkAt / DoExclusiveOperationAt, on the same reservation (A32JitState::excl_res)
// and buckets, so an inline LDREX pairs with a called-out STREX and the other way round:
//   LDREX: exclusive_state = 1; version = LDAR bucket (odd: call out, which spins); value = plain load;
//          reservation = {address, version, bucket, value}.
//   STREX: exclusive_state 0: fail; else clear it; reservation address != address or odd version: fail;
//          bucket CAS version -> version + 1 (acq_rel; fails if any STREX hit the bucket since our LDREX: fail);
//          memory CAS saved value -> new value (seq_cst); bucket = version + 2 (release); status = !CAS.
// Not naturally aligned, out of the page table, unmapped or (store) NOWRITE: call out (exclusive_slow_path), which runs
// the monitor operation through the memory callbacks exactly as before (faults, copy-on-write break). Host atomics are
// CASAL with FEAT_LSE (EmitConfig::excl_lse), else LDAXR/STLXR loops, as the compiler emits for the C++ atomics.
// Uses Xscratch0-2 (x16, x17, x30), one scratch GPR and the result register as temporaries. The address register's
// upper half is not assumed clear (the page table is silently mirrored): only its low 32 bits are hashed, stored and
// compared, as the callbacks see them.
bool UseInlineExclusive(EmitContext& ctx, size_t bitsize, IR::Inst* inst) {
    return ctx.conf.state_excl_offset != 0 && ctx.conf.page_table_pointer != 0 && bitsize <= 64 && !IsOrdered(inst->GetArg(inst->NumArgs() - 1).GetAccType());
}

constexpr u32 ExclusiveSel(size_t bitsize, bool is_store) {
    return (is_store ? 1u : 0u) | ((bitsize == 8 ? 0u : bitsize == 16 ? 1u : bitsize == 32 ? 2u : 3u) << 1);
}

// Xout = host address of Xaddr for an exclusive access, or to the fallback. Uses Xscratch0 and Xscratch1.
template<size_t bitsize>
void EmitExclusiveHostAddress(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xaddr, oaknut::XReg Xout, const SharedLabel& fallback, bool is_store) {
    const size_t valid_page_index_bits = ctx.conf.page_table_address_space_bits - page_bits;
    const size_t unused_top_bits = 64 - ctx.conf.page_table_address_space_bits;

    if constexpr (bitsize > 8) {
        code.TST(Xaddr, bitsize / 8 - 1);
        code.B(NE, *fallback);
    }
    if (ctx.conf.tagged_offset_page_table) {  // Purplish offset page table (EmitOffsetEntryLookup)
        EmitOffsetEntryLookup(code, ctx, Xaddr, fallback, is_store);
        code.ADD(Xout, Xscratch0, oaknut::RReg{Xaddr.toW()}, oaknut::AddSubExt::UXTW);
        return;
    }
    if (ctx.conf.silently_mirror_page_table || unused_top_bits == 0) {
        code.UBFX(Xscratch0, Xaddr, page_bits, valid_page_index_bits);
    } else {
        code.LSR(Xscratch0, Xaddr, page_bits);
        code.TST(Xscratch0, u64(~u64(0)) << valid_page_index_bits);
        code.B(NE, *fallback);
    }
    code.LDR(Xscratch0, Xpagetable, Xscratch0, LSL, 3);
    if (is_store && ctx.conf.page_table_pointer_mask_bits != 0) {
        code.TBNZ(Xscratch0, 0, *fallback);
        ctx.short_deferred_pending = true;
    }
    if (ctx.conf.page_table_pointer_mask_bits != 0) {
        code.AND(Xscratch0, Xscratch0, u64(~u64(0)) << ctx.conf.page_table_pointer_mask_bits);
    }
    code.CBZ(Xscratch0, *fallback);
    if (ctx.conf.absolute_offset_page_table) {
        code.ADD(Xout, Xscratch0, oaknut::RReg{Xaddr.toW()}, oaknut::AddSubExt::UXTW);
    } else {
        code.AND(Xscratch1, Xaddr, page_mask);
        code.ADD(Xout, Xscratch0, Xscratch1);
    }
}

template<size_t bitsize>
void InlineEmitExclusiveReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rvalue = ctx.reg_alloc.WriteReg<std::max<std::size_t>(bitsize, 32)>(inst);
    const SlowPathFpState fp = CaptureSlowPathFp(ctx);
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);
    const oaknut::XReg Xbucket = ctx.reg_alloc.ScratchGpr();
    const oaknut::XReg Xvalue{Rvalue->index()};
    const size_t off = ctx.conf.state_excl_offset;
    ASSERT(off % 8 == 0 && off + 8 <= 504);

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    code.MOV(Wscratch0, 1);
    code.STRB(Wscratch0, Xstate, ctx.conf.state_exclusive_state_offset);
    EmitExclusiveHostAddress<bitsize>(code, ctx, *Xaddr, Xscratch2, fallback, false);
    // ExclusiveMonitor::BucketFor: buckets + (((address >> 2) * mul) >> (64 - BUCKET_BITS)) * sizeof(Bucket).
    static_assert(sizeof(ExclusiveMonitor::Bucket) == 64);
    code.LDP(Xscratch0, Xscratch1, Xstate, off + 8);
    code.UBFX(Xbucket, *Xaddr, 2, 30);
    code.MUL(Xbucket, Xbucket, Xscratch1);
    code.LSR(Xbucket, Xbucket, 64 - ExclusiveMonitor::BUCKET_BITS);
    code.ADD(Xbucket, Xscratch0, Xbucket, LSL, 6);
    code.LDAR(Xscratch1, Xbucket);
    code.TBNZ(Xscratch1, 0, *fallback);
    ctx.short_deferred_pending = true;
    switch (bitsize) {
    case 8:
        code.LDRB(Xvalue.toW(), Xscratch2);
        break;
    case 16:
        code.LDRH(Xvalue.toW(), Xscratch2);
        break;
    case 32:
        code.LDR(Xvalue.toW(), Xscratch2);
        break;
    case 64:
        code.LDR(Xvalue, Xscratch2);
        break;
    }
    static_assert(offsetof(ExclusiveMonitor::Reservation, address) == 0 && offsetof(ExclusiveMonitor::Reservation, version) == 8);
    static_assert(offsetof(ExclusiveMonitor::Reservation, bucket) == 16 && offsetof(ExclusiveMonitor::Reservation, value) == 24);
    code.LDR(Xscratch0, Xstate, off);
    code.MOV(Xscratch2.toW(), Xaddr->toW());  // zero-extended address
    code.STP(Xscratch2, Xscratch1, Xscratch0, 0);
    code.STP(Xbucket, Xvalue, Xscratch0, 16);
    ctx.reg_alloc.FreeScratchGpr(Xbucket);

    ctx.deferred_emits.emplace_back([&code, &ctx, Xaddr = *Xaddr, Xvalue, fallback, end, fp] {
        code.l(*fallback);
        SlowPathFpBeforeCall(code, fp);
        code.MOV(Xscratch0, Xaddr);
        EmitRelocation(code, ctx, LinkTarget::ExclusiveSlowPath);
        code.dw(ExclusiveSel(bitsize, false));
        code.MOV(Xvalue, Xscratch0);
        SlowPathFpAfterCall(code, fp);
        code.B(*end);
    });

    code.l(*end);
}

template<size_t bitsize>
void InlineEmitExclusiveWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rnew = ctx.reg_alloc.ReadReg<std::max<std::size_t>(bitsize, 32)>(args[2]);
    auto Wstatus = ctx.reg_alloc.WriteW(inst);
    const SlowPathFpState fp = CaptureSlowPathFp(ctx);
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rnew, Wstatus);
    const oaknut::XReg Xt = ctx.reg_alloc.ScratchGpr();
    const oaknut::XReg Xs{Wstatus->index()};
    const oaknut::XReg Xnew{Rnew->index()};
    const size_t off = ctx.conf.state_excl_offset;
    ASSERT(off % 8 == 0 && off + 8 <= 504);

    // Width of the guest access: W registers below 64 bits (8/16-bit values are zero-extended in the reservation,
    // and LDAXRB/H and CASALB/H return them zero-extended).
    const auto R = [](oaknut::XReg x) {
        if constexpr (bitsize == 64) {
            return x;
        } else {
            return x.toW();
        }
    };

    SharedLabel fallback = GenSharedLabel(), fail = GenSharedLabel(), end = GenSharedLabel();

    code.LDRB(Wscratch0, Xstate, ctx.conf.state_exclusive_state_offset);
    code.CBZ(Wscratch0, *fail);
    code.STRB(WZR, Xstate, ctx.conf.state_exclusive_state_offset);
    EmitExclusiveHostAddress<bitsize>(code, ctx, *Xaddr, Xscratch2, fallback, true);
    code.LDR(Xt, Xstate, off);
    code.LDP(Xscratch0, Xscratch1, Xt, 0);  // reservation address, version
    code.CMP(Xscratch0, oaknut::RReg{Xaddr->toW()}, oaknut::AddSubExt::UXTW);
    code.B(NE, *fail);
    code.TBNZ(Xscratch1, 0, *fail);
    ctx.short_deferred_pending = true;
    code.LDR(Xscratch0, Xt, 16);  // bucket

    if (ctx.conf.excl_lse) {
        code.ADD(Xs, Xscratch1, 1);
        code.CASAL(Xscratch1, Xs, Xscratch0);  // bucket: version -> version + 1
        code.ADD(Xscratch1, Xscratch1, 1);
        code.CMP(Xscratch1, Xs);
        code.B(NE, *fail);
        code.LDR(Xt, Xt, 24);  // saved value
        code.MOV(Xscratch1, Xt);
        switch (bitsize) {
        case 8:
            code.CASALB(Wscratch1, Xnew.toW(), Xscratch2);
            break;
        case 16:
            code.CASALH(Wscratch1, Xnew.toW(), Xscratch2);
            break;
        case 32:
            code.CASAL(Wscratch1, Xnew.toW(), Xscratch2);
            break;
        case 64:
            code.CASAL(Xscratch1, Xnew, Xscratch2);
            break;
        }
        code.CMP(R(Xscratch1), R(Xt));
        code.ADD(Xscratch1, Xs, 1);
        code.STLR(Xscratch1, Xscratch0);  // bucket: version + 2
        code.CSET(*Wstatus, NE);
    } else {
        oaknut::Label r1, r2, d2;
        code.LDR(Xt, Xt, 24);  // saved value
        code.l(r1);
        code.LDR(Xscratch1, Xstate, off);
        code.LDR(Xscratch1, Xscratch1, 8);  // version
        code.LDAXR(Xs, Xscratch0);
        code.CMP(Xs, Xscratch1);
        code.B(NE, *fail);
        code.ADD(Xs, Xs, 1);
        code.STLXR(Wscratch1, Xs, Xscratch0);
        code.CBNZ(Wscratch1, r1);
        code.l(r2);
        switch (bitsize) {
        case 8:
            code.LDAXRB(Wscratch1, Xscratch2);
            break;
        case 16:
            code.LDAXRH(Wscratch1, Xscratch2);
            break;
        case 32:
            code.LDAXR(Wscratch1, Xscratch2);
            break;
        case 64:
            code.LDAXR(Xscratch1, Xscratch2);
            break;
        }
        code.CMP(R(Xscratch1), R(Xt));
        code.B(NE, d2);
        switch (bitsize) {
        case 8:
            code.STLXRB(*Wstatus, Xnew.toW(), Xscratch2);
            break;
        case 16:
            code.STLXRH(*Wstatus, Xnew.toW(), Xscratch2);
            break;
        case 32:
            code.STLXR(*Wstatus, Xnew.toW(), Xscratch2);
            break;
        case 64:
            code.STLXR(*Wstatus, Xnew, Xscratch2);
            break;
        }
        code.CBNZ(*Wstatus, r2);
        code.l(d2);
        code.CSET(*Wstatus, NE);
        code.LDR(Xscratch1, Xscratch0);  // held by us: version + 1
        code.ADD(Xscratch1, Xscratch1, 1);
        code.STLR(Xscratch1, Xscratch0);  // bucket: version + 2
    }
    ctx.reg_alloc.FreeScratchGpr(Xt);

    ctx.deferred_emits.emplace_back([&code, Wstatus = *Wstatus, fail, end] {
        code.l(*fail);
        code.MOV(Wstatus, 1);
        code.B(*end);
    });
    ctx.deferred_emits.emplace_back([&code, &ctx, Xaddr = *Xaddr, Xnew, Wstatus = *Wstatus, fallback, end, fp] {
        code.l(*fallback);
        SlowPathFpBeforeCall(code, fp);
        code.MOV(Xscratch0, Xaddr);
        code.MOV(Xscratch1, Xnew);
        EmitRelocation(code, ctx, LinkTarget::ExclusiveSlowPath);
        code.dw(ExclusiveSel(bitsize, true));
        code.MOV(Wstatus, Wscratch0);
        SlowPathFpAfterCall(code, fp);
        code.B(*end);
    });

    code.l(*end);
}

std::optional<DoNotFastmemMarker> ShouldFastmem(EmitContext& ctx, IR::Inst* inst) {
    if (!ctx.conf.fastmem_pointer || !ctx.fastmem.SupportsFastmem()) {
        return std::nullopt;
    }

    const auto marker = std::make_tuple(ctx.block.Location(), inst->GetName());
    if (ctx.fastmem.ShouldFastmem(marker)) {
        return marker;
    }
    return std::nullopt;
}

inline bool ShouldExt32(EmitContext& ctx) {
    return ctx.conf.fastmem_address_space_bits == 32 && ctx.conf.silently_mirror_fastmem;
}

// May use Xscratch0 as scratch register
// Address to read/write = [ret0 + ret1], ret0 is always Xfastmem and ret1 is either Xaddr or Xscratch0
// Trashes NZCV
template<size_t bitsize>
std::pair<oaknut::XReg, oaknut::XReg> FastmemEmitVAddrLookup(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xaddr, const SharedLabel& fallback) {
    if (ctx.conf.fastmem_address_space_bits == 64 || ShouldExt32(ctx)) {
        return std::make_pair(Xfastmem, Xaddr);
    }

    if (ctx.conf.silently_mirror_fastmem) {
        code.UBFX(Xscratch0, Xaddr, 0, ctx.conf.fastmem_address_space_bits);
        return std::make_pair(Xfastmem, Xscratch0);
    }

    code.LSR(Xscratch0, Xaddr, ctx.conf.fastmem_address_space_bits);
    code.CBNZ(Xscratch0, *fallback);
    return std::make_pair(Xfastmem, Xaddr);
}

template<size_t bitsize>
void FastmemEmitReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, DoNotFastmemMarker marker) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rvalue = [&] {
        if constexpr (bitsize == 128) {
            return ctx.reg_alloc.WriteQ(inst);
        } else {
            return ctx.reg_alloc.WriteReg<std::max<std::size_t>(bitsize, 32)>(inst);
        }
    }();
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    ctx.fpsr.LeaveStandard();  // Purplish: the fastmem fault path calls host code; keep upstream FPCR there
    ctx.fpsr.Spill();
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    const auto [Xbase, Xoffset] = FastmemEmitVAddrLookup<bitsize>(code, ctx, Xaddr, fallback);
    const auto fastmem_location = EmitMemoryLdr<bitsize>(code, Rvalue->index(), Xbase, Xoffset, ordered, ShouldExt32(ctx));

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, marker, Xaddr = *Xaddr, Rvalue = *Rvalue, ordered, fallback, end, fastmem_location] {
        ctx.ebi.fastmem_patch_info.emplace(
            fastmem_location - ctx.ebi.entry_point,
            FastmemPatchInfo{
                .marker = marker,
                .fc = FakeCall{
                    .call_pc = mcl::bit_cast<u64>(code.xptr<void*>()),
                },
                .recompile = ctx.conf.recompile_on_fastmem_failure,
            });

        code.l(*fallback);
        code.MOV(Xscratch0, Xaddr);
        EmitRelocation(code, ctx, WrappedReadMemoryLinkTarget(bitsize));
        if (ordered) {
            code.DMB(oaknut::BarrierOp::ISH);
        }
        if constexpr (bitsize == 128) {
            code.MOV(Rvalue.B16(), Q0.B16());
        } else {
            code.MOV(Rvalue.toX(), Xscratch0);
        }
        ctx.conf.emit_check_memory_abort(code, ctx, inst, *end);
        code.B(*end);
    });

    code.l(*end);
}

template<size_t bitsize>
void FastmemEmitWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, DoNotFastmemMarker marker) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rvalue = [&] {
        if constexpr (bitsize == 128) {
            return ctx.reg_alloc.ReadQ(args[2]);
        } else {
            return ctx.reg_alloc.ReadReg<std::max<std::size_t>(bitsize, 32)>(args[2]);
        }
    }();
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    ctx.fpsr.LeaveStandard();  // Purplish: the fastmem fault path calls host code; keep upstream FPCR there
    ctx.fpsr.Spill();
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    const auto [Xbase, Xoffset] = FastmemEmitVAddrLookup<bitsize>(code, ctx, Xaddr, fallback);
    const auto fastmem_location = EmitMemoryStr<bitsize>(code, Rvalue->index(), Xbase, Xoffset, ordered, ShouldExt32(ctx));

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, marker, Xaddr = *Xaddr, Rvalue = *Rvalue, ordered, fallback, end, fastmem_location] {
        ctx.ebi.fastmem_patch_info.emplace(
            fastmem_location - ctx.ebi.entry_point,
            FastmemPatchInfo{
                .marker = marker,
                .fc = FakeCall{
                    .call_pc = mcl::bit_cast<u64>(code.xptr<void*>()),
                },
                .recompile = ctx.conf.recompile_on_fastmem_failure,
            });

        code.l(*fallback);
        if constexpr (bitsize == 128) {
            code.MOV(Xscratch0, Xaddr);
            code.MOV(Q0.B16(), Rvalue.B16());
        } else {
            code.MOV(Xscratch0, Xaddr);
            code.MOV(Xscratch1, Rvalue.toX());
        }
        if (ordered) {
            code.DMB(oaknut::BarrierOp::ISH);
        }
        EmitRelocation(code, ctx, WrappedWriteMemoryLinkTarget(bitsize));
        if (ordered) {
            code.DMB(oaknut::BarrierOp::ISH);
        }
        ctx.conf.emit_check_memory_abort(code, ctx, inst, *end);
        code.B(*end);
    });

    code.l(*end);
}

}  // namespace

template<size_t bitsize>
void EmitReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (const auto marker = ShouldFastmem(ctx, inst)) {
        FastmemEmitReadMemory<bitsize>(code, ctx, inst, *marker);
    } else if (ctx.conf.page_table_pointer != 0) {
        InlinePageTableEmitReadMemory<bitsize>(code, ctx, inst);
    } else {
        CallbackOnlyEmitReadMemory<bitsize>(code, ctx, inst);
    }
}

template<size_t bitsize>
void EmitExclusiveReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if constexpr (bitsize <= 64) {
        if (UseInlineExclusive(ctx, bitsize, inst)) {
            InlineEmitExclusiveReadMemory<bitsize>(code, ctx, inst);
            return;
        }
    }
    CallbackOnlyEmitExclusiveReadMemory<bitsize>(code, ctx, inst);
}

template<size_t bitsize>
void EmitWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (const auto marker = ShouldFastmem(ctx, inst)) {
        FastmemEmitWriteMemory<bitsize>(code, ctx, inst, *marker);
    } else if (ctx.conf.page_table_pointer != 0) {
        InlinePageTableEmitWriteMemory<bitsize>(code, ctx, inst);
    } else {
        CallbackOnlyEmitWriteMemory<bitsize>(code, ctx, inst);
    }
}

template<size_t bitsize>
void EmitExclusiveWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if constexpr (bitsize <= 64) {
        if (UseInlineExclusive(ctx, bitsize, inst)) {
            InlineEmitExclusiveWriteMemory<bitsize>(code, ctx, inst);
            return;
        }
    }
    CallbackOnlyEmitExclusiveWriteMemory<bitsize>(code, ctx, inst);
}

template void EmitReadMemory<8>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitReadMemory<16>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitReadMemory<32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitReadMemory<64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitReadMemory<128>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<8>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<16>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<128>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<8>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<16>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<128>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<8>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<16>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<128>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);


// Purplish memory groups: plan (EmitConfig::mem_group_reuse). Each plain 8-64-bit, non-ordered, non-exclusive load or
// store's address is resolved through Identity and Add/Sub(x, imm) to (root SSA value or constant, offset). Accesses
// of one root form a group while their byte span stays <= kMaxSpan; anything that can run host code that changes this
// task's mappings (svc, exceptions, cache / coprocessor ops, barriers, exclusives) closes every open group. Only one
// group can hold Xgroup at a time, so the groups kept are a best non-overlapping set (weight = members - 1).
namespace {
constexpr s64 kMemGroupMaxSpan = 1024;

bool MemGroupAccess(const IR::Inst& inst, bool& store, unsigned& bytes, bool& exclusive, bool& wide) {
    using O = IR::Opcode;
    exclusive = wide = false;
    switch (inst.GetOpcode()) {
#define MGA(o, st, b, ex) \
    case O::o: store = st; bytes = b; exclusive = ex; wide = b > 8; return true;
        MGA(A32ReadMemory8, false, 1, false) MGA(A32ReadMemory16, false, 2, false) MGA(A32ReadMemory32, false, 4, false) MGA(A32ReadMemory64, false, 8, false)
        MGA(A32WriteMemory8, true, 1, false) MGA(A32WriteMemory16, true, 2, false) MGA(A32WriteMemory32, true, 4, false) MGA(A32WriteMemory64, true, 8, false)
        MGA(A64ReadMemory8, false, 1, false) MGA(A64ReadMemory16, false, 2, false) MGA(A64ReadMemory32, false, 4, false) MGA(A64ReadMemory64, false, 8, false)
        MGA(A64WriteMemory8, true, 1, false) MGA(A64WriteMemory16, true, 2, false) MGA(A64WriteMemory32, true, 4, false) MGA(A64WriteMemory64, true, 8, false)
        MGA(A64ReadMemory128, false, 16, false) MGA(A64WriteMemory128, true, 16, false)
        MGA(A32ExclusiveReadMemory8, false, 1, true) MGA(A32ExclusiveReadMemory16, false, 2, true) MGA(A32ExclusiveReadMemory32, false, 4, true) MGA(A32ExclusiveReadMemory64, false, 8, true)
        MGA(A32ExclusiveWriteMemory8, true, 1, true) MGA(A32ExclusiveWriteMemory16, true, 2, true) MGA(A32ExclusiveWriteMemory32, true, 4, true) MGA(A32ExclusiveWriteMemory64, true, 8, true)
        MGA(A64ExclusiveReadMemory8, false, 1, true) MGA(A64ExclusiveReadMemory16, false, 2, true) MGA(A64ExclusiveReadMemory32, false, 4, true) MGA(A64ExclusiveReadMemory64, false, 8, true)
        MGA(A64ExclusiveReadMemory128, false, 16, true)
        MGA(A64ExclusiveWriteMemory8, true, 1, true) MGA(A64ExclusiveWriteMemory16, true, 2, true) MGA(A64ExclusiveWriteMemory32, true, 4, true) MGA(A64ExclusiveWriteMemory64, true, 8, true)
        MGA(A64ExclusiveWriteMemory128, true, 16, true)
#undef MGA
    default:
        return false;
    }
}

bool MemGroupBreak(const IR::Inst& inst) {
    using O = IR::Opcode;
    switch (inst.GetOpcode()) {
    case O::A32CallSupervisor:
    case O::A32ExceptionRaised:
    case O::A64CallSupervisor:
    case O::A64ExceptionRaised:
    case O::A64DataCacheOperationRaised:
    case O::A64InstructionCacheOperationRaised:
    case O::A32ClearExclusive:
    case O::A64ClearExclusive:
        return true;
    default:
        return inst.IsBarrier() || inst.IsCoprocessorInstruction() || inst.CausesCPUException() || inst.AltersExclusiveState();
    }
}

void MemGroupResolveAddr(IR::Value v, const IR::Inst*& root, s64& off) {
    using O = IR::Opcode;
    off = 0;
    for (int depth = 0; depth < 64; depth++) {
        if (v.IsImmediate()) {
            root = nullptr;
            off += static_cast<s64>(static_cast<u32>(v.GetImmediateAsU64()));   // low 32 bits are what the table sees
            return;
        }
        const IR::Inst* in = v.GetInst();
        const O op = in->GetOpcode();
        if (op == O::Identity) {
            v = in->GetArg(0);
            continue;
        }
        const bool add = op == O::Add32 || op == O::Add64, sub = op == O::Sub32 || op == O::Sub64;
        if ((add || sub) && in->GetArg(2).IsImmediate() && in->GetArg(2).GetU1() == sub) {
            const bool w32 = op == O::Add32 || op == O::Sub32;
            auto imm = [&](IR::Value x) { return w32 ? static_cast<s64>(static_cast<s32>(x.GetImmediateAsU64())) : static_cast<s64>(x.GetImmediateAsU64()); };
            if (in->GetArg(1).IsImmediate()) {
                off += sub ? -imm(in->GetArg(1)) : imm(in->GetArg(1));
                v = in->GetArg(0);
                continue;
            }
            if (add && in->GetArg(0).IsImmediate()) {
                off += imm(in->GetArg(0));
                v = in->GetArg(1);
                continue;
            }
        }
        root = in;
        return;
    }
    root = v.IsImmediate() ? nullptr : v.GetInst();
}
}  // namespace

void PlanMemGroups(EmitContext& ctx) {
    struct Acc {
        const IR::Inst* inst;
        size_t idx;
        s64 off;
        unsigned bytes;
    };
    struct Grp {
        const IR::Inst* root;
        s64 lo, hi;
        std::vector<Acc> m;
    };
    std::vector<Grp> open, done;
    struct Stats {   // IOSUSER_PT_GROUP_STATS=</abs/file>: emit-time counts, rewritten every 256 planned blocks
        std::atomic<u64> blocks{0}, accesses{0}, groups{0}, members{0}, cand{0}, cand_members{0};
    };
    static Stats st;
    static const char* st_path = std::getenv("IOSUSER_PT_GROUP_STATS");
    u64 st_acc = 0;
    auto close_all = [&] {
        for (Grp& g : open) done.push_back(std::move(g));
        open.clear();
    };
    size_t idx = 0;
    for (const IR::Inst& inst : ctx.block) {
        idx++;
        bool store, exclusive, wide;
        unsigned bytes;
        if (MemGroupAccess(inst, store, bytes, exclusive, wide)) {
            st_acc++;
            if (exclusive) {
                close_all();
                continue;
            }
            if (bytes > 8 || IsOrdered(inst.GetArg(store ? 3 : 2).GetAccType())) continue;
            const IR::Inst* root;
            s64 off;
            MemGroupResolveAddr(inst.GetArg(1), root, off);
            if (!root) off &= 0xffffffff;
            const s64 lo = off, hi = off + bytes;
            auto it = std::find_if(open.begin(), open.end(), [&](const Grp& g) { return g.root == root && (root || (g.lo >> 12) == (lo >> 12)); });
            if (it != open.end()) {
                const s64 nlo = std::min(it->lo, lo), nhi = std::max(it->hi, hi);
                if (nhi - nlo <= kMemGroupMaxSpan && (root || (nhi - 1) >> 12 == nlo >> 12)) {
                    it->lo = nlo;
                    it->hi = nhi;
                    it->m.push_back({&inst, idx, off, bytes});
                    continue;
                }
                done.push_back(std::move(*it));
                *it = Grp{root, lo, hi, {{&inst, idx, off, bytes}}};
                continue;
            }
            open.push_back(Grp{root, lo, hi, {{&inst, idx, off, bytes}}});
            continue;
        }
        if (MemGroupBreak(inst)) close_all();
    }
    close_all();

    // Members whose offset cannot be an LDR/STR immediate (unaligned and >= 256) leave the group.
    std::vector<Grp*> cand;
    for (Grp& g : done) {
        std::erase_if(g.m, [&](const Acc& a) { const s64 k = a.off - g.lo; return k % a.bytes != 0 && k >= 256; });
        if (g.m.size() < 2) continue;
        g.lo = g.m[0].off;
        g.hi = g.m[0].off + g.m[0].bytes;
        for (const Acc& a : g.m) {
            g.lo = std::min(g.lo, a.off);
            g.hi = std::max(g.hi, a.off + static_cast<s64>(a.bytes));
        }
        bool ok = true;
        for (const Acc& a : g.m) {
            const s64 k = a.off - g.lo;
            if (k % a.bytes != 0 && k >= 256) ok = false;
        }
        if (ok) cand.push_back(&g);
    }
    if (st_path) st.accesses += st_acc;
    if (cand.empty()) return;

    // Weighted interval scheduling: intervals [first member, last member], weight members - 1, no overlap, once per
    // group register (the second, x23, A64 only: EmitConfig::mem_group_second_reg) over the groups still left.
    std::sort(cand.begin(), cand.end(), [](const Grp* a, const Grp* b) { return a->m.back().idx < b->m.back().idx; });
    const size_t n = cand.size();
    std::vector<bool> taken(n, false);
    u32 id = 0;
    const int nregs = ctx.conf.mem_group_second_reg ? 2 : 1;
    for (int reg = 0; reg < nregs; reg++) {
        std::vector<size_t> left;
        for (size_t i = 0; i < n; i++)
            if (!taken[i]) left.push_back(i);
        const size_t m = left.size();
        if (m == 0) break;
        std::vector<size_t> best(m + 1, 0), prev(m, 0);
        for (size_t i = 0; i < m; i++) {
            const size_t start = cand[left[i]]->m.front().idx;
            size_t p = i;
            while (p > 0 && cand[left[p - 1]]->m.back().idx >= start) p--;
            prev[i] = p;
            best[i + 1] = std::max(best[i], best[p] + cand[left[i]]->m.size() - 1);
        }
        for (size_t i = m; i > 0;) {
            if (best[i] == best[i - 1]) {
                i--;
                continue;
            }
            const Grp* g = cand[left[i - 1]];
            taken[left[i - 1]] = true;
            id++;
            const s64 head_off = g->m.front().off;
            for (size_t j = 0; j < g->m.size(); j++) {
                MemGroupMember mm;
                mm.k = static_cast<s32>(g->m[j].off - g->lo);
                mm.id = id;
                mm.reg = static_cast<u8>(reg);
                if (j == 0) {
                    mm.head = true;
                    mm.head_delta = static_cast<s32>(g->lo - head_off);
                    mm.span = static_cast<u32>(g->hi - g->lo);
                }
                ctx.mem_group[g->m[j].inst] = mm;
            }
            i = prev[i - 1];
            if (st_path) {
                st.groups++;
                st.members += g->m.size();
            }
        }
    }
    if (st_path) {
        st.cand += n;
        for (const Grp* g : cand) st.cand_members += g->m.size();
        if ((++st.blocks & 255) == 0 && st_path[0] == '/') {
            if (FILE* f = std::fopen(st_path, "w")) {
                std::fprintf(f, "ptgroup: blocks %llu (with a candidate) accesses %llu candidates %llu (%llu members) kept groups %llu members %llu lookups saved %llu\n",
                             (unsigned long long)st.blocks.load(), (unsigned long long)st.accesses.load(), (unsigned long long)st.cand.load(),
                             (unsigned long long)st.cand_members.load(), (unsigned long long)st.groups.load(), (unsigned long long)st.members.load(),
                             (unsigned long long)(st.members.load() - st.groups.load()));
                std::fclose(f);
            }
        }
    }
}

}  // namespace Dynarmic::Backend::Arm64
