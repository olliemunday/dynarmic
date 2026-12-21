/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>
#include "dynarmic/backend/arm64/emit_arm64.h"

#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/emit_context.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/backend/arm64/verbose_debugging_output.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

template<>
void EmitIR<IR::Opcode::Void>(oaknut::CodeGenerator&, EmitContext&, IR::Inst*) {}

template<>
void EmitIR<IR::Opcode::Identity>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.DefineAsExisting(inst, args[0]);
}

template<>
void EmitIR<IR::Opcode::Breakpoint>(oaknut::CodeGenerator& code, EmitContext&, IR::Inst*) {
    code.BRK(0);
}

template<>
void EmitIR<IR::Opcode::CallHostFunction>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.PrepareForCall(args[1], args[2], args[3]);
    code.MOV(Xscratch0, args[0].GetImmediateU64());
    code.BLR(Xscratch0);
}

template<>
void EmitIR<IR::Opcode::PushRSB>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (!ctx.conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const IR::LocationDescriptor target{args[0].GetImmediateU64()};

    code.LDR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));
    code.ADD(Wscratch2, Wscratch2, sizeof(RSBEntry));
    code.AND(Wscratch2, Wscratch2, RSBIndexMask);
    code.STR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));
    code.ADD(Xscratch2, SP, Xscratch2);

    // Purplish: both RSB entry words are literals at the end of the block (deferred), not MOVs plus an inline
    // LDR / B over / literal. The code-pointer literal is a MoveToScratch1 link site whose site offset is the
    // literal's minus 8, so relinking (literal at site + 8) and the pcache masks work unchanged.
    SharedLabel l_ptr = GenSharedLabel(), l_desc = GenSharedLabel();
    code.LDR(Xscratch0, *l_desc);
    code.LDR(Xscratch1, *l_ptr);
    code.STP(Xscratch0, Xscratch1, Xscratch2, offsetof(StackLayout, rsb));

    ctx.deferred_emits.emplace_back([&code, &ctx, target, l_ptr, l_desc] {
        code.align(8);
        code.l(*l_ptr);
        ctx.ebi.block_relocations.emplace_back(BlockRelocation{target, static_cast<u32>(code.xptr<CodePtr>() - ctx.ebi.entry_point) - 8, BlockRelocationType::MoveToScratch1});
        code.dx(0);
        code.l(*l_desc);
        code.dx(target.Value());
    });
}

template<>
void EmitIR<IR::Opcode::GetCarryFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (VerifyChecks()) ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetOverflowFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (VerifyChecks()) ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetGEFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (VerifyChecks()) ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetNZCVFromOp>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.WasValueDefined(inst)) {
        return;
    }

    switch (args[0].GetType()) {
    case IR::Type::U32: {
        auto Wvalue = ctx.reg_alloc.ReadW(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Wvalue, flags);

        code.TST(*Wvalue, Wvalue);
        break;
    }
    case IR::Type::U64: {
        auto Xvalue = ctx.reg_alloc.ReadX(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Xvalue, flags);

        code.TST(*Xvalue, Xvalue);
        break;
    }
    default:
        ASSERT_FALSE("Invalid type for GetNZCVFromOp");
        break;
    }
}

template<>
void EmitIR<IR::Opcode::GetNZFromOp>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.WasValueDefined(inst)) {
        return;
    }

    switch (args[0].GetType()) {
    case IR::Type::U32: {
        auto Wvalue = ctx.reg_alloc.ReadW(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Wvalue, flags);

        code.TST(*Wvalue, *Wvalue);
        break;
    }
    case IR::Type::U64: {
        auto Xvalue = ctx.reg_alloc.ReadX(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Xvalue, flags);

        code.TST(*Xvalue, *Xvalue);
        break;
    }
    default:
        ASSERT_FALSE("Invalid type for GetNZFromOp");
        break;
    }
}

template<>
void EmitIR<IR::Opcode::GetUpperFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (VerifyChecks()) ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetLowerFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (VerifyChecks()) ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetCFlagFromNZCV>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    auto Wc = ctx.reg_alloc.WriteW(inst);
    auto Wnzcv = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wc, Wnzcv);

    code.AND(Wc, Wnzcv, 1 << 29);
}

template<>
void EmitIR<IR::Opcode::NZCVFromPackedFlags>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.DefineAsExisting(inst, args[0]);
}

static void EmitAddCycles(oaknut::CodeGenerator& code, EmitContext& ctx, size_t cycles_to_add) {
    if (!ctx.conf.enable_cycle_counting) {
        return;
    }
    if (cycles_to_add == 0) {
        return;
    }

    if (oaknut::AddSubImm::is_valid(cycles_to_add)) {
        code.SUB(Xticks, Xticks, cycles_to_add);
    } else {
        code.MOV(Xscratch1, cycles_to_add);
        code.SUB(Xticks, Xticks, Xscratch1);
    }
}

// Purplish (FpsrManager lazy standard FPCR): ops that may run while the host FPCR holds the ASIMD standard value
// instead of the guest's. Either they go through MaybeStandardFPSCRValue (which picks the FPCR they need), or
// they never read FPCR and make no host call except through RegAlloc::PrepareForCall or the memory slow paths,
// which both switch back. Anything not listed returns to the guest FPCR first.
static bool IsStandardHelperOp(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::FPVectorAdd32:
    case IR::Opcode::FPVectorAdd64:
    case IR::Opcode::FPVectorSub32:
    case IR::Opcode::FPVectorSub64:
    case IR::Opcode::FPVectorMul32:
    case IR::Opcode::FPVectorMul64:
    case IR::Opcode::FPVectorMulAdd32:
    case IR::Opcode::FPVectorMulAdd64:
        return FpsrManager::LazyOn();  // each emits one FP instruction inside MaybeStandardFPSCRValue, nothing after
    default:
        return false;
    }
}

static bool KeepsStandardFpcr(IR::Opcode op) {
    if (IsStandardHelperOp(op)) {
        return true;
    }
    switch (op) {
    case IR::Opcode::Void:
    case IR::Opcode::Identity:
    case IR::Opcode::A32GetRegister:
    case IR::Opcode::A32SetRegister:
    case IR::Opcode::A32GetExtendedRegister32:
    case IR::Opcode::A32GetExtendedRegister64:
    case IR::Opcode::A32SetExtendedRegister32:
    case IR::Opcode::A32SetExtendedRegister64:
    case IR::Opcode::A32GetVector:
    case IR::Opcode::A32SetVector:
    case IR::Opcode::A32ReadMemory8:
    case IR::Opcode::A32ReadMemory16:
    case IR::Opcode::A32ReadMemory32:
    case IR::Opcode::A32ReadMemory64:
    case IR::Opcode::A32WriteMemory8:
    case IR::Opcode::A32WriteMemory16:
    case IR::Opcode::A32WriteMemory32:
    case IR::Opcode::A32WriteMemory64:
    case IR::Opcode::Pack2x32To1x64:
    case IR::Opcode::LeastSignificantWord:
    case IR::Opcode::MostSignificantWord:
    case IR::Opcode::Add32:
    case IR::Opcode::Add64:
    case IR::Opcode::Sub32:
    case IR::Opcode::Sub64:
    case IR::Opcode::And32:
    case IR::Opcode::And64:
    case IR::Opcode::Or32:
    case IR::Opcode::Or64:
    case IR::Opcode::Eor32:
    case IR::Opcode::Eor64:
    case IR::Opcode::LogicalShiftLeft32:
    case IR::Opcode::LogicalShiftLeft64:
    case IR::Opcode::LogicalShiftRight32:
    case IR::Opcode::LogicalShiftRight64:
    case IR::Opcode::ZeroExtendWordToLong:
    case IR::Opcode::VectorZeroUpper:
    case IR::Opcode::VectorOr:
    case IR::Opcode::VectorAnd:
    case IR::Opcode::VectorEor:
    case IR::Opcode::VectorBroadcastElement32:
    case IR::Opcode::VectorBroadcastElementLower32:
    case IR::Opcode::VectorGetElement32:
    case IR::Opcode::VectorGetElement64:
    case IR::Opcode::VectorSetElement32:
    case IR::Opcode::VectorSetElement64:
        return FpsrManager::LazyOn();
    default:
        return false;
    }
}

// Purplish code-size stats (IOSUSER_JIT_CODESIZE=<file>): host bytes per IR opcode, inline and deferred (slow
// paths), plus block entry condition, terminal and padding, guest instructions and blocks. The file is rewritten
// every 4096 blocks with cumulative totals.
namespace {
struct CodeSizeStats {
    std::atomic<u64> inl[IR::OpcodeCount]{}, def[IR::OpcodeCount]{}, cnt[IR::OpcodeCount]{};
    std::atomic<u64> blocks{0}, guest{0}, cond{0}, term{0}, tail{0}, total{0}, flush{0};
};
const char* CodeSizePath() {
    static const char* p = std::getenv("IOSUSER_JIT_CODESIZE");
    return p;
}
CodeSizeStats& CS() {
    static CodeSizeStats s;
    return s;
}
void CodeSizeDump() {
    static std::mutex mu;
    std::lock_guard<std::mutex> g(mu);
    FILE* f = std::fopen(CodeSizePath(), "w");
    if (!f) return;
    auto& s = CS();
    std::fprintf(f, "blocks %llu guest %llu total %llu cond %llu term %llu tail %llu flush %llu\n",
                 (unsigned long long)s.blocks.load(), (unsigned long long)s.guest.load(), (unsigned long long)s.total.load(),
                 (unsigned long long)s.cond.load(), (unsigned long long)s.term.load(), (unsigned long long)s.tail.load(),
                 (unsigned long long)s.flush.load());
    for (size_t i = 0; i < IR::OpcodeCount; i++) {
        if (s.cnt[i].load() == 0) continue;
        std::fprintf(f, "op %s %llu %llu %llu\n", IR::GetNameOf(static_cast<IR::Opcode>(i)).c_str(),
                     (unsigned long long)s.cnt[i].load(), (unsigned long long)s.inl[i].load(), (unsigned long long)s.def[i].load());
    }
    std::fclose(f);
}
}  // namespace

EmittedBlockInfo EmitArm64(oaknut::CodeGenerator& code, IR::Block block, const EmitConfig& conf, FastmemManager& fastmem_manager) {
    const bool cs_on = CodeSizePath() != nullptr;
    std::vector<IR::Opcode> cs_def_ops;  // opcode of each pending deferred emit
    if (conf.very_verbose_debugging_output) {
        std::puts(IR::DumpBlock(block).c_str());
    }

    EmittedBlockInfo ebi;

    FpsrManager fpsr_manager{code, conf.state_fpsr_offset};
    // Purplish memory groups, second group register (x23): not allocated.
    static const std::vector<int> gpr_no23 = [] { std::vector<int> v; for (int r : GPR_ORDER) if (r != 23) v.push_back(r); return v; }();
    RegAlloc reg_alloc{code, fpsr_manager, conf.mem_group_second_reg ? gpr_no23 : std::vector<int>(GPR_ORDER), FPR_ORDER};
    EmitContext ctx{block, reg_alloc, conf, ebi, fpsr_manager, fastmem_manager, {}};
    if (conf.mem_group_reuse) PlanMemGroups(ctx);   // Purplish memory groups
    fpsr_manager.SetFpcr(ctx.FPCR().Value(), ctx.FPCR(false).Value());

    ebi.entry_point = code.xptr<CodePtr>();

    if (ctx.block.GetCondition() == IR::Cond::AL) {
        ASSERT(!ctx.block.HasConditionFailedLocation());
    } else {
        ASSERT(ctx.block.HasConditionFailedLocation());
        oaknut::Label pass;

        pass = conf.emit_cond(code, ctx, ctx.block.GetCondition());
        EmitAddCycles(code, ctx, ctx.block.ConditionFailedCycleCount());
        conf.emit_condition_failed_terminal(code, ctx);

        code.l(pass);
    }
    if (cs_on) CS().cond += code.xptr<CodePtr>() - ebi.entry_point;

    // Purplish: slow paths (deferred_emits) are reached by B.cond / CBZ / CBNZ, +-1 MB. A huge guest block (Minecraft PE
    // world generation: well over 1 MB of host code) put them out of range: OaknutException at the label, whole app
    // aborts. Every 128 KB of main code, branch over and emit the pending ones there. Smaller blocks are unchanged.
    CodePtr deferred_base = code.xptr<CodePtr>();
    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        IR::Inst* inst = &*iter;

        // With a short (TBZ/TBNZ, +-32 KB) branch pending: main code since the last flush plus a bound on the pending
        // deferred code (each is under 256 bytes) stays within 8 KB before the next IR inst. The farthest short branch
        // then reaches past at most 8 KB of main code, one IR inst, the terminal and 8 KB of deferred code.
        const size_t main_bytes = static_cast<size_t>(code.xptr<CodePtr>() - deferred_base);
        if (!ctx.deferred_emits.empty() && (main_bytes > 128 * 1024 || (ctx.short_deferred_pending && main_bytes + ctx.deferred_emits.size() * 256 > 8 * 1024))) {
            oaknut::Label skip;
            fpsr_manager.LeaveStandard();  // deferred code may change the manager's state; start the flush from guest FPCR
            code.B(skip);
            for (size_t di = 0; di < ctx.deferred_emits.size(); di++) {
                CodePtr d0 = code.xptr<CodePtr>();
                ctx.deferred_emits[di]();
                if (cs_on) CS().def[static_cast<size_t>(cs_def_ops[di])] += code.xptr<CodePtr>() - d0;
            }
            ctx.deferred_emits.clear();
            ctx.short_deferred_pending = false;
            cs_def_ops.clear();
            if (cs_on) CS().flush++;
            code.l(skip);
            deferred_base = code.xptr<CodePtr>();
        }

        if (fpsr_manager.StandardActive() && !KeepsStandardFpcr(inst->GetOpcode())) {
            fpsr_manager.LeaveStandard();
        }
        fpsr_manager.SetStayAllowed(IsStandardHelperOp(inst->GetOpcode()));
        CodePtr cs_i0 = code.xptr<CodePtr>();

        switch (inst->GetOpcode()) {
#define OPCODE(name, type, ...)                    \
    case IR::Opcode::name:                         \
        EmitIR<IR::Opcode::name>(code, ctx, inst); \
        break;
#define A32OPC(name, type, ...)                         \
    case IR::Opcode::A32##name:                         \
        EmitIR<IR::Opcode::A32##name>(code, ctx, inst); \
        break;
#define A64OPC(name, type, ...)                         \
    case IR::Opcode::A64##name:                         \
        EmitIR<IR::Opcode::A64##name>(code, ctx, inst); \
        break;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
        default:
            ASSERT_FALSE("Invalid opcode: {}", inst->GetOpcode());
            break;
        }

        reg_alloc.UpdateAllUses();
        if (VerifyChecks()) reg_alloc.AssertAllUnlocked();
        if (cs_on) {
            const size_t oi = static_cast<size_t>(inst->GetOpcode());
            CS().inl[oi] += code.xptr<CodePtr>() - cs_i0;
            CS().cnt[oi]++;
            cs_def_ops.resize(ctx.deferred_emits.size(), inst->GetOpcode());
        }

        if (conf.very_verbose_debugging_output) {
            EmitVerboseDebuggingOutput(code, ctx);
        }
    }

    CodePtr cs_t0 = code.xptr<CodePtr>();
    fpsr_manager.LeaveStandard();  // linked blocks and the dispatcher expect the guest FPCR
    fpsr_manager.Spill();

    if (VerifyChecks()) reg_alloc.AssertNoMoreUses();

    EmitAddCycles(code, ctx, block.CycleCount());
    conf.emit_terminal(code, ctx);
    CodePtr cs_t1 = code.xptr<CodePtr>();
    code.BRK(0);
    if (cs_on) cs_def_ops.resize(ctx.deferred_emits.size(), IR::Opcode::Void);  // terminal slow paths

    for (size_t di = 0; di < ctx.deferred_emits.size(); di++) {
        CodePtr d0 = code.xptr<CodePtr>();
        ctx.deferred_emits[di]();
        if (cs_on) CS().def[static_cast<size_t>(cs_def_ops[di])] += code.xptr<CodePtr>() - d0;
    }
    // Purplish: no BRK after the deferred code (each slow path ends in a branch back); the one after the terminal
    // stays, the stale-icache tripwire (native/cpu/dynarmic_a32.cpp sigill_handler).

    ebi.size = code.xptr<CodePtr>() - ebi.entry_point;
    if (cs_on) {
        auto& s = CS();
        s.term += cs_t1 - cs_t0;
        s.tail += 4;
        s.total += ebi.size;
        s.guest += block.CycleCount();
        if ((++s.blocks & 4095) == 0) CodeSizeDump();
    }
    return ebi;
}

void EmitRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, LinkTarget link_target) {
    ctx.ebi.relocations.emplace_back(Relocation{code.xptr<CodePtr>() - ctx.ebi.entry_point, link_target});
    code.NOP();
}

void EmitBlockLinkRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, const IR::LocationDescriptor& descriptor, BlockRelocationType type) {
    if (type == BlockRelocationType::MoveToScratch1) {
        // Purplish: LDR Xscratch1, [pc+8]; B over; .quad target, the literal 8-byte aligned. Relinking
        // stores the literal (one single-copy-atomic data write). The ADRP+ADD form was rewritten as two
        // instructions while other threads of a shared code space ran the block: a torn pair put a wild
        // host address in the RSB -> SIGILL / garbage execution.
        if (code.xptr<std::uintptr_t>() & 7) {
            code.NOP();
        }
        ctx.ebi.block_relocations.emplace_back(BlockRelocation{descriptor, static_cast<u32>(code.xptr<CodePtr>() - ctx.ebi.entry_point), type});
        oaknut::Label lit, over;
        code.LDR(Xscratch1, lit);
        code.B(over);
        code.l(lit);
        code.dw(0);
        code.dw(0);
        code.l(over);
        return;
    }
    ctx.ebi.block_relocations.emplace_back(BlockRelocation{descriptor, static_cast<u32>(code.xptr<CodePtr>() - ctx.ebi.entry_point), type});
    switch (type) {
    case BlockRelocationType::Branch:
        code.NOP();
        break;
    case BlockRelocationType::MoveToScratch1:
        code.BRK(0);
        code.NOP();
        break;
    default:
        UNREACHABLE();
    }
}

}  // namespace Dynarmic::Backend::Arm64
