/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/a32_address_space.h"

#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/devirtualize.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/frontend/A32/a32_ir_emitter.h"
#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/frontend/A32/translate/a32_translate.h"
#include "dynarmic/frontend/A32/translate/translate_callbacks.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::Backend::Arm64 {

template<auto mfp, typename T>
static void* EmitCallTrampoline(oaknut::CodeGenerator& code, T* this_) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    void* target = code.xptr<void*>();
    code.LDR(X0, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    code.l(l_this);
    code.dx(info.this_ptr);
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto mfp, typename T>
static void* EmitWrappedReadCallTrampoline(oaknut::CodeGenerator& code, T* this_) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    constexpr u64 save_regs = ABI_CALLER_SAVE & ~ToRegList(Xscratch0);

    void* target = code.xptr<void*>();
    ABI_PushRegisters(code, save_regs, 0);
    code.LDR(X0, l_this);
    code.MOV(X1, Xscratch0);
    code.LDR(Xscratch0, l_addr);
    code.BLR(Xscratch0);
    code.MOV(Xscratch0, X0);
    ABI_PopRegisters(code, save_regs, 0);
    code.RET();

    code.align(8);
    code.l(l_this);
    code.dx(info.this_ptr);
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto callback, typename T>
static void* EmitExclusiveReadCallTrampoline(oaknut::CodeGenerator& code, const A32::UserConfig& conf) {
    using namespace oaknut::util;

    oaknut::Label l_addr, l_this;

    auto fn = [](const A32::UserConfig& conf, A32::VAddr vaddr) -> T {
        return conf.global_monitor->ReadAndMark<T>(conf.processor_id_fn ? conf.processor_id_fn() : conf.processor_id, vaddr, [&]() -> T {
            return (conf.callbacks->*callback)(vaddr);
        });
    };

    void* target = code.xptr<void*>();
    code.LDR(X0, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    code.l(l_this);
    code.dx(mcl::bit_cast<u64>(&conf));
    code.l(l_addr);
    code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));

    return target;
}

template<auto mfp, typename T>
static void* EmitWrappedWriteCallTrampoline(oaknut::CodeGenerator& code, T* this_) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    constexpr u64 save_regs = ABI_CALLER_SAVE;

    void* target = code.xptr<void*>();
    ABI_PushRegisters(code, save_regs, 0);
    code.LDR(X0, l_this);
    code.MOV(X1, Xscratch0);
    code.MOV(X2, Xscratch1);
    code.LDR(Xscratch0, l_addr);
    code.BLR(Xscratch0);
    ABI_PopRegisters(code, save_regs, 0);
    code.RET();

    code.align(8);
    code.l(l_this);
    code.dx(info.this_ptr);
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto callback, typename T>
static void* EmitExclusiveWriteCallTrampoline(oaknut::CodeGenerator& code, const A32::UserConfig& conf) {
    using namespace oaknut::util;

    oaknut::Label l_addr, l_this;

    auto fn = [](const A32::UserConfig& conf, A32::VAddr vaddr, T value) -> u32 {
        return conf.global_monitor->DoExclusiveOperation<T>(conf.processor_id_fn ? conf.processor_id_fn() : conf.processor_id, vaddr,
                                                            [&](T expected) -> bool {
                                                                return (conf.callbacks->*callback)(vaddr, value, expected);
                                                            })
                 ? 0
                 : 1;
    };

    void* target = code.xptr<void*>();
    code.LDR(X0, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    code.l(l_this);
    code.dx(mcl::bit_cast<u64>(&conf));
    code.l(l_addr);
    code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));

    return target;
}

A32AddressSpace::A32AddressSpace(const A32::UserConfig& conf)
        : AddressSpace(conf.code_cache_size)
        , conf(conf) {
    role32 = 3;  // Purplish pcache (pcache.h): A32 spaces may record / install cached blocks
    EmitPrelude();
    RegisterSpace();
}

A32AddressSpace::~A32AddressSpace() {
    UnregisterSpace();
}

namespace {
// Purplish: translation for a space with hooked pages (cross-task shared-cache space): the block ends before an
// instruction whose bytes reach a hooked page other than the block's first page (a T32 instruction may straddle
// the page end), so a shared block entered in a clean page never runs a hooked page's unpatched code.
struct StopBeforeHookedPage final : A32::TranslateCallbacks {
    StopBeforeHookedPage(A32::TranslateCallbacks* in, const AddressSpace& space)
            : in(in), space(space) {}
    std::optional<std::uint32_t> MemoryReadCode(A32::VAddr vaddr) override { return in->MemoryReadCode(vaddr); }
    bool PreCodeReadHook(bool is_thumb, A32::VAddr pc, A32::IREmitter& ir) override {
        const u32 start = A32::LocationDescriptor{ir.block.Location()}.PC();
        if (pc != start && space.SpansIntoHooked(start, pc + 4)) {
            ir.SetTerm(IR::Term::LinkBlock{ir.current_location});
            return false;
        }
        return in->PreCodeReadHook(is_thumb, pc, ir);
    }
    void PreCodeTranslationHook(bool is_thumb, A32::VAddr pc, A32::IREmitter& ir) override { in->PreCodeTranslationHook(is_thumb, pc, ir); }
    std::uint64_t GetTicksForCode(bool is_thumb, A32::VAddr vaddr, std::uint32_t instruction) override { return in->GetTicksForCode(is_thumb, vaddr, instruction); }
    A32::TranslateCallbacks* in;
    const AddressSpace& space;
};
}  // namespace

void A32AddressSpace::MarkHookedPage(u32 addr) {
    const u32 page = addr >> 12;
    std::unique_lock<std::recursive_mutex> space_lock(space_mutex);
    BumpEmitEpoch();  // parallel translations in flight re-check the page under the lock (ParInstall)
    std::atomic<u64>* b = hooked_pages.load(std::memory_order_acquire);
    if (!b) {
        b = new std::atomic<u64>[kHookedWords];
        for (size_t i = 0; i < kHookedWords; ++i) {
            b[i].store(0, std::memory_order_relaxed);
        }
        hooked_pages.store(b, std::memory_order_seq_cst);
    }
    const u64 bit = u64(1) << (page & 63);
    if (b[page >> 6].fetch_or(bit, std::memory_order_seq_cst) & bit) {
        // Already hooked (by another task): nothing of this space reaches into it any more. Still make every
        // lookup cache entry into this space miss: the hooking task's other threads may hold entries for the page
        // (shared translations of it) that their inline dispatcher probe would hit until their next halt.
        BumpLookupGen();
        return;
    }
    // Blocks that start in the page or run on into it: out of the tables, incoming links unlinked. The bit is
    // set first, so no later link or relink goes back into the page. The code is never freed here.
    boost::icl::interval_set<u32> r;
    r.add(boost::icl::discrete_interval<u32>::closed(page << 12, (page << 12) | 0xfff));
    InvalidateBasicBlocks(block_ranges.InvalidateRanges(r));
}

IR::Block A32AddressSpace::GenerateIR(IR::LocationDescriptor descriptor) const {
    StopBeforeHookedPage stop{conf.callbacks, *this};
    A32::TranslateCallbacks* const tcb = AnyHookedPages() ? static_cast<A32::TranslateCallbacks*>(&stop) : conf.callbacks;
    IR::Block ir_block = A32::Translate(A32::LocationDescriptor{descriptor}, tcb, {conf.arch_version, conf.define_unpredictable_behaviour, conf.hook_hint_instructions});

    Optimization::PolyfillPass(ir_block, {});
    Optimization::NamingPass(ir_block);
    if (conf.HasOptimization(OptimizationFlag::GetSetElimination)) {
        Optimization::A32GetSetElimination(ir_block, {.convert_nzc_to_nz = true});
        Optimization::DeadCodeElimination(ir_block);
    }
    if (conf.HasOptimization(OptimizationFlag::ConstProp)) {
        Optimization::A32ConstantMemoryReads(ir_block, conf.callbacks);
        Optimization::ConstantPropagation(ir_block);
        Optimization::DeadCodeElimination(ir_block);
    }
    Optimization::IdentityRemovalPass(ir_block);
    if (VerifyChecks()) Optimization::VerificationPass(ir_block);

    return ir_block;
}

void A32AddressSpace::InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges) {
    auto* const hook = dynarmic_perf_hook;
    std::unique_lock<std::recursive_mutex> space_lock(space_mutex, std::defer_lock);
    if (hook) {
        unsigned long long wait_ns;
        const auto a = PerfLock(space_lock, wait_ns, 2);
        if (wait_ns) {
            hook(5, wait_ns, a, 0);
        }
    } else {
        space_lock.lock();
    }
    InvalidateBasicBlocks(block_ranges.InvalidateRanges(ranges));
}

void A32AddressSpace::EmitHelpers(PreludeInfo& pi, oaknut::Label& return_from_run_code) {
    using namespace oaknut::util;

    pi.read_memory_8 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead8>(code, conf.callbacks);
    pi.read_memory_16 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead16>(code, conf.callbacks);
    pi.read_memory_32 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead32>(code, conf.callbacks);
    pi.read_memory_64 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead64>(code, conf.callbacks);
    pi.wrapped_read_memory_8 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead8>(code, conf.callbacks);
    pi.wrapped_read_memory_16 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead16>(code, conf.callbacks);
    pi.wrapped_read_memory_32 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead32>(code, conf.callbacks);
    pi.wrapped_read_memory_64 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead64>(code, conf.callbacks);
    pi.exclusive_read_memory_8 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead8, u8>(code, conf);
    pi.exclusive_read_memory_16 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead16, u16>(code, conf);
    pi.exclusive_read_memory_32 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead32, u32>(code, conf);
    pi.exclusive_read_memory_64 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead64, u64>(code, conf);
    pi.write_memory_8 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite8>(code, conf.callbacks);
    pi.write_memory_16 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite16>(code, conf.callbacks);
    pi.write_memory_32 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite32>(code, conf.callbacks);
    pi.write_memory_64 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite64>(code, conf.callbacks);
    pi.wrapped_write_memory_8 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite8>(code, conf.callbacks);
    pi.wrapped_write_memory_16 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite16>(code, conf.callbacks);
    pi.wrapped_write_memory_32 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite32>(code, conf.callbacks);
    pi.wrapped_write_memory_64 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite64>(code, conf.callbacks);
    pi.exclusive_write_memory_8 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive8, u8>(code, conf);
    pi.exclusive_write_memory_16 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive16, u16>(code, conf);
    pi.exclusive_write_memory_32 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive32, u32>(code, conf);
    pi.exclusive_write_memory_64 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive64, u64>(code, conf);
    pi.call_svc = EmitCallTrampoline<&A32::UserCallbacks::CallSVC>(code, conf.callbacks);
    pi.exception_raised = EmitCallTrampoline<&A32::UserCallbacks::ExceptionRaised>(code, conf.callbacks);
    pi.isb_raised = EmitCallTrampoline<&A32::UserCallbacks::InstructionSynchronizationBarrierRaised>(code, conf.callbacks);
    pi.add_ticks = EmitCallTrampoline<&A32::UserCallbacks::AddTicks>(code, conf.callbacks);
    pi.get_ticks_remaining = EmitCallTrampoline<&A32::UserCallbacks::GetTicksRemaining>(code, conf.callbacks);

    pi.return_to_dispatcher = code.xptr<void*>();
    {
        oaknut::Label l_this, l_addr;

        code.LDAR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);

        if (conf.enable_cycle_counting) {
            code.CMP(Xticks, 0);
            code.B(LE, return_from_run_code);
        }

        // Inline lookup-cache probe; key = A32JitState::GetLocationDescriptor() (regs[15] | upper << 32).
        static_assert(offsetof(A32JitState, regs) + 16 * sizeof(u32) == offsetof(A32JitState, upper_location_descriptor));
        code.LDUR(X0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
        EmitLookupProbe(code, offsetof(A32JitState, lookup_cache));

        code.LDR(X0, l_this);
        code.MOV(X1, Xstate);
        code.LDR(Xscratch0, l_addr);
        code.BLR(Xscratch0);
        code.BR(X0);

        const auto fn = [](A32AddressSpace& self, A32JitState& context) -> CodePtr {
            return self.Resolve(context.GetLocationDescriptor(), &context.lookup_cache);
        };

        code.align(8);
        code.l(l_this);
        code.dx(mcl::bit_cast<u64>(this));
        code.l(l_addr);
        code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));
    }

    // Purplish: FastDispatchHint site cache, first miss (emit_arm64_a32.cpp). Entered from a site whose desc
    // literal is still empty, after its halt check; Xscratch1 = the site's literal pair. Resolves and fills
    // (FillDispatchSite, this space = the one holding the site), then runs the target.
    pi.fast_dispatch_fill = code.xptr<void*>();
    {
        oaknut::Label l_this, l_addr;

        code.MOV(X2, Xscratch1);
        code.LDR(X0, l_this);
        code.MOV(X1, Xstate);
        code.LDR(Xscratch0, l_addr);
        code.BLR(Xscratch0);
        code.BR(X0);

        const auto fn = [](A32AddressSpace& self, A32JitState& context, CodePtr lit) -> CodePtr {
            return self.FillDispatchSite(context.GetLocationDescriptor(), &context.lookup_cache, lit);
        };

        code.align(8);
        code.l(l_this);
        code.dx(mcl::bit_cast<u64>(this));
        code.l(l_addr);
        code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));
    }

    // Purplish inline exclusives' call-out (emit_arm64_memory.cpp): `BL exclusive_slow_path; .word sel` with
    // Xscratch0 = address, Xscratch1 = value to store; sel bit 0 = store, bits 1-2 = log2(bytes). Runs today's
    // monitor operation on this thread's reservation (A32JitState::excl_res) through the memory callbacks and
    // returns the value read / the STREX status in Xscratch0, past the sel word. Caller-saved registers are kept.
    if (InlineExclusives()) {
        pi.exclusive_slow_path = code.xptr<void*>();
        oaknut::Label l_conf, l_fn;

        ABI_PushRegisters(code, ABI_CALLER_SAVE, 0);
        code.LDR(W4, X30);
        code.LDR(X0, l_conf);
        code.MOV(X1, Xstate);
        code.MOV(X2, Xscratch0);
        code.MOV(X3, Xscratch1);
        code.LDR(Xscratch0, l_fn);
        code.BLR(Xscratch0);
        code.MOV(Xscratch0, X0);
        ABI_PopRegisters(code, ABI_CALLER_SAVE, 0);
        code.ADD(X30, X30, 4);
        code.RET();

        const auto fn = [](const A32::UserConfig& c, A32JitState& st, u64 vaddr64, u64 value, u32 sel) -> u64 {
            ExclusiveMonitor& mon = *c.global_monitor;
            auto& r = *static_cast<ExclusiveMonitor::Reservation*>(st.excl_res);
            A32::UserCallbacks* const cb = c.callbacks;
            const u32 vaddr = static_cast<u32>(vaddr64);
            switch (sel) {
            case 0:
                return mon.ReadAndMarkAt<u8>(r, vaddr, [&] { return cb->MemoryRead8(vaddr); });
            case 2:
                return mon.ReadAndMarkAt<u16>(r, vaddr, [&] { return cb->MemoryRead16(vaddr); });
            case 4:
                return mon.ReadAndMarkAt<u32>(r, vaddr, [&] { return cb->MemoryRead32(vaddr); });
            case 6:
                return mon.ReadAndMarkAt<u64>(r, vaddr, [&] { return cb->MemoryRead64(vaddr); });
            case 1:
                return mon.DoExclusiveOperationAt<u8>(r, vaddr, [&](u8 e) { return cb->MemoryWriteExclusive8(vaddr, static_cast<u8>(value), e); }) ? 0 : 1;
            case 3:
                return mon.DoExclusiveOperationAt<u16>(r, vaddr, [&](u16 e) { return cb->MemoryWriteExclusive16(vaddr, static_cast<u16>(value), e); }) ? 0 : 1;
            case 5:
                return mon.DoExclusiveOperationAt<u32>(r, vaddr, [&](u32 e) { return cb->MemoryWriteExclusive32(vaddr, static_cast<u32>(value), e); }) ? 0 : 1;
            case 7:
                return mon.DoExclusiveOperationAt<u64>(r, vaddr, [&](u64 e) { return cb->MemoryWriteExclusive64(vaddr, value, e); }) ? 0 : 1;
            }
            UNREACHABLE();
        };

        code.align(8);
        code.l(l_conf);
        code.dx(mcl::bit_cast<u64>(&conf));
        code.l(l_fn);
        code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));
    }

    pi.return_from_run_code = code.xptr<void*>();
    {
        code.l(return_from_run_code);

        if (conf.enable_cycle_counting) {
            code.LDR(X1, SP, offsetof(StackLayout, cycles_to_run));
            code.SUB(X1, X1, Xticks);
            code.BL(pi.add_ticks);
        }

        code.LDR(Wscratch0, SP, offsetof(StackLayout, save_host_fpcr));
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);

        oaknut::Label exit_hr_loop;
        code.l(exit_hr_loop);
        code.LDAXR(W0, Xhalt);
        code.STLXR(Wscratch0, WZR, Xhalt);
        code.CBNZ(Wscratch0, exit_hr_loop);

        ABI_PopRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));
        code.RET();
    }

    // Purplish compact stubs. Page-table slow path: `BL page_table_slow_path; .word desc` (emit_arm64_memory.cpp,
    // EmitCompactSlowPath): desc bits 0-4 address register, 5-9 value register, 10 store, 11-12 log2(bytes),
    // 13-24 + 29-30 signed word offset from the desc word to the resume point. The registers are only ever x0-x15 / x19-x23
    // (GPR_ORDER): they are spilled to a frame indexed by register number, the address (and the store value) is read
    // from it, the usual wrapped trampoline runs, a load's result (all of x16, as the inline stub's MOV) is written to
    // the value register's slot, everything is reloaded and the stub resumes. NZCV is dead here (SpillFlags), the
    // FPRs are saved by the wrapped trampoline; x16, x17 and x30 are scratch.
    pi.page_table_slow_path = code.xptr<void*>();
    {
        oaknut::Label table, done, no_result;
        code.SUB(SP, SP, 256);
        for (int i = 0; i < 16; i += 2) {
            code.STP(oaknut::XReg{i}, oaknut::XReg{i + 1}, SP, i * 8);
        }
        code.STP(X19, X20, SP, 19 * 8);
        code.STP(X21, X22, SP, 21 * 8);
        code.STP(X23, X30, SP, 23 * 8);  // x30 (the desc word's address) in slot 24
        code.LDR(W17, X30);
        code.UBFX(X16, X17, 0, 5);
        code.LDR(X16, SP, X16, LSL, 3);
        code.UBFX(X17, X17, 5, 5);
        code.LDR(X17, SP, X17, LSL, 3);
        code.LDR(W0, X30);
        code.UBFX(X0, X0, 10, 3);  // store + 2 * log2(bytes)
        code.ADR(X1, table);
        code.ADD(X1, X1, X0, LSL, 3);
        code.BR(X1);
        code.l(table);
        void* const fns[8] = {pi.wrapped_read_memory_8, pi.wrapped_write_memory_8, pi.wrapped_read_memory_16, pi.wrapped_write_memory_16,
                              pi.wrapped_read_memory_32, pi.wrapped_write_memory_32, pi.wrapped_read_memory_64, pi.wrapped_write_memory_64};
        for (void* fn : fns) {
            code.BL(fn);
            code.B(done);
        }
        code.l(done);
        code.LDR(X30, SP, 24 * 8);
        code.LDR(W0, X30);
        code.TBNZ(W0, 10, no_result);
        code.UBFX(X1, X0, 5, 5);
        code.STR(X16, SP, X1, LSL, 3);
        code.l(no_result);
        code.SBFX(X1, X0, 29, 2);   // offset bits 12-13 (signed)
        code.UBFX(X0, X0, 13, 12);  // offset bits 0-11
        code.ORR(X0, X0, X1, LSL, 12);
        code.ADD(X17, X30, X0, LSL, 2);
        for (int i = 0; i < 16; i += 2) {
            code.LDP(oaknut::XReg{i}, oaknut::XReg{i + 1}, SP, i * 8);
        }
        code.LDP(X19, X20, SP, 19 * 8);
        code.LDP(X21, X22, SP, 21 * 8);
        code.LDR(X23, SP, 23 * 8);
        code.ADD(SP, SP, 256);
        code.BR(X17);
    }

    // Unlinked block exit: `BL return_to_dispatcher_set_pc; .word pc` stores pc to R15 and returns to the dispatcher,
    // as the inline MOV/MOVK/STR + B.
    pi.return_to_dispatcher_set_pc = code.xptr<void*>();
    {
        code.LDR(Wscratch0, Xscratch2);
        code.STR(Wscratch0, Xstate, offsetof(A32JitState, regs) + sizeof(u32) * 15);
        code.B(pi.return_to_dispatcher);
    }
}

void A32AddressSpace::EmitChunkHelpers(PreludeInfo& pi) {
    // Copy of the helpers for a growth chunk (position-independent: each trampoline loads its own
    // literals; return_from_run_code only uses the StackLayout pushed by run_code). run_code and
    // step_code are entered from the host by absolute pointer, so chunk 0's are used.
    oaknut::Label return_from_run_code;
    EmitHelpers(pi, return_from_run_code);
    pi.run_code = prelude_info.run_code;
    pi.step_code = prelude_info.step_code;
}

void A32AddressSpace::EmitPrelude() {
    using namespace oaknut::util;

    UnprotectCodeMemory();

    oaknut::Label return_from_run_code, l_return_to_dispatcher;

    EmitHelpers(prelude_info, return_from_run_code);

    prelude_info.run_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        code.MOV(Xscratch0, SP);  // StackLayout of this run, for AddressSpace pool reclaim (RSB scrub)
        code.STR(Xscratch0, Xstate, offsetof(A32JitState, run_sp));
        if (conf.page_table) {
            code.LDR(Xpagetable, Xstate, static_cast<u32>(offsetof(A32JitState, page_table)));
        }
        if (conf.fastmem_pointer) {
            code.MOV(Xfastmem, *conf.fastmem_pointer);
        }

        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            code.LDR(Xscratch0, l_return_to_dispatcher);
            for (size_t i = 0; i < RSBCount; i++) {
                code.STR(Xscratch0, SP, offsetof(StackLayout, rsb) + offsetof(RSBEntry, code_ptr) + i * sizeof(RSBEntry));
            }
        }

        if (conf.enable_cycle_counting) {
            code.BL(prelude_info.get_ticks_remaining);
            code.MOV(Xticks, X0);
            code.STR(Xticks, SP, offsetof(StackLayout, cycles_to_run));
        }

        code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
        code.AND(Wscratch0, Wscratch0, 0xffff0000);
        code.MRS(Xscratch1, oaknut::SystemReg::FPCR);
        code.STR(Wscratch1, SP, offsetof(StackLayout, save_host_fpcr));
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);

        code.LDAR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);

        code.BR(X19);
    }

    prelude_info.step_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        code.MOV(Xscratch0, SP);  // StackLayout of this run, for AddressSpace pool reclaim (RSB scrub)
        code.STR(Xscratch0, Xstate, offsetof(A32JitState, run_sp));
        if (conf.page_table) {
            code.LDR(Xpagetable, Xstate, static_cast<u32>(offsetof(A32JitState, page_table)));
        }
        if (conf.fastmem_pointer) {
            code.MOV(Xfastmem, *conf.fastmem_pointer);
        }

        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            code.LDR(Xscratch0, l_return_to_dispatcher);
            for (size_t i = 0; i < RSBCount; i++) {
                code.STR(Xscratch0, SP, offsetof(StackLayout, rsb) + offsetof(RSBEntry, code_ptr) + i * sizeof(RSBEntry));
            }
        }

        if (conf.enable_cycle_counting) {
            code.MOV(Xticks, 1);
            code.STR(Xticks, SP, offsetof(StackLayout, cycles_to_run));
        }

        code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
        code.AND(Wscratch0, Wscratch0, 0xffff0000);
        code.MRS(Xscratch1, oaknut::SystemReg::FPCR);
        code.STR(Wscratch1, SP, offsetof(StackLayout, save_host_fpcr));
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);

        oaknut::Label step_hr_loop;
        code.l(step_hr_loop);
        code.LDAXR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);
        code.ORR(Wscratch0, Wscratch0, static_cast<u32>(HaltReason::Step));
        code.STLXR(Wscratch1, Wscratch0, Xhalt);
        code.CBNZ(Wscratch1, step_hr_loop);

        code.BR(X19);
    }

    code.align(8);
    code.l(l_return_to_dispatcher);
    code.dx(mcl::bit_cast<u64>(prelude_info.return_to_dispatcher));

    prelude_info.end_of_prelude = code.offset();

    // Only the prelude has been written; every block emitted later invalidates its own range.
    // (invalidate_all flushed the whole 128 MB cache on each new Jit: ~5 ms per guest thread.)
    mem.invalidate(mem.ptr(), static_cast<size_t>(prelude_info.end_of_prelude));
    ProtectCodeMemory();
}

EmitConfig A32AddressSpace::GetEmitConfig() {
    return EmitConfig{
        .optimizations = conf.unsafe_optimizations ? conf.optimizations : conf.optimizations & all_safe_optimizations,

        .hook_isb = conf.hook_isb,

        .cntfreq_el0{},
        .ctr_el0{},
        .dczid_el0{},
        .tpidrro_el0{},
        .tpidr_el0{},

        .check_halt_on_memory_access = conf.check_halt_on_memory_access,

        .page_table_pointer = mcl::bit_cast<u64>(conf.page_table),
        .page_table_address_space_bits = 32,
        .page_table_pointer_mask_bits = conf.page_table_pointer_mask_bits,
        .silently_mirror_page_table = true,
        .absolute_offset_page_table = conf.absolute_offset_page_table,
        .detect_misaligned_access_via_page_table = conf.detect_misaligned_access_via_page_table,
        .only_detect_misalignment_via_page_table_on_page_boundary = conf.only_detect_misalignment_via_page_table_on_page_boundary,
        .tagged_offset_page_table = conf.page_table != nullptr && conf.tagged_offset_page_table,
        .mem_group_reuse = conf.page_table != nullptr && conf.tagged_offset_page_table && conf.mem_group_reuse,

        .fastmem_pointer = conf.fastmem_pointer,
        .recompile_on_fastmem_failure = conf.recompile_on_fastmem_failure,
        .fastmem_address_space_bits = 32,
        .silently_mirror_fastmem = true,

        .wall_clock_cntpct = conf.wall_clock_cntpct,
        .enable_cycle_counting = conf.enable_cycle_counting,

        .always_little_endian = conf.always_little_endian,

        .descriptor_to_fpcr = [](const IR::LocationDescriptor& location) { return FP::FPCR{A32::LocationDescriptor{location}.FPSCR().Value()}; },
        .emit_cond = EmitA32Cond,
        .emit_condition_failed_terminal = EmitA32ConditionFailedTerminal,
        .emit_terminal = EmitA32Terminal,
        .emit_check_memory_abort = EmitA32CheckMemoryAbort,

        .state_nzcv_offset = offsetof(A32JitState, cpsr_nzcv),
        .state_fpsr_offset = offsetof(A32JitState, fpsr),
        .state_exclusive_state_offset = offsetof(A32JitState, exclusive_state),

        .coprocessors = conf.coprocessors,

        .very_verbose_debugging_output = conf.very_verbose_debugging_output,

        .compact_stubs = true,

        .state_excl_offset = InlineExclusives() ? offsetof(A32JitState, excl_res) : 0,
        .excl_lse = conf.inline_exclusive_lse,
    };
}

// Purplish pcache: FNV-1a over the aligned guest words covering [pc, end] (Thumb: halfword PCs), the descriptor and
// the parts of this space's config that change emitted code. The cache file is tied to the host build only, so a
// file recorded under another config (IOSUSER_PT, IOSUSER_STATS, ...) misses instead of installing foreign code.
// Seeded apart from A64AddressSpace::GuestHash, so A32 and A64 records never match each other. Only the code words
// are hashed: valid while IsReadOnlyMemory stays false (A32ConstantMemoryReads would fold data from outside them).
u64 A32AddressSpace::GuestHash(u64 desc, u64 end_desc) {
    const u32 pc = A32::LocationDescriptor{IR::LocationDescriptor{desc}}.PC();
    const u32 end = A32::LocationDescriptor{IR::LocationDescriptor{end_desc}}.PC();
    if (end < pc || end - pc > (1u << 16)) {
        return 0;
    }
    u64 h = 0xcbf29ce484222325ull ^ 0xa32a32a32a32a32aull;
    const auto mix = [&h](u64 v) { h = (h ^ v) * 0x100000001b3ull; };
    mix(desc);
    mix(static_cast<u64>(conf.arch_version));
    mix(static_cast<u64>(GetEmitConfig().optimizations));
    mix((conf.page_table ? 1u : 0u) | (conf.absolute_offset_page_table ? 2u : 0u) | (conf.fastmem_pointer ? 4u : 0u) |
        (conf.recompile_on_fastmem_failure ? 8u : 0u) | (conf.only_detect_misalignment_via_page_table_on_page_boundary ? 16u : 0u) |
        (conf.enable_cycle_counting ? 32u : 0u) | (conf.check_halt_on_memory_access ? 64u : 0u) |
        (conf.define_unpredictable_behaviour ? 128u : 0u) | (conf.hook_hint_instructions ? 256u : 0u) |
        (conf.hook_isb ? 512u : 0u) | (conf.wall_clock_cntpct ? 1024u : 0u) | (conf.always_little_endian ? 2048u : 0u) |
        (conf.fastmem_exclusive_access ? 4096u : 0u) | (conf.very_verbose_debugging_output ? 8192u : 0u));
    mix(InlineExclusives() ? (conf.inline_exclusive_lse ? 0x45584c53ull : 0x45584c30ull) : 0);  // Purplish: inline LDREX/STREX
    mix(FpsrManager::LazyOn() ? 0x46504c415a59ull : 0);  // Purplish: lazy standard FPCR / FPSR changes emitted code
    mix(static_cast<u64>(conf.page_table_pointer_mask_bits) | (static_cast<u64>(conf.detect_misaligned_access_via_page_table) << 32));
    mix(conf.page_table && conf.tagged_offset_page_table ? 0x5441474f46465054ull : 0);  // Purplish: tagged offset page table
    mix(conf.page_table && conf.tagged_offset_page_table && conf.mem_group_reuse ? 0x4d454d47525031ull : 0);  // Purplish: memory groups
    {
        // Purplish: FastDispatchHint terminal variant (PURPLISH_JIT_FASTDISP, PURPLISH_JIT_LOOKUP_CACHE)
        const int fd = A32FastDispatchVariant(conf.HasOptimization(OptimizationFlag::BlockLinking));
        mix(fd ? (0x46444953ull << 8) | static_cast<u64>(fd) : 0);
    }
    for (u32 a = pc & ~3u; a <= (end & ~3u); a += 4) {
        const auto w = conf.callbacks->MemoryReadCode(a);
        if (!w) {
            if (a + 4 <= end) {
                return 0;
            }
            mix(0x1'0000'0000ull);
        } else {
            mix(*w);
        }
    }
    return h | 1;  // never 0
}

void A32AddressSpace::RegisterCachedBlock(u64 desc, u64 end_desc) {
    const A32::LocationDescriptor descriptor{IR::LocationDescriptor{desc}};
    const A32::LocationDescriptor end_location{IR::LocationDescriptor{end_desc}};
    const auto range = boost::icl::discrete_interval<u32>::closed(descriptor.PC(), end_location.PC() - 1);
    block_ranges.AddRange(range, descriptor);
}

void A32AddressSpace::RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo&) {
    const A32::LocationDescriptor descriptor{block.Location()};
    const A32::LocationDescriptor end_location{block.EndLocation()};
    const auto range = boost::icl::discrete_interval<u32>::closed(descriptor.PC(), end_location.PC() - 1);
    block_ranges.AddRange(range, descriptor);
}

}  // namespace Dynarmic::Backend::Arm64
