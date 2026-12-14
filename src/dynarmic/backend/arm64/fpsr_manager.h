/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <mcl/stdint.hpp>

namespace oaknut {
struct CodeGenerator;
struct WReg;
}  // namespace oaknut

namespace Dynarmic::Backend::Arm64 {

class FpsrManager {
public:
    explicit FpsrManager(oaknut::CodeGenerator& code, size_t state_fpsr_offset);

    void Spill();
    void Load();
    void Overwrite() { fpsr_loaded = false; }

    void GetFpsr(oaknut::WReg);
    bool IsLoaded() const { return fpsr_loaded; }

    // Purplish: lazy ASIMD "standard FPSCR" mode. A32 NEON float ops run with FZ+DN+RN instead of the guest's
    // FPSCR; upstream switches FPCR to that value and back around every op (two MSR FPCR each). Here the
    // block stays in standard mode across a run of such ops and only goes back to the guest FPCR before an op
    // that needs it, before any host call (RegAlloc::PrepareForCall) and before the terminal.
    // IOSUSER_JIT_FPLAZY=0: upstream behaviour (also keeps the FPSR spill before every memory access).
    static bool LazyOn();
    void SetFpcr(u32 guest, u32 standard) { guest_fpcr = guest; standard_fpcr = standard; }
    void EnterStandard();
    void LeaveStandard();
    bool StandardActive() const { return standard_active; }
    // Set by EmitArm64 per op: only the listed helper ops (KeepsStandardFpcr) may leave standard mode on.
    void SetStayAllowed(bool v) { stay_allowed = v; }
    bool StayAllowed() const { return stay_allowed; }

private:
    u32 guest_fpcr = 0, standard_fpcr = 0;
    bool standard_active = false;
    bool stay_allowed = false;
    oaknut::CodeGenerator& code;
    size_t state_fpsr_offset;
    bool fpsr_loaded = false;
};

}  // namespace Dynarmic::Backend::Arm64
