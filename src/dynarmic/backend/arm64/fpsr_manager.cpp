/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/fpsr_manager.h"

#include <cstdlib>

#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/abi.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

FpsrManager::FpsrManager(oaknut::CodeGenerator& code, size_t state_fpsr_offset)
        : code{code}, state_fpsr_offset{state_fpsr_offset} {}

void FpsrManager::Spill() {
    if (!fpsr_loaded)
        return;

    code.LDR(Wscratch0, Xstate, state_fpsr_offset);
    code.MRS(Xscratch1, oaknut::SystemReg::FPSR);
    code.ORR(Wscratch0, Wscratch0, Wscratch1);
    code.STR(Wscratch0, Xstate, state_fpsr_offset);

    fpsr_loaded = false;
}

void FpsrManager::Load() {
    if (fpsr_loaded)
        return;

    code.MSR(oaknut::SystemReg::FPSR, XZR);

    fpsr_loaded = true;
}

bool FpsrManager::LazyOn() {
    static const bool on = [] { const char* e = std::getenv("IOSUSER_JIT_FPLAZY"); return !(e && e[0] == '0'); }();
    return on;
}

void FpsrManager::EnterStandard() {
    if (standard_active)
        return;
    code.MOV(Wscratch0, standard_fpcr);
    code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
    standard_active = true;
}

void FpsrManager::LeaveStandard() {
    if (!standard_active)
        return;
    code.MOV(Wscratch0, guest_fpcr);
    code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
    standard_active = false;
}

void FpsrManager::GetFpsr(oaknut::WReg dest) {
    code.LDR(dest, Xstate, state_fpsr_offset);

    if (fpsr_loaded) {
        code.MRS(Xscratch1, oaknut::SystemReg::FPSR);
        code.ORR(dest, dest, Wscratch1);
    }
}

}  // namespace Dynarmic::Backend::Arm64
