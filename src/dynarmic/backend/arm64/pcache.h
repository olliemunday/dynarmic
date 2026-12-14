/* Purplish: persistent JIT block cache hooks (host side: native/cpu/jit_pcache.cpp). */
#pragma once

#include <cstdint>

extern "C" {
struct DynarmicPcacheReloc {
    uint32_t offset;
    uint32_t target;  // LinkTarget
};
struct DynarmicPcacheLink {
    uint64_t target;  // IR::LocationDescriptor value
    uint32_t offset;
    uint32_t type;  // BlockRelocationType
};
// One emitted block, position-independent apart from its relocations and link sites (which Link() rewrites).
struct DynarmicPcacheBlock {
    uint64_t desc;        // IR::LocationDescriptor value
    uint64_t end_desc;    // block.EndLocation() value
    uint64_t guest_hash;  // hash of the guest code it was translated from (A64AddressSpace::GuestHash)
    const uint8_t* code;
    uint32_t code_size;
    uint32_t align;  // entry address mod 16 (emission is alignment-dependent, e.g. MoveToScratch1 literals)
    const DynarmicPcacheReloc* relocs;
    uint32_t n_relocs;
    const DynarmicPcacheLink* links;
    uint32_t n_links;
};
typedef uint64_t (*dynarmic_pcache_hash_fn)(void* ctx, uint64_t desc, uint64_t end_desc);
// Both null = off. record: a block of an A64 shared (role 1) or task (role 2) space, or of an A32 space (role 3), was just emitted and linked.
// find: a cached block for desc whose guest_hash equals hash(ctx, desc, its end_desc), or null; the result
// is only used until the hook is called again on this thread. Both are called under the space mutex.
extern void (*dynarmic_pcache_record)(int role, const DynarmicPcacheBlock* b);
extern const DynarmicPcacheBlock* (*dynarmic_pcache_find)(int role, uint64_t desc, dynarmic_pcache_hash_fn hash, void* ctx);
}
