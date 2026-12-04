#pragma once

#include "core/expert_bank.h"
#include "core/memory.h"
#include "core/weight_view.h"

namespace ninfer {

struct ExpertBankId {
    std::uint32_t index = UINT32_MAX;

    friend bool operator==(ExpertBankId, ExpertBankId) = default;
};

struct ExpertKey {
    ExpertBankId bank;
    std::uint32_t expert = 0;

    friend bool operator==(ExpertKey, ExpertKey) = default;
};

// Rows are measured in the flattened parent, preserving its last (K) axis.
struct WeightBankRegion {
    std::uint64_t row_begin  = 0;
    std::uint32_t count      = 0;
    std::uint64_t rows       = 0;
    std::uint64_t row_stride = 0;

    friend bool operator==(const WeightBankRegion&, const WeightBankRegion&) = default;
};

struct WeightBankPlane {
    std::uint64_t offset        = 0;
    std::uint64_t expert_bytes  = 0;
    std::uint64_t expert_stride = 0;

    friend bool operator==(const WeightBankPlane&, const WeightBankPlane&) = default;
};

// Pointer-free description. Plane offsets refer to the original encoded parent.
struct WeightBankLayout {
    WeightBankRegion region;
    QType format          = QType::BF16;
    QuantLayout layout    = QuantLayout::Contiguous;
    std::uint64_t columns = 0;
    WeightBankPlane codes, high, scales;
    std::uint64_t divisor_begin  = 0;
    std::uint64_t divisor_stride = 0;
    bool has_divisors            = false;

    friend bool operator==(const WeightBankLayout&, const WeightBankLayout&) = default;
};

// port (sm_89): per-expert byte offsets added to each plane's own (already rebased) offset.
// Set when experts live in separately committed segments (host file tier); a plane keeps its
// stride when null. Borrows immutable backing and Host divisor metadata from the model.
struct WeightBankView {
    const WeightParent* parent = nullptr;
    WeightBankLayout layout;
    const std::uint64_t* expert_offsets = nullptr;
    // port (sm_89): a fused bank keeps its codes, high and scales runs far apart inside one object,
    // so a single per-expert offset cannot name all three. These carry one offset per plane when set;
    // the single table above keeps serving the per-expert layout, whose experts are one contiguous
    // image each.
    const std::uint64_t* codes_offsets  = nullptr;
    const std::uint64_t* high_offsets   = nullptr;
    const std::uint64_t* scales_offsets = nullptr;

    // port (sm_89): the plane is named by role, not by reference. Callers hand in copies of the
    // layout's planes (an initializer list is the natural way to walk all three), so comparing
    // addresses inside plane() silently fell through to the scales table.
    [[nodiscard]] ConstMemorySpan plane(ExpertPlaneKind role, std::uint32_t expert) const;
    // Returns the multiplicative identity when the representation has no matrix divisor.
    [[nodiscard]] float divisor(std::uint32_t expert) const;
};

struct ExpertBankSource {
    WeightBankView gate_up;
    WeightBankView down;
    // Optional for CPU-only math; GPU replicas require registered views of both parents.
    CudaHostView gate_up_upload;
    CudaHostView down_upload;
};

// port (sm_89): a CPU expert bank whose pages are committed on demand. Called with the routed
// ids of the next CPU layer; implementations are synchronous and host side.
class HostResidency {
public:
    virtual ~HostResidency() = default;
    virtual void ensure(ExpertBankId bank, std::span<const std::int32_t> experts,
                        const std::int32_t* resident_mask) = 0;
};

// port (sm_89), ledger 294: "this expert's bytes are in the ring, not in the pool".
//
// The pool is a flat slot space, so an expert is named `plane base + offsets[expert]`. The
// independent ring (NINFER_RING2) is a second space of the same shape: it holds one whole *pool
// image* per expert - the read_entry image, i.e. the chunk table already applied - so the same
// `plane base + ring_offsets[expert]` names it, with each plane base carrying that plane's offset
// inside the entry image exactly as the pool base does.
//
// What it is NOT is an affine stride. `pitch` is the artifact's own packed stride for a bank whose
// expert is one contiguous chunk, and the padded entry pitch otherwise; it differs per (layer,
// bank), so it must never be derived from the pool's 128 KiB-aligned slot pitch, and it is reported
// here rather than recomputed by a consumer.
//
// Empty by default (offsets == nullptr), and `offsets` alone is the switch: a null table means the
// ring is not in play and every existing path reads exactly the bytes it read before.
inline constexpr std::uint64_t kExpertRingAbsent = ~std::uint64_t{0};

struct ExpertRingSource {
    // Plane bases inside the ring: `ring + entry.<plane>.offset`, the same plane offsets the pool
    // base uses. `ring_offsets` then adds this (layer, bank, expert)'s position in the ring.
    const std::byte* codes  = nullptr;
    const std::byte* high   = nullptr;
    const std::byte* scales = nullptr;
    // One offset per logical expert, relative to the ring's base; kExpertRingAbsent when the ring
    // does not hold that expert. Never a slot index: it is a byte offset, like the pool's table.
    const std::uint64_t* offsets = nullptr;
    // The stride this table was built with (the artifact's packed stride). Documentation and
    // diagnostics only - a consumer must read the table, not multiply this by anything.
    std::uint64_t pitch = 0;
    // So a caller can be told that an offset does not land inside the ring it claims.
    ConstMemorySpan storage;

    [[nodiscard]] bool present() const noexcept { return offsets != nullptr; }
};

// Affine planes use base + expert * stride. Indexed planes use base + offsets[expert].
// Divisors are independently indexed by logical expert; a null plane is absent.
struct ExpertMatrixDeviceView {
    const std::byte* codes    = nullptr;
    const std::byte* high     = nullptr;
    const std::byte* scales   = nullptr;
    std::uint64_t code_stride = 0, high_stride = 0, scale_stride = 0;
    const std::uint64_t* offsets = nullptr;
    const float* divisors        = nullptr;
    std::uint64_t divisor_stride = 0;
    // Indexed addresses refer into this backing; the owner retains selected entries through
    // execution.
    ConstMemorySpan indexed_storage;

    // port (sm_89): Q20's second addressing leg, and the reason the host arena is mapped.
    //
    // When `host_flags[expert]` is non-zero the expert's planes are read from `host_*` at
    // `host_offsets[expert]` instead of from codes/high/scales at `offsets[expert]`. Both legs are
    // one table of the same shape, so a route the pool cannot hold is served by the same GEMM from
    // the pinned tier: no upload, no CPU half, and nothing in the layer the host has to wait on.
    //
    // All five are null on every existing path. The kernel tests `host_flags` alone, so the
    // publisher must set the other four whenever it sets that one.
    const std::byte* host_codes       = nullptr;
    const std::byte* host_high        = nullptr;
    const std::byte* host_scales      = nullptr;
    const std::uint64_t* host_offsets = nullptr;
    const std::int32_t* host_flags    = nullptr;

    // port (sm_89), ledger 294: the third leg - the VRAM ring (ExpertRingSource above). It is
    // carried per view because the ring is carved per (layer, bank) and the split form's three
    // runs have three different prefixes. Empty on every path that does not use the ring.
    ExpertRingSource ring;
};

struct ExpertBankDeviceView {
    ExpertMatrixDeviceView gate_up, down;
    std::uint32_t count = 0;
    Device device;
};

[[nodiscard]] WeightBankLayout describe_weight_bank(const WeightGeometry& geometry,
                                                    const WeightBankRegion& region);
[[nodiscard]] WeightBankView bind_weight_bank(const WeightParent& parent,
                                              const WeightBankLayout& layout);
[[nodiscard]] Weight matrix_weight(const WeightBankView& bank, std::uint32_t expert,
                                   float input_divisor = 0.0F);
// Borrows resident CUDA planes and their original divisor arrays; performs no allocation.
[[nodiscard]] ExpertMatrixDeviceView device_weight_bank(const WeightBankView& bank);
[[nodiscard]] ExpertBankDeviceView device_expert_bank(const WeightBankView& gate_up,
                                                      const WeightBankView& down);

} // namespace ninfer
