#pragma once

#include "artifact/schema.h"
#include "core/arena.h"
#include "core/cuda_host.h"
#include "core/device.h"
#include "core/weight_view.h"
#include "ninfer/types.h"

#include <memory>
#include <span>
#include <vector>

namespace ninfer::artifact {

class Reader;

struct DevicePlacement {
    ObjectHandle object;
    std::uint64_t offset    = 0;
    std::uint64_t bytes     = 0;
    std::uint64_t alignment = 256;
};

struct HostPlacement {
    ObjectHandle object;
    // Already-read resources move into final storage without invalidating their byte views.
    std::vector<std::byte> data;
};

// port (sm_89): an object the load plan deliberately does not read. The tier that owns it reads
// the bytes later, so only its description survives materialization.
struct StreamedPlacement {
    ObjectHandle object;
    WeightGeometry geometry;
};

struct MaterializationPlan {
    const Reader* source                = nullptr;
    std::size_t object_count            = 0;
    std::uint64_t device_capacity_bytes = 0;
    std::uint64_t prior_read_bytes      = 0;
    std::uint64_t owned_value_bytes     = 0;
    std::vector<DevicePlacement> device_objects;
    std::vector<HostPlacement> host_objects;
    // port (sm_89): described but not read. Only the geometry survives.
    std::vector<StreamedPlacement> streamed_objects;
};

struct MaterializationStats {
    std::uint64_t file_bytes = 0; // Declared container file set, including framing.
    std::uint64_t read_bytes = 0; // Actual payload reads, including direct-I/O alignment.
    std::uint64_t h2d_bytes  = 0;
    std::uint64_t device_capacity_bytes = 0;
    std::uint64_t retained_host_bytes   = 0;
    std::uint64_t owned_value_bytes     = 0;
    std::uint64_t peak_staging_bytes    = 0;
    std::size_t device_object_count     = 0;
    std::size_t host_object_count       = 0;
    double upload_seconds               = 0;
};

class MaterializedArtifact {
public:
    MaterializedArtifact()                                           = default;
    ~MaterializedArtifact()                                          = default;
    MaterializedArtifact(MaterializedArtifact&&) noexcept            = default;
    MaterializedArtifact& operator=(MaterializedArtifact&&) noexcept = default;
    MaterializedArtifact(const MaterializedArtifact&)                = delete;
    MaterializedArtifact& operator=(const MaterializedArtifact&)     = delete;

    [[nodiscard]] const WeightParent& device_parent(ObjectHandle handle) const;
    [[nodiscard]] const WeightParent& host_parent(ObjectHandle handle) const;
    // port (sm_89): description of an object the plan left in the artifact.
    [[nodiscard]] const WeightParent& streamed_parent(ObjectHandle handle) const;
    [[nodiscard]] std::span<const std::byte> host_bytes(ObjectHandle handle) const;
    [[nodiscard]] bool has_device(ObjectHandle handle) const noexcept;

    // port (sm_89): pinned Host view of a Host-resident object, for expert uploads. The
    // registration is created on first use and kept for the artifact's lifetime.
    [[nodiscard]] CudaHostView host_transfer_view(ObjectHandle handle) const;

    // Task-58: allocate a fresh device arena for objects that were intentionally materialized
    // Host-resident (currently the vision tower), copy their retained Host bytes, and publish
    // device parents. The Host bytes stay owned, so an already-promoted object is left untouched.
    void promote_host_objects_to_device(DeviceContext& device,
                                       std::span<const ObjectHandle> handles);
    // Task-72, experimental: transcode retained Host GGML Q8_0 expert banks to native
    // Q8_G32_FP16 row-split in the existing device arena. The caller must have reserved their
    // promoted payload in MaterializationPlan::device_capacity_bytes before materialize().
    void promote_q8_0_host_objects_to_device(DeviceContext& device,
                                            std::span<const ObjectHandle> handles);

    [[nodiscard]] const MaterializationStats& stats() const noexcept { return stats_; }

private:
    friend MaterializedArtifact materialize(const Reader&, MaterializationPlan&&, DeviceContext&,
                                            const StartupObserver*);

    struct ObjectStorage {
        std::optional<WeightParent> device;
        std::optional<WeightParent> host;
        std::vector<std::byte> host_data;
        // port (sm_89) V10-13: the divisors a block-scaled parent stores, one per declared domain.
        // Owned here so the Host and the device parent borrow the same span.
        std::vector<float> weight_divisors;
    };

    std::unique_ptr<DeviceArena> arena_;
    // Task-58: device allocations made after startup for Host-resident lazy components.
    std::vector<std::unique_ptr<DeviceArena>> promoted_arenas_;
    std::vector<ObjectStorage> objects_;
    std::vector<std::optional<WeightParent>> streamed_;
    MaterializationStats stats_;
    // port (sm_89): CUDA ordinal of the backing, and one lazy pin per Host object.
    int cuda_ordinal_ = -1;
    mutable std::vector<std::unique_ptr<CudaHostRegistration>> host_registrations_;
};

[[nodiscard]] MaterializedArtifact materialize(const Reader& reader, MaterializationPlan&& plan,
                                               DeviceContext& device,
                                               const StartupObserver* startup_observer = nullptr);

} // namespace ninfer::artifact
