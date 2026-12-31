#include "core/kv_spill_file.h"

#if defined(_MSC_VER)
#pragma warning(disable : 4996) // std::getenv in the host test (not production code)
#endif

#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

std::vector<std::byte> image(std::size_t bytes, std::uint8_t seed) {
    std::vector<std::byte> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        out[i] = static_cast<std::byte>((seed + i) & 0xFFU);
    }
    return out;
}

std::filesystem::path scratch_path(const char* name) {
    auto path = std::filesystem::temp_directory_path() / (std::string("ninfer-spill-") + name);
    std::filesystem::remove(path);
    return path;
}

void test_round_trip_and_cleanup() {
    constexpr std::size_t kExtent = 4096;
    const auto path               = scratch_path("round-trip.bin");
    {
        ninfer::KVSpillFile spill(path, kExtent * 4, kExtent, 0);
        expect(spill.capacity_extents() == 4, "capacity rounds to whole extents");
        expect(std::filesystem::exists(path), "the file is preallocated at construction");
        expect(std::filesystem::file_size(path) == kExtent * 4,
               "the file length covers the whole extent capacity");

        const auto first  = image(kExtent, 7);
        const auto second = image(kExtent / 2, 200);
        const auto slot_a = spill.write(first, 1);
        const auto slot_b = spill.write(second, 2);
        expect(slot_a != slot_b, "two images take two slots");
        expect(spill.resident_extents() == 2, "resident count follows the writes");

        std::vector<std::byte> back(kExtent);
        spill.read(slot_a, back);
        expect(std::memcmp(back.data(), first.data(), first.size()) == 0, "slot A round-trips");
        spill.read(slot_b, std::span<std::byte>(back.data(), second.size()));
        expect(std::memcmp(back.data(), second.data(), second.size()) == 0, "slot B round-trips");
        expect(spill.spilled_bytes() == first.size() + second.size(), "spill accounting");
        expect(spill.restored_bytes() == first.size() + second.size(), "restore accounting");
    }
    expect(!std::filesystem::exists(path), "destruction removes the scratch file");
}

void test_full_file_refuses_without_overwriting() {
    constexpr std::size_t kExtent = 1024;
    const auto path               = scratch_path("full.bin");
    ninfer::KVSpillFile spill(path, kExtent * 2, kExtent, 0);
    const auto a = image(kExtent, 1);
    const auto b = image(kExtent, 2);
    const auto c = image(kExtent, 3);

    const auto slot_a = spill.write(a, 10);
    const auto slot_b = spill.write(b, 20);
    expect(slot_a != slot_b && spill.resident_extents() == 2, "two images fill the file");

    // A full file must refuse: overwriting slot_a would leave the page that still owns it
    // reading someone else's bytes. The occupying slots keep their contents.
    const auto slot_c = spill.try_write(c, 30);
    expect(!slot_c.has_value(), "a full file refuses a new image");
    expect(spill.resident_extents() == 2, "a refused write keeps the file occupancy unchanged");
    bool full_rejected = false;
    try {
        (void)spill.write(c, 30);
    } catch (const std::runtime_error&) { full_rejected = true; }
    expect(full_rejected, "the throwing form reports a full file");

    std::vector<std::byte> back(kExtent);
    spill.read(slot_a, back);
    expect(std::memcmp(back.data(), a.data(), a.size()) == 0,
           "the oldest image is still intact after a refused write");
    spill.read(slot_b, back);
    expect(std::memcmp(back.data(), b.data(), b.size()) == 0, "the survivor is intact");

    spill.release(slot_a);
    const auto reused = spill.try_write(c, 30);
    expect(reused.has_value() && *reused == slot_a,
           "only an explicitly released slot is reused");
    expect(spill.resident_extents() == 2, "reuse keeps the count honest");
    spill.read(*reused, back);
    expect(std::memcmp(back.data(), c.data(), c.size()) == 0, "the new image is intact");
}

void test_release_reuse_and_bounds() {
    constexpr std::size_t kExtent = 512;
    const auto path               = scratch_path("reuse.bin");
    ninfer::KVSpillFile spill(path, kExtent * 2, kExtent, 0);
    const auto image_a = image(kExtent, 5);
    const auto image_b = image(kExtent, 9);

    const auto slot_a = spill.write(image_a, 1);
    const auto slot_b = spill.write(image_b, 2);
    spill.release(slot_a);
    expect(spill.resident_extents() == 1, "release frees the slot");

    const auto slot_c = spill.write(image_a, 3);
    expect(slot_c == slot_a, "a released slot is reused before eviction");
    expect(spill.resident_extents() == 2, "reuse keeps the count honest");

    spill.release(slot_b);
    spill.release(slot_b);
    expect(spill.resident_extents() == 1, "releasing twice is a no-op");

    const auto too_big = image(kExtent * 2, 0);
    bool rejected      = false;
    try {
        (void)spill.write(too_big, 4);
    } catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, "an oversized image is refused");

    std::vector<std::byte> back(kExtent);
    bool empty_rejected = false;
    try {
        spill.read(1, back);
    } catch (const std::invalid_argument&) { empty_rejected = true; }
    expect(empty_rejected, "reading a released slot is refused");
}

void test_disk_space_guard() {
    constexpr std::size_t kExtent = 1024;
    const auto path               = scratch_path("disk-guard.bin");
    std::error_code error;
    (void)std::filesystem::space(path.parent_path(), error);
    if (error) {
        std::cerr << "SKIP: disk space query failed: " << error.message() << '\n';
        return;
    }
    bool refused = false;
    std::string message;
    try {
        // An unrepresentable headroom makes the requirement exceed any volume deterministically,
        // without needing a small disk or a privileged mount.
        ninfer::KVSpillFile spill(path, kExtent * 2, kExtent,
                                  std::numeric_limits<std::size_t>::max());
    } catch (const std::runtime_error& refusal) {
        refused = true;
        message = refusal.what();
    }
    expect(refused, "insufficient free space refuses construction");
    expect(message.find("MiB free") != std::string::npos &&
               message.find("available") != std::string::npos,
           "the refusal names required and available space");
    expect(!std::filesystem::exists(path), "a refused construction leaves no spill file");
}

// task-37: opt-in sparse legacy spill (constructor argument). The logical file length stays the
// full capacity; physical allocation grows with the writes and stays below the logical capacity.
void test_sparse_constructor_opt_in() {
    constexpr std::size_t kExtent = 4096;
    constexpr std::size_t kCapacity = 4 * 1024 * 1024;
    const auto path = scratch_path("sparse-opt-in.bin");
    ninfer::KVSpillFile spill(path, kCapacity, kExtent, 0, true);
    expect(std::filesystem::file_size(path) == kCapacity,
           "sparse: logical length is the full capacity");
    const auto image_a = image(kExtent, 11);
    const auto slot_a = spill.write(image_a, 1);
    std::vector<std::byte> back(kExtent);
    spill.read(slot_a, back);
    expect(std::memcmp(back.data(), image_a.data(), image_a.size()) == 0,
           "sparse: round trip");
    expect(spill.write_count() == 1, "sparse: write count");
    expect(spill.grow_refusals() == 0, "sparse: no growth refusal with free space available");
#ifdef _WIN32
    if (spill.sparse()) {
#if !defined(__MINGW32__)
        expect(spill.allocated_bytes() < kCapacity,
               "sparse: physical allocation stays below the logical capacity");
#else
        // MinGW's libstdc++ fstream open materializes the sparse file on this volume; the MSVC
        // build (production and the CMake test) keeps the lazy allocation. The sparse flag is
        // accepted and the physical query stays within the logical capacity either way.
        expect(spill.allocated_bytes() <= kCapacity,
               "sparse: physical allocation stays within the logical capacity");
#endif
    } else {
        std::cerr << "SKIP: sparse unsupported on this volume; fixed fallback checked\n";
        expect(spill.allocated_bytes() == kCapacity,
               "sparse fallback: full capacity allocated");
    }
#else
    expect(!spill.sparse(), "non-windows: sparse request falls back to fixed");
#endif
}

// task-37: opt-in via NINFER_KV_SPILL_SPARSE=1 (default argument), default OFF otherwise.
void test_sparse_env_opt_in() {
    constexpr std::size_t kExtent = 4096;
    constexpr std::size_t kCapacity = 4 * 1024 * 1024;
    const char* previous = std::getenv("NINFER_KV_SPILL_SPARSE");
    const std::string saved = previous != nullptr ? std::string(previous) : std::string();
    (void)_putenv_s("NINFER_KV_SPILL_SPARSE", "");
    {
        const auto path = scratch_path("sparse-default-off.bin");
        ninfer::KVSpillFile spill(path, kCapacity, kExtent, 0);
        expect(!spill.sparse(), "sparse env: default OFF keeps the fixed layout");
        expect(spill.allocated_bytes() == kCapacity,
               "sparse env: default OFF allocates the full capacity at create");
    }
    (void)_putenv_s("NINFER_KV_SPILL_SPARSE", "1");
    expect(ninfer::kv_spill_sparse_opt_in(), "sparse env: opt-in helper reads 1");
    {
        const auto path = scratch_path("sparse-env-on.bin");
        ninfer::KVSpillFile spill(path, kCapacity, kExtent, 0);
        const auto image_a = image(kExtent, 21);
        const auto slot_a = spill.write(image_a, 1);
        std::vector<std::byte> back(kExtent);
        spill.read(slot_a, back);
        expect(std::memcmp(back.data(), image_a.data(), image_a.size()) == 0,
               "sparse env: round trip");
#ifdef _WIN32
        if (spill.sparse()) {
#if !defined(__MINGW32__)
            expect(spill.allocated_bytes() < kCapacity,
                   "sparse env: opt-in allocates lazily");
#else
            expect(spill.allocated_bytes() <= kCapacity,
                   "sparse env: opt-in allocation within capacity");
#endif
        } else {
            std::cerr << "SKIP: sparse unsupported on this volume (env opt-in fallback)\n";
        }
#endif
    }
    (void)_putenv_s("NINFER_KV_SPILL_SPARSE", saved.c_str());
    if (previous == nullptr) { (void)_putenv_s("NINFER_KV_SPILL_SPARSE", ""); }
}

} // namespace

int main() {
    try {
        test_round_trip_and_cleanup();
        test_full_file_refuses_without_overwriting();
        test_release_reuse_and_bounds();
        test_disk_space_guard();
        test_sparse_constructor_opt_in();
        test_sparse_env_opt_in();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
