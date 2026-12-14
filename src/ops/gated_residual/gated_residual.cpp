#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/launch.h"

#include <stdexcept>

namespace ninfer::ops {
namespace hc = detail::hc;

namespace detail::hc {
HcGeometry& hc_geometry() noexcept {
    static HcGeometry geometry;
    return geometry;
}

void set_hc_geometry(int width, int rank) {
    // The four streams are the layout every kernel indexes, so only the stream-wide width and the
    // low-rank inner extent move with the checkpoint. The multiples keep each kernel's tile
    // arithmetic exact: 512 columns cover the two-elements-per-BF16 pair block and the 16-byte
    // vector tile, 64 the MMA/quantized group tile the folded Up stage reads.
    if (width <= 0 || width > kMaxWidth) throw std::invalid_argument("hc: width is out of range");
    if (rank <= 0 || rank > kMaxRank) throw std::invalid_argument("hc: rank is out of range");
    if (width % 512 != 0) throw std::invalid_argument("hc: width is not a multiple of 512");
    if (rank % 64 != 0) throw std::invalid_argument("hc: rank is not a multiple of 64");
    static_assert(kStreams == 4, "the mixer's four-stream layout is a build-time constant");
    hc_geometry() = HcGeometry{width, kStreams, rank, width * kStreams};
}
} // namespace detail::hc

void set_hc_geometry(int width, int rank) { hc::set_hc_geometry(width, rank); }

namespace {
void execute(hc::Form form, const Tensor& input, const Tensor* block, const Tensor* injection,
             const Tensor* weight, float eps, Tensor* residual, Tensor* normalized,
             DeviceExecutionView execution, const char* name, bool unit_offset) {
    hc::launch(form,
               hc::validate(form, input, block, injection, weight, eps, residual, normalized,
                            execution, name, unit_offset ? 1.0F : 0.0F),
               execution);
}
} // namespace

void hc_expand_norm(const Tensor& embedding, const Tensor& weight, float eps, Tensor& residual,
                    Tensor& normalized, DeviceExecutionView execution) {
    execute(hc::Form::ExpandNorm, embedding, nullptr, nullptr, &weight, eps, &residual, &normalized,
            execution, "hc_expand_norm", true);
}

void hc_grouped_rmsnorm(const Tensor& residual, const Tensor& weight, float eps, Tensor& normalized,
                        DeviceExecutionView execution, bool unit_offset) {
    execute(hc::Form::GroupedNorm, residual, nullptr, nullptr, &weight, eps, nullptr, &normalized,
            execution, "hc_grouped_rmsnorm", unit_offset);
}

void hc_combine(const Tensor& residual, const Tensor& block, const Tensor& injection,
                Tensor& updated, DeviceExecutionView execution) {
    execute(hc::Form::Combine, residual, &block, &injection, nullptr, 0, &updated, nullptr,
            execution, "hc_combine", true);
}

void hc_combine_norm(const Tensor& residual, const Tensor& block, const Tensor& injection,
                     const Tensor& weight, float eps, Tensor& updated, Tensor& normalized,
                     DeviceExecutionView execution, bool unit_offset) {
    execute(hc::Form::CombineNorm, residual, &block, &injection, &weight, eps, &updated,
            &normalized, execution, "hc_combine_norm", unit_offset);
}

void hc_combine_norm(const Tensor& residual, const Tensor& block, const Tensor& weight, float eps,
                     Tensor& updated, Tensor& normalized, DeviceExecutionView execution,
                     bool unit_offset) {
    execute(hc::Form::AddNorm, residual, &block, nullptr, &weight, eps, &updated, &normalized,
            execution, "hc_combine_norm", unit_offset);
}
} // namespace ninfer::ops
