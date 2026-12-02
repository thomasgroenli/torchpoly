// Sample order statistics for the adjoint's launch: how much consecutive
// samples share cells, and which primal cells a window of them touches.
//
// Cells. A sample's key in dimension d is (row, b) with row = ix mod
// table_period and b = (ix * stride) mod extent: the cells it touches along
// d are (b + table[row][o]) mod extent, o < order, so its stencil depends on
// ix only through the key. Keys are row-major over the dimensions.
//
// - The change rate p: the share of consecutive valid samples (no NaN
//   fraction) whose interval tuples differ.
// - The working set WS(L): for a window of L consecutive samples, the
//   number of primal cells their stencils touch. Each key is marked with the
//   first window length (level) that reaches it; the map is then pushed
//   through each dimension's stencil relation, one axis at a time, each
//   primal cell keeping the lowest level among its preimages (the stencil is
//   a product over dimensions, so the union of stencils is the composition
//   of per-axis images). A histogram of levels gives WS(L) for every window
//   length at once. Measured at a few window starts and averaged.
//
// Both are measured on the samples' device with ATen operations and read
// back (a synchronization), then cached per sample tensors (identity, data
// pointer and version) and basis addressing. They only steer the launch, so
// a stale entry can cost speed but never correctness.

#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <vector>

#include "prep.h"

namespace torchpoly {

// Most keys (prod of table_period * extent) the working-set map takes.
constexpr int64_t kMaxOrderKeys = int64_t(1) << 26;

struct ChangeCounts {
  int64_t pairs = 0;    // consecutive pairs of valid samples
  int64_t changes = 0;  // ... with different interval tuples

  double rate() const { return pairs ? static_cast<double>(changes) / pairs : 1.0; }
};

ChangeCounts change_counts(const Prepared& P);

// WS(L) in primal cells for each window length in `windows` (increasing),
// averaged over `starts` window starts spread over the samples. Requires
// order_keys(P) <= kMaxOrderKeys.
std::vector<double> working_set(const Prepared& P, const std::vector<int64_t>& windows,
                                int starts = 4);

int64_t order_keys(const Prepared& P);

// First samples of the measured windows: `starts` evenly spaced over the
// samples, each with room for the longest window; one at 0 when the samples
// are no longer than it.
std::vector<int64_t> window_starts(int64_t n, int64_t longest, int starts);

}  // namespace torchpoly
