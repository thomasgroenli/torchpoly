#pragma once

#include <cstdint>

#include "torchpoly.h"

namespace torchpoly {

template <typename T>
void cpu_forward(const Problem<T>& P);

template <typename T>
void cpu_adjoint(const Problem<T>& P, int64_t primal_numel);

}  // namespace torchpoly
