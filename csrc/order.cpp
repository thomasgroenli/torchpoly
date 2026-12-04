#include "order.h"

#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace torchpoly {
namespace {

// Sample tensors and addressing, as bytes: the cache key. The sample tensors
// are the caller's (P.interval and P.frac are views made per call).
std::string identity(const Prepared& P) {
  std::string k;
  auto put = [&](int64_t v) { k.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
  auto tensor = [&](const at::Tensor& t) {
    put(reinterpret_cast<intptr_t>(t.unsafeGetTensorImpl()));
    put(reinterpret_cast<intptr_t>(t.data_ptr()));
    put(t.is_inference() ? -1 : static_cast<int64_t>(t._version()));
    put(t.dim());
    for (int64_t s : t.sizes()) put(s);
    for (int64_t s : t.strides()) put(s);
  };
  tensor(P.interval_given);
  tensor(P.frac_given);
  put(P.ndim);
  for (int64_t d = 0; d < P.ndim; ++d) {
    put(P.extents[d]);
    put(P.strides[d]);
    put(P.coefs[d].size(1));
    if (P.tables[d].defined()) {
      tensor(P.tables[d]);
    } else {
      put(0);
    }
  }
  return k;
}

struct Entry {
  bool has_changes = false;
  ChangeCounts changes;
  std::vector<std::pair<std::vector<int64_t>, std::vector<double>>> sets;  // windows -> WS
};

class Cache {
 public:
  template <typename F>
  auto with(const std::string& key, F&& f) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = index_.find(key);
    if (it == index_.end()) {
      order_.emplace_front(key, Entry{});
      it = index_.emplace(key, order_.begin()).first;
      if (order_.size() > kMax) {
        index_.erase(order_.back().first);
        order_.pop_back();
      }
    } else {
      order_.splice(order_.begin(), order_, it->second);
    }
    return f(it->second->second);
  }

 private:
  static constexpr size_t kMax = 64;
  std::mutex mutex_;
  std::list<std::pair<std::string, Entry>> order_;
  std::unordered_map<std::string, std::list<std::pair<std::string, Entry>>::iterator> index_;
};

Cache& cache() {
  static Cache* c = new Cache();
  return *c;
}

ChangeCounts measure_changes(const Prepared& P) {
  const int64_t n = P.n;
  if (n < 2) return {};
  const at::Tensor valid = at::isnan(P.frac).any(1).logical_not();
  const at::Tensor diff = P.interval.slice(0, 1).ne(P.interval.slice(0, 0, n - 1)).any(1);
  const at::Tensor both = valid.slice(0, 1).logical_and(valid.slice(0, 0, n - 1));
  const at::Tensor counts = at::stack({both.sum(), both.logical_and(diff).sum()}).cpu();
  return {counts[0].item<int64_t>(), counts[1].item<int64_t>()};
}

// Row-major key per sample, -1 for masked samples.
at::Tensor sample_keys(const Prepared& P) {
  const at::Tensor ix = P.interval.to(at::kLong);
  at::Tensor key = at::zeros({P.n}, ix.options());
  for (int64_t d = 0; d < P.ndim; ++d) {
    const int64_t tper = P.tables[d].defined() ? P.tables[d].size(0) : 1;
    const int64_t pext = P.extents[d];
    const at::Tensor col = ix.select(1, d);
    const at::Tensor row = at::remainder(col, tper);
    const at::Tensor b = at::remainder(col * P.strides[d], pext);
    key = key * (tper * pext) + row * pext + b;
  }
  const at::Tensor valid = at::isnan(P.frac).any(1).logical_not();
  return at::where(valid, key, at::full({}, -1, key.options()));
}

std::vector<double> measure_working_set(const Prepared& P, const std::vector<int64_t>& windows,
                                        int starts) {
  const int64_t levels = static_cast<int64_t>(windows.size());
  std::vector<double> ws(levels, 0.0);
  if (P.n == 0 || levels == 0) return ws;
  const at::TensorOptions lopt = P.interval.options().dtype(at::kLong);
  const at::TensorOptions iopt = P.interval.options().dtype(at::kInt);
  const at::Tensor keys = sample_keys(P);
  const at::Tensor bounds = at::tensor(windows, at::TensorOptions().dtype(at::kLong)).to(P.interval.device());

  // Key shape: (table_period * extent) per dim; the tables' entries on the host.
  std::vector<int64_t> key_shape;
  std::vector<at::Tensor> host_tables;
  for (int64_t d = 0; d < P.ndim; ++d) {
    const int64_t tper = P.tables[d].defined() ? P.tables[d].size(0) : 1;
    key_shape.push_back(tper * P.extents[d]);
    host_tables.push_back(P.tables[d].defined() ? P.tables[d].cpu() : at::Tensor());
  }
  int64_t key_total = 1;
  for (int64_t s : key_shape) key_total *= s;

  const std::vector<int64_t> st = window_starts(P.n, windows.back(), starts);
  for (int64_t start : st) {
    const int64_t len = std::min(windows.back(), P.n - start);
    const at::Tensor k = keys.slice(0, start, start + len);
    const at::Tensor level = at::searchsorted(bounds, at::arange(len, lopt), false, true);
    const at::Tensor keep = k.ge(0);
    at::Tensor map = at::full({key_total}, levels, iopt);
    map.scatter_reduce_(0, k.masked_select(keep), level.masked_select(keep).to(at::kInt), "amin",
                        true);
    // Through each dimension's stencil relation, one axis at a time.
    std::vector<int64_t> shape = key_shape;
    at::Tensor cur = map.view(shape);
    for (int64_t d = 0; d < P.ndim; ++d) {
      const int64_t pext = P.extents[d];
      const int64_t tper = shape[d] / pext;
      // Axis d split into (table row, cell base).
      std::vector<int64_t> split;
      for (int64_t e = 0; e < P.ndim; ++e) {
        if (e == d) {
          split.push_back(tper);
          split.push_back(pext);
        } else {
          split.push_back(shape[e]);
        }
      }
      const at::Tensor parts = cur.reshape(split);
      std::vector<int64_t> out_shape = shape;
      out_shape[d] = pext;
      at::Tensor out = at::full(out_shape, levels, iopt);
      const int64_t order = P.coefs[d].size(1);
      for (int64_t row = 0; row < tper; ++row) {
        const at::Tensor src = parts.select(d, row);
        for (int64_t o = 0; o < order; ++o) {
          const int64_t entry =
              host_tables[d].defined() ? host_tables[d][row][o].item<int32_t>() : o;
          const int64_t shift = ((entry % pext) + pext) % pext;
          out = at::minimum(out, shift ? at::roll(src, {shift}, {d}) : src);
        }
      }
      cur = out;
      shape = out_shape;
    }
    const at::Tensor flat = cur.reshape({-1});
    const at::Tensor hist =
        at::bincount(flat.masked_select(flat.lt(levels)), {}, levels).cumsum(0).cpu();
    for (int64_t j = 0; j < levels; ++j) ws[j] += static_cast<double>(hist[j].item<int64_t>());
  }
  for (double& v : ws) v /= static_cast<double>(st.size());
  return ws;
}

}  // namespace

std::vector<int64_t> window_starts(int64_t n, int64_t longest, int starts) {
  if (n <= longest) return {0};
  if (starts <= 1) return {(n - longest) / 2};
  const int64_t span = n - longest;
  std::vector<int64_t> out;
  for (int k = 0; k < starts; ++k)
    out.push_back(static_cast<int64_t>((k + 0.5) * static_cast<double>(span) / starts));
  return out;
}

int64_t order_keys(const Prepared& P) {
  int64_t keys = 1;
  for (int64_t d = 0; d < P.ndim; ++d) {
    const int64_t tper = P.tables[d].defined() ? P.tables[d].size(0) : 1;
    const int64_t k = tper * P.extents[d];
    if (keys > kMaxOrderKeys / k) return kMaxOrderKeys + 1;
    keys *= k;
  }
  return keys;
}

ChangeCounts change_counts(const Prepared& P) {
  const std::string key = identity(P);
  ChangeCounts out;
  const bool hit = cache().with(key, [&](Entry& e) {
    if (e.has_changes) out = e.changes;
    return e.has_changes;
  });
  if (hit) return out;
  out = measure_changes(P);
  cache().with(key, [&](Entry& e) {
    e.changes = out;
    e.has_changes = true;
    return 0;
  });
  return out;
}

std::vector<double> working_set(const Prepared& P, const std::vector<int64_t>& windows,
                                int starts) {
  const std::string key = identity(P);
  std::vector<double> out;
  const bool hit = cache().with(key, [&](Entry& e) {
    for (const auto& s : e.sets)
      if (s.first == windows) {
        out = s.second;
        return true;
      }
    return false;
  });
  if (hit) return out;
  out = measure_working_set(P, windows, starts);
  cache().with(key, [&](Entry& e) {
    e.sets.emplace_back(windows, out);
    return 0;
  });
  return out;
}

}  // namespace torchpoly
