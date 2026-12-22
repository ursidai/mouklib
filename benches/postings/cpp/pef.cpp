// Partitioned Elias-Fano with optimal partitions (Ottaviano & Venturini), documents only.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "partitioned_sequence.hpp"

using namespace quasi_succinct;

namespace {
using sequence = partitioned_sequence<>;
struct store {
    global_parameters params;
    uint64_t universe;
    std::vector<std::unique_ptr<succinct::bit_vector>> bits;
    std::vector<uint64_t> lens;
};
}  // namespace

extern "C" {
void* pef_new(uint64_t universe) {
    auto p = new store;
    p->universe = universe;
    return p;
}

size_t pef_push(void* p, uint32_t const* v, size_t n) {
    auto& ix = *static_cast<store*>(p);
    succinct::bit_vector_builder b;
    sequence::write(b, v, ix.universe, n, ix.params);
    size_t size = b.size();
    ix.bits.emplace_back(new succinct::bit_vector(&b));
    ix.lens.push_back(n);
    return (size + 7) / 8;
}

// The authors' `and_query`, writing the matches instead of counting them.
size_t pef_and(void* p, uint32_t const* ids, size_t k, uint32_t* out) {
    auto& ix = *static_cast<store*>(p);
    std::vector<uint32_t> order(ids, ids + k);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return ix.lens[a] < ix.lens[b]; });
    std::vector<sequence::enumerator> e;
    e.reserve(k);
    for (auto i : order)
        e.emplace_back(*ix.bits[i], 0, ix.universe, ix.lens[i], ix.params);
    uint32_t* start = out;
    uint64_t candidate = e[0].move(0).second;
    size_t i = 1;
    while (candidate < ix.universe) {
        for (; i < k; ++i) {
            uint64_t at = e[i].next_geq(candidate).second;
            if (at != candidate) {
                candidate = at;
                i = 0;
                break;
            }
        }
        if (i == k) {
            *out++ = candidate;
            candidate = e[0].next().second;
            i = 1;
        }
    }
    return out - start;
}
}
