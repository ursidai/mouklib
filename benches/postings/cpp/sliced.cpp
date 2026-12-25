// Sliced indexes (Pibiri, "On Slicing Sorted Integer Sequences").
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "builder.hpp"
#include "contains.hpp"
#include "intersection.hpp"
#include "intersection_many.hpp"

using namespace sliced;

namespace {
struct store {
    std::vector<std::vector<uint8_t>> lists;
    std::vector<s_sequence> query;
    std::vector<std::pair<uint32_t, s_sequence>> order;
};

// Tests ascending values against one list, never walking backwards.
struct probe {
    s_sequence::iterator it;
    uint32_t chunk = UINT32_MAX;
    uint8_t const *head = nullptr, *head_end = nullptr, *data = nullptr;

    explicit probe(s_sequence const& s) : it(s.begin()) {}

    bool test(uint32_t x) {
        if (x >> 16 != chunk) {
            chunk = x >> 16;
            // Not `skip_to_value`: it adds up wrong offsets unless it starts at every 32nd chunk.
            it.advance(chunk);
            if (it.id() == chunk && it.type() == type::sparse) {
                head = it.data;
                head_end = data = head + it.blocks() * 2;
            }
        }
        if (it.id() != chunk) return false;
        x &= 0xFFFF;
        if (it.type() == type::full) return true;
        if (it.type() == type::dense)
            return bitmap_contains(reinterpret_cast<uint64_t const*>(it.data), x);
        while (head != head_end && *head < x >> 8) {
            int c = head[1] + 1;
            data += c < 31 ? c : 32;
            head += 2;
        }
        if (head == head_end || *head != x >> 8) return false;
        int c = head[1] + 1;
        x &= 0xFF;
        return c < 31 ? sparse_block_contains(data, c, x)
                      : bitmap_contains(reinterpret_cast<uint64_t const*>(data), x);
    }
};
}  // namespace

extern "C" {
void* sliced_new() { return new store; }

size_t sliced_push(void* p, uint32_t const* v, size_t n) {
    s_sequence::builder b;
    b.build(v, n);
    std::vector<uint8_t> bytes;
    struct {
        std::vector<uint8_t>& to;
        void visit(std::vector<uint8_t>& from) { to = from; }
    } copy{bytes};
    b.visit(copy);
    size_t size = bytes.size();
    // The SIMD kernels load whole vectors.
    bytes.resize(size + 64);
    bytes.shrink_to_fit();
    static_cast<store*>(p)->lists.push_back(std::move(bytes));
    return size;
}

size_t sliced_and(void* p, uint32_t const* ids, size_t k, uint32_t* out) {
    auto& ix = *static_cast<store*>(p);
    if (k == 2)
        return pairwise_intersection(s_sequence(ix.lists[ids[0]].data()),
                                     s_sequence(ix.lists[ids[1]].data()), out);
    ix.query.clear();
    for (size_t i = 0; i != k; ++i) ix.query.emplace_back(ix.lists[ids[i]].data());
    return intersection(ix.query, out);
}

// Not the authors': the plan of `StrataBitmap`, which intersects the two shortest lists and tests
// the survivors against the others. Much faster than `intersection` when one list is short.
size_t sliced_probe_and(void* p, uint32_t const* ids, size_t k, uint32_t* out) {
    auto& ix = *static_cast<store*>(p);
    ix.query.clear();
    for (size_t i = 0; i != k; ++i) ix.query.emplace_back(ix.lists[ids[i]].data());
    if (k > 2) {
        // `cardinality` walks all chunks, so it is called once per list.
        ix.order.clear();
        for (auto const& s : ix.query) ix.order.emplace_back(s.cardinality(), s);
        std::sort(ix.order.begin(), ix.order.end(),
                  [](auto const& a, auto const& b) { return a.first < b.first; });
        for (size_t i = 0; i != k; ++i) ix.query[i] = ix.order[i].second;
    }
    size_t n = pairwise_intersection(ix.query[0], ix.query[1], out);
    for (size_t i = 2; i < k && n; ++i) {
        probe other(ix.query[i]);
        size_t kept = 0;
        for (size_t j = 0; j != n; ++j) {
            uint32_t x = out[j];
            out[kept] = x;
            kept += other.test(x);
        }
        n = kept;
    }
    return n;
}
}
