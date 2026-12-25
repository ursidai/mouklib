// Compressed binary tries (Arroyuelo & Castillo, "Trie-Compressed Intersectable Sets"): the variant
// tuned for speed, whose leaves are 64-bit words.
//
// The recursions are called directly with a reused output buffer. The authors' `Intersect` allocates
// 8 MB for every query and asks the system for the number of cores, which would count against them.
#define LINUX
#include "../src/fastTrieIntersection.cpp"

namespace {
using rank_v = rank_support_v<1>;
using trie = fastBinaryTrie<rank_v, uint64_t>;
struct store {
    std::vector<trie*> lists, query;
    std::vector<uint64_t> out;
};
}  // namespace

extern "C" {
void* trie_new() { return new store; }

size_t trie_push(void* p, uint32_t const* v, size_t n, uint64_t universe) {
    std::vector<uint64_t> wide(v, v + n);
    auto t = new trie(wide, universe);
    t->encodeRuns();
    static_cast<store*>(p)->lists.push_back(t);
    return t->size_in_bytes();
}

size_t trie_and(void* p, uint32_t const* ids, size_t k) {
    auto& s = *static_cast<store*>(p);
    s.query.clear();
    for (size_t i = 0; i != k; ++i) s.query.push_back(s.lists[ids[i]]);
    s.out.clear();
    uint64_t height = s.query[0]->getHeight();
    uint64_t roots[16] = {};
    bool active[16];
    std::fill(active, active + 16, true);
    runsAND<rank_v, uint64_t>(s.query, k, height, 0, roots, active, 0, s.out);
    return s.out.size();
}

uint64_t const* trie_out(void* p) { return static_cast<store*>(p)->out.data(); }
}
