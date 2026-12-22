// Compressed binary tries, the variants of the paper: plain bit vectors down to the last level, with
// the fast (`v`) or the small (`v5`) rank directory. See `trie.cpp`.
#define LINUX
#define forceBruteIntersection forceBruteIntersectionPlain
#include "../src/intersection.cpp"

namespace {
struct store {
    bool small;
    std::vector<binaryTrie*> lists, query;
    std::vector<uint64_t> out;
};
}  // namespace

extern "C" {
void* trie_plain_new(bool small) { return new store{small, {}, {}, {}}; }

size_t trie_plain_push(void* p, uint32_t const* v, size_t n, uint64_t universe) {
    auto& s = *static_cast<store*>(p);
    std::vector<uint64_t> wide(v, v + n);
    binaryTrie* t;
    if (s.small)
        t = new flatBinTrie<rank_support_v5<1>>(wide, universe);
    else
        t = new flatBinTrie<rank_support_v<1>>(wide, universe);
    t->encodeRuns();
    s.lists.push_back(t);
    return t->size_in_bytes();
}

size_t trie_plain_and(void* p, uint32_t const* ids, size_t k) {
    auto& s = *static_cast<store*>(p);
    s.query.clear();
    for (size_t i = 0; i != k; ++i) s.query.push_back(s.lists[ids[i]]);
    s.out.clear();
    uint64_t height = s.query[0]->getHeight();
    uint64_t roots[16] = {};
    bool active[16];
    std::fill(active, active + 16, true);
    runsAND(s.query, k, height, 0, roots, active, 0, s.out);
    return s.out.size();
}

uint64_t const* trie_plain_out(void* p) { return static_cast<store*>(p)->out.data(); }
}
