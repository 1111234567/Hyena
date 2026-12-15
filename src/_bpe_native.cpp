// Native C++17 BPE training kernel (100% bit-for-bit identical to pure Python fallback).
// Tie-breaking rule: highest pair count first; on equal count, smallest (a, b) lexicographically.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <vector>

#ifdef _WIN32
#define BPE_EXPORT __declspec(dllexport)
#else
#define BPE_EXPORT __attribute__((visibility("default")))
#endif

namespace {

static constexpr uint64_t EMPTY_KEY = std::numeric_limits<uint64_t>::max();

static inline uint64_t pack_pair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

static inline uint64_t hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static size_t next_pow2(size_t v) {
    size_t p = 1024;
    while (p < v && p < (static_cast<size_t>(1) << 30)) {
        p <<= 1;
    }
    return p;
}

struct PairEntry {
    uint64_t key;
    int64_t count;    // >= 0 for normal pairs; -1 for forbidden pairs
    int32_t head;     // head index into occ_pool, -1 if empty
    int32_t touched;  // merge step id when last touched (-1 initially)
};

struct PairTable {
    std::vector<PairEntry> entries;
    size_t mask = 0;
    size_t count = 0;

    explicit PairTable(size_t initial_cap) {
        size_t cap = next_pow2(initial_cap);
        entries.assign(cap, PairEntry{EMPTY_KEY, 0, -1, -1});
        mask = cap - 1;
        count = 0;
    }

    size_t capacity() const { return entries.size(); }

    void rehash(size_t new_cap) {
        std::vector<PairEntry> old = std::move(entries);
        entries.assign(new_cap, PairEntry{EMPTY_KEY, 0, -1, -1});
        mask = new_cap - 1;
        for (const auto& e : old) {
            if (e.key == EMPTY_KEY) continue;
            size_t idx = static_cast<size_t>(hash64(e.key)) & mask;
            while (entries[idx].key != EMPTY_KEY) {
                idx = (idx + 1) & mask;
            }
            entries[idx] = e;
        }
    }

    size_t find_or_insert(uint64_t key) {
        if ((count + 1) * 10 >= entries.size() * 6) {
            rehash(entries.size() * 2);
        }
        size_t idx = static_cast<size_t>(hash64(key)) & mask;
        while (true) {
            uint64_t k = entries[idx].key;
            if (k == key) return idx;
            if (k == EMPTY_KEY) {
                entries[idx] = PairEntry{key, 0, -1, -1};
                count++;
                return idx;
            }
            idx = (idx + 1) & mask;
        }
    }

    size_t find_existing(uint64_t key) const {
        size_t idx = static_cast<size_t>(hash64(key)) & mask;
        while (true) {
            uint64_t k = entries[idx].key;
            if (k == key) return idx;
            if (k == EMPTY_KEY) return entries.size();
            idx = (idx + 1) & mask;
        }
    }
};

struct OccNode {
    int32_t pos;
    int32_t next;
};

struct HeapItem {
    int64_t count;
    uint64_t key;  // (a << 32) | b

    // std::priority_queue keeps the "largest" item on top:
    // larger count wins; on equal count, SMALLER key (lexicographically smaller (a, b)) wins.
    bool operator<(const HeapItem& other) const {
        if (count != other.count) return count < other.count;
        return key > other.key;
    }
};

static inline uint64_t hash_seq(const int32_t* data, int32_t len) {
    uint64_t h = 0xcbf29ce484222325ULL ^ static_cast<uint64_t>(len);
    for (int32_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(data[i]));
        h *= 0x100000001b3ULL;
    }
    return hash64(h);
}

}  // namespace

typedef void (*BpeProgressCallback)(int32_t merges_done, int32_t target_merges, int64_t best_count);

extern "C" BPE_EXPORT int32_t bpe_train_stage(
    const int32_t* in_tokens,
    const int32_t* in_offsets,
    const uint32_t* in_freqs,
    int32_t num_seqs,
    int32_t target_merges,
    int32_t start_id,
    int64_t min_count,
    const int32_t* forbidden_a,
    const int32_t* forbidden_b,
    int32_t num_forbidden,
    int32_t* out_merges_a,
    int32_t* out_merges_b,
    int32_t* out_final_tokens,
    int32_t* out_final_offsets,
    int32_t progress_interval,
    BpeProgressCallback progress_cb) {
    if (num_seqs <= 0 || target_merges <= 0) {
        if (out_final_offsets != nullptr) {
            for (int32_t w = 0; w <= num_seqs; ++w) out_final_offsets[w] = 0;
        }
        return 0;
    }
    if (min_count < 1) min_count = 1;
    const int32_t total_tokens = in_offsets[num_seqs];
    if (total_tokens <= 0) {
        if (out_final_offsets != nullptr) {
            for (int32_t w = 0; w <= num_seqs; ++w) out_final_offsets[w] = 0;
        }
        return 0;
    }

    std::vector<int32_t> sym(static_cast<size_t>(total_tokens));
    std::vector<int32_t> prev_node(static_cast<size_t>(total_tokens));
    std::vector<int32_t> next_node(static_cast<size_t>(total_tokens));
    std::vector<uint32_t> wfreq(static_cast<size_t>(total_tokens));

    for (int32_t w = 0; w < num_seqs; ++w) {
        const int32_t s = in_offsets[w];
        const int32_t e = in_offsets[w + 1];
        const uint32_t f = in_freqs[w];
        for (int32_t i = s; i < e; ++i) {
            sym[i] = in_tokens[i];
            prev_node[i] = (i > s) ? (i - 1) : -1;
            next_node[i] = (i + 1 < e) ? (i + 1) : -1;
            wfreq[i] = f;
        }
    }

    size_t est_pairs = static_cast<size_t>(total_tokens / 2) + static_cast<size_t>(num_forbidden) * 2 + 1024;
    if (est_pairs > (static_cast<size_t>(1) << 24)) {
        est_pairs = static_cast<size_t>(1) << 24;
    }
    PairTable pairs(est_pairs);

    if (num_forbidden > 0 && forbidden_a != nullptr && forbidden_b != nullptr) {
        for (int32_t i = 0; i < num_forbidden; ++i) {
            uint64_t key = pack_pair(forbidden_a[i], forbidden_b[i]);
            size_t slot = pairs.find_or_insert(key);
            pairs.entries[slot].count = -1;
        }
    }

    std::vector<OccNode> occ_pool;
    occ_pool.reserve(static_cast<size_t>(total_tokens) + static_cast<size_t>(total_tokens / 2));

    for (int32_t w = 0; w < num_seqs; ++w) {
        const int32_t s = in_offsets[w];
        const int32_t e = in_offsets[w + 1];
        const int64_t f = static_cast<int64_t>(in_freqs[w]);
        for (int32_t i = s; i + 1 < e; ++i) {
            uint64_t key = pack_pair(sym[i], sym[i + 1]);
            size_t slot = pairs.find_or_insert(key);
            auto& ent = pairs.entries[slot];
            if (ent.count < 0) continue;  // forbidden
            ent.count += f;
            int32_t node_idx = static_cast<int32_t>(occ_pool.size());
            occ_pool.push_back(OccNode{i, ent.head});
            ent.head = node_idx;
        }
    }

    std::vector<HeapItem> heap_init;
    heap_init.reserve(pairs.count);
    for (const auto& ent : pairs.entries) {
        if (ent.key != EMPTY_KEY && ent.count >= min_count) {
            heap_init.push_back(HeapItem{ent.count, ent.key});
        }
    }
    std::priority_queue<HeapItem> heap(std::less<HeapItem>(), std::move(heap_init));

    std::vector<int32_t> scratch_pos;
    std::vector<uint64_t> touched_keys;
    scratch_pos.reserve(16384);
    touched_keys.reserve(4096);

    int32_t actual_merges = 0;
    int32_t last_reported = -1;
    int64_t last_best_count = 0;
    for (int32_t step = 0; step < target_merges; ++step) {
        HeapItem best{0, EMPTY_KEY};
        bool found = false;
        while (!heap.empty()) {
            HeapItem top = heap.top();
            heap.pop();
            if (top.count < min_count) {
                break;
            }
            size_t slot = pairs.find_existing(top.key);
            if (slot == pairs.capacity()) continue;
            if (pairs.entries[slot].count != top.count) continue;
            best = top;
            found = true;
            break;
        }
        if (!found) break;

        const int32_t a = static_cast<int32_t>(best.key >> 32);
        const int32_t b = static_cast<int32_t>(best.key & 0xFFFFFFFFULL);
        const int32_t new_id = start_id + actual_merges;
        out_merges_a[actual_merges] = a;
        out_merges_b[actual_merges] = b;
        actual_merges++;

        size_t best_slot = pairs.find_existing(best.key);
        int32_t cur = pairs.entries[best_slot].head;
        pairs.entries[best_slot].head = -1;

        scratch_pos.clear();
        while (cur != -1) {
            scratch_pos.push_back(occ_pool[cur].pos);
            cur = occ_pool[cur].next;
        }
        std::sort(scratch_pos.begin(), scratch_pos.end());
        scratch_pos.erase(std::unique(scratch_pos.begin(), scratch_pos.end()), scratch_pos.end());

        touched_keys.clear();

        auto dec_pair = [&](uint64_t key, int64_t f) {
            size_t sl = pairs.find_existing(key);
            if (sl == pairs.capacity()) return;
            auto& ent = pairs.entries[sl];
            if (ent.count < 0) return;
            ent.count -= f;
            if (ent.count < 0) ent.count = 0;
            if (ent.touched != step) {
                ent.touched = step;
                touched_keys.push_back(key);
            }
        };

        auto inc_pair = [&](uint64_t key, int64_t f, int32_t pos) {
            size_t sl = pairs.find_or_insert(key);
            auto& ent = pairs.entries[sl];
            if (ent.count < 0) return;
            ent.count += f;
            int32_t node_idx = static_cast<int32_t>(occ_pool.size());
            occ_pool.push_back(OccNode{pos, ent.head});
            ent.head = node_idx;
            if (ent.touched != step) {
                ent.touched = step;
                touched_keys.push_back(key);
            }
        };

        for (int32_t pos : scratch_pos) {
            if (sym[pos] != a) continue;
            int32_t j = next_node[pos];
            if (j == -1 || sym[j] != b) continue;

            const int64_t f = static_cast<int64_t>(wfreq[pos]);
            const int32_t L = prev_node[pos];
            const int32_t R = next_node[j];

            dec_pair(best.key, f);
            if (L != -1) dec_pair(pack_pair(sym[L], a), f);
            if (R != -1) dec_pair(pack_pair(b, sym[R]), f);

            sym[pos] = new_id;
            sym[j] = -1;
            next_node[pos] = R;
            if (R != -1) prev_node[R] = pos;

            if (L != -1) inc_pair(pack_pair(sym[L], new_id), f, L);
            if (R != -1) inc_pair(pack_pair(new_id, sym[R]), f, pos);
        }

        for (uint64_t key : touched_keys) {
            size_t sl = pairs.find_existing(key);
            if (sl != pairs.capacity() && pairs.entries[sl].count >= min_count) {
                heap.push(HeapItem{pairs.entries[sl].count, key});
            }
        }

        if (progress_cb != nullptr && progress_interval > 0 &&
            (actual_merges % progress_interval == 0 || actual_merges == 1)) {
            progress_cb(actual_merges, target_merges, best.count);
            last_reported = actual_merges;
        }
        last_best_count = best.count;
    }

    if (progress_cb != nullptr && progress_interval > 0 && actual_merges != last_reported) {
        progress_cb(actual_merges, target_merges, last_best_count);
    }

    if (out_final_tokens != nullptr && out_final_offsets != nullptr) {
        int32_t out_pos = 0;
        for (int32_t w = 0; w < num_seqs; ++w) {
            out_final_offsets[w] = out_pos;
            const int32_t s = in_offsets[w];
            const int32_t e = in_offsets[w + 1];
            if (s < e) {
                int32_t cur = s;
                while (cur != -1) {
                    out_final_tokens[out_pos++] = sym[cur];
                    cur = next_node[cur];
                }
            }
        }
        out_final_offsets[num_seqs] = out_pos;
    }

    return actual_merges;
}

// Expand Stage-2 segments from Stage-1 chunk IDs into deduplicated Stage-1 token sequences.
// Input:
//   seg_chunk_ids[seg_chunk_offsets[w] .. seg_chunk_offsets[w+1]) = chunk IDs of segment w
//   chunk_tokens[chunk_offsets[c] .. chunk_offsets[c+1]) = Stage-1 final token IDs of chunk c
// Output:
//   Writes deduplicated sequences (len >= 2) into caller-owned buffer allocated via malloc?
//   Better: two-pass or direct Stage-2 train wrapper so zero cross-DLL free!
//   Here we expose a clean combined Stage-2 expand + dedup + train entry point!
extern "C" BPE_EXPORT int32_t bpe_train_stage2_from_chunks(
    const int32_t* seg_chunk_ids,
    const int32_t* seg_chunk_offsets,
    int32_t num_raw_segs,
    const int32_t* chunk_tokens,
    const int32_t* chunk_offsets,
    int32_t target_merges,
    int32_t start_id,
    int64_t min_count,
    const int32_t* forbidden_a,
    const int32_t* forbidden_b,
    int32_t num_forbidden,
    int32_t* out_merges_a,
    int32_t* out_merges_b,
    int32_t progress_interval,
    BpeProgressCallback progress_cb) {
    if (num_raw_segs <= 0 || target_merges <= 0) {
        return 0;
    }

    // Pass 1: compute total expanded tokens (skipping length < 2) and build unique map
    std::vector<int32_t> unique_tokens;
    std::vector<int32_t> unique_offsets;
    std::vector<uint32_t> unique_freqs;
    unique_offsets.push_back(0);

    // Reserve roughly based on raw chunks
    const int32_t total_raw_chunks = seg_chunk_offsets[num_raw_segs];
    unique_tokens.reserve(static_cast<size_t>(total_raw_chunks));
    unique_offsets.reserve(static_cast<size_t>(num_raw_segs) + 1);
    unique_freqs.reserve(static_cast<size_t>(num_raw_segs));

    // Open-addressing dedup table storing index into unique_freqs (-1 = empty)
    size_t map_cap = next_pow2(static_cast<size_t>(num_raw_segs) * 2 + 1024);
    std::vector<int32_t> map_slots(map_cap, -1);
    std::vector<uint64_t> unique_hashes;
    unique_hashes.reserve(static_cast<size_t>(num_raw_segs));
    size_t map_mask = map_cap - 1;
    size_t map_size = 0;

    auto rehash_dedup = [&]() {
        size_t new_cap = map_cap * 2;
        size_t new_mask = new_cap - 1;
        std::vector<int32_t> new_slots(new_cap, -1);
        for (int32_t uid = 0; uid < static_cast<int32_t>(unique_freqs.size()); ++uid) {
            size_t idx = static_cast<size_t>(unique_hashes[uid]) & new_mask;
            while (new_slots[idx] != -1) {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = uid;
        }
        map_slots = std::move(new_slots);
        map_cap = new_cap;
        map_mask = new_mask;
    };

    std::vector<int32_t> cur_seg;
    cur_seg.reserve(256);

    for (int32_t s = 0; s < num_raw_segs; ++s) {
        const int32_t cs = seg_chunk_offsets[s];
        const int32_t ce = seg_chunk_offsets[s + 1];
        cur_seg.clear();
        for (int32_t i = cs; i < ce; ++i) {
            const int32_t cid = seg_chunk_ids[i];
            const int32_t ts = chunk_offsets[cid];
            const int32_t te = chunk_offsets[cid + 1];
            cur_seg.insert(cur_seg.end(), chunk_tokens + ts, chunk_tokens + te);
        }
        const int32_t len = static_cast<int32_t>(cur_seg.size());
        if (len < 2) continue;

        const uint64_t h = hash_seq(cur_seg.data(), len);
        if ((map_size + 1) * 10 >= map_cap * 6) {
            rehash_dedup();
        }
        size_t idx = static_cast<size_t>(h) & map_mask;
        int32_t found_uid = -1;
        while (map_slots[idx] != -1) {
            int32_t uid = map_slots[idx];
            if (unique_hashes[uid] == h) {
                int32_t us = unique_offsets[uid];
                int32_t ulen = unique_offsets[uid + 1] - us;
                if (ulen == len &&
                    std::memcmp(unique_tokens.data() + us, cur_seg.data(),
                                static_cast<size_t>(len) * sizeof(int32_t)) == 0) {
                    found_uid = uid;
                    break;
                }
            }
            idx = (idx + 1) & map_mask;
        }
        if (found_uid != -1) {
            unique_freqs[found_uid]++;
        } else {
            int32_t new_uid = static_cast<int32_t>(unique_freqs.size());
            unique_tokens.insert(unique_tokens.end(), cur_seg.begin(), cur_seg.end());
            unique_offsets.push_back(static_cast<int32_t>(unique_tokens.size()));
            unique_freqs.push_back(1);
            unique_hashes.push_back(h);
            map_slots[idx] = new_uid;
            map_size++;
        }
    }

    // Free dedup hash table before running Stage-2 BPE merges to minimize peak RAM
    map_slots.clear();
    map_slots.shrink_to_fit();
    unique_hashes.clear();
    unique_hashes.shrink_to_fit();
    cur_seg.clear();
    cur_seg.shrink_to_fit();

    if (unique_freqs.empty()) {
        return 0;
    }

    return bpe_train_stage(
        unique_tokens.data(),
        unique_offsets.data(),
        unique_freqs.data(),
        static_cast<int32_t>(unique_freqs.size()),
        target_merges,
        start_id,
        min_count,
        forbidden_a,
        forbidden_b,
        num_forbidden,
        out_merges_a,
        out_merges_b,
        nullptr,
        nullptr,
        progress_interval,
        progress_cb);
}
