// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

#include "parquet/static_symbol_table_tokenizer.h"

#include <algorithm>
#include <cstring>
#include <numeric>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#  define PARQUET_TOKENIZER_HAS_AVX2 1
#  include <immintrin.h>
#endif

#include "arrow/util/macros.h"
#include "parquet/exception.h"

namespace parquet::symbol_table {

namespace {

// Layout of a slot of the trie, a uint64_t:
//   bits  0-31  base: the child for byte c is the slot at index base + c. 0 for a
//               node without children.
//   bits 32-47  the id of the longest token on the way from the root to this node
//   bits 48-51  how many bytes this node is deeper than the end of that token
//   bits 55-63  the byte that leads from the parent to this node, or 256 for a slot
//               that is not a node
//
// The slot at base + c is the child of a node for byte c exactly when it holds the
// byte c. This needs no parent index in the slot, because no two nodes with
// children have the same base: the slot at index i with byte c can only belong to
// the node with base i - c.
constexpr int kTokenShift = 32;
constexpr int kBytesPastTokenShift = 48;
constexpr uint64_t kBytesPastTokenMask = 15;
constexpr int kByteShift = 55;
constexpr uint64_t kUnusedSlot = uint64_t{256} << kByteShift;

// Layout of an entry of transitions_, the trie for the AVX2 form, a uint32_t:
//   bits  0-18  base, as in a slot
//   bits 19-22  how many bytes this node is deeper than the end of its longest token
//   bits 23-31  the byte that leads from the parent to this node, or 256
// The token id does not fit, so the AVX2 form writes the slot index of the node
// where a token ends, and looks up token_of_slot_ afterwards.
constexpr int kTransitionBaseBits = 19;
constexpr uint32_t kTransitionBaseMask = (uint32_t{1} << kTransitionBaseBits) - 1;
constexpr int kTransitionBytesPastTokenShift = 19;
constexpr int kTransitionByteShift = 23;

/// The values of GreedyTokenizer::form_choice_.
enum FormChoice : int {
  kPlainForm = 1,
  kAvx2Form = 2,
  /// Set by a test: the AVX2 form also for calls with few rows.
  kAvx2FormForEveryCall = 3,
};

/// The AVX2 form steps this many groups of eight rows in turn. One group alone is
/// slow, because each step waits for the gather of the step before; the gathers
/// of different groups overlap. Measured on Raptor Lake: 1 group 550 MB/s,
/// 2 groups 850, 3 groups 1090, 4 groups 1220, 6 groups 1230.
constexpr int kAvx2Groups = 4;
constexpr int kAvx2Lanes = kAvx2Groups * 8;

/// Below this many rows the AVX2 form does not pay: its lanes would mostly be
/// finished one by one.
constexpr size_t kMinRowsForAvx2 = 4 * kAvx2Lanes;

/// How many bytes after a row a walk may read: kMaxTokenLength for a token that
/// starts at the last byte, and the AVX2 form reads 4 bytes where it needs one.
constexpr size_t kReadableTailBytes = GreedyTokenizer::kMaxTokenLength + 4;

/// The base of a node without children. The slots 0 to 255 are never nodes, so
/// the lookup of a child of such a node fails for every byte.
constexpr uint32_t kNoChildrenBase = 0;
constexpr size_t kFirstNodeSlot = 256;

/// How many rows are tokenized at the same time. Measured on x86-64 (Raptor Lake):
/// more than 5 gives nothing, because the state of the lanes no longer fits the
/// registers.
constexpr int kLaneCount = 5;

/// A trie node while the trie is built.
struct BuildNode {
  uint32_t parent;
  /// The children form a list in ascending byte order; 0 means none (node 0 is
  /// the root and never a child).
  uint32_t first_child = 0;
  uint32_t last_child = 0;
  uint32_t next_sibling = 0;
  /// The byte that leads from the parent to this node.
  uint8_t byte = 0;
  /// The number of bytes from the root to this node.
  uint8_t depth = 0;
  /// The longest token on the way from the root to this node; length 0 for none.
  uint8_t longest_token_length = 0;
  uint16_t longest_token = 0;
  /// The index of the slot of this node, and the base of its children.
  uint32_t slot = 0;
  uint32_t base = kNoChildrenBase;
};

}  // namespace

struct GreedyTokenizer::Lane {
  /// The next byte to look at.
  const uint8_t* position;
  /// The end of the row.
  const uint8_t* row_end;
  /// The slot contents of the trie node that the bytes since the start of the
  /// current token lead to.
  uint64_t node;
  /// Where the next token id of the row goes, and where its first one went.
  uint32_t* next_token_id;
  uint32_t* first_token_id;
  /// The index of the row; kNoRow when the lane has no row.
  size_t row;
};

GreedyTokenizer::GreedyTokenizer(const std::vector<std::string_view>& tokens) {
  if (tokens.size() > 65536) {
    throw ParquetException("Too many tokens for 16 bit token ids");
  }
  token_lengths_.resize(tokens.size());
  for (size_t id = 0; id < tokens.size(); ++id) {
    if (tokens[id].empty() || tokens[id].size() > kMaxTokenLength) {
      throw ParquetException("A token must have between 1 and 16 bytes");
    }
    token_lengths_[id] = static_cast<uint8_t>(tokens[id].size());
  }

  // Build the nodes. The tokens are added in ascending order, so a token shares
  // its first bytes with the token before it, and the nodes of those bytes are
  // still in `path`. A parent is always created before its children.
  std::vector<uint32_t> ids_in_byte_order(tokens.size());
  std::iota(ids_in_byte_order.begin(), ids_in_byte_order.end(), 0);
  const auto is_less = [&](uint32_t left, uint32_t right) {
    return tokens[left] < tokens[right];
  };
  if (!std::is_sorted(ids_in_byte_order.begin(), ids_in_byte_order.end(), is_less)) {
    std::sort(ids_in_byte_order.begin(), ids_in_byte_order.end(), is_less);
  }
  std::vector<BuildNode> nodes;
  nodes.reserve(tokens.size() * 3 + 1);
  nodes.push_back(BuildNode{0});
  std::vector<uint32_t> path = {0};
  std::string_view previous_token;
  for (uint32_t id : ids_in_byte_order) {
    const std::string_view token = tokens[id];
    size_t common_length = 0;
    while (common_length < previous_token.size() && common_length < token.size() &&
           previous_token[common_length] == token[common_length]) {
      ++common_length;
    }
    path.resize(common_length + 1);
    for (size_t depth = common_length; depth < token.size(); ++depth) {
      const uint32_t parent = path.back();
      const uint32_t node = static_cast<uint32_t>(nodes.size());
      BuildNode new_node{parent};
      new_node.byte = static_cast<uint8_t>(token[depth]);
      new_node.depth = static_cast<uint8_t>(depth + 1);
      new_node.longest_token_length = nodes[parent].longest_token_length;
      new_node.longest_token = nodes[parent].longest_token;
      nodes.push_back(new_node);
      if (nodes[parent].last_child != 0) {
        nodes[nodes[parent].last_child].next_sibling = node;
      } else {
        nodes[parent].first_child = node;
      }
      nodes[parent].last_child = node;
      path.push_back(node);
    }
    nodes[path.back()].longest_token = static_cast<uint16_t>(id);
    nodes[path.back()].longest_token_length = static_cast<uint8_t>(token.size());
    previous_token = token;
  }

  // Give every node with children a base: the first one where the slots of all
  // its children are free and that no other node has.
  size_t slot_capacity = nodes.size() * 2 + 1024;
  slots_.assign(slot_capacity, kUnusedSlot);
  std::vector<uint8_t> is_slot_used(slot_capacity, 0);
  std::vector<uint8_t> is_base_used(slot_capacity, 0);
  size_t search_start = kFirstNodeSlot;
  size_t last_used_slot = kFirstNodeSlot;
  for (size_t n = 0; n < nodes.size(); ++n) {
    BuildNode& node = nodes[n];
    if (node.first_child != 0) {
      const uint8_t first_child_byte = nodes[node.first_child].byte;
      while (is_slot_used[search_start]) {
        ++search_start;
      }
      size_t tried_count = 0;
      for (size_t first_child_slot = search_start;; ++first_child_slot) {
        // Where many slots are taken, most nodes do not fit. Later nodes start
        // their search after such a region, or the build takes quadratic time.
        if (++tried_count == 64) {
          search_start = first_child_slot;
        }
        if (first_child_slot + 2 * 256 > slot_capacity) {
          slot_capacity *= 2;
          slots_.resize(slot_capacity, kUnusedSlot);
          is_slot_used.resize(slot_capacity, 0);
          is_base_used.resize(slot_capacity, 0);
        }
        if (is_slot_used[first_child_slot]) {
          continue;
        }
        const size_t base = first_child_slot - first_child_byte;
        if (is_base_used[base]) {
          continue;
        }
        bool are_all_slots_free = true;
        for (uint32_t child = node.first_child; child != 0;
             child = nodes[child].next_sibling) {
          if (is_slot_used[base + nodes[child].byte]) {
            are_all_slots_free = false;
            break;
          }
        }
        if (are_all_slots_free) {
          node.base = static_cast<uint32_t>(base);
          break;
        }
      }
      is_base_used[node.base] = 1;
      for (uint32_t child = node.first_child; child != 0;
           child = nodes[child].next_sibling) {
        const size_t slot = node.base + nodes[child].byte;
        is_slot_used[slot] = 1;
        nodes[child].slot = static_cast<uint32_t>(slot);
        last_used_slot = std::max(last_used_slot, slot);
      }
    }
    if (n == 0) {
      continue;  // The root has no slot: a token starts at first_byte_slots_.
    }
    const uint64_t slot_content =
        node.base | (static_cast<uint64_t>(node.longest_token) << kTokenShift) |
        (static_cast<uint64_t>(node.depth - node.longest_token_length)
         << kBytesPastTokenShift) |
        (static_cast<uint64_t>(node.byte) << kByteShift);
    slots_[node.slot] = slot_content;
    if (node.parent == 0) {
      if (node.longest_token_length != 1) {
        throw ParquetException("The tokenizer needs a token for every byte value");
      }
      first_byte_slots_[node.byte] = slot_content;
    }
  }
  if (nodes[0].first_child == 0 || nodes.size() < 257) {
    throw ParquetException("The tokenizer needs a token for every byte value");
  }
  size_t depth_one_count = 0;
  for (uint32_t child = nodes[0].first_child; child != 0;
       child = nodes[child].next_sibling) {
    ++depth_one_count;
  }
  if (depth_one_count != 256) {
    throw ParquetException("The tokenizer needs a token for every byte value");
  }
  slots_.resize(last_used_slot + 1 + 256, kUnusedSlot);
  slots_.shrink_to_fit();

#ifdef PARQUET_TOKENIZER_HAS_AVX2
  if (slots_.size() <= kTransitionBaseMask && __builtin_cpu_supports("avx2")) {
    transitions_.resize(slots_.size());
    token_of_slot_.resize(slots_.size());
    for (size_t slot = 0; slot < slots_.size(); ++slot) {
      const uint64_t content = slots_[slot];
      transitions_[slot] =
          static_cast<uint32_t>(content) |
          (static_cast<uint32_t>((content >> kBytesPastTokenShift) & kBytesPastTokenMask)
           << kTransitionBytesPastTokenShift) |
          (static_cast<uint32_t>(content >> kByteShift) << kTransitionByteShift);
      token_of_slot_[slot] = static_cast<uint16_t>(content >> kTokenShift);
    }
    root_base_ = nodes[0].base;
    form_choice_ = kAvx2Form;
  }
#endif
}

namespace {

constexpr size_t kNoRow = ~size_t{0};

/// One trie step of a lane: looks at the next byte, and either goes on to the
/// child node or ends the token and starts the next one. Returns the end of the
/// token when one ended, else nullptr.
///
/// The step does not check the end of the row, so a token can take bytes that
/// follow the row. The caller sees that from the returned end and repairs it.
inline const uint8_t* StepLane(const uint64_t* slots, const uint64_t* first_byte_slots,
                               const uint8_t*& position, uint64_t& node,
                               uint32_t*& next_token_id) {
  const uint64_t byte = *position;
  const uint64_t child = slots[static_cast<uint32_t>(node) + byte];
  // Written in every step, kept only when the token ends here: a store is cheaper
  // than a branch that the processor cannot predict.
  *next_token_id = static_cast<uint16_t>(node >> kTokenShift);
  // The walk may be past the end of the longest token; the next token starts
  // right after that token.
  const uint8_t* const token_end =
      position - ((node >> kBytesPastTokenShift) & kBytesPastTokenMask);
  const uint64_t node_of_next_token = first_byte_slots[*token_end];
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  // Conditional moves, written out: compilers turn the selects below into a
  // branch on the data, which the processor mispredicts about once per token.
  uint64_t new_node = node_of_next_token;
  const uint8_t* new_position = token_end;
  uint32_t* new_next_token_id = next_token_id + 1;
  const uint8_t* ended_token_end = token_end;
  const uint8_t* const no_token_end = nullptr;
  __asm__(
      "cmp %[byte], %[child_byte]\n\t"
      "cmove %[child], %[new_node]\n\t"
      "cmove %[position], %[new_position]\n\t"
      "cmove %[next_token_id], %[new_next_token_id]\n\t"
      "cmove %[no_token_end], %[ended_token_end]"
      : [new_node] "+r"(new_node), [new_position] "+r"(new_position),
        [new_next_token_id] "+r"(new_next_token_id),
        [ended_token_end] "+r"(ended_token_end)
      : [byte] "r"(byte), [child_byte] "r"(child >> kByteShift), [child] "r"(child),
        [position] "r"(position), [next_token_id] "r"(next_token_id),
        [no_token_end] "r"(no_token_end)
      : "cc");
  node = new_node;
  position = new_position + 1;
  next_token_id = new_next_token_id;
  return ended_token_end;
#else
  const bool is_child = (child >> kByteShift) == byte;
  node = is_child ? child : node_of_next_token;
  next_token_id += is_child ? 0 : 1;
  const uint8_t* const ended_token_end = is_child ? nullptr : token_end;
  position = (is_child ? position : token_end) + 1;
  return ended_token_end;
#endif
}

}  // namespace

void GreedyTokenizer::FinishRow(Lane* lane, uint32_t* token_counts) const {
  // StepLane() has already moved to the byte after the first byte of what it took
  // for the next token.
  const uint8_t* const last_token_end = lane->position - 1;
  if (last_token_end > lane->row_end) {
    // The last token took bytes after the row. Split the rest of the row again,
    // this time with a walk that stops at the end of the row.
    --lane->next_token_id;
    const uint8_t* position = last_token_end - token_lengths_[*lane->next_token_id];
    while (position != lane->row_end) {
      uint64_t node = first_byte_slots_[*position];
      size_t depth = 1;
      for (; position + depth != lane->row_end; ++depth) {
        const uint64_t byte = position[depth];
        const uint64_t child = slots_[static_cast<uint32_t>(node) + byte];
        if ((child >> kByteShift) != byte) {
          break;
        }
        node = child;
      }
      *lane->next_token_id++ = static_cast<uint16_t>(node >> kTokenShift);
      position += depth - ((node >> kBytesPastTokenShift) & kBytesPastTokenMask);
    }
  }
  token_counts[lane->row] =
      static_cast<uint32_t>(lane->next_token_id - lane->first_token_id);
}

void GreedyTokenizer::TokenizeRowsWithReadableTail(const uint8_t* first_row_bytes,
                                                   const uint32_t* offsets,
                                                   size_t num_rows, uint32_t* token_ids,
                                                   uint32_t* token_counts) const {
  const uint64_t* const slots = slots_.data();
  const uint64_t* const first_byte_slots = first_byte_slots_;
  size_t next_row = 0;
  // Gives the lane the next row that has bytes. Returns false when no row is left.
  const auto take_next_row = [&](Lane& lane) {
    while (next_row < num_rows) {
      const size_t row = next_row++;
      const uint32_t row_start = offsets[row] - offsets[0];
      const uint32_t row_size = offsets[row + 1] - offsets[row];
      if (row_size == 0) {
        token_counts[row] = 0;
        continue;
      }
      const uint8_t* const row_bytes = first_row_bytes + row_start;
      lane = Lane{row_bytes + 1, row_bytes + row_size, first_byte_slots[*row_bytes],
                  token_ids + row_start, token_ids + row_start, row};
      return true;
    }
    lane.row = kNoRow;
    return false;
  };

  // Every lane is a local variable of its own, so that the compiler keeps the
  // lane state in registers during the loop.
  Lane lane0, lane1, lane2, lane3, lane4;
  Lane* const lanes[kLaneCount] = {&lane0, &lane1, &lane2, &lane3, &lane4};
  bool has_every_lane_a_row = true;
  for (Lane* lane : lanes) {
    has_every_lane_a_row &= take_next_row(*lane);
  }
// One step of a lane. Leaves the loop when the row of the lane is finished and no
// row is left for it.
#define PARQUET_TOKENIZER_LANE_TURN(lane)                                          \
  {                                                                                \
    const uint8_t* const token_end =                                               \
        StepLane(slots, first_byte_slots, lane.position, lane.node,                \
                 lane.next_token_id);                                              \
    if (ARROW_PREDICT_FALSE(token_end >= lane.row_end)) {                          \
      FinishRow(&lane, token_counts);                                              \
      if (!take_next_row(lane)) break;                                             \
    }                                                                              \
  }
  if (has_every_lane_a_row) {
    for (;;) {
      PARQUET_TOKENIZER_LANE_TURN(lane0)
      PARQUET_TOKENIZER_LANE_TURN(lane1)
      PARQUET_TOKENIZER_LANE_TURN(lane2)
      PARQUET_TOKENIZER_LANE_TURN(lane3)
      PARQUET_TOKENIZER_LANE_TURN(lane4)
    }
  }
#undef PARQUET_TOKENIZER_LANE_TURN
  // The rows that the other lanes still hold are finished one after the other.
  for (Lane* lane : lanes) {
    if (lane->row == kNoRow) {
      continue;
    }
    while (StepLane(slots, first_byte_slots, lane->position, lane->node,
                    lane->next_token_id) < lane->row_end) {
    }
    FinishRow(lane, token_counts);
  }
}

#ifdef PARQUET_TOKENIZER_HAS_AVX2

uint32_t GreedyTokenizer::SplitRestOfRowIntoSlots(const uint8_t* row_bytes,
                                                  uint32_t position, uint32_t row_end,
                                                  uint32_t transition, uint32_t slot,
                                                  uint32_t* slot_indexes) const {
  uint32_t token_count = 0;
  for (;;) {
    if (position < row_end) {
      const uint32_t byte = row_bytes[position];
      const uint32_t child = (transition & kTransitionBaseMask) + byte;
      const uint32_t child_transition = transitions_[child];
      if ((child_transition >> kTransitionByteShift) == byte) {
        transition = child_transition;
        slot = child;
        ++position;
        continue;
      }
    }
    // No child, or the row ends. Slot 0 stands for the root, where no token ends.
    if (slot != 0) {
      slot_indexes[token_count++] = slot;
      position -= (transition >> kTransitionBytesPastTokenShift) & kBytesPastTokenMask;
      transition = root_base_;
      slot = 0;
    }
    if (position >= row_end) {
      return token_count;
    }
  }
}

// Each of the kAvx2Lanes lanes holds: the position of the next byte and the end of
// its row (as offsets from first_row_bytes), the transition entry and the slot
// index of its node, and the index where its next token goes.
//
// One step of a group of eight lanes: gather the next byte of every lane, gather
// the transition entry of the child for that byte, and compare. A lane with a
// child goes on to it. A lane without one writes the slot of its node as a token,
// moves back to the end of that token, and continues from the root; the root is a
// node like any other here, so that a step needs no third gather for the first
// byte of the next token.
__attribute__((target("avx2"))) void GreedyTokenizer::TokenizeRowsWithAvx2(
    const uint8_t* first_row_bytes, const uint32_t* offsets, size_t num_rows,
    uint32_t* slot_indexes, uint32_t* token_counts) const {
  const uint32_t first_offset = offsets[0];
  // The slot indexes of the tokens of row r start at index offsets[r] - first_offset.
  // A lane writes one entry in every step and keeps it only when a token ends; this
  // never reaches the entries of the next row, because a row that is not finished
  // has fewer tokens than bytes.
  const int* const transitions = reinterpret_cast<const int*>(transitions_.data());

  // The lane state as arrays. The loop keeps it in vectors, and only stores and
  // loads the arrays when a lane gets a new row.
  alignas(32) uint32_t position_of[kAvx2Lanes];
  alignas(32) uint32_t row_end_of[kAvx2Lanes];
  alignas(32) uint32_t transition_of[kAvx2Lanes];
  alignas(32) uint32_t slot_of[kAvx2Lanes];
  alignas(32) uint32_t next_token_of[kAvx2Lanes];
  uint32_t first_token_of[kAvx2Lanes];
  size_t row_of[kAvx2Lanes];
  size_t next_row = 0;
  // Gives the lane the next row that has bytes. Returns false when no row is left.
  const auto take_next_row = [&](int lane) {
    while (next_row < num_rows) {
      const size_t row = next_row++;
      if (offsets[row] == offsets[row + 1]) {
        token_counts[row] = 0;
        continue;
      }
      position_of[lane] = offsets[row] - first_offset;
      row_end_of[lane] = offsets[row + 1] - first_offset;
      transition_of[lane] = root_base_;
      slot_of[lane] = 0;
      next_token_of[lane] = first_token_of[lane] = offsets[row] - first_offset;
      row_of[lane] = row;
      return true;
    }
    row_of[lane] = kNoRow;
    return false;
  };
  bool has_every_lane_a_row = true;
  for (int lane = 0; lane < kAvx2Lanes; ++lane) {
    has_every_lane_a_row &= take_next_row(lane);
  }

  if (has_every_lane_a_row) {
    const __m256i byte_mask = _mm256_set1_epi32(0xFF);
    const __m256i base_mask = _mm256_set1_epi32(kTransitionBaseMask);
    const __m256i bytes_past_token_mask = _mm256_set1_epi32(kBytesPastTokenMask);
    const __m256i root_transition = _mm256_set1_epi32(static_cast<int>(root_base_));
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i zero = _mm256_setzero_si256();
    __m256i position[kAvx2Groups], row_end[kAvx2Groups], transition[kAvx2Groups];
    __m256i slot[kAvx2Groups], next_token[kAvx2Groups];
    const auto load = [](const uint32_t* values) {
      return _mm256_load_si256(reinterpret_cast<const __m256i*>(values));
    };
    const auto store = [](uint32_t* values, __m256i vector) {
      _mm256_store_si256(reinterpret_cast<__m256i*>(values), vector);
    };
    for (int group = 0; group < kAvx2Groups; ++group) {
      position[group] = load(position_of + 8 * group);
      row_end[group] = load(row_end_of + 8 * group);
      transition[group] = load(transition_of + 8 * group);
      slot[group] = load(slot_of + 8 * group);
      next_token[group] = load(next_token_of + 8 * group);
    }
    for (bool is_row_left = true; is_row_left;) {
      for (int group = 0; group < kAvx2Groups; ++group) {
        // The gather reads 4 bytes at each position; only the first one is used.
        const __m256i byte = _mm256_and_si256(
            _mm256_i32gather_epi32(reinterpret_cast<const int*>(first_row_bytes),
                                   position[group], 1),
            byte_mask);
        const __m256i child =
            _mm256_add_epi32(_mm256_and_si256(transition[group], base_mask), byte);
        const __m256i child_transition = _mm256_i32gather_epi32(transitions, child, 4);
        const __m256i has_child = _mm256_cmpeq_epi32(
            _mm256_srli_epi32(child_transition, kTransitionByteShift), byte);
        // AVX2 has no instruction that stores to eight addresses, so the slot of
        // every lane is stored one by one. Stored in every step and kept only when a
        // token ends, as in the plain form.
        alignas(32) uint32_t next_token_now[8];
        alignas(32) uint32_t slot_now[8];
        store(next_token_now, next_token[group]);
        store(slot_now, slot[group]);
        for (int i = 0; i < 8; ++i) {
          slot_indexes[next_token_now[i]] = slot_now[i];
        }
        // A lane at the root has no token to end: it only takes its first byte.
        const __m256i is_at_root = _mm256_cmpeq_epi32(slot[group], zero);
        const __m256i ends_token =
            _mm256_andnot_si256(_mm256_or_si256(has_child, is_at_root), one);
        const __m256i token_end = _mm256_sub_epi32(
            position[group],
            _mm256_and_si256(
                _mm256_srli_epi32(transition[group], kTransitionBytesPastTokenShift),
                bytes_past_token_mask));
        // The walk does not look at the end of the row. A token that ends at or after
        // it finishes the row; one that ends after it is replaced below.
        const __m256i ends_row = _mm256_and_si256(
            _mm256_cmpgt_epi32(ends_token, zero),
            _mm256_cmpgt_epi32(token_end, _mm256_sub_epi32(row_end[group], one)));
        next_token[group] = _mm256_add_epi32(next_token[group], ends_token);
        position[group] = _mm256_blendv_epi8(
            token_end, _mm256_add_epi32(position[group], one), has_child);
        transition[group] =
            _mm256_blendv_epi8(root_transition, child_transition, has_child);
        slot[group] = _mm256_and_si256(child, has_child);

        const uint32_t lanes_with_finished_row =
            static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(ends_row)));
        if (ARROW_PREDICT_FALSE(lanes_with_finished_row != 0)) {
          store(position_of + 8 * group, position[group]);
          store(next_token_of + 8 * group, next_token[group]);
          for (uint32_t lanes = lanes_with_finished_row; lanes != 0;
               lanes &= lanes - 1) {
            const int lane = 8 * group + __builtin_ctz(lanes);
            uint32_t token_count = next_token_of[lane] - first_token_of[lane];
            if (position_of[lane] > row_end_of[lane]) {
              // The last token took bytes after the row. Split the row again from
              // the start of that token, this time only to the end of the row.
              uint32_t* const last_token = slot_indexes + next_token_of[lane] - 1;
              const uint32_t last_token_length =
                  token_lengths_[token_of_slot_[*last_token]];
              token_count = token_count - 1 +
                            SplitRestOfRowIntoSlots(first_row_bytes,
                                                    position_of[lane] - last_token_length,
                                                    row_end_of[lane], root_base_, 0,
                                                    last_token);
            }
            token_counts[row_of[lane]] = token_count;
            is_row_left &= take_next_row(lane);
          }
          if (!is_row_left) {
            // The lanes that still have a row are finished after the loop, from
            // the arrays. The lanes of this group whose row ended have their state
            // there already.
            for (int g = 0; g < kAvx2Groups; ++g) {
              alignas(32) uint32_t position_now[8];
              alignas(32) uint32_t next_token_after_step[8];
              alignas(32) uint32_t transition_now[8];
              alignas(32) uint32_t slot_after_step[8];
              store(position_now, position[g]);
              store(next_token_after_step, next_token[g]);
              store(transition_now, transition[g]);
              store(slot_after_step, slot[g]);
              for (int i = 0; i < 8; ++i) {
                const bool has_new_state =
                    g == group && ((lanes_with_finished_row >> i) & 1) != 0;
                if (!has_new_state) {
                  position_of[8 * g + i] = position_now[i];
                  next_token_of[8 * g + i] = next_token_after_step[i];
                  transition_of[8 * g + i] = transition_now[i];
                  slot_of[8 * g + i] = slot_after_step[i];
                }
              }
            }
            break;
          }
          // Load the state of the lanes with a new row. For the other lanes of the
          // group the arrays hold the same values as the vectors, except for their
          // node, which is kept from the vectors.
          alignas(32) uint32_t is_new_of[8];
          for (int i = 0; i < 8; ++i) {
            is_new_of[i] = ((lanes_with_finished_row >> i) & 1) != 0 ? ~uint32_t{0} : 0;
          }
          const __m256i is_new = load(is_new_of);
          position[group] = load(position_of + 8 * group);
          row_end[group] = load(row_end_of + 8 * group);
          next_token[group] = load(next_token_of + 8 * group);
          transition[group] = _mm256_blendv_epi8(transition[group], root_transition, is_new);
          slot[group] = _mm256_andnot_si256(is_new, slot[group]);
        }
      }
    }
  }
  // Without vectors: the rows that lanes still hold when no row is left to take.
  for (int lane = 0; lane < kAvx2Lanes; ++lane) {
    if (row_of[lane] == kNoRow) {
      continue;
    }
    const uint32_t tokens_so_far = next_token_of[lane] - first_token_of[lane];
    // The lane may have walked past the end of its row, so its current token is
    // split again from its start: the node of the lane is as many bytes deep as its
    // longest token has, plus the bytes the walk is past that token.
    uint32_t token_start = position_of[lane];
    if (slot_of[lane] != 0) {
      token_start -= token_lengths_[token_of_slot_[slot_of[lane]]] +
                     ((transition_of[lane] >> kTransitionBytesPastTokenShift) &
                      kBytesPastTokenMask);
    }
    token_counts[row_of[lane]] =
        tokens_so_far + SplitRestOfRowIntoSlots(first_row_bytes, token_start,
                                                row_end_of[lane], root_base_, 0,
                                                slot_indexes + next_token_of[lane]);
  }
}

#endif  // PARQUET_TOKENIZER_HAS_AVX2

bool GreedyTokenizer::UseOnlyOneFormForTesting(bool use_avx2_form) {
  if (use_avx2_form && transitions_.empty()) {
    return false;
  }
  form_choice_ = use_avx2_form ? kAvx2FormForEveryCall : kPlainForm;
  return true;
}

const uint16_t* GreedyTokenizer::TokenizeRowsWithFastestForm(
    const uint8_t* first_row_bytes, const uint32_t* offsets, size_t num_rows,
    uint32_t* entries, uint32_t* token_counts) const {
#ifdef PARQUET_TOKENIZER_HAS_AVX2
  const size_t byte_count = num_rows == 0 ? 0 : offsets[num_rows] - offsets[0];
  // The AVX2 form keeps positions as signed 32 bit offsets from the first row.
  const int choice = form_choice_;
  const bool can_use_avx2 =
      !transitions_.empty() && byte_count < (size_t{1} << 30) &&
      (num_rows >= kMinRowsForAvx2 || choice == kAvx2FormForEveryCall);
  if (can_use_avx2) {
    if (choice == kAvx2Form || choice == kAvx2FormForEveryCall) {
      TokenizeRowsWithAvx2(first_row_bytes, offsets, num_rows, entries, token_counts);
      return token_of_slot_.data();
    }
  }
#endif
  TokenizeRowsWithReadableTail(first_row_bytes, offsets, num_rows, entries,
                               token_counts);
  return nullptr;
}

const uint16_t* GreedyTokenizer::TokenizeIntoEntries(const uint8_t* bytes,
                                                    size_t bytes_size,
                                                    const uint32_t* offsets,
                                                    size_t num_rows, uint32_t* entries,
                                                    uint32_t* token_counts) const {
  if (num_rows == 0) {
    return nullptr;
  }
  for (size_t row = 0; row < num_rows; ++row) {
    if (offsets[row] > offsets[row + 1]) {
      throw ParquetException("The row offsets do not ascend");
    }
  }
  if (offsets[num_rows] > bytes_size) {
    throw ParquetException("The row offsets end after the bytes");
  }
  // A walk reads up to kReadableTailBytes bytes after the row. The last rows do not
  // have that many bytes after them and are tokenized apart, below.
  size_t rows_with_readable_tail = num_rows;
  while (rows_with_readable_tail > 0 &&
         offsets[rows_with_readable_tail] + kReadableTailBytes > bytes_size) {
    --rows_with_readable_tail;
  }
  const uint16_t* const token_of_entry = TokenizeRowsWithFastestForm(
      bytes + offsets[0], offsets, rows_with_readable_tail, entries, token_counts);
  if (rows_with_readable_tail == num_rows) {
    return token_of_entry;
  }
  if (token_of_entry != nullptr) {
#ifdef PARQUET_TOKENIZER_HAS_AVX2
    // The entries are slot indexes. This walk looks at the end of the row, so it
    // reads no byte after it.
    for (size_t row = rows_with_readable_tail; row < num_rows; ++row) {
      token_counts[row] =
          SplitRestOfRowIntoSlots(bytes, offsets[row], offsets[row + 1], root_base_, 0,
                                  entries + (offsets[row] - offsets[0]));
    }
#endif
    return token_of_entry;
  }
  // The entries are token ids: tokenize the last rows with the plain form, in a
  // copy with zeros after it. The zeros can become part of a token like the bytes
  // of a next row, and FinishRow() repairs that.
  const uint32_t copy_start = offsets[rows_with_readable_tail];
  const size_t copy_size = offsets[num_rows] - copy_start;
  std::vector<uint8_t> last_rows(copy_size + kReadableTailBytes, 0);
  std::memcpy(last_rows.data(), bytes + copy_start, copy_size);
  TokenizeRowsWithReadableTail(last_rows.data(), offsets + rows_with_readable_tail,
                               num_rows - rows_with_readable_tail,
                               entries + (copy_start - offsets[0]),
                               token_counts + rows_with_readable_tail);
  return nullptr;
}

void GreedyTokenizer::Tokenize(const uint8_t* bytes, size_t bytes_size,
                               const uint32_t* offsets, size_t num_rows,
                               uint16_t* token_ids, uint32_t* token_counts) const {
  if (num_rows == 0) {
    return;
  }
  std::vector<uint32_t> entries(
      offsets[num_rows] > offsets[0] ? offsets[num_rows] - offsets[0] : 0);
  const uint16_t* const token_of_entry = TokenizeIntoEntries(
      bytes, bytes_size, offsets, num_rows, entries.data(), token_counts);
  for (size_t row = 0; row < num_rows; ++row) {
    const uint32_t row_start = offsets[row] - offsets[0];
    for (uint32_t i = 0; i < token_counts[row]; ++i) {
      const uint32_t entry = entries[row_start + i];
      token_ids[row_start + i] =
          token_of_entry != nullptr ? token_of_entry[entry] : static_cast<uint16_t>(entry);
    }
  }
}

}  // namespace parquet::symbol_table
