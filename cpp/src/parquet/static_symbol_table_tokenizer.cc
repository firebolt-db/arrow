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

// This file is compiled once per instruction set: Highway's foreach_target.h
// includes it again for every instruction set that the build can produce code for.
// The file has three parts:
//  1. PARQUET_TOKENIZER_SHARED_PART: what does not depend on the instruction set.
//  2. The vector walk, once per instruction set, each in a namespace of its own.
//  3. HWY_ONCE: the functions of GreedyTokenizer, which pick the vector walk for
//     the processor at run time (kVectorWalks).
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "parquet/static_symbol_table_tokenizer.cc"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"

#ifndef PARQUET_TOKENIZER_SHARED_PART
#  define PARQUET_TOKENIZER_SHARED_PART

#  include "parquet/static_symbol_table_tokenizer.h"

#  include <algorithm>
#  include <cstring>
#  include <limits>
#  include <numeric>
#  include <string>

#  include "arrow/util/logging.h"
#  include "arrow/util/macros.h"
#  include "parquet/exception.h"

// Marks a condition that the processor cannot predict, so that the compiler
// selects between two values without a branch (a conditional move). Without it,
// compilers turn the selects of a trie step into a branch on the input data,
// which is mispredicted about once per token.
#  if defined(__clang__)
#    define PARQUET_TOKENIZER_UNPREDICTABLE(condition) __builtin_unpredictable(condition)
#  elif defined(__GNUC__)
#    define PARQUET_TOKENIZER_UNPREDICTABLE(condition) \
      __builtin_expect_with_probability(condition, 1, 0.5)
#  else
#    define PARQUET_TOKENIZER_UNPREDICTABLE(condition) (condition)
#  endif

namespace parquet::symbol_table {

namespace {

/// A "word" is one entry of the trie table, and also the state of a walk that is
/// in a node. It holds:
///   - the base of the node,
///   - how many bytes the node is deeper than the end of its longest token ("bytes
///     past the token"),
///   - the byte that leads from the parent to the node; 256 in an entry that is
///     not a node, which no input byte equals.
///
/// NarrowWord is the word of the fast walks: bits 0-18 base, 19-22 bytes past the
/// token, 23-31 byte. Tries of up to about half a million nodes fit.
struct NarrowWord {
  using Bits = uint32_t;
  static constexpr int kBaseBits = 19;
  static constexpr uint32_t kBaseMask = (uint32_t{1} << kBaseBits) - 1;
  static constexpr int kPastShift = 19;
  static constexpr int kByteShift = 23;
  /// The table must be shorter than this, so that every base fits.
  static constexpr size_t kMaxTableSize = size_t{1} << kBaseBits;

  static Bits Make(size_t base, uint32_t bytes_past_token, uint32_t byte) {
    return static_cast<uint32_t>(base) | (bytes_past_token << kPastShift) |
           (byte << kByteShift);
  }
  static uint32_t Base(Bits word) { return word & kBaseMask; }
  static uint32_t BytesPastToken(Bits word) { return (word >> kPastShift) & 15; }
  static uint32_t Byte(Bits word) { return word >> kByteShift; }
};

/// The word for a trie that is too large for NarrowWord: bits 0-31 base, 32-35
/// bytes past the token, 36-44 byte.
struct WideWord {
  using Bits = uint64_t;

  static Bits Make(size_t base, uint32_t bytes_past_token, uint32_t byte) {
    return static_cast<uint64_t>(base) | (static_cast<uint64_t>(bytes_past_token) << 32) |
           (static_cast<uint64_t>(byte) << 36);
  }
  static uint32_t Base(Bits word) { return static_cast<uint32_t>(word); }
  static uint32_t BytesPastToken(Bits word) {
    return static_cast<uint32_t>(word >> 32) & 15;
  }
  static uint32_t Byte(Bits word) { return static_cast<uint32_t>(word >> 36); }
};

/// The byte of an entry that is not a node.
constexpr uint32_t kNotANode = 256;

/// The nodes of the 256 single byte tokens, the children of the root, have fixed
/// bases: kFirstLevelBase + (byte << kFirstLevelShift). A walk that starts a token
/// computes the node of its first byte instead of looking it up.
constexpr size_t kFirstLevelBase = 256;
constexpr int kFirstLevelShift = 8;

/// The state of a walk in the node of the token that is the single byte `byte`.
/// The byte that leads to the node is left out: a walk reads that only from the
/// entries of the table, not from its own state.
template <typename Word>
inline typename Word::Bits FirstLevelWord(uint32_t byte) {
  return Word::Make(kFirstLevelBase + (static_cast<size_t>(byte) << kFirstLevelShift), 0,
                    0);
}

/// How many bytes after a row the fast walks may read: kMaxTokenLength for a token
/// that starts at the last byte, and the vector walks read 4 bytes where they
/// need one.
constexpr size_t kReadableTailBytes = GreedyTokenizer::kMaxTokenLength + 4;

/// How many rows the scalar walk steps in turn. More lanes overlap more table
/// lookups, until the state of the lanes no longer fits the registers of the
/// processor: x86-64 has 16 of them, ARM has 31.
#  if defined(__aarch64__)
constexpr int kScalarLanes = 8;
#  else
constexpr int kScalarLanes = 5;
#  endif

/// The vector walk steps this many groups of rows in turn. A step of a group waits
/// for its gather; the steps of the other groups fill that time. Measured with
/// AVX2 on Raptor Lake: 2 groups are 20% slower than 4, and 3, 6 or 8 groups 1 to
/// 4% slower. With SVE on Neoverse V1 and V2, 8 groups are 10% slower than 4.
constexpr int kVectorGroups = 4;

constexpr uint32_t kNoBase = ~uint32_t{0};
constexpr size_t kNoRow = ~size_t{0};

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
  /// The base of the node in the table.
  uint32_t base = kNoBase;
};

/// Which bases and table entries are taken while the trie is laid out as a table.
/// Every node gets a base that no other node has. A node with children also needs
/// the entries base + byte of its children to be free.
class TableLayout {
 public:
  explicit TableLayout(std::vector<BuildNode>* nodes) : nodes_(*nodes) {}

  /// Whether no node has `base` and the entries of all children of `node` are free.
  bool IsBaseFreeFor(const BuildNode& node, size_t base) const {
    if (base < is_base_used_.size() && is_base_used_[base]) {
      return false;
    }
    for (uint32_t child = node.first_child; child != 0;
         child = nodes_[child].next_sibling) {
      const size_t entry = base + nodes_[child].byte;
      if (entry < is_entry_used_.size() && is_entry_used_[entry]) {
        return false;
      }
    }
    return true;
  }

  /// Gives `node` the base `base`, which must be free for it.
  void TakeBase(BuildNode* node, size_t base) {
    if (is_base_used_.size() < base + 256) {
      is_base_used_.resize(base + 256, 0);
      is_entry_used_.resize(base + 256, 0);
    }
    is_base_used_[base] = 1;
    for (uint32_t child = node->first_child; child != 0;
         child = nodes_[child].next_sibling) {
      is_entry_used_[base + nodes_[child].byte] = 1;
    }
    node->base = static_cast<uint32_t>(base);
    table_size_ = std::max(table_size_, base + 256);
  }

  /// The size of the table: base + byte is a valid index for every base.
  size_t table_size() const { return table_size_; }

 private:
  std::vector<BuildNode>& nodes_;
  /// By base: whether a node has it.
  std::vector<uint8_t> is_base_used_;
  /// By table index: whether the entry is the child of a node.
  std::vector<uint8_t> is_entry_used_;
  size_t table_size_ = 0;
};

/// Writes the table of the trie with words of type `Word`.
template <typename Word>
std::vector<typename Word::Bits> MakeTable(const std::vector<BuildNode>& nodes,
                                           size_t table_size) {
  std::vector<typename Word::Bits> table(table_size, Word::Make(0, 0, kNotANode));
  for (size_t n = 1; n < nodes.size(); ++n) {
    const BuildNode& node = nodes[n];
    table[nodes[node.parent].base + node.byte] =
        Word::Make(node.base, node.depth - node.longest_token_length, node.byte);
  }
  return table;
}

/// What a walk needs of a tokenizer whose table has words of type `Word`.
template <typename Word>
struct Trie {
  /// The child of the node with base b for the byte x is table[b + x], if that
  /// entry holds the byte x.
  const typename Word::Bits* table;
  /// By base: the id of the longest token on the way to the node.
  const uint16_t* token_of_base;
  /// By token id: the length of the token in bytes.
  const uint8_t* token_lengths;
  /// The state of a walk at the root.
  typename Word::Bits root;

  uint32_t TokenLengthOfBase(uint32_t base) const {
    return token_lengths[token_of_base[base]];
  }
};

/// One row that is being split.
template <typename Word>
struct Lane {
  /// Offset in the bytes of the next input byte.
  uint32_t position;
  /// Offset in the bytes where the row ends.
  uint32_t end;
  /// The node the walk is in.
  typename Word::Bits word;
  /// Where the next entry of the row is written, and where its first one is.
  uint32_t* next_entry;
  uint32_t* first_entry;
  size_t row;
};

/// Hands out the rows of a call in order, to the lanes of a walk.
struct RowQueue {
  /// One more entry than rows: row r is the bytes [offsets[r], offsets[r + 1]).
  const uint32_t* offsets;
  size_t num_rows;
  /// The entries of row r start at entries[offsets[r] - offsets[0]].
  uint32_t* entries;
  uint32_t* token_counts;
  size_t next_row = 0;

  /// The next row that has bytes, or kNoRow after the last row. Rows without bytes
  /// get their token count of zero here and are never given to a lane: a lane
  /// writes to the first entry of its row before it knows where the row ends.
  size_t NextRowWithBytes() {
    while (next_row < num_rows) {
      const size_t row = next_row++;
      if (offsets[row] < offsets[row + 1]) {
        return row;
      }
      token_counts[row] = 0;
    }
    return kNoRow;
  }

  uint32_t* FirstEntryOf(size_t row) const {
    return entries + (offsets[row] - offsets[0]);
  }

  /// Puts `lane` at the start of the next row that has bytes. Returns false after
  /// the last row.
  template <typename Word>
  bool LoadNextRow(const Trie<Word>& trie, Lane<Word>* lane) {
    const size_t row = NextRowWithBytes();
    if (row == kNoRow) {
      return false;
    }
    *lane = Lane<Word>{offsets[row],      offsets[row + 1],  trie.root,
                       FirstEntryOf(row), FirstEntryOf(row), row};
    return true;
  }
};

/// Splits the bytes [start, end) with a walk that checks the end of the row in
/// every step and reads no byte after it. Writes one entry per token, the base of
/// the node where the token ended, and returns the number of tokens.
template <typename Word>
uint32_t SplitChecked(const Trie<Word>& trie, const uint8_t* bytes, uint32_t start,
                      uint32_t end, uint32_t* entries) {
  uint32_t position = start;
  uint32_t count = 0;
  typename Word::Bits word = trie.root;
  for (;;) {
    if (position < end) {
      const uint32_t byte = bytes[position];
      const typename Word::Bits child = trie.table[Word::Base(word) + byte];
      if (Word::Byte(child) == byte) {
        word = child;
        ++position;
        continue;
      }
    }
    // No child, or the row ends: the longest token on the way ends here. The root
    // has a child for every byte, so the walk is only at the root here when the
    // row has ended.
    if (word != trie.root) {
      entries[count++] = Word::Base(word);
      position -= Word::BytesPastToken(word);
      word = trie.root;
    }
    if (position >= end) {
      return count;
    }
  }
}

/// Called when a token of the row of `lane` ended at or after the end of the row;
/// `lane.position` is where that token ended. Stores the token count of the row.
template <typename Word>
void FinishRow(const Trie<Word>& trie, const uint8_t* bytes, Lane<Word> lane,
               uint32_t* token_counts) {
  if (lane.position > lane.end) {
    // The last token took bytes of the next row, because the walk does not look
    // at the end of the row. Split its part of the row again.
    --lane.next_entry;
    const uint32_t token_start = lane.position - trie.TokenLengthOfBase(*lane.next_entry);
    lane.next_entry += SplitChecked(trie, bytes, token_start, lane.end, lane.next_entry);
  }
  token_counts[lane.row] = static_cast<uint32_t>(lane.next_entry - lane.first_entry);
}

/// Splits the rest of a row whose walk was stopped at any step.
template <typename Word>
void FinishStartedRow(const Trie<Word>& trie, const uint8_t* bytes,
                      const Lane<Word>& lane, uint32_t* token_counts) {
  // The walk may be past the end of the row, so its current token starts again:
  // the walk has taken the length of the node's longest token plus the bytes past
  // it since then.
  uint32_t depth = 0;
  if (lane.word != trie.root) {
    depth =
        trie.TokenLengthOfBase(Word::Base(lane.word)) + Word::BytesPastToken(lane.word);
  }
  const uint32_t count =
      SplitChecked(trie, bytes, lane.position - depth, lane.end, lane.next_entry);
  token_counts[lane.row] =
      static_cast<uint32_t>(lane.next_entry - lane.first_entry) + count;
}

/// One step of a lane: reads the next byte and goes on to the child node, or ends
/// the token and starts the next one with its first byte. Returns the offset where
/// the token ended, or 0 when no token ended (no token ends at offset 0).
///
/// The step does not check the end of the row, so a token can take bytes that
/// follow the row. The caller sees that from the returned offset and repairs it.
template <typename Word>
ARROW_FORCE_INLINE uint32_t StepLane(const uint8_t* bytes,
                                     const typename Word::Bits* table, uint32_t& position,
                                     typename Word::Bits& word, uint32_t*& next_entry) {
  const uint32_t byte = bytes[position];
  const typename Word::Bits child = table[Word::Base(word) + byte];
  // The entry of the token that ends here. It is written in every step and kept
  // only if the token ends: a store is cheaper than a branch that is taken once
  // every few bytes.
  *next_entry = Word::Base(word);
  // If the token ends, the next one starts right after it, which can be some bytes
  // back. Its first byte is read here already and gives its first node. That
  // saves a step per token.
  const uint32_t token_end = position - Word::BytesPastToken(word);
  const typename Word::Bits first_node_of_next_token =
      FirstLevelWord<Word>(bytes[token_end]);
  const bool is_child = Word::Byte(child) == byte;
  word = PARQUET_TOKENIZER_UNPREDICTABLE(is_child) ? child : first_node_of_next_token;
  next_entry += PARQUET_TOKENIZER_UNPREDICTABLE(is_child) ? 0 : 1;
  position = (PARQUET_TOKENIZER_UNPREDICTABLE(is_child) ? position : token_end) + 1;
  return PARQUET_TOKENIZER_UNPREDICTABLE(is_child) ? 0 : token_end;
}

/// Finishes the row of `lane`, whose position is where its last token ended, and
/// puts the lane on its next row. Returns false, and sets lane->row to kNoRow, if
/// there is none. Not inlined: it runs once per row, and inside the loop of the
/// walk it would take registers from the steps.
template <typename Word, typename NextLane>
ARROW_NOINLINE bool NextRowOfLane(const Trie<Word>& trie, const uint8_t* bytes,
                                  Lane<Word>* lane, NextLane& next_lane,
                                  uint32_t* token_counts) {
  FinishRow(trie, bytes, *lane, token_counts);
  if (!next_lane(lane)) {
    lane->row = kNoRow;
    return false;
  }
  return true;
}

// Calls X(i) for the number i of every lane of the scalar walk.
#  if defined(__aarch64__)
#    define PARQUET_TOKENIZER_FOR_EACH_SCALAR_LANE(X) \
      X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
static_assert(kScalarLanes == 8,
              "PARQUET_TOKENIZER_FOR_EACH_SCALAR_LANE lists the lanes");
#  else
#    define PARQUET_TOKENIZER_FOR_EACH_SCALAR_LANE(X) X(0) X(1) X(2) X(3) X(4)
static_assert(kScalarLanes == 5,
              "PARQUET_TOKENIZER_FOR_EACH_SCALAR_LANE lists the lanes");
#  endif

// What a step changes of lane i: local variables of their own, whose address is
// never taken, so that the compiler keeps them in registers during the loop. The
// rest of the lane stays in lanes[i], in memory: the registers are too few for all
// of it, and a step only reads the end of the row from there.
#  define PARQUET_TOKENIZER_LANE_STATE(i)        \
    uint32_t position##i = lanes[i].position;    \
    typename Word::Bits word##i = lanes[i].word; \
    uint32_t* next_entry##i = lanes[i].next_entry;

// One step of lane i. Leaves the loop when the row of the lane is finished and no
// row is left for it.
#  define PARQUET_TOKENIZER_LANE_TURN(i)                                       \
    {                                                                          \
      const uint32_t token_end =                                               \
          StepLane<Word>(bytes, table, position##i, word##i, next_entry##i);   \
      if (ARROW_PREDICT_FALSE(token_end >= lanes[i].end)) {                    \
        lanes[i].position = token_end;                                         \
        lanes[i].word = word##i;                                               \
        lanes[i].next_entry = next_entry##i;                                   \
        if (!NextRowOfLane(trie, bytes, &lanes[i], next_lane, token_counts)) { \
          break;                                                               \
        }                                                                      \
        position##i = lanes[i].position;                                       \
        word##i = lanes[i].word;                                               \
        next_entry##i = lanes[i].next_entry;                                   \
      }                                                                        \
    }

// Writes the state of lane i back to lanes[i], unless the lane has no row.
#  define PARQUET_TOKENIZER_KEEP_LANE_STATE(i) \
    if (lanes[i].row != kNoRow) {              \
      lanes[i].position = position##i;         \
      lanes[i].word = word##i;                 \
      lanes[i].next_entry = next_entry##i;     \
    }

/// The scalar walk: splits the rows of the lanes that `next_lane(Lane*)` fills,
/// until it returns false. A lane can be at the start of its row or at any later
/// step of it. Every row needs kReadableTailBytes readable bytes after it.
template <typename Word, typename NextLane>
ARROW_NOINLINE void RunLanes(const Trie<Word>& trie, const uint8_t* bytes,
                             NextLane& next_lane, uint32_t* token_counts) {
  Lane<Word> lanes[kScalarLanes];
  bool has_every_lane_a_row = true;
  for (Lane<Word>& lane : lanes) {
    lane.row = kNoRow;
    if (has_every_lane_a_row && !next_lane(&lane)) {
      lane.row = kNoRow;
      has_every_lane_a_row = false;
    }
  }
  if (has_every_lane_a_row) {
    const typename Word::Bits* const table = trie.table;
    PARQUET_TOKENIZER_FOR_EACH_SCALAR_LANE(PARQUET_TOKENIZER_LANE_STATE)
    for (;;) {
      PARQUET_TOKENIZER_FOR_EACH_SCALAR_LANE(PARQUET_TOKENIZER_LANE_TURN)
    }
    PARQUET_TOKENIZER_FOR_EACH_SCALAR_LANE(PARQUET_TOKENIZER_KEEP_LANE_STATE)
  }
  // The rows that are still in lanes: too few rows to fill the lanes, or the rows
  // that were not finished when the last row was handed out.
  for (const Lane<Word>& lane : lanes) {
    if (lane.row != kNoRow) {
      FinishStartedRow(trie, bytes, lane, token_counts);
    }
  }
}

#  undef PARQUET_TOKENIZER_FOR_EACH_SCALAR_LANE
#  undef PARQUET_TOKENIZER_LANE_STATE
#  undef PARQUET_TOKENIZER_LANE_TURN
#  undef PARQUET_TOKENIZER_KEEP_LANE_STATE

/// The scalar walk over the rows of `rows`.
template <typename Word>
void SplitRowsScalar(const Trie<Word>& trie, const uint8_t* bytes, RowQueue rows) {
  auto next_lane = [&](Lane<Word>* lane) { return rows.LoadNextRow(trie, lane); };
  RunLanes(trie, bytes, next_lane, rows.token_counts);
}

/// The state of the lanes of a vector walk as plain values. The walk keeps the
/// state in vectors and only writes it here to give a lane its next row, and at
/// its end.
struct VectorLanes {
  /// 64 lanes are four groups of AVX-512 vectors.
  static constexpr int kMaxLanes = 64;
  static constexpr int kMaxLanesPerGroup = kMaxLanes / kVectorGroups;

  const Trie<NarrowWord>& trie;
  RowQueue rows;
  /// Offset in the bytes of the next input byte, per lane.
  alignas(64) uint32_t position[kMaxLanes];
  /// Offset in the bytes where the row ends.
  alignas(64) uint32_t end[kMaxLanes];
  /// The node the walk is in.
  alignas(64) uint32_t word[kMaxLanes];
  /// Index in rows.entries where the next entry of the row goes.
  alignas(64) uint32_t next_entry[kMaxLanes];
  /// The row of every lane, or kNoRow for a lane without a row.
  size_t row_of_lane[kMaxLanes];

  VectorLanes(const Trie<NarrowWord>& trie_of_walk, RowQueue rows_of_walk)
      : trie(trie_of_walk), rows(rows_of_walk) {
    std::fill(row_of_lane, row_of_lane + kMaxLanes, kNoRow);
  }

  /// Puts the lane on the next row that has bytes. Returns false after the last
  /// row.
  bool LoadRow(int lane) {
    const size_t row = rows.NextRowWithBytes();
    row_of_lane[lane] = row;
    if (row == kNoRow) {
      return false;
    }
    position[lane] = rows.offsets[row];
    end[lane] = rows.offsets[row + 1];
    word[lane] = trie.root;
    next_entry[lane] = rows.offsets[row] - rows.offsets[0];
    return true;
  }

  /// Puts the first `lane_count` lanes on rows. Returns false if there are fewer
  /// rows than that; then the vectors are not used at all.
  bool LoadFirstRows(int lane_count) {
    for (int lane = 0; lane < lane_count; ++lane) {
      if (!LoadRow(lane)) {
        return false;
      }
    }
    return true;
  }

  /// The state of a lane in the form of the scalar walk.
  Lane<NarrowWord> LaneOf(int lane) const {
    const size_t row = row_of_lane[lane];
    return Lane<NarrowWord>{
        position[lane],         end[lane], word[lane], rows.entries + next_entry[lane],
        rows.FirstEntryOf(row), row};
  }

  /// Called when a token of the row of `lane` ended at `token_end`, at or after
  /// the end of the row: stores the token count of the row and puts the lane on
  /// its next row. Returns false after the last row.
  bool FinishRowAndLoadNext(const uint8_t* bytes, int lane, uint32_t token_end) {
    Lane<NarrowWord> finished = LaneOf(lane);
    finished.position = token_end;
    FinishRow(trie, bytes, finished, rows.token_counts);
    return LoadRow(lane);
  }

  /// Lets the scalar walk take over the rows that are still in lanes, where they
  /// are: too few rows to fill the lanes, or the rows that were not finished when
  /// the last row was handed out.
  void FinishWithScalarWalk(const uint8_t* bytes) {
    int next_lane_index = 0;
    auto next_lane = [&](Lane<NarrowWord>* lane) {
      while (next_lane_index < kMaxLanes) {
        const int lane_index = next_lane_index++;
        if (row_of_lane[lane_index] != kNoRow) {
          *lane = LaneOf(lane_index);
          return true;
        }
      }
      return false;
    };
    RunLanes(trie, bytes, next_lane, rows.token_counts);
  }
};

}  // namespace
}  // namespace parquet::symbol_table

#endif  // PARQUET_TOKENIZER_SHARED_PART

// Part 2: the vector walk, once per instruction set.
//
// A step of a group of rows (one vector of lanes) reads the table with one gather.
// The input bytes come from a second gather, which reads four bytes per row and
// so serves four steps. Terms used below:
// - window: the four input bytes that the last gather read for a row.
// - stalled: a lane whose next byte is not in its window. That happens when a
//   token ended some bytes before the current position, so the lane goes back. It
//   does nothing until the next gather. Few lanes stall: most tokens end at the
//   current position.
//
// The next token starts at the end of the one before. If that is the current
// byte, the byte gives the first node of the next token (FirstLevelWord), and the
// lane goes on with the byte after it: that saves a step for most tokens. If it
// is some bytes back, the lane starts again there, at the root.
//
// A vector of SVE has no size at compile time, so it cannot be an array element.
// The state of each group is therefore a set of variables of its own, and the
// code of a step is a macro that takes the number of the group.
//
// AVX2, AVX-512 and SVE have a gather instruction. The other instruction sets
// do not and get no vector walk: the scalar walk is used for them.
#if (HWY_ARCH_X86 && HWY_TARGET <= HWY_AVX2) || HWY_TARGET_IS_SVE
HWY_BEFORE_NAMESPACE();
namespace parquet::symbol_table {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#  if HWY_TARGET_IS_SVE
// SVE: masks are registers of their own, and one scatter writes the entries of the
// lanes where a token ended. Measured on Neoverse V1 and V2: plain stores of all
// lanes, as below for x86, are 35 to 45% slower.
#    define PARQUET_TOKENIZER_HAS_TOKEN_ENDED(group)  \
      const M is_active = hn::Not(is_stalled##group); \
      const M has_token_ended = hn::AndNot(is_match, is_active);
#    define PARQUET_TOKENIZER_WRITE_ENTRIES(group)                                   \
      hn::MaskedScatterIndex(base, has_token_ended, d, entries,                      \
                             hn::BitCast(di, next_entry##group));                    \
      next_entry##group =                                                            \
          hn::IfThenElse(has_token_ended, hn::Add(next_entry##group, hn::Set(d, 1)), \
                         next_entry##group);
#    define PARQUET_TOKENIZER_KEEP_STALLED_LANES(group)                           \
      position##group = hn::IfThenElse(is_active, new_position, position##group); \
      word##group = hn::IfThenElse(is_active, new_word, word##group);
// Sets `lane` to each finished lane of the group in turn.
#    define PARQUET_TOKENIZER_FOR_EACH_FINISHED_LANE                    \
      uint32_t is_lane_finished[VectorLanes::kMaxLanesPerGroup];        \
      hn::StoreU(hn::VecFromMask(d, is_finished), d, is_lane_finished); \
      for (int lane = 0; lane < lanes_per_group; ++lane)                \
        if (is_lane_finished[lane] != 0)
#  else
// x86: every lane writes its entry in every step with a plain store, and keeps it
// only if the token ended. AVX2 has no scatter. AVX-512 has one, but on Ice Lake
// it is not faster than the plain stores.
#    define PARQUET_TOKENIZER_HAS_TOKEN_ENDED(group) \
      const M has_token_ended = hn::Not(hn::Or(is_match, is_stalled##group));
#    define PARQUET_TOKENIZER_WRITE_ENTRIES(group)                      \
      HWY_ALIGN uint32_t bases[VectorLanes::kMaxLanesPerGroup];         \
      HWY_ALIGN uint32_t entry_indexes[VectorLanes::kMaxLanesPerGroup]; \
      hn::Store(base, d, bases);                                        \
      hn::Store(next_entry##group, d, entry_indexes);                   \
      for (int lane = 0; lane < lanes_per_group; ++lane) {              \
        entries[entry_indexes[lane]] = bases[lane];                     \
      }                                                                 \
      PARQUET_TOKENIZER_COUNT_ENTRY(group)
#    if HWY_TARGET <= HWY_AVX3
#      define PARQUET_TOKENIZER_COUNT_ENTRY(group)                                     \
        next_entry##group =                                                            \
            hn::IfThenElse(has_token_ended, hn::Add(next_entry##group, hn::Set(d, 1)), \
                           next_entry##group);
#    else
// A mask of AVX2 is a vector of 0 or -1, which is subtracted.
#      define PARQUET_TOKENIZER_COUNT_ENTRY(group) \
        next_entry##group =                        \
            hn::Sub(next_entry##group, hn::VecFromMask(d, has_token_ended));
#    endif
#    define PARQUET_TOKENIZER_KEEP_STALLED_LANES(group)                     \
      position##group =                                                     \
          hn::IfThenElse(is_stalled##group, position##group, new_position); \
      word##group = hn::IfThenElse(is_stalled##group, word##group, new_word);
// Sets `lane` to each finished lane of the group in turn.
#    define PARQUET_TOKENIZER_FOR_EACH_FINISHED_LANE                              \
      uint8_t finished_lane_bits[8] = {};                                         \
      hn::StoreMaskBits(d, is_finished, finished_lane_bits);                      \
      uint64_t finished_lanes;                                                    \
      std::memcpy(&finished_lanes, finished_lane_bits, 8);                        \
      for (int lane;                                                              \
           finished_lanes != 0 && (lane = __builtin_ctzll(finished_lanes), true); \
           finished_lanes &= finished_lanes - 1)
#  endif

#  define PARQUET_TOKENIZER_FOR_EACH_GROUP(X) X(0) X(1) X(2) X(3)
static_assert(kVectorGroups == 4, "PARQUET_TOKENIZER_FOR_EACH_GROUP lists the groups");

// The state of a group, loaded from the plain state.
#  define PARQUET_TOKENIZER_GROUP_STATE(group)                                      \
    V position##group = hn::LoadU(d, lanes.position + group * lanes_per_group);     \
    V end##group = hn::LoadU(d, lanes.end + group * lanes_per_group);               \
    V word##group = hn::LoadU(d, lanes.word + group * lanes_per_group);             \
    V next_entry##group = hn::LoadU(d, lanes.next_entry + group * lanes_per_group); \
    /* The window of each lane, and the lanes that are stalled. */                  \
    V window##group = hn::Zero(d);                                                  \
    M is_stalled##group = hn::MaskFalse(d);

// Writes what the walk changes of the state of a group to the plain state.
#  define PARQUET_TOKENIZER_KEEP_GROUP_STATE(group)                               \
    hn::StoreU(position##group, d, lanes.position + group * lanes_per_group);     \
    hn::StoreU(next_entry##group, d, lanes.next_entry + group * lanes_per_group); \
    hn::StoreU(word##group, d, lanes.word + group * lanes_per_group);

#  define PARQUET_TOKENIZER_KEEP_STATE_OF_OTHER_GROUP(group) \
    if (group_without_rows != group) {                       \
      PARQUET_TOKENIZER_KEEP_GROUP_STATE(group)              \
    }

// One step of a group, with byte number `byte_in_window` of the window. Leaves the
// walk when a lane of the group has no row any more.
#  define PARQUET_TOKENIZER_STEP(group, byte_in_window)                                 \
    {                                                                                   \
      if (byte_in_window == 0) {                                                        \
        window##group =                                                                 \
            hn::GatherOffset(d, byte_words, hn::BitCast(di, position##group));          \
        is_stalled##group = hn::MaskFalse(d);                                           \
      }                                                                                 \
      const V byte =                                                                    \
          hn::And(hn::ShiftRight<8 * byte_in_window>(window##group), byte_mask);        \
      const V base = hn::And(word##group, base_mask);                                   \
      const V child = hn::GatherIndex(d, table, hn::BitCast(di, hn::Add(base, byte)));  \
      /* The lanes where the node has a child for the byte. */                          \
      const M is_match = hn::Eq(hn::ShiftRight<NarrowWord::kByteShift>(child), byte);   \
      PARQUET_TOKENIZER_HAS_TOKEN_ENDED(group)                                          \
      /* The entry of the token that ends here is the base of its node. */              \
      PARQUET_TOKENIZER_WRITE_ENTRIES(group)                                            \
      /* Where the token ends, if it ends: the walk may be some bytes past it. */       \
      const V bytes_past_token =                                                        \
          hn::And(hn::ShiftRight<NarrowWord::kPastShift>(word##group), past_mask);      \
      const V token_end = hn::Sub(position##group, bytes_past_token);                   \
      const M is_token_end_here = hn::Eq(bytes_past_token, hn::Zero(d));                \
      const V first_node =                                                              \
          hn::Add(hn::ShiftLeft<kFirstLevelShift>(byte), first_level_base);             \
      const V word_of_next_token =                                                      \
          hn::IfThenElse(is_token_end_here, first_node, root_word);                     \
      const M goes_to_next_byte = hn::Or(is_match, is_token_end_here);                  \
      const V new_position = hn::IfThenElse(                                            \
          goes_to_next_byte, hn::Add(position##group, hn::Set(d, 1)), token_end);       \
      const V new_word = hn::IfThenElse(is_match, child, word_of_next_token);           \
      /* A stalled lane stays where it is. */                                           \
      PARQUET_TOKENIZER_KEEP_STALLED_LANES(group)                                       \
      /* A row is finished when a token ended at or after the end of the row. */        \
      /* Offsets are below 2^31, so the cheaper signed comparison is right. */          \
      const M is_before_end = hn::RebindMask(                                           \
          d, hn::Gt(hn::BitCast(di, end##group), hn::BitCast(di, token_end)));          \
      const M is_finished = hn::AndNot(is_before_end, has_token_ended);                 \
      /* A lane that went back waits for the next gather. */                            \
      is_stalled##group = hn::Or(is_stalled##group, hn::Not(goes_to_next_byte));        \
      if (HWY_UNLIKELY(!hn::AllFalse(d, is_finished))) {                                \
        /* Give the finished lanes their next rows, through the plain state. */         \
        const int first_lane = group * lanes_per_group;                                 \
        uint32_t token_ends[VectorLanes::kMaxLanesPerGroup];                            \
        uint32_t windows[VectorLanes::kMaxLanesPerGroup];                               \
        uint32_t is_lane_stalled[VectorLanes::kMaxLanesPerGroup];                       \
        hn::StoreU(token_end, d, token_ends);                                           \
        hn::StoreU(window##group, d, windows);                                          \
        hn::StoreU(hn::VecFromMask(d, is_stalled##group), d, is_lane_stalled);          \
        PARQUET_TOKENIZER_KEEP_GROUP_STATE(group)                                       \
        bool is_out_of_rows = false;                                                    \
        PARQUET_TOKENIZER_FOR_EACH_FINISHED_LANE {                                      \
          if (lanes.FinishRowAndLoadNext(bytes, first_lane + lane, token_ends[lane])) { \
            /* The window of the lane, so that the next steps of the group find the */  \
            /* first bytes of the row in it. After the last step of a window, the */    \
            /* next step gathers a new one. */                                          \
            uint32_t first_bytes;                                                       \
            std::memcpy(&first_bytes, bytes + lanes.position[first_lane + lane], 4);    \
            windows[lane] = first_bytes << (8 * ((byte_in_window + 1) % 4));            \
            is_lane_stalled[lane] = 0;                                                  \
          } else {                                                                      \
            is_out_of_rows = true;                                                      \
          }                                                                             \
        }                                                                               \
        if (is_out_of_rows) {                                                           \
          group_without_rows = group;                                                   \
          goto out_of_rows;                                                             \
        }                                                                               \
        position##group = hn::LoadU(d, lanes.position + first_lane);                    \
        word##group = hn::LoadU(d, lanes.word + first_lane);                            \
        end##group = hn::LoadU(d, lanes.end + first_lane);                              \
        next_entry##group = hn::LoadU(d, lanes.next_entry + first_lane);                \
        window##group = hn::LoadU(d, windows);                                          \
        is_stalled##group = hn::Ne(hn::LoadU(d, is_lane_stalled), hn::Zero(d));         \
      }                                                                                 \
    }
#  define PARQUET_TOKENIZER_STEP_0(group) PARQUET_TOKENIZER_STEP(group, 0)
#  define PARQUET_TOKENIZER_STEP_1(group) PARQUET_TOKENIZER_STEP(group, 1)
#  define PARQUET_TOKENIZER_STEP_2(group) PARQUET_TOKENIZER_STEP(group, 2)
#  define PARQUET_TOKENIZER_STEP_3(group) PARQUET_TOKENIZER_STEP(group, 3)

/// The vector walk: four vectors of rows in turn. Every row needs
/// kReadableTailBytes readable bytes after it, and all offsets must be below 2^31.
static void SplitRowsVector(const Trie<NarrowWord>& trie, const uint8_t* bytes,
                            RowQueue rows) {
  const hn::ScalableTag<uint32_t> d;
  const hn::RebindToSigned<decltype(d)> di;
  using V = hn::Vec<decltype(d)>;
  using M = hn::Mask<decltype(d)>;
  const int lanes_per_group = static_cast<int>(hn::Lanes(d));
  if (lanes_per_group > VectorLanes::kMaxLanesPerGroup) {
    // SVE allows vectors of up to 2048 bits, which VectorLanes has no room for.
    SplitRowsScalar(trie, bytes, rows);
    return;
  }
  VectorLanes lanes(trie, rows);
  // With fewer rows than lanes, the vectors are not used at all.
  if (lanes.LoadFirstRows(kVectorGroups * lanes_per_group)) {
    uint32_t* const entries = rows.entries;
    const uint32_t* const table = trie.table;
    // The gather of the window reads four bytes at any byte offset.
    const uint32_t* const byte_words = reinterpret_cast<const uint32_t*>(bytes);
    const V byte_mask = hn::Set(d, 0xFF);
    const V base_mask = hn::Set(d, NarrowWord::kBaseMask);
    const V past_mask = hn::Set(d, 15);
    const V root_word = hn::Set(d, trie.root);
    const V first_level_base = hn::Set(d, kFirstLevelBase);
    // The group with a lane that got no next row, which ends the walk.
    int group_without_rows = -1;
    PARQUET_TOKENIZER_FOR_EACH_GROUP(PARQUET_TOKENIZER_GROUP_STATE)
    for (;;) {
      PARQUET_TOKENIZER_FOR_EACH_GROUP(PARQUET_TOKENIZER_STEP_0)
      PARQUET_TOKENIZER_FOR_EACH_GROUP(PARQUET_TOKENIZER_STEP_1)
      PARQUET_TOKENIZER_FOR_EACH_GROUP(PARQUET_TOKENIZER_STEP_2)
      PARQUET_TOKENIZER_FOR_EACH_GROUP(PARQUET_TOKENIZER_STEP_3)
    }
  out_of_rows:
    // Keep the state of the other groups for the scalar walk. The group that ran
    // out of rows has stored its state already, before its lanes got new rows.
    PARQUET_TOKENIZER_FOR_EACH_GROUP(PARQUET_TOKENIZER_KEEP_STATE_OF_OTHER_GROUP)
  }
  lanes.FinishWithScalarWalk(bytes);
}

#  undef PARQUET_TOKENIZER_HAS_TOKEN_ENDED
#  undef PARQUET_TOKENIZER_WRITE_ENTRIES
#  undef PARQUET_TOKENIZER_COUNT_ENTRY
#  undef PARQUET_TOKENIZER_KEEP_STALLED_LANES
#  undef PARQUET_TOKENIZER_FOR_EACH_FINISHED_LANE
#  undef PARQUET_TOKENIZER_FOR_EACH_GROUP
#  undef PARQUET_TOKENIZER_GROUP_STATE
#  undef PARQUET_TOKENIZER_KEEP_GROUP_STATE
#  undef PARQUET_TOKENIZER_KEEP_STATE_OF_OTHER_GROUP
#  undef PARQUET_TOKENIZER_STEP
#  undef PARQUET_TOKENIZER_STEP_0
#  undef PARQUET_TOKENIZER_STEP_1
#  undef PARQUET_TOKENIZER_STEP_2
#  undef PARQUET_TOKENIZER_STEP_3

}  // namespace HWY_NAMESPACE
}  // namespace parquet::symbol_table
HWY_AFTER_NAMESPACE();
#endif  // an instruction set with a gather

// Part 3: the functions of GreedyTokenizer.
#if HWY_ONCE
namespace parquet::symbol_table {

namespace {

/// The vector walk for one instruction set.
struct VectorWalk {
  /// Highway's name of the instruction set, for example "AVX2".
  const char* name;
  /// Highway's bit of the instruction set in hwy::SupportedTargets().
  int64_t target;
  void (*split_rows)(const Trie<NarrowWord>& trie, const uint8_t* bytes, RowQueue rows);
};

/// The vector walks that this build has, the newest instruction set first.
/// HWY_TARGETS holds the instruction sets that Part 2 was compiled for, and
/// N_<name> is the namespace of each.
const VectorWalk kVectorWalks[] = {
#  if HWY_TARGETS & HWY_AVX3_SPR
    {"AVX3_SPR", HWY_AVX3_SPR, &N_AVX3_SPR::SplitRowsVector},
#  endif
#  if HWY_TARGETS & HWY_AVX3_ZEN4
    {"AVX3_ZEN4", HWY_AVX3_ZEN4, &N_AVX3_ZEN4::SplitRowsVector},
#  endif
#  if HWY_TARGETS & HWY_AVX3_DL
    {"AVX3_DL", HWY_AVX3_DL, &N_AVX3_DL::SplitRowsVector},
#  endif
#  if HWY_TARGETS & HWY_AVX3
    {"AVX3", HWY_AVX3, &N_AVX3::SplitRowsVector},
#  endif
#  if HWY_TARGETS & HWY_AVX2
    {"AVX2", HWY_AVX2, &N_AVX2::SplitRowsVector},
#  endif
#  if HWY_TARGETS & HWY_SVE2_128
    {"SVE2_128", HWY_SVE2_128, &N_SVE2_128::SplitRowsVector},
#  endif
#  if HWY_TARGETS & HWY_SVE_256
    {"SVE_256", HWY_SVE_256, &N_SVE_256::SplitRowsVector},
#  endif
#  if HWY_TARGETS & HWY_SVE2
    {"SVE2", HWY_SVE2, &N_SVE2::SplitRowsVector},
#  endif
#  if HWY_TARGETS & HWY_SVE
    {"SVE", HWY_SVE, &N_SVE::SplitRowsVector},
#  endif
    // Ends the list, so that the array is not empty in a build without vector walks.
    {nullptr, 0, nullptr},
};

constexpr int kScalarWalk = -1;

/// The index in kVectorWalks of the fastest vector walk that the processor can
/// run, or kScalarWalk if there is none.
int FastestVectorWalkOfProcessor() {
  const int64_t targets_of_processor = hwy::SupportedTargets();
  int fastest = kScalarWalk;
  for (int walk = 0; kVectorWalks[walk].name != nullptr; ++walk) {
    if ((kVectorWalks[walk].target & targets_of_processor) == 0) {
      continue;
    }
    if (fastest == kScalarWalk) {
      fastest = walk;
    }
    // Highway sets HWY_AVX3_ZEN4 only for AMD processors. On those, the AVX2 walk
    // is as fast as or faster than the AVX-512 walks: measured on Zen 4, where
    // vectors of 512 bits are 10 to 15% slower, and on Zen 5, where AVX2 is 2 to
    // 10% faster than AVX-512 with either vector size.
    if ((targets_of_processor & HWY_AVX3_ZEN4) != 0 &&
        kVectorWalks[walk].target == HWY_AVX2) {
      fastest = walk;
    }
  }
  return fastest;
}

/// A fixed token set and rows for GreedyTokenizer::CheckedVectorWalkOfProcessor():
/// tokens of up to 16 bytes that share many prefixes, and more rows than a vector
/// walk has lanes, some of them empty.
struct SelfCheckInput {
  std::vector<std::string> tokens;
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> offsets{0};

  SelfCheckInput() {
    // A small random number generator with a fixed start, so that the input is
    // the same in every process.
    uint32_t state = 12345;
    const auto next_number = [&state](uint32_t limit) {
      state = state * 1664525u + 1013904223u;
      return (state >> 8) % limit;
    };
    for (int byte = 0; byte < 256; ++byte) {
      tokens.emplace_back(1, static_cast<char>(byte));
    }
    // Four letters only, so that tokens start with other tokens and match often.
    for (int i = 0; i < 1500; ++i) {
      std::string token(2 + next_number(GreedyTokenizer::kMaxTokenLength - 1), 'a');
      for (char& letter : token) {
        letter = static_cast<char>('a' + next_number(4));
      }
      tokens.push_back(token);
    }
    for (int row = 0; row < 600; ++row) {
      const uint32_t length = next_number(8) == 0 ? 0 : next_number(70);
      for (uint32_t i = 0; i < length; ++i) {
        // Sometimes a byte that is in no longer token.
        bytes.push_back(next_number(40) == 0
                            ? uint8_t{0xFF}
                            : static_cast<uint8_t>('a' + next_number(4)));
      }
      offsets.push_back(static_cast<uint32_t>(bytes.size()));
    }
  }
};

}  // namespace

int GreedyTokenizer::CheckedVectorWalkOfProcessor() {
  // Computed once per process. The tokenizers of the check do not come back
  // here: they are built with the walk they use.
  static const int checked_walk = [] {
    const int walk = FastestVectorWalkOfProcessor();
    if (walk == kScalarWalk) {
      return kScalarWalk;
    }
    const SelfCheckInput input;
    const std::vector<std::string_view> tokens(input.tokens.begin(), input.tokens.end());
    const size_t num_rows = input.offsets.size() - 1;
    std::vector<uint16_t> ids_of_scalar_walk(input.bytes.size());
    std::vector<uint16_t> ids_of_vector_walk(input.bytes.size());
    std::vector<uint32_t> counts_of_scalar_walk(num_rows);
    std::vector<uint32_t> counts_of_vector_walk(num_rows);
    GreedyTokenizer(tokens, kScalarWalk)
        .Tokenize(input.bytes.data(), input.bytes.size(), input.offsets.data(), num_rows,
                  ids_of_scalar_walk.data(), counts_of_scalar_walk.data());
    GreedyTokenizer(tokens, walk)
        .Tokenize(input.bytes.data(), input.bytes.size(), input.offsets.data(), num_rows,
                  ids_of_vector_walk.data(), counts_of_vector_walk.data());
    bool is_same = counts_of_scalar_walk == counts_of_vector_walk;
    for (size_t row = 0; is_same && row < num_rows; ++row) {
      // Only the ids of the tokens of a row are defined, not the room after them.
      const auto row_ids = ids_of_scalar_walk.begin() + input.offsets[row];
      is_same = std::equal(row_ids, row_ids + counts_of_scalar_walk[row],
                           ids_of_vector_walk.begin() + input.offsets[row]);
    }
    if (!is_same) {
      ARROW_LOG(WARNING) << "The " << kVectorWalks[walk].name
                         << " walk of the symbol table tokenizer splits rows wrongly on "
                            "this processor. The scalar walk is used instead.";
      return kScalarWalk;
    }
    return walk;
  }();
  return checked_walk;
}

GreedyTokenizer::GreedyTokenizer(const std::vector<std::string_view>& tokens)
    : GreedyTokenizer(tokens, CheckedVectorWalkOfProcessor()) {}

GreedyTokenizer::GreedyTokenizer(const std::vector<std::string_view>& tokens,
                                 int vector_walk) {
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
  // Of two equal tokens, the one with the higher id comes last and gives the node
  // its token id.
  const auto is_less = [&](uint32_t left, uint32_t right) {
    return tokens[left] != tokens[right] ? tokens[left] < tokens[right] : left < right;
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

  // Every byte value must be a token: the root has 256 children, and a token ends
  // in each of them.
  size_t single_byte_token_count = 0;
  for (uint32_t child = nodes[0].first_child; child != 0;
       child = nodes[child].next_sibling) {
    single_byte_token_count += nodes[child].longest_token_length == 1 ? 1 : 0;
  }
  if (single_byte_token_count != 256) {
    throw ParquetException("The tokenizer needs a token for every byte value");
  }

  // Lay the trie out as a table. The children of the root get their fixed bases
  // first. These are 256 apart, so the entries of their children cannot collide.
  TableLayout layout(&nodes);
  for (uint32_t child = nodes[0].first_child; child != 0;
       child = nodes[child].next_sibling) {
    layout.TakeBase(
        &nodes[child],
        kFirstLevelBase + (static_cast<size_t>(nodes[child].byte) << kFirstLevelShift));
  }
  // Every other node with children gets the first base at which the entries of
  // all its children are free.
  size_t search_start = 1;
  for (BuildNode& node : nodes) {
    if (node.first_child == 0 || node.base != kNoBase) {
      continue;
    }
    size_t base = search_start;
    for (size_t failed_tries = 1; !layout.IsBaseFreeFor(node, base); ++failed_tries) {
      ++base;
      // The table is dense up to here. Later nodes do not search it again, or
      // laying out a large trie would take quadratic time.
      if (failed_tries == 64) {
        search_start = base;
      }
    }
    layout.TakeBase(&node, base);
  }
  // A node without children needs no free entries, only a base that no other node
  // has. No entry at base + x holds the byte x then, so a walk finds no child, and
  // the base alone still says which node it is.
  size_t next_base = 1;
  for (BuildNode& node : nodes) {
    if (node.base != kNoBase) {
      continue;
    }
    while (!layout.IsBaseFreeFor(node, next_base)) {
      ++next_base;
    }
    layout.TakeBase(&node, next_base);
  }

  const size_t table_size = layout.table_size();
  token_of_base_.assign(table_size, 0);
  for (const BuildNode& node : nodes) {
    token_of_base_[node.base] = node.longest_token;
  }
  root_base_ = nodes[0].base;
  if (table_size < NarrowWord::kMaxTableSize) {
    narrow_table_ = MakeTable<NarrowWord>(nodes, table_size);
    vector_walk_ = vector_walk;
  } else {
    wide_table_ = MakeTable<WideWord>(nodes, table_size);
  }
}

std::vector<std::string> GreedyTokenizer::WalksForTesting() const {
  std::vector<std::string> names{"scalar"};
  if (!narrow_table_.empty()) {
    const int64_t targets_of_processor = hwy::SupportedTargets();
    for (int walk = 0; kVectorWalks[walk].name != nullptr; ++walk) {
      if ((kVectorWalks[walk].target & targets_of_processor) != 0) {
        names.emplace_back(kVectorWalks[walk].name);
      }
    }
  }
  return names;
}

std::string GreedyTokenizer::WalkForTesting() const {
  return vector_walk_ == kScalarWalk ? "scalar" : kVectorWalks[vector_walk_].name;
}

void GreedyTokenizer::UseWalkForTesting(const std::string& name) {
  const std::vector<std::string> names = WalksForTesting();
  if (std::find(names.begin(), names.end(), name) == names.end()) {
    throw ParquetException("The tokenizer has no walk with the name " + name);
  }
  vector_walk_ = kScalarWalk;
  for (int walk = 0; kVectorWalks[walk].name != nullptr; ++walk) {
    if (name == kVectorWalks[walk].name) {
      vector_walk_ = walk;
    }
  }
}

const uint16_t* GreedyTokenizer::TokenizeIntoEntries(const uint8_t* bytes,
                                                     size_t bytes_size,
                                                     const uint32_t* offsets,
                                                     size_t num_rows, uint32_t* entries,
                                                     uint32_t* token_counts) const {
  for (size_t row = 0; row < num_rows; ++row) {
    if (offsets[row] > offsets[row + 1]) {
      throw ParquetException("The row offsets do not ascend");
    }
  }
  if (num_rows > 0 && offsets[num_rows] > bytes_size) {
    throw ParquetException("The row offsets end after the bytes");
  }
  // The fast walks read up to kReadableTailBytes bytes after a row. The last rows
  // of `bytes` do not have that many bytes after them and are split apart, below.
  // The same holds for rows that end so close to 2^32 that an offset of a byte
  // after them does not fit the 32 bit positions of the fast walks.
  const uint64_t end_of_readable_bytes =
      std::min<uint64_t>(bytes_size, std::numeric_limits<uint32_t>::max());
  size_t rows_with_readable_tail = num_rows;
  while (rows_with_readable_tail > 0 &&
         uint64_t{offsets[rows_with_readable_tail]} + kReadableTailBytes >
             end_of_readable_bytes) {
    --rows_with_readable_tail;
  }
  const RowQueue rows{offsets, rows_with_readable_tail, entries, token_counts};
  if (!narrow_table_.empty()) {
    const Trie<NarrowWord> trie{narrow_table_.data(), token_of_base_.data(),
                                token_lengths_.data(),
                                NarrowWord::Make(root_base_, 0, kNotANode)};
    // The vector walk keeps offsets as signed 32 bit numbers.
    const bool can_use_vector_walk =
        vector_walk_ != kScalarWalk && num_rows > 0 &&
        uint64_t{offsets[num_rows]} + kReadableTailBytes < (uint64_t{1} << 31);
    if (can_use_vector_walk) {
      kVectorWalks[vector_walk_].split_rows(trie, bytes, rows);
    } else {
      SplitRowsScalar(trie, bytes, rows);
    }
    for (size_t row = rows_with_readable_tail; row < num_rows; ++row) {
      token_counts[row] = SplitChecked(trie, bytes, offsets[row], offsets[row + 1],
                                       entries + (offsets[row] - offsets[0]));
    }
  } else {
    const Trie<WideWord> trie{wide_table_.data(), token_of_base_.data(),
                              token_lengths_.data(),
                              WideWord::Make(root_base_, 0, kNotANode)};
    SplitRowsScalar(trie, bytes, rows);
    for (size_t row = rows_with_readable_tail; row < num_rows; ++row) {
      token_counts[row] = SplitChecked(trie, bytes, offsets[row], offsets[row + 1],
                                       entries + (offsets[row] - offsets[0]));
    }
  }
  return token_of_base_.data();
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
      token_ids[row_start + i] = token_of_entry[entries[row_start + i]];
    }
  }
}

}  // namespace parquet::symbol_table
#endif  // HWY_ONCE
