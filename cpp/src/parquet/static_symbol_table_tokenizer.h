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

// GreedyTokenizer splits byte strings into the tokens of a fixed token set: at
// every position it takes the longest token that the next bytes start with. The
// encoder of the static symbol table encoding (static_symbol_table.h) uses it to
// turn values into codes.
//
// How it works:
// - The tokens are stored in a trie: a tree with one node for every string that
//   starts a token. The children of a node are indexed by the next byte. Every
//   node knows the longest token on the way from the root to it.
// - To find a token, the tokenizer walks down the trie with the next bytes until
//   there is no child, and takes the longest token the last node knows.
// - Several rows are tokenized at the same time, one trie step per row in turn
//   (each such row is a "lane"). The steps of different rows do not depend on each
//   other, so the processor works on them in parallel. A step has no branch that
//   depends on the data, because the processor could not predict it.
//
// On x86-64 processors with AVX2 there is a second form of the same walk that
// steps 32 rows at once with vector instructions (see TokenizeRowsWithAvx2). How
// fast it is depends on how fast the processor reads many table entries with one
// "gather" instruction. It is used whenever the processor has AVX2: measured, it
// is faster than the plain form on Raptor Lake for every code width (1.05 to 1.25
// times) and on Ice Lake server processors for tables with 12 and 16 bit codes
// (1.3 to 1.6 times). Both forms give the same tokens.
//
// The trie is a "double array": all nodes live in one array of slots, and the
// child of a node for byte c is the slot at index base + c, where base is a number
// chosen per node so that the children of different nodes do not collide.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "parquet/platform.h"

namespace parquet::symbol_table {

class PARQUET_EXPORT GreedyTokenizer {
 public:
  /// The largest token length in bytes.
  static constexpr size_t kMaxTokenLength = 16;

  /// `tokens[i]` holds the bytes of the token with id i. There are at most 65536
  /// tokens of 1 to kMaxTokenLength bytes, and every byte value is a token, so
  /// that every string can be split. Throws ParquetException otherwise.
  explicit GreedyTokenizer(const std::vector<std::string_view>& tokens);

  /// Splits `num_rows` rows into tokens. Row r is the bytes
  /// bytes[offsets[r]..offsets[r + 1]); `bytes_size` is the size of `bytes`.
  ///
  /// The ids of the tokens of row r are written to `token_ids`, starting at index
  /// offsets[r] - offsets[0], and their count to token_counts[r]. A row has at most
  /// as many tokens as bytes, so `token_ids` needs room for
  /// offsets[num_rows] - offsets[0] ids. The entries after the tokens of a row, up
  /// to the first token of the next row, are not defined.
  ///
  /// Throws ParquetException when the offsets do not ascend or end after
  /// `bytes_size`.
  void Tokenize(const uint8_t* bytes, size_t bytes_size, const uint32_t* offsets,
                size_t num_rows, uint16_t* token_ids, uint32_t* token_counts) const;

  /// The same split as Tokenize(), in the form that is cheapest to produce: the
  /// entries of row r are written to `entries` from index offsets[r] - offsets[0]
  /// on, token_counts[r] of them; `entries` needs room for one entry per row byte.
  ///
  /// Returns how to read an entry. nullptr: an entry is a token id. Otherwise a
  /// table that gives the token id of an entry: id = table[entry]. The table
  /// belongs to the tokenizer. Which of the two a call returns can differ from
  /// call to call.
  const uint16_t* TokenizeIntoEntries(const uint8_t* bytes, size_t bytes_size,
                                      const uint32_t* offsets, size_t num_rows,
                                      uint32_t* entries, uint32_t* token_counts) const;

  /// For tests: makes every later call use the AVX2 form (also for few rows) or
  /// the plain form, instead of the form that was measured as faster. Returns
  /// false, and changes nothing, when the AVX2 form is asked for but cannot be
  /// used on this processor or for this token set.
  bool UseOnlyOneFormForTesting(bool use_avx2_form);

 private:
  /// The state of one row that is being tokenized.
  struct Lane;

  /// Tokenizes rows that have enough readable bytes after their last byte for
  /// every form (kReadableTailBytes in the .cc file), with the form that is
  /// fastest on this processor. `first_row_bytes` points to the first byte of the
  /// first row, and `offsets`, `entries` and `token_counts` to the entries of
  /// the first row. Returns what TokenizeIntoEntries() returns.
  const uint16_t* TokenizeRowsWithFastestForm(const uint8_t* first_row_bytes,
                                              const uint32_t* offsets, size_t num_rows,
                                              uint32_t* entries,
                                              uint32_t* token_counts) const;

  /// The plain form: tokenizes such rows without vector instructions. Writes
  /// token ids as entries.
  void TokenizeRowsWithReadableTail(const uint8_t* first_row_bytes,
                                    const uint32_t* offsets, size_t num_rows,
                                    uint32_t* token_ids, uint32_t* token_counts) const;

  /// The same as TokenizeRowsWithReadableTail, with AVX2 instructions, but writes
  /// as entries the slot index of the node where each token ends; token_of_slot_
  /// gives its token id. Only called when transitions_ is filled and the
  /// processor has AVX2.
  void TokenizeRowsWithAvx2(const uint8_t* first_row_bytes, const uint32_t* offsets,
                            size_t num_rows, uint32_t* slot_indexes,
                            uint32_t* token_counts) const;

  /// Walks the row bytes [position, row_end) from the node (`transition`, `slot`)
  /// without vector instructions, and appends the slot index of the node where
  /// each token ends to `slot_indexes`. Returns the number of tokens. Part of the
  /// AVX2 form.
  uint32_t SplitRestOfRowIntoSlots(const uint8_t* row_bytes, uint32_t position,
                                   uint32_t row_end, uint32_t transition, uint32_t slot,
                                   uint32_t* slot_indexes) const;

  /// Called when the last token written for the row of `lane` ends at or after the
  /// end of the row. Replaces a token that took bytes of the next row, and writes
  /// the token count of the row.
  void FinishRow(Lane* lane, uint32_t* token_counts) const;

  /// The trie nodes; see the layout of a slot in the .cc file. Slot 0 is not a
  /// node, and the last 256 slots are unused, so that base + byte is always a
  /// valid index.
  std::vector<uint64_t> slots_;
  /// The slot contents of the 256 nodes of depth 1, by their byte. A copy, so that
  /// the start of a token costs one read of a small array.
  uint64_t first_byte_slots_[256];
  /// The length in bytes of every token, by id.
  std::vector<uint8_t> token_lengths_;

  /// For the AVX2 form: the trie with 32 bit slots, at the same indexes as slots_;
  /// see the layout in the .cc file. Empty when the trie has too many slots for
  /// that layout, or on other processors: then only the plain form is used.
  std::vector<uint32_t> transitions_;
  /// For the AVX2 form: the id of the longest token on the way to each slot.
  std::vector<uint16_t> token_of_slot_;
  /// Which form Tokenize() uses; a value of FormChoice in the .cc file. Set by the
  /// constructor: the AVX2 form when the processor has AVX2 and the trie fits its
  /// layout, else the plain form. Only UseOnlyOneFormForTesting() changes it later.
  int form_choice_ = 1;
  /// For the AVX2 form: the base of the root, which is also the transition entry
  /// of a lane that starts a token.
  uint32_t root_base_ = 0;
};

}  // namespace parquet::symbol_table
