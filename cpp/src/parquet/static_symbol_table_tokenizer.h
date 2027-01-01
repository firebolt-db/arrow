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
// - A trie walk without a second pass. The tokens are stored in a trie: a tree
//   with one node for every string that starts a token. Finding the longest token
//   is a walk from the root, one node per input byte, until the current node has
//   no child for the next byte. Every node knows the longest token on the way to
//   it and how many bytes the walk is past the end of that token. So when the
//   walk ends, the token and the start of the next token are known at once.
// - One table lookup per byte. The trie is a "double array": all nodes share one
//   table. A node has a number, its "base", and its child for the byte x is the
//   table entry base + x. The entry holds the byte that leads to it, so a lookup
//   that lands on the entry of another node is recognised. Every node has a base
//   of its own, also a node without children, so the base alone says which node a
//   walk is in.
// - Many rows at once. One step of a walk is a table lookup whose address depends
//   on the step before, so a single walk is limited by the time of one lookup. The
//   tokenizer walks several rows in turn (each such row is a "lane"), so that the
//   lookups of different rows overlap. Where the processor has a gather
//   instruction (AVX2, AVX-512, SVE), four vectors of rows are walked, which are
//   16 to 64 rows (the "vector walk"). Else 5 rows, or 8 on ARM, are walked with
//   plain instructions (the "scalar walk"). Both give the same tokens.
// - One source for all processors. The vector walk is written with the Highway
//   library (github.com/google/highway), which maps its operations to the
//   instructions of each instruction set. The instruction set is picked at run
//   time, for the processor.
// - No branch per byte. Whether a token ends at a byte is as hard to predict as
//   the input. A step does the same work either way: it writes the entry of the
//   token in every step, and keeps it only if the token ended.
// - No check of the row end per byte. A walk only looks at the end of its row
//   when a token ends. A last token that took bytes after its row is split again,
//   this time up to the end of the row.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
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
  /// that every string can be split. Throws ParquetException otherwise. If two
  /// tokens have the same bytes, the one with the higher id is used.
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
  /// Returns the table that gives the token id of an entry: id = table[entry]. The
  /// table belongs to the tokenizer. (An entry is the base of the trie node where
  /// the token ended.)
  const uint16_t* TokenizeIntoEntries(const uint8_t* bytes, size_t bytes_size,
                                      const uint32_t* offsets, size_t num_rows,
                                      uint32_t* entries, uint32_t* token_counts) const;

  /// For tests: the names of the walks that this tokenizer can use on this
  /// processor. "scalar" is always one. The others are the vector walks, named
  /// after their instruction set, for example "AVX3" and "AVX2": a processor has
  /// the older sets too, and only a test runs the vector walk of an older set.
  /// A token set whose trie is too large for the vector walk has only "scalar".
  std::vector<std::string> WalksForTesting() const;

  /// For tests: the name of the walk that this tokenizer uses.
  std::string WalkForTesting() const;

  /// For tests: makes every later call of this tokenizer use the walk `name`, one
  /// of WalksForTesting(). Throws ParquetException for another name.
  void UseWalkForTesting(const std::string& name);

 private:
  /// Builds the tokenizer with the given walk: an index in kVectorWalks of the .cc
  /// file, or -1 for the scalar walk.
  GreedyTokenizer(const std::vector<std::string_view>& tokens, int vector_walk);

  /// The walk that a new tokenizer uses: the index in kVectorWalks of the fastest
  /// vector walk of the processor, or -1 for the scalar walk if there is none.
  ///
  /// The first call checks the vector walk: it splits a fixed input with it and
  /// with the scalar walk. If the results differ, it logs a warning and every
  /// tokenizer of the process uses the scalar walk. This guards against a
  /// processor or a compiler that the tests did not run on.
  static int CheckedVectorWalkOfProcessor();

  /// The trie as a table of 32 bit words; see NarrowWord in the .cc file. Empty
  /// when the trie is too large for such words.
  std::vector<uint32_t> narrow_table_;
  /// The trie as a table of 64 bit words (WideWord), only filled when
  /// narrow_table_ is empty. Only the scalar walk reads it.
  std::vector<uint64_t> wide_table_;
  /// By base: the id of the longest token on the way to the node.
  std::vector<uint16_t> token_of_base_;
  /// The length in bytes of every token, by id.
  std::vector<uint8_t> token_lengths_;
  /// The base of the root of the trie.
  uint32_t root_base_ = 0;
  /// The vector walk that splits the rows, as an index in kVectorWalks of the .cc
  /// file, or -1 for the scalar walk. Always -1 when narrow_table_ is empty. Only
  /// UseWalkForTesting() changes it after the constructor.
  int vector_walk_ = -1;
};

}  // namespace parquet::symbol_table
