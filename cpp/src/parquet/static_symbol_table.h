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


// The static symbol table encoding of BYTE_ARRAY values.
//
// A symbol is a byte string of 1 to 16 bytes. A symbol table is a list of symbols.
// A value is stored as a list of codes; each code is the position of a symbol in the
// table, and the value is the concatenation of these symbols. One table serves all
// data pages of a column chunk and is stored in its own page (SYMBOL_TABLE_PAGE).
//
// FSST and OnPair are two ways to choose the symbols ("to train the table"). Both
// produce the same layout, so a reader does not need to know which one was used.
//
// Table page body: the symbols in strictly ascending byte order, encoded with
// DELTA_BYTE_ARRAY. The code of a symbol is its rank in that order.
//
// The code width is given by the SymbolTableType of the table page:
//   - FSST (8 bits): at most 255 symbols. A value is a list of bytes. The byte 255 is
//     the escape code: the next byte is appended to the output as it is.
//   - FSST_12 (12 bits): at most 4096 symbols. Two codes c0, c1 are stored in 3 bytes
//     as the little endian number c0 | (c1 << 12). When a value has an odd number of
//     codes, the last code is stored as a little endian uint16. Packing starts again
//     with every value.
//   - FSST_16 (16 bits): at most 65536 symbols. A code is a little endian uint16.
// The 12 and 16 bit widths have no escape code. Their table holds a symbol of one
// byte for every byte value that occurs in the data.
//
// Data page body:
//   offset_encoding      1 byte, a FsstOffsetEncoding value
//   num_values           int32, little endian
//   offset_array_length  int32, little endian, the byte length of the offset array
//   offset array         one end offset per value, counted in bytes from the start of
//                        the code bytes; PLAIN (int32) or DELTA_BINARY_PACKED
//   code bytes
// Value i takes the code bytes from end_offset[i - 1] (0 for the first value) up to
// end_offset[i]. Every value starts on a byte boundary, so one value can be decoded
// without decoding the values before it.
//
// A writer must split a value greedily: at every position it takes the longest
// symbol of the table that matches the bytes that follow.
//
// The layout follows the draft "Parquet FSST encoding" document and the recommendations
// of the Parquet sync of 14 December 2026. It is not final.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "arrow/buffer.h"
#include "arrow/memory_pool.h"
#include "parquet/platform.h"
#include "parquet/types.h"

namespace parquet::symbol_table {

class GreedyTokenizer;

/// The longest symbol a table may hold, in bytes.
constexpr size_t kMaxSymbolLength = 16;

/// The byte that marks a literal byte in a value with 8 bit codes.
constexpr uint8_t kEscapeCode = 255;
/// The longest symbol the trainers build unless told otherwise. The layout allows
/// 16 bytes. With 15, a reader can keep a symbol and its length in 16 bytes, which
/// halves its lookup table against 16 byte symbols and costs next to no compression.
constexpr int32_t kDefaultMaxSymbolLength = 15;

/// The algorithm that chooses the symbols of a table, and the width of its codes.
enum class TrainerType {
  kFsst8,     // FSST as published (the vendored reference library), 8 bit codes.
  kFsst12,    // The FSST algorithm with up to 4096 symbols.
  kFsst16,    // The FSST algorithm with up to 65536 symbols.
  kOnPair12,  // OnPair with up to 4096 symbols.
  kOnPair16,  // OnPair with up to 65536 symbols.
};

/// How a column chunk trains its symbol table.
struct PARQUET_EXPORT SymbolTableOptions {
  TrainerType trainer = TrainerType::kFsst8;
  /// The longest symbol kFsst12 and kFsst16 may build, from 2 to 16 bytes. kFsst8
  /// always stops at 8 bytes and the OnPair trainers at 16.
  int32_t fsst_max_symbol_length = kDefaultMaxSymbolLength;
  /// The longest symbol the OnPair trainers may build, in bytes, from 2 to 16.
  int32_t onpair_max_symbol_length = kDefaultMaxSymbolLength;
  /// The writer holds back the first data pages of a column chunk until they have
  /// this many value bytes, and trains the table on them. A chunk with fewer bytes
  /// trains on all of its values.
  int64_t training_data_bytes = int64_t{8} << 20;
  /// Not 0: a column chunk that is written with a dictionary stores the dictionary
  /// values in the layout of a data page with a symbol table, and trains the table on
  /// them. Its dictionary may grow to this many value bytes instead of the dictionary
  /// page size limit of the writer, as long as the dictionary is expected to save
  /// space. 0: the dictionary page is PLAIN and keeps the limit of the writer.
  ///
  /// Off by default: the draft of the Parquet symbol table encodings leaves a
  /// dictionary page with a symbol table to a later change of the format.
  int64_t dictionary_value_bytes_limit = 0;

  bool operator==(const SymbolTableOptions& other) const {
    return trainer == other.trainer &&
           fsst_max_symbol_length == other.fsst_max_symbol_length &&
           onpair_max_symbol_length == other.onpair_max_symbol_length &&
           training_data_bytes == other.training_data_bytes &&
           dictionary_value_bytes_limit == other.dictionary_value_bytes_limit;
  }
  bool operator!=(const SymbolTableOptions& other) const { return !(*this == other); }
};

/// The page type value that belongs to the code width of a trainer.
PARQUET_EXPORT SymbolTableType::type SymbolTableTypeOf(TrainerType trainer);

/// A trained symbol table that can encode values. Not changed after construction, so
/// several threads may encode with it.
class PARQUET_EXPORT StaticSymbolTable {
 public:
  ~StaticSymbolTable();

  /// Trains a table on rows. Row i is bytes[offsets[i]..offsets[i + 1]); `offsets`
  /// has num_rows + 1 entries and starts at 0. Zero rows give a valid table.
  static std::shared_ptr<StaticSymbolTable> Train(const SymbolTableOptions& options,
                                                  const uint8_t* bytes,
                                                  const uint32_t* offsets,
                                                  size_t num_rows);

  /// Builds a table from symbols in any order. Equal symbols are stored once. Throws
  /// ParquetException when a symbol is empty or too long, when there are too many
  /// symbols for the code width, or when a 12 or 16 bit table misses a byte value.
  static std::shared_ptr<StaticSymbolTable> FromSymbols(SymbolTableType::type type,
                                                        std::vector<std::string> symbols);

  SymbolTableType::type type() const { return type_; }

  /// The symbols in ascending byte order. The index of a symbol is its code.
  const std::vector<std::string>& symbols() const { return symbols_; }

  /// The body of the symbol table page.
  std::shared_ptr<::arrow::Buffer> Serialize(::arrow::MemoryPool* pool) const;

  /// Encodes rows (given as for Train) into code bytes. Appends one end offset per
  /// row to `end_offsets` and the code bytes to `code_bytes`; both must be empty.
  /// Returns false, with unspecified output, when the code bytes would be longer
  /// than `max_code_bytes`: the caller then stores the page in another encoding.
  bool EncodeRows(const uint8_t* bytes, const uint32_t* offsets, size_t num_rows,
                  size_t max_code_bytes, std::vector<int32_t>* end_offsets,
                  std::vector<uint8_t>* code_bytes) const;

 private:
  StaticSymbolTable(SymbolTableType::type type, std::vector<std::string> symbols);

  /// Returns the tokenizer, and builds it on the first call. A reader never
  /// encodes, so it does not pay for the tokenizer.
  const GreedyTokenizer& tokenizer() const;

  SymbolTableType::type type_;
  std::vector<std::string> symbols_;
  /// Only for 8 bit tables: the bytes that have no symbol, in ascending order.
  /// The tokenizer has the token id symbols_.size() + i for escaped_bytes_[i].
  std::vector<uint8_t> escaped_bytes_;
  /// Splits values into symbols. Its token ids are the codes; for 8 bit tables the
  /// ids from symbols_.size() on are the escaped bytes. Built by tokenizer().
  mutable std::unique_ptr<GreedyTokenizer> tokenizer_;
  /// Makes concurrent first calls of tokenizer() build it once.
  mutable std::once_flag tokenizer_once_;
};

}  // namespace parquet::symbol_table
