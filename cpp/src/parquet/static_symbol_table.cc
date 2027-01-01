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


#include "parquet/static_symbol_table.h"
#include "parquet/static_symbol_table_tokenizer.h"

#include <algorithm>
#include <cstdlib>
#include <array>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>

#include "arrow/util/endian.h"
#include "arrow/util/ubsan.h"
#include "arrow/vendored/fsst/fsst.h"
#include "parquet/encoding.h"
#include "parquet/exception.h"
#include "parquet/onpair/fsst16.h"
#include "parquet/onpair/onpair.h"

namespace parquet::symbol_table {

namespace {

/// The largest number of symbols a table of this code width can hold.
size_t MaxSymbolCount(SymbolTableType::type type) {
  switch (type) {
    case SymbolTableType::FSST:
      // Code 255 is the escape code.
      return 255;
    case SymbolTableType::FSST_12:
      return 4096;
    case SymbolTableType::FSST_16:
      return 65536;
    default:
      throw ParquetException("Unknown symbol table type");
  }
}

/// The symbols of a table trained by the vendored FSST reference library.
std::vector<std::string> TrainFsst8(const uint8_t* bytes, const uint32_t* offsets,
                                    size_t num_rows) {
  if (num_rows == 0 || offsets[num_rows] == 0) {
    return {};
  }
  std::vector<size_t> row_lengths(num_rows);
  std::vector<const unsigned char*> row_pointers(num_rows);
  for (size_t row = 0; row < num_rows; ++row) {
    row_lengths[row] = offsets[row + 1] - offsets[row];
    row_pointers[row] = bytes + offsets[row];
  }
  fsst_encoder_t* encoder =
      fsst_create(num_rows, row_lengths.data(), row_pointers.data(), /*zeroTerminated=*/0);
  if (encoder == nullptr) {
    throw ParquetException("FSST failed to train a symbol table");
  }
  const fsst_decoder_t decoder = fsst_decoder(encoder);
  // The library does not tell the number of symbols directly. Byte 1 of its own
  // serialized form holds it.
  std::array<unsigned char, FSST_MAXHEADER> exported_table{};
  const unsigned int exported_size = fsst_export(encoder, exported_table.data());
  fsst_destroy(encoder);
  if (exported_size < 17) {
    throw ParquetException("FSST produced an invalid symbol table");
  }
  const size_t symbol_count = exported_table[1];
  std::vector<std::string> symbols;
  symbols.reserve(symbol_count);
  for (size_t code = 0; code < symbol_count; ++code) {
    const uint64_t symbol_bytes = ::arrow::bit_util::FromLittleEndian(
        static_cast<uint64_t>(decoder.symbol[code]));
    symbols.emplace_back(reinterpret_cast<const char*>(&symbol_bytes), decoder.len[code]);
  }
  return symbols;
}

/// How the FSST trainer for wide codes differs from the reference FSST, whose numbers
/// are chosen for 255 symbols. With them a table of 65536 codes stays mostly empty
/// (a third of the codes used on a column of URLs): the reference reads 16 KiB, drops
/// every symbol seen fewer than 5 times in that sample, and runs 5 rounds, in each
/// of which a symbol can grow by one pair. The numbers here are measured on URL and
/// title columns: more rounds or a lower count did not compress better.
///
/// The bytes of values the trainer reads for every code of the table, and the most it
/// reads. 12 bit codes read 4 MiB and 16 bit codes 16 MiB. Training time grows with
/// the sample, and a table of 4096 codes is full after 4 MiB.
constexpr size_t kWideFsstTrainingBytesPerCode = 1024;
constexpr size_t kWideFsstMaxTrainingBytes = size_t{16} << 20;
/// A symbol must be seen this often in the sample to stay in the table.
constexpr uint64_t kWideFsstMinCount = 2;
/// Gives 9 rounds: each reads 15/128 of the sample more than the one before.
constexpr size_t kWideFsstSampleFractionStep = 15;

/// The symbols of a table trained by the FSST algorithm with codes wider than 8
/// bits. Always holds the 256 symbols of one byte.
std::vector<std::string> TrainWideFsst(const SymbolTableOptions& options,
                                       size_t max_symbol_count, const uint8_t* bytes,
                                       const uint32_t* offsets, size_t num_rows) {
  fsst16::Config config;
  config.max_symbol_len = options.fsst_max_symbol_length;
  config.max_symbols = max_symbol_count;
  config.sample_target =
      std::min(max_symbol_count * kWideFsstTrainingBytesPerCode, kWideFsstMaxTrainingBytes);
  config.min_count_in_full_sample = kWideFsstMinCount;
  config.sample_fraction_step = kWideFsstSampleFractionStep;
  const fsst16::Tokens tokens = fsst16::Train(bytes, offsets, num_rows, config);
  std::vector<std::string> symbols;
  symbols.reserve(tokens.num_tokens());
  for (size_t token = 0; token < tokens.num_tokens(); ++token) {
    symbols.emplace_back(
        reinterpret_cast<const char*>(tokens.bytes.data() + tokens.offsets[token]),
        tokens.offsets[token + 1] - tokens.offsets[token]);
  }
  return symbols;
}

/// The bytes of values that the OnPair trainer reads.
constexpr int64_t kOnPairTrainingBytes = int64_t{16} << 20;

/// How many bytes of rows EncodeRows tokenizes at a time, unless a single row is
/// longer. The token ids of a chunk take twice as many bytes, and both fit the
/// second level cache.
constexpr size_t kEncodeChunkBytes = size_t{64} << 10;

/// The tokens of a chunk of rows, as GreedyTokenizer::TokenizeIntoEntries() writes
/// them: the entries of row i start at entries[offsets[i] - offsets[0]].
struct ChunkOfEntries {
  const uint32_t* entries;
  const uint32_t* offsets;
  const uint32_t* token_counts;
  size_t row_count;
};

/// Writes the code bytes of the rows of a chunk to `out`, which has room for 2
/// bytes per token, and the end offset of every row to `end_offsets`; the offsets
/// count from `code_bytes_before`, the code bytes of the rows before the chunk.
/// `token_of(entry)` gives the token id of an entry. Token ids from `symbol_count`
/// on stand for the bytes `escaped_bytes`, which only a table with 8 bit codes has.
/// Returns the number of bytes written.
template <typename TokenOfEntry>
size_t WriteCodesOfChunk(SymbolTableType::type type, const ChunkOfEntries& chunk,
                         TokenOfEntry token_of, size_t symbol_count,
                         const uint8_t* escaped_bytes, size_t code_bytes_before,
                         uint8_t* out, int32_t* end_offsets) {
  const uint8_t* const out_start = out;
  for (size_t i = 0; i < chunk.row_count; ++i) {
    const uint32_t* const row_entries =
        chunk.entries + (chunk.offsets[i] - chunk.offsets[0]);
    const size_t code_count = chunk.token_counts[i];
    switch (type) {
      case SymbolTableType::FSST:
        for (size_t k = 0; k < code_count; ++k) {
          const uint16_t token = token_of(row_entries[k]);
          if (token < symbol_count) {
            *out++ = static_cast<uint8_t>(token);
          } else {
            *out++ = kEscapeCode;
            *out++ = escaped_bytes[token - symbol_count];
          }
        }
        break;
      case SymbolTableType::FSST_12: {
        // Two codes in 3 bytes, and a last single code in 2 bytes.
        size_t k = 0;
        for (; k + 2 <= code_count; k += 2) {
          const uint32_t code_pair =
              token_of(row_entries[k]) |
              (static_cast<uint32_t>(token_of(row_entries[k + 1])) << 12);
          out[0] = static_cast<uint8_t>(code_pair);
          out[1] = static_cast<uint8_t>(code_pair >> 8);
          out[2] = static_cast<uint8_t>(code_pair >> 16);
          out += 3;
        }
        if (k < code_count) {
          const uint16_t token = token_of(row_entries[k]);
          out[0] = static_cast<uint8_t>(token);
          out[1] = static_cast<uint8_t>(token >> 8);
          out += 2;
        }
        break;
      }
      case SymbolTableType::FSST_16:
        for (size_t k = 0; k < code_count; ++k) {
          const uint16_t token = token_of(row_entries[k]);
          out[0] = static_cast<uint8_t>(token);
          out[1] = static_cast<uint8_t>(token >> 8);
          out += 2;
        }
        break;
      default:
        throw ParquetException("Unknown symbol table type");
    }
    end_offsets[i] = static_cast<int32_t>(code_bytes_before + (out - out_start));
  }
  return static_cast<size_t>(out - out_start);
}

/// The symbols of a table trained by OnPair. Always holds the 256 symbols of one byte.
std::vector<std::string> TrainOnPair(const SymbolTableOptions& options,
                                     uint8_t code_width_bits, const uint8_t* bytes,
                                     const uint32_t* offsets, size_t num_rows) {
  onpair::Config config;
  config.max_dict_bits = code_width_bits;
  config.max_token_len = static_cast<size_t>(options.onpair_max_symbol_length);
  // OnPair trains on rows picked at random from all rows it is given. About 16 MiB of
  // them are enough for a table of this size, and more would only make training slower.
  const double value_bytes = num_rows == 0 ? 0.0 : static_cast<double>(offsets[num_rows]);
  config.sample_fraction = std::min(1.0, static_cast<double>(kOnPairTrainingBytes) / std::max(value_bytes, 1.0));
  const onpair::Column column =
      onpair::Compress(bytes, num_rows == 0 ? 0 : offsets[num_rows], offsets, num_rows, config);
  std::vector<std::string> symbols;
  symbols.reserve(column.dict.num_tokens());
  for (size_t token = 0; token < column.dict.num_tokens(); ++token) {
    const auto token_id = static_cast<onpair::Token>(token);
    symbols.emplace_back(reinterpret_cast<const char*>(column.dict.token_ptr(token_id)),
                         column.dict.token_len(token_id));
  }
  return symbols;
}

/// Compares byte strings as unsigned bytes, the order of the symbol table page.
bool IsLessInByteOrder(const std::string& left, const std::string& right) {
  const size_t common_length = std::min(left.size(), right.size());
  const int order = std::memcmp(left.data(), right.data(), common_length);
  return order != 0 ? order < 0 : left.size() < right.size();
}

}  // namespace

SymbolTableType::type SymbolTableTypeOf(TrainerType trainer) {
  switch (trainer) {
    case TrainerType::kFsst8:
      return SymbolTableType::FSST;
    case TrainerType::kFsst12:
    case TrainerType::kOnPair12:
      return SymbolTableType::FSST_12;
    case TrainerType::kFsst16:
    case TrainerType::kOnPair16:
      return SymbolTableType::FSST_16;
  }
  throw ParquetException("Unknown symbol table trainer");
}

StaticSymbolTable::~StaticSymbolTable() = default;

StaticSymbolTable::StaticSymbolTable(SymbolTableType::type type,
                                     std::vector<std::string> symbols)
    : type_(type), symbols_(std::move(symbols)) {
  std::array<bool, 256> is_byte_a_symbol{};
  for (const std::string& symbol : symbols_) {
    if (symbol.size() == 1) {
      is_byte_a_symbol[static_cast<uint8_t>(symbol[0])] = true;
    }
  }
  // The tokenizer needs a token for every byte, or it cannot split all inputs. The
  // bytes without a symbol get token ids after the symbols; EncodeRows writes them
  // as an escape code and the byte.
  for (int byte = 0; byte < 256; ++byte) {
    if (!is_byte_a_symbol[byte]) {
      if (type_ != SymbolTableType::FSST) {
        throw ParquetException(
            "A symbol table with 12 or 16 bit codes needs a symbol for every byte value");
      }
      escaped_bytes_.push_back(static_cast<uint8_t>(byte));
    }
  }
}

const GreedyTokenizer& StaticSymbolTable::tokenizer() const {
  std::call_once(tokenizer_once_, [this] {
    std::vector<std::string_view> tokens;
    tokens.reserve(symbols_.size() + escaped_bytes_.size());
    for (const std::string& symbol : symbols_) {
      tokens.emplace_back(symbol);
    }
    for (const uint8_t& byte : escaped_bytes_) {
      tokens.emplace_back(reinterpret_cast<const char*>(&byte), 1);
    }
    tokenizer_ = std::make_unique<GreedyTokenizer>(tokens);
  });
  return *tokenizer_;
}

std::shared_ptr<StaticSymbolTable> StaticSymbolTable::FromSymbols(
    SymbolTableType::type type, std::vector<std::string> symbols) {
  for (const std::string& symbol : symbols) {
    if (symbol.empty() || symbol.size() > kMaxSymbolLength) {
      throw ParquetException("A symbol must have between 1 and 16 bytes");
    }
  }
  std::sort(symbols.begin(), symbols.end(), IsLessInByteOrder);
  symbols.erase(std::unique(symbols.begin(), symbols.end()), symbols.end());
  if (symbols.size() > MaxSymbolCount(type)) {
    throw ParquetException("Too many symbols for the code width of the symbol table");
  }
  return std::shared_ptr<StaticSymbolTable>(
      new StaticSymbolTable(type, std::move(symbols)));
}

std::shared_ptr<StaticSymbolTable> StaticSymbolTable::Train(
    const SymbolTableOptions& options, const uint8_t* bytes, const uint32_t* offsets,
    size_t num_rows) {
  static constexpr uint32_t kNoRowsOffsets[1] = {0};
  if (num_rows == 0) {
    offsets = kNoRowsOffsets;
  }
  if (options.fsst_max_symbol_length < 2 ||
      options.fsst_max_symbol_length > static_cast<int32_t>(kMaxSymbolLength)) {
    throw ParquetException("The longest FSST symbol must have between 2 and 16 bytes");
  }
  if (options.onpair_max_symbol_length < 2 ||
      options.onpair_max_symbol_length > static_cast<int32_t>(kMaxSymbolLength)) {
    throw ParquetException("The longest OnPair symbol must have between 2 and 16 bytes");
  }
  const SymbolTableType::type type = SymbolTableTypeOf(options.trainer);
  std::vector<std::string> symbols;
  switch (options.trainer) {
    case TrainerType::kFsst8:
      symbols = TrainFsst8(bytes, offsets, num_rows);
      break;
    case TrainerType::kFsst12:
    case TrainerType::kFsst16:
      symbols = TrainWideFsst(options, MaxSymbolCount(type), bytes, offsets, num_rows);
      break;
    case TrainerType::kOnPair12:
      symbols = TrainOnPair(options, 12, bytes, offsets, num_rows);
      break;
    case TrainerType::kOnPair16:
      symbols = TrainOnPair(options, 16, bytes, offsets, num_rows);
      break;
  }
  // A table with 12 or 16 bit codes keeps its highest code unused, so that a reader has
  // a code that stands for nothing: it can decode a fixed number of codes per step and
  // fill the positions behind the end of a value with that code. The trainers return
  // their symbols in the order they found them useful, so the last one that is not a
  // single byte is given up.
  if (type != SymbolTableType::FSST && symbols.size() >= MaxSymbolCount(type)) {
    for (size_t i = symbols.size(); i-- > 0;) {
      if (symbols[i].size() > 1) {
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(i));
        break;
      }
    }
  }
  return FromSymbols(type, std::move(symbols));
}

std::shared_ptr<::arrow::Buffer> StaticSymbolTable::Serialize(
    ::arrow::MemoryPool* pool) const {
  auto encoder = MakeTypedEncoder<ByteArrayType>(Encoding::DELTA_BYTE_ARRAY,
                                                 /*use_dictionary=*/false,
                                                 /*descr=*/nullptr, pool);
  std::vector<ByteArray> symbol_values;
  symbol_values.reserve(symbols_.size());
  for (const std::string& symbol : symbols_) {
    symbol_values.emplace_back(static_cast<uint32_t>(symbol.size()),
                               reinterpret_cast<const uint8_t*>(symbol.data()));
  }
  encoder->Put(symbol_values.data(), static_cast<int>(symbol_values.size()));
  return encoder->FlushValues();
}

bool StaticSymbolTable::EncodeRows(const uint8_t* bytes, const uint32_t* offsets,
                                   size_t num_rows, size_t max_code_bytes,
                                   std::vector<int32_t>* end_offsets,
                                   std::vector<uint8_t>* code_bytes) const {
  if (num_rows == 0) {
    return true;
  }
  const GreedyTokenizer& greedy_tokenizer = tokenizer();
  // An end offset is stored as an int32, so the code bytes of a page must fit one.
  max_code_bytes =
      std::min<size_t>(max_code_bytes, std::numeric_limits<int32_t>::max());
  end_offsets->resize(num_rows);
  const size_t bytes_size = offsets[num_rows];
  const size_t symbol_count = symbols_.size();
  // Rough sizes, to grow the vector less often: a symbol covers a few bytes.
  code_bytes->reserve(std::min(max_code_bytes, (bytes_size - offsets[0]) / 2 + 64));

  // The rows are tokenized in chunks, so that the entries of a chunk are still in
  // the processor cache when they are written as code bytes.
  // `entries` holds the tokens of row i of the chunk from index
  // offsets[i] - offsets[chunk_start] on; it has token_counts[i] of them.
  std::vector<uint32_t> entries;
  std::vector<uint32_t> token_counts;
  size_t code_bytes_size = 0;
  for (size_t chunk_start = 0; chunk_start < num_rows;) {
    size_t chunk_end = chunk_start + 1;
    while (chunk_end < num_rows &&
           offsets[chunk_end + 1] - offsets[chunk_start] <= kEncodeChunkBytes) {
      ++chunk_end;
    }
    const size_t chunk_rows = chunk_end - chunk_start;
    const uint32_t* const chunk_offsets = offsets + chunk_start;
    const size_t chunk_bytes = offsets[chunk_end] - offsets[chunk_start];
    if (entries.size() < chunk_bytes) {
      entries.resize(chunk_bytes);
    }
    if (token_counts.size() < chunk_rows) {
      token_counts.resize(chunk_rows);
    }
    const uint16_t* const token_of_entry = greedy_tokenizer.TokenizeIntoEntries(
        bytes, bytes_size, chunk_offsets, chunk_rows, entries.data(),
        token_counts.data());

    // Room for the most code bytes the chunk can have, so that the rows are
    // written through a pointer without a pass that counts first: 2 bytes per
    // token in every code width.
    size_t chunk_token_count = 0;
    for (size_t i = 0; i < chunk_rows; ++i) {
      chunk_token_count += token_counts[i];
    }
    code_bytes->resize(code_bytes_size + chunk_token_count * 2);
    uint8_t* const chunk_out = code_bytes->data() + code_bytes_size;
    int32_t* const chunk_end_offsets = end_offsets->data() + chunk_start;
    const ChunkOfEntries chunk{entries.data(), chunk_offsets, token_counts.data(),
                               chunk_rows};
    size_t chunk_code_bytes;
    if (token_of_entry != nullptr) {
      chunk_code_bytes = WriteCodesOfChunk(
          type_, chunk, [token_of_entry](uint32_t entry) { return token_of_entry[entry]; },
          symbol_count, escaped_bytes_.data(), code_bytes_size, chunk_out,
          chunk_end_offsets);
    } else {
      chunk_code_bytes = WriteCodesOfChunk(
          type_, chunk, [](uint32_t entry) { return static_cast<uint16_t>(entry); },
          symbol_count, escaped_bytes_.data(), code_bytes_size, chunk_out,
          chunk_end_offsets);
    }
    code_bytes_size += chunk_code_bytes;
    if (code_bytes_size > max_code_bytes) {
      return false;
    }
    code_bytes->resize(code_bytes_size);
    chunk_start = chunk_end;
  }
  return true;
}

}  // namespace parquet::symbol_table
