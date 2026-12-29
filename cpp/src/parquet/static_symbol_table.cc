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

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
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

/// The symbols of a table trained by the FSST algorithm with codes wider than 8
/// bits. Always holds the 256 symbols of one byte.
std::vector<std::string> TrainWideFsst(const SymbolTableOptions& options,
                                       size_t max_symbol_count, const uint8_t* bytes,
                                       const uint32_t* offsets, size_t num_rows) {
  fsst16::Config config;
  config.max_symbol_len = options.fsst_max_symbol_length;
  config.max_symbols = max_symbol_count;
  // The reference FSST samples 16 KiB, which is enough for 255 symbols. A larger
  // table needs more text to find its symbols, so the sample grows with the table.
  config.sample_target = max_symbol_count * 64;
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

/// The symbols of a table trained by OnPair. Always holds the 256 symbols of one byte.
std::vector<std::string> TrainOnPair(uint8_t code_width_bits, const uint8_t* bytes,
                                     const uint32_t* offsets, size_t num_rows) {
  onpair::Config config;
  config.max_dict_bits = code_width_bits;
  // The caller already passes a sample of the column chunk, so all of it is used.
  config.sample_fraction = 1.0;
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

struct StaticSymbolTable::Tokenizer {
  explicit Tokenizer(const onpair::CompactDictionary& dictionary)
      : greedy_tokenizer(dictionary) {}

  onpair::DictionaryTokenizer greedy_tokenizer;
  /// Only for 8 bit tables: the byte that the token id symbols_.size() + i stands for.
  std::vector<uint8_t> escaped_bytes;
};

StaticSymbolTable::~StaticSymbolTable() = default;

StaticSymbolTable::StaticSymbolTable(SymbolTableType::type type,
                                     std::vector<std::string> symbols)
    : type_(type), symbols_(std::move(symbols)) {
  onpair::CompactDictionary dictionary;
  dictionary.offsets.push_back(0);
  std::array<bool, 256> is_byte_a_symbol{};
  for (const std::string& symbol : symbols_) {
    dictionary.bytes.insert(dictionary.bytes.end(), symbol.begin(), symbol.end());
    dictionary.offsets.push_back(static_cast<uint32_t>(dictionary.bytes.size()));
    if (symbol.size() == 1) {
      is_byte_a_symbol[static_cast<uint8_t>(symbol[0])] = true;
    }
  }
  // The tokenizer needs a token for every byte, or it cannot split all inputs. The
  // bytes without a symbol get token ids after the symbols; EncodeRows writes them
  // as an escape code and the byte.
  std::vector<uint8_t> escaped_bytes;
  for (int byte = 0; byte < 256; ++byte) {
    if (!is_byte_a_symbol[byte]) {
      if (type_ != SymbolTableType::FSST) {
        throw ParquetException(
            "A symbol table with 12 or 16 bit codes needs a symbol for every byte value");
      }
      escaped_bytes.push_back(static_cast<uint8_t>(byte));
      dictionary.bytes.push_back(static_cast<uint8_t>(byte));
      dictionary.offsets.push_back(static_cast<uint32_t>(dictionary.bytes.size()));
    }
  }
  // The tokenizer reads up to 16 bytes at the start of a token.
  dictionary.bytes.resize(dictionary.bytes.size() + onpair::kMaxTokenSize, 0);
  dictionary.RecomputeMaxTokenLen();
  tokenizer_ = std::make_unique<Tokenizer>(dictionary);
  tokenizer_->escaped_bytes = std::move(escaped_bytes);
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
      symbols = TrainOnPair(12, bytes, offsets, num_rows);
      break;
    case TrainerType::kOnPair16:
      symbols = TrainOnPair(16, bytes, offsets, num_rows);
      break;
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
  // tokens holds the token ids of all rows; row i has the ids
  // tokens[token_offsets[i]..token_offsets[i + 1]).
  std::vector<uint16_t> tokens;
  std::vector<uint32_t> token_offsets;
  tokenizer_->greedy_tokenizer.Tokenize(bytes, offsets[num_rows], offsets, num_rows,
                                        &tokens, &token_offsets);

  // An end offset is stored as an int32, so the code bytes of a page must fit one.
  max_code_bytes =
      std::min<size_t>(max_code_bytes, std::numeric_limits<int32_t>::max());
  end_offsets->resize(num_rows);
  const size_t symbol_count = symbols_.size();
  switch (type_) {
    case SymbolTableType::FSST: {
      size_t escaped_token_count = 0;
      for (uint16_t token : tokens) {
        escaped_token_count += token >= symbol_count;
      }
      if (tokens.size() + escaped_token_count > max_code_bytes) {
        return false;
      }
      code_bytes->resize(tokens.size() + escaped_token_count);
      uint8_t* out = code_bytes->data();
      for (size_t row = 0; row < num_rows; ++row) {
        for (uint32_t i = token_offsets[row]; i < token_offsets[row + 1]; ++i) {
          const uint16_t token = tokens[i];
          if (token < symbol_count) {
            *out++ = static_cast<uint8_t>(token);
          } else {
            *out++ = kEscapeCode;
            *out++ = tokenizer_->escaped_bytes[token - symbol_count];
          }
        }
        (*end_offsets)[row] = static_cast<int32_t>(out - code_bytes->data());
      }
      return true;
    }
    case SymbolTableType::FSST_12: {
      // A row with n codes takes 3 bytes for every pair and 2 bytes for a last
      // single code.
      size_t total_code_bytes = 0;
      for (size_t row = 0; row < num_rows; ++row) {
        const size_t code_count = token_offsets[row + 1] - token_offsets[row];
        total_code_bytes += code_count / 2 * 3 + code_count % 2 * 2;
      }
      if (total_code_bytes > max_code_bytes) {
        return false;
      }
      code_bytes->resize(total_code_bytes);
      uint8_t* out = code_bytes->data();
      for (size_t row = 0; row < num_rows; ++row) {
        uint32_t i = token_offsets[row];
        const uint32_t row_end = token_offsets[row + 1];
        for (; i + 2 <= row_end; i += 2) {
          const uint32_t code_pair = tokens[i] | (static_cast<uint32_t>(tokens[i + 1]) << 12);
          out[0] = static_cast<uint8_t>(code_pair);
          out[1] = static_cast<uint8_t>(code_pair >> 8);
          out[2] = static_cast<uint8_t>(code_pair >> 16);
          out += 3;
        }
        if (i < row_end) {
          out[0] = static_cast<uint8_t>(tokens[i]);
          out[1] = static_cast<uint8_t>(tokens[i] >> 8);
          out += 2;
        }
        (*end_offsets)[row] = static_cast<int32_t>(out - code_bytes->data());
      }
      return true;
    }
    case SymbolTableType::FSST_16: {
      if (tokens.size() * 2 > max_code_bytes) {
        return false;
      }
      code_bytes->resize(tokens.size() * 2);
#if ARROW_LITTLE_ENDIAN
      std::memcpy(code_bytes->data(), tokens.data(), tokens.size() * 2);
#else
      for (size_t i = 0; i < tokens.size(); ++i) {
        (*code_bytes)[2 * i] = static_cast<uint8_t>(tokens[i]);
        (*code_bytes)[2 * i + 1] = static_cast<uint8_t>(tokens[i] >> 8);
      }
#endif
      for (size_t row = 0; row < num_rows; ++row) {
        (*end_offsets)[row] = static_cast<int32_t>(token_offsets[row + 1] * 2);
      }
      return true;
    }
    default:
      throw ParquetException("Unknown symbol table type");
  }
}

}  // namespace parquet::symbol_table
