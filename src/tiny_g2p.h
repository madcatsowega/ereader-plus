#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ereader {
namespace tiny {

struct WordTokenSpan {
    int word_index = 0;     // 0-based index into spoken words
    int token_start = 0;    // inclusive index in blank-interleaved sequence
    int token_end = 0;      // exclusive index in blank-interleaved sequence
};

struct PhonemeSeq {
    std::vector<int32_t> phone_ids;
    std::vector<int32_t> tone_ids;
    std::vector<int32_t> lang_ids;
    std::vector<WordTokenSpan> word_spans;
};

class TinyG2P {
public:
    bool load(const std::string &path);
    bool is_loaded() const { return !offsets_.empty(); }

    /* Convert English text to blank-interleaved TinyTTS token IDs + word spans */
    PhonemeSeq phonemize(const std::string &text) const;

private:
    struct CodePair { uint8_t sym_id; uint8_t tone_id; };

    bool lookup_word(const std::string &upper,
                     std::vector<uint8_t> &out_syms,
                     std::vector<uint8_t> &out_tones) const;
    void fallback_oov(const std::string &lower,
                      std::vector<uint8_t> &out_syms,
                      std::vector<uint8_t> &out_tones) const;

    std::vector<CodePair> table_;
    std::vector<uint32_t> offsets_;
    std::vector<uint8_t> blob_;
};

} // namespace tiny
} // namespace ereader
