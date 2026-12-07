#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ereader {
namespace kitten {

struct WordTokenRange {
    uint16_t tok_start = 0; /* Index into returned token_ids (including leading 0) */
    uint16_t tok_end   = 0; /* Exclusive end index */
};

class KittenG2P {
public:
    bool load(const std::string &g2p_path);
    bool is_loaded() const { return count_ > 0; }
    uint32_t word_count() const { return count_; }

    /*
     * Convert English text into Kitten-TTS-2 Pico token IDs:
     *   [0, ...phoneme/punctuation IDs..., 10, 0]
     * Also returns per-whitespace-word [tok_start, tok_end) ranges so the
     * 40 Hz neural duration predictor maps directly to word-by-word karaoke!
     */
    void text_to_tokens(const std::string &text,
                        std::vector<int> &out_tokens,
                        std::vector<WordTokenRange> &out_word_ranges) const;

private:
    uint32_t count_ = 0;
    std::vector<uint32_t> offsets_;
    std::vector<uint8_t>  pool_;

    bool lookup_exact(const std::string &lower_word, std::vector<uint8_t> &out_ids) const;
    void lookup_word(const std::string &word, std::vector<uint8_t> &out_ids) const;
    static void fallback_rules(const std::string &lower_word, std::vector<uint8_t> &out_ids);
    static void expand_number(const std::string &digits, std::vector<std::string> &words);
};

} /* namespace kitten */
} /* namespace ereader */
