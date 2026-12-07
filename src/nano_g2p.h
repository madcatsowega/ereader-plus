#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace ereader {
namespace nano {

struct NanoLexicon {
    FILE *fp = nullptr;
    uint32_t n_words = 0;
    uint32_t block_size = 16;
    uint32_t n_blocks = 0;
    uint32_t data_off = 0;
    std::vector<uint32_t> block_offsets; /* ~45 KB in RAM */

    struct PosOverride {
        uint8_t pos_id; /* 1=NOUN, 2=VERB, 3=ADJ, 4=ADV, 5=VBD, 6=VBN, 7=VBP, 8=DT */
        std::vector<uint8_t> phones;
    };
    struct PosEntry {
        std::string word;
        std::vector<PosOverride> overrides;
    };
    std::vector<PosEntry> pos_table; /* ~691 sorted homographs in RAM (~25 KB) */

    NanoLexicon() = default;
    ~NanoLexicon() { close(); }
    NanoLexicon(const NanoLexicon &) = delete;
    NanoLexicon &operator=(const NanoLexicon &) = delete;

    bool load(const std::string &path);
    void close();
    bool is_loaded() const { return fp != nullptr && n_words > 0; }

    bool lookup_word(const std::string &word, std::vector<uint8_t> &out_phones) const;
    bool lookup_pos(const std::string &word, uint8_t tag_id, std::vector<uint8_t> &out_phones) const;
};

class NanoG2P {
public:
    bool load(const std::string &us_lex_path, const std::string &gb_lex_path);
    bool is_loaded() const { return lex_us_.is_loaded(); }
    bool has_british() const { return lex_gb_.is_loaded(); }

    /* Load custom pronunciation overrides ("Word = respelling" or "Word = /kokoro_ipa/") */
    int load_pronunciation_overrides(const std::string &path);
    uint64_t pronunciation_hash() const { return pron_hash_; }

    /* Fast dictionary membership check for Book OOV Name Scanner (does not run OOV fallback) */
    bool is_in_lexicon(const std::string &word, char accent) const;
    std::string get_custom_override(const std::string &word) const;

    /* Convert English text into Kokoro phoneme IDs & Penn Treebank tag IDs
     * (bounded with 0 at both ends, ready for NanoTTS TextSide).
     * accent: 'a' = American English, 'b' = British English.
     * word_end_tok: for each word in text, the index in out_ids of its last phoneme. */
    void phonemize(const std::string &text,
                   char accent,
                   std::vector<uint8_t> &out_ids,
                   std::vector<uint8_t> &out_tags,
                   std::vector<int> *word_end_tok = nullptr) const;

private:
    NanoLexicon lex_us_;
    NanoLexicon lex_gb_;
    std::unordered_map<std::string, std::string> custom_overrides_;
    uint64_t pron_hash_ = 0;

    bool lookup_single(const NanoLexicon &lex,
                       const std::string &word,
                       uint8_t tag_id,
                       char accent,
                       std::vector<uint8_t> &out) const;
    void phonemize_word(const NanoLexicon &lex,
                        const std::string &raw,
                        uint8_t tag_id,
                        char accent,
                        std::vector<uint8_t> &out,
                        int depth = 0) const;
};

} // namespace nano
} // namespace ereader
