#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ereader {
namespace voca {

struct VocaWordSpan {
    int word_index = 0;
    int token_start = 0;
    int token_end = 0;
};

struct VocaTokenSeq {
    std::vector<int32_t> token_ids; // 0..75
    std::vector<int32_t> stress;    // 0, 1, 2
    std::vector<VocaWordSpan> word_spans;
};

class VocaG2P {
public:
    bool load(const std::string &path);
    bool is_loaded() const { return !offsets_.empty(); }

    VocaTokenSeq phonemize(const std::string &text) const;

private:
    bool lookup(const std::string &lower,
                std::vector<uint8_t> &out_ids,
                std::vector<uint8_t> &out_stress) const;
    bool resolve_word(const std::string &lower,
                      std::vector<uint8_t> &out_ids,
                      std::vector<uint8_t> &out_stress,
                      int depth = 0) const;
    void fallback_oov(const std::string &lower,
                      std::vector<uint8_t> &out_ids,
                      std::vector<uint8_t> &out_stress) const;

    std::vector<uint32_t> offsets_;
    std::vector<uint8_t> blob_;
};

} // namespace voca
} // namespace ereader
