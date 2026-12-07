#include "kitten_g2p.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>

namespace ereader {
namespace kitten {

/* Key Kitten-TTS-2 vocab.json IDs */
static constexpr uint8_t TOK_PAD   = 0;
static constexpr uint8_t TOK_SEMI  = 1;
static constexpr uint8_t TOK_COLON = 2;
static constexpr uint8_t TOK_COMMA = 3;
static constexpr uint8_t TOK_DOT   = 4;
static constexpr uint8_t TOK_EXCL  = 5;
static constexpr uint8_t TOK_QUEST = 6;
static constexpr uint8_t TOK_END   = 10;
static constexpr uint8_t TOK_QUOTE = 11;
static constexpr uint8_t TOK_SPACE = 16;

/* Phoneme IDs for English inflections & OOV rule fallback (from vocab.json) */
static constexpr uint8_t PH_A_EY = 24;  /* A (face) */
static constexpr uint8_t PH_I_AY = 25;  /* I (price) */
static constexpr uint8_t PH_O_OW = 31;  /* O (goat) */
static constexpr uint8_t PH_W_AW = 39;  /* W (mouth) */
static constexpr uint8_t PH_B    = 44;
static constexpr uint8_t PH_D    = 46;
static constexpr uint8_t PH_F    = 48;
static constexpr uint8_t PH_H    = 50;
static constexpr uint8_t PH_I    = 51;  /* i (fleece) */
static constexpr uint8_t PH_J    = 52;
static constexpr uint8_t PH_K    = 53;
static constexpr uint8_t PH_L    = 54;
static constexpr uint8_t PH_M    = 55;
static constexpr uint8_t PH_N    = 56;
static constexpr uint8_t PH_P    = 58;
static constexpr uint8_t PH_S    = 61;
static constexpr uint8_t PH_T    = 62;
static constexpr uint8_t PH_U    = 63;
static constexpr uint8_t PH_V    = 64;
static constexpr uint8_t PH_W    = 65;
static constexpr uint8_t PH_Z    = 68;
static constexpr uint8_t PH_AA   = 69;  /* ɑ */
static constexpr uint8_t PH_AE   = 72;  /* æ */
static constexpr uint8_t PH_AO   = 76;  /* ɔ */
static constexpr uint8_t PH_DH   = 81;  /* ð */
static constexpr uint8_t PH_JH   = 82;  /* ʤ */
static constexpr uint8_t PH_AH   = 83;  /* ə */
static constexpr uint8_t PH_ER   = 85;  /* ɚ */
static constexpr uint8_t PH_EH   = 86;  /* ɛ */
static constexpr uint8_t PH_G    = 92;  /* ɡ */
static constexpr uint8_t PH_IH   = 102; /* ɪ */
static constexpr uint8_t PH_NG   = 112; /* ŋ */
static constexpr uint8_t PH_TH   = 119; /* θ */
static constexpr uint8_t PH_R    = 123; /* ɹ */
static constexpr uint8_t PH_SH   = 131; /* ʃ */
static constexpr uint8_t PH_CH   = 133; /* ʧ */
static constexpr uint8_t PH_UH   = 135; /* ʊ */
static constexpr uint8_t PH_VU   = 138; /* ʌ */
static constexpr uint8_t PH_ZH   = 147; /* ʒ */
static constexpr uint8_t PH_STR1 = 156; /* ˈ */
static constexpr uint8_t PH_IH_U = 177; /* ᵻ */

bool KittenG2P::load(const std::string &g2p_path) {
    std::ifstream f(g2p_path, std::ios::binary);
    if (!f.is_open()) return false;

    char magic[4];
    uint32_t count = 0, vocab_cnt = 0;
    f.read(magic, 4);
    f.read((char *)&count, 4);
    f.read((char *)&vocab_cnt, 4);
    if (!f || std::memcmp(magic, "G2P1", 4) != 0 || count == 0) return false;

    offsets_.resize(count);
    f.read((char *)offsets_.data(), (std::streamsize)(count * sizeof(uint32_t)));
    if (!f) return false;

    std::streampos cur = f.tellg();
    f.seekg(0, std::ios::end);
    size_t pool_sz = (size_t)(f.tellg() - cur);
    f.seekg(cur);
    pool_.resize(pool_sz);
    f.read((char *)pool_.data(), (std::streamsize)pool_sz);
    if (!f) return false;

    count_ = count;
    return true;
}

bool KittenG2P::lookup_exact(const std::string &w, std::vector<uint8_t> &out_ids) const {
    if (count_ == 0 || w.empty()) return false;
    uint32_t lo = 0, hi = count_;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t off = offsets_[mid];
        uint8_t wlen = pool_[off];
        const char *mw = (const char *)&pool_[off + 1];
        size_t cmp_len = std::min<size_t>(w.size(), wlen);
        int c = std::memcmp(w.data(), mw, cmp_len);
        if (c == 0) {
            if (w.size() == wlen) {
                uint8_t tlen = pool_[off + 1 + wlen];
                const uint8_t *tptr = &pool_[off + 2 + wlen];
                out_ids.insert(out_ids.end(), tptr, tptr + tlen);
                return true;
            }
            c = (w.size() < wlen) ? -1 : 1;
        }
        if (c < 0) hi = mid;
        else lo = mid + 1;
    }
    return false;
}

void KittenG2P::fallback_rules(const std::string &w, std::vector<uint8_t> &out) {
    /* Clean English grapheme-to-phoneme fallback for OOV proper nouns & fantasy names */
    if (w.empty()) return;
    bool stressed = false;
    size_t n = w.size();
    for (size_t i = 0; i < n; ) {
        char c = w[i];
        char nxt = (i + 1 < n) ? w[i + 1] : 0;
        char nxt2 = (i + 2 < n) ? w[i + 2] : 0;

        /* Common digraphs */
        if (c == 't' && nxt == 'h') { out.push_back((i == 0 && (nxt2 == 'e' || nxt2 == 'a' || nxt2 == 'i')) ? PH_DH : PH_TH); i += 2; continue; }
        if (c == 's' && nxt == 'h') { out.push_back(PH_SH); i += 2; continue; }
        if (c == 'c' && nxt == 'h') { out.push_back(PH_CH); i += 2; continue; }
        if (c == 'p' && nxt == 'h') { out.push_back(PH_F);  i += 2; continue; }
        if (c == 'w' && nxt == 'h') { out.push_back(PH_W);  i += 2; continue; }
        if (c == 'n' && nxt == 'g') { out.push_back(PH_NG); i += 2; continue; }
        if (c == 'c' && nxt == 'k') { out.push_back(PH_K);  i += 2; continue; }
        if (c == 'q' && nxt == 'u') { out.push_back(PH_K); out.push_back(PH_W); i += 2; continue; }
        if (c == 'e' && nxt == 'e') { if (!stressed) { out.push_back(PH_STR1); stressed = true; } out.push_back(PH_I); i += 2; continue; }
        if (c == 'e' && nxt == 'a') { if (!stressed) { out.push_back(PH_STR1); stressed = true; } out.push_back(PH_I); i += 2; continue; }
        if (c == 'o' && nxt == 'o') { if (!stressed) { out.push_back(PH_STR1); stressed = true; } out.push_back(PH_U); i += 2; continue; }
        if (c == 'a' && nxt == 'e') { if (!stressed) { out.push_back(PH_STR1); stressed = true; } out.push_back(PH_A_EY); i += 2; continue; }
        if (c == 'a' && (nxt == 'i' || nxt == 'y')) { if (!stressed) { out.push_back(PH_STR1); stressed = true; } out.push_back(PH_A_EY); i += 2; continue; }
        if (c == 'o' && (nxt == 'u' || nxt == 'w')) { if (!stressed) { out.push_back(PH_STR1); stressed = true; } out.push_back(PH_W_AW); i += 2; continue; }
        if (c == 'a' && nxt == 'r') { if (!stressed) { out.push_back(PH_STR1); stressed = true; } out.push_back(PH_AA); out.push_back(PH_R); i += 2; continue; }
        if ((c == 'e' || c == 'i' || c == 'u') && nxt == 'r') { out.push_back(PH_ER); i += 2; continue; }
        if (c == 'o' && nxt == 'r') { out.push_back(PH_AO); out.push_back(PH_R); i += 2; continue; }

        /* Skip duplicate consonant */
        if (c == nxt && c != 'e' && c != 'o') { i++; continue; }

        /* Silent trailing 'e' */
        if (c == 'e' && i + 1 == n && n >= 4) { i++; continue; }

        auto mark_stress = [&]() {
            if (!stressed) { out.push_back(PH_STR1); stressed = true; }
        };

        switch (c) {
            case 'a': mark_stress(); out.push_back((i + 2 < n && w[n - 1] == 'e') ? PH_A_EY : PH_AE); break;
            case 'e': mark_stress(); out.push_back(PH_EH); break;
            case 'i': mark_stress(); out.push_back((i + 2 < n && w[n - 1] == 'e') ? PH_I_AY : PH_IH); break;
            case 'o': mark_stress(); out.push_back((i + 1 == n) ? PH_O_OW : PH_AA); break;
            case 'u': mark_stress(); out.push_back(PH_VU); break;
            case 'y': out.push_back((i == 0) ? PH_J : PH_I); break;
            case 'b': out.push_back(PH_B); break;
            case 'c': out.push_back((nxt == 'e' || nxt == 'i' || nxt == 'y') ? PH_S : PH_K); break;
            case 'd': out.push_back(PH_D); break;
            case 'f': out.push_back(PH_F); break;
            case 'g': out.push_back((nxt == 'e' || nxt == 'i' || nxt == 'y') ? PH_JH : PH_G); break;
            case 'h': out.push_back(PH_H); break;
            case 'j': out.push_back(PH_JH); break;
            case 'k': out.push_back(PH_K); break;
            case 'l': out.push_back(PH_L); break;
            case 'm': out.push_back(PH_M); break;
            case 'n': out.push_back(PH_N); break;
            case 'p': out.push_back(PH_P); break;
            case 'q': out.push_back(PH_K); break;
            case 'r': out.push_back(PH_R); break;
            case 's': out.push_back(PH_S); break;
            case 't': out.push_back(PH_T); break;
            case 'v': out.push_back(PH_V); break;
            case 'w': out.push_back(PH_W); break;
            case 'x': out.push_back(PH_K); out.push_back(PH_S); break;
            case 'z': out.push_back(PH_Z); break;
            default: break;
        }
        i++;
    }
}

static void append_s_suffix(std::vector<uint8_t> &ids) {
    if (ids.empty()) { ids.push_back(PH_S); return; }
    uint8_t last = ids.back();
    if (last == PH_P || last == PH_T || last == PH_K || last == PH_F || last == PH_TH) {
        ids.push_back(PH_S);
    } else if (last == PH_S || last == PH_Z || last == PH_SH || last == PH_ZH || last == PH_CH || last == PH_JH) {
        ids.push_back(PH_IH_U);
        ids.push_back(PH_Z);
    } else {
        ids.push_back(PH_Z);
    }
}

void KittenG2P::expand_number(const std::string &digits, std::vector<std::string> &words) {
    static const char *kOnes[] = { "zero","one","two","three","four","five","six","seven","eight","nine",
                                   "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen" };
    static const char *kTens[] = { "","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety" };

    if (digits.size() <= 4) {
        int val = std::atoi(digits.c_str());
        if (val < 20) { words.push_back(kOnes[val]); return; }
        if (val < 100) {
            words.push_back(kTens[val / 10]);
            if (val % 10) words.push_back(kOnes[val % 10]);
            return;
        }
        if (val < 1000) {
            words.push_back(kOnes[val / 100]);
            words.push_back("hundred");
            int rem = val % 100;
            if (rem > 0) expand_number(std::to_string(rem), words);
            return;
        }
        if (val >= 1100 && val <= 2099 && (val % 1000 >= 100 || val >= 2000)) {
            /* Natural year reading: 1984 -> nineteen eighty four */
            if (val >= 2000 && val < 2010) {
                words.push_back("two"); words.push_back("thousand");
                if (val % 10) words.push_back(kOnes[val % 10]);
            } else {
                expand_number(std::to_string(val / 100), words);
                int lo = val % 100;
                if (lo == 0) words.push_back("hundred");
                else if (lo < 10) { words.push_back("oh"); words.push_back(kOnes[lo]); }
                else expand_number(std::to_string(lo), words);
            }
            return;
        }
    }
    /* Digit-by-digit fallback for long numbers */
    for (char c : digits) {
        if (c >= '0' && c <= '9') words.push_back(kOnes[c - '0']);
    }
}

void KittenG2P::lookup_word(const std::string &raw, std::vector<uint8_t> &out_ids) const {
    std::string w;
    w.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '\'' || c == '-') w.push_back((char)std::tolower(c));
    }
    while (!w.empty() && (w.front() == '\'' || w.front() == '-')) w.erase(w.begin());
    while (!w.empty() && (w.back()  == '\'' || w.back()  == '-')) w.pop_back();
    if (w.empty()) return;

    /* Pure digits -> spoken number words */
    bool all_digits = true;
    for (char c : w) if (!std::isdigit((unsigned char)c)) { all_digits = false; break; }
    if (all_digits) {
        std::vector<std::string> nw;
        expand_number(w, nw);
        for (size_t i = 0; i < nw.size(); i++) {
            if (i > 0) out_ids.push_back(TOK_SPACE);
            lookup_word(nw[i], out_ids);
        }
        return;
    }

    /* 1. Exact CMUdict lookup */
    if (lookup_exact(w, out_ids)) return;

    /* 2. Hyphenated compound split */
    if (w.find('-') != std::string::npos) {
        size_t i = 0;
        bool first = true;
        while (i < w.size()) {
            size_t dash = w.find('-', i);
            if (dash == std::string::npos) dash = w.size();
            std::string part = w.substr(i, dash - i);
            if (!part.empty()) {
                if (!first) out_ids.push_back(TOK_SPACE);
                lookup_word(part, out_ids);
                first = false;
            }
            i = dash + 1;
        }
        return;
    }

    /* 3. Possessive 's */
    if (w.size() > 2 && w.compare(w.size() - 2, 2, "'s") == 0) {
        if (lookup_exact(w.substr(0, w.size() - 2), out_ids)) {
            append_s_suffix(out_ids);
            return;
        }
    }

    /* 4. Plural / 3rd-person -s */
    if (w.size() > 3 && w.back() == 's' && lookup_exact(w.substr(0, w.size() - 1), out_ids)) {
        append_s_suffix(out_ids);
        return;
    }

    /* 5. Past -ed / progressive -ing / adverb -ly */
    if (w.size() > 4 && w.compare(w.size() - 2, 2, "ed") == 0) {
        if (lookup_exact(w.substr(0, w.size() - 2), out_ids) ||
            lookup_exact(w.substr(0, w.size() - 1), out_ids)) {
            out_ids.push_back(PH_D);
            return;
        }
    }
    if (w.size() > 5 && w.compare(w.size() - 3, 3, "ing") == 0) {
        if (lookup_exact(w.substr(0, w.size() - 3), out_ids) ||
            lookup_exact(w.substr(0, w.size() - 3) + "e", out_ids)) {
            out_ids.push_back(PH_IH);
            out_ids.push_back(PH_NG);
            return;
        }
    }
    if (w.size() > 4 && w.compare(w.size() - 2, 2, "ly") == 0 &&
        lookup_exact(w.substr(0, w.size() - 2), out_ids)) {
        out_ids.push_back(PH_L);
        out_ids.push_back(PH_I);
        return;
    }

    /* 6. Clean English G2P rule fallback */
    fallback_rules(w, out_ids);
}

static uint8_t punct_to_tok(char c) {
    switch (c) {
        case ';': return TOK_SEMI;
        case ':': return TOK_COLON;
        case ',': return TOK_COMMA;
        case '.': return TOK_DOT;
        case '!': return TOK_EXCL;
        case '?': return TOK_QUEST;
        case '"': return TOK_QUOTE;
        default:  return 0;
    }
}

void KittenG2P::text_to_tokens(const std::string &text,
                               std::vector<int> &out_tokens,
                               std::vector<WordTokenRange> &out_word_ranges) const {
    out_tokens.clear();
    out_word_ranges.clear();
    out_tokens.push_back(TOK_PAD);

    size_t i = 0;
    bool need_space = false;
    while (i < text.size()) {
        while (i < text.size() && std::isspace((unsigned char)text[i])) i++;
        if (i >= text.size()) break;
        size_t ws = i;
        while (i < text.size() && !std::isspace((unsigned char)text[i])) i++;
        std::string tok_str = text.substr(ws, i - ws);

        if (need_space && out_tokens.size() > 1 && out_tokens.back() != TOK_SPACE) {
            out_tokens.push_back(TOK_SPACE);
        }

        uint16_t start_idx = (uint16_t)out_tokens.size();

        /* Leading punctuation (e.g., opening quote) */
        size_t a = 0;
        while (a < tok_str.size() && !std::isalnum((unsigned char)tok_str[a])) {
            uint8_t pt = punct_to_tok(tok_str[a]);
            if (pt) out_tokens.push_back(pt);
            a++;
        }

        /* Trailing punctuation */
        size_t b = tok_str.size();
        std::vector<uint8_t> trail_p;
        while (b > a && !std::isalnum((unsigned char)tok_str[b - 1])) {
            uint8_t pt = punct_to_tok(tok_str[b - 1]);
            if (pt) trail_p.push_back(pt);
            b--;
        }
        std::reverse(trail_p.begin(), trail_p.end());

        /* Core word phonemes */
        if (b > a) {
            std::vector<uint8_t> ph;
            lookup_word(tok_str.substr(a, b - a), ph);
            for (uint8_t id : ph) out_tokens.push_back(id);
        }
        for (uint8_t pt : trail_p) out_tokens.push_back(pt);

        uint16_t end_idx = (uint16_t)out_tokens.size();
        out_word_ranges.push_back({start_idx, end_idx});
        need_space = true;
    }

    /* Official KittenTTS training recipe: [0] + phonemes + [10, 0] */
    out_tokens.push_back(TOK_END);
    out_tokens.push_back(TOK_PAD);

    /* Safety clamp to ALBERT max_position_embeddings = 512 */
    if (out_tokens.size() > 510) {
        out_tokens.resize(508);
        out_tokens.push_back(TOK_END);
        out_tokens.push_back(TOK_PAD);
    }
}

} /* namespace kitten */
} /* namespace ereader */
