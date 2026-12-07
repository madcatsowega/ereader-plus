#include "tiny_g2p.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace ereader {
namespace tiny {

namespace {

constexpr uint8_t SYM_PAD   = 0;   // "_"
constexpr uint8_t SYM_BANG  = 208; // "!"
constexpr uint8_t SYM_QUEST = 209; // "?"
constexpr uint8_t SYM_ELLIP = 210; // "…"
constexpr uint8_t SYM_COMMA = 211; // ","
constexpr uint8_t SYM_DOT   = 212; // "."
constexpr uint8_t SYM_APOS  = 213; // "'"
constexpr uint8_t SYM_DASH  = 214; // "-"
constexpr uint8_t SYM_UNK   = 218; // "UNK"

constexpr uint8_t LANG_EN = 2;
constexpr uint8_t TONE_OFF = 7;

/* Exact TinyTTS symbol IDs for English ARPAbet phonemes (from symbols.py) */
constexpr uint8_t PH_AA = 21, PH_AE = 22, PH_AH = 23, PH_AO = 27, PH_AW = 28, PH_AY = 29;
constexpr uint8_t PH_B  = 30, PH_CH = 33, PH_D  = 34, PH_DH = 35, PH_EH = 39, PH_ER = 43;
constexpr uint8_t PH_EY = 44, PH_F  = 45, PH_G  = 46, PH_HH = 49, PH_IH = 59, PH_IY = 65;
constexpr uint8_t PH_JH = 67, PH_K  = 68, PH_L  = 70, PH_M  = 71, PH_N  = 73, PH_NG = 74;
constexpr uint8_t PH_OW = 80, PH_OY = 81, PH_P  = 82, PH_R  = 85, PH_S  = 87, PH_SH = 88;
constexpr uint8_t PH_T  = 89, PH_TH = 90, PH_UH = 98, PH_UW = 102, PH_V = 14, PH_W  = 107;
constexpr uint8_t PH_Y  = 109, PH_Z = 110;

uint8_t map_punct_char(char c) {
    switch (c) {
        case '!': return SYM_BANG;
        case '?': return SYM_QUEST;
        case ',': case ';': case ':': return SYM_COMMA;
        case '.': case '\n': return SYM_DOT;
        case '\'': return SYM_APOS;
        case '-': return SYM_DASH;
        default: return 255; // ignore quotes/parens/etc.
    }
}

/* Strip leading/trailing UTF-8 curly quotes / normalize em-dash & ellipsis */
std::string normalize_ascii_punct(const std::string &in) {
    std::string out;
    out.reserve(in.size() + 8);
    size_t i = 0, n = in.size();
    while (i < n) {
        unsigned char c = (unsigned char)in[i];
        if (c == 0xE2 && i + 2 < n && (unsigned char)in[i + 1] == 0x80) {
            unsigned char b2 = (unsigned char)in[i + 2];
            if (b2 == 0x98 || b2 == 0x99) { out.push_back('\''); i += 3; continue; }
            if (b2 == 0x9C || b2 == 0x9D) { i += 3; continue; }
            if (b2 == 0x93 || b2 == 0x94) { out.append(", "); i += 3; continue; }
            if (b2 == 0xA6) { out.append("..."); i += 3; continue; }
        }
        if (c == '"') { i++; continue; }
        out.push_back((char)c);
        i++;
    }
    return out;
}

} // namespace

bool TinyG2P::load(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;

    uint8_t hdr[16];
    if (std::fread(hdr, 1, 16, f) != 16 || std::memcmp(hdr, "TG2P", 4) != 0) {
        std::fclose(f);
        return false;
    }
    uint32_t ver = 0, n_table = 0, n_words = 0;
    std::memcpy(&ver, hdr + 4, 4);
    std::memcpy(&n_table, hdr + 8, 4);
    std::memcpy(&n_words, hdr + 12, 4);
    if (ver != 1 || n_table == 0 || n_table > 256 || n_words == 0 || n_words > 500000) {
        std::fclose(f);
        return false;
    }

    table_.resize(n_table);
    if (std::fread(table_.data(), 2, n_table, f) != n_table) {
        std::fclose(f);
        return false;
    }

    offsets_.resize(n_words);
    if (std::fread(offsets_.data(), 4, n_words, f) != n_words) {
        std::fclose(f);
        return false;
    }

    long cur = std::ftell(f);
    std::fseek(f, 0, SEEK_END);
    long end = std::ftell(f);
    std::fseek(f, cur, SEEK_SET);
    size_t blob_sz = (end > cur) ? (size_t)(end - cur) : 0;
    blob_.resize(blob_sz);
    if (blob_sz > 0 && std::fread(blob_.data(), 1, blob_sz, f) != blob_sz) {
        std::fclose(f);
        offsets_.clear();
        return false;
    }
    std::fclose(f);
    return true;
}

bool TinyG2P::lookup_word(const std::string &upper,
                          std::vector<uint8_t> &out_syms,
                          std::vector<uint8_t> &out_tones) const {
    if (offsets_.empty() || upper.empty()) return false;
    size_t lo = 0, hi = offsets_.size();
    const size_t ulen = upper.size();
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        uint32_t off = offsets_[mid];
        if (off >= blob_.size()) return false;
        uint8_t wlen = blob_[off];
        const char *wp = (const char *)(blob_.data() + off + 1);
        size_t cmp_len = std::min((size_t)wlen, ulen);
        int cmp = std::memcmp(wp, upper.data(), cmp_len);
        if (cmp == 0) {
            if (wlen == ulen) {
                size_t poff = off + 1 + wlen;
                if (poff >= blob_.size()) return false;
                uint8_t plen = blob_[poff];
                if (poff + 1 + plen > blob_.size()) return false;
                for (uint8_t i = 0; i < plen; i++) {
                    uint8_t code = blob_[poff + 1 + i];
                    if (code < table_.size()) {
                        out_syms.push_back(table_[code].sym_id);
                        out_tones.push_back(table_[code].tone_id);
                    }
                }
                return true;
            }
            cmp = (wlen < ulen) ? -1 : 1;
        }
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

void TinyG2P::fallback_oov(const std::string &lower,
                           std::vector<uint8_t> &out_syms,
                           std::vector<uint8_t> &out_tones) const {
    /* Clean rule-based English G2P fallback for rare proper nouns / archaic words */
    auto push = [&](uint8_t sym, uint8_t stress = 0) {
        out_syms.push_back(sym);
        out_tones.push_back((uint8_t)(TONE_OFF + stress));
    };
    const size_t n = lower.size();
    bool stressed = false;
    auto vowel_stress = [&]() -> uint8_t {
        if (!stressed) { stressed = true; return 2; } // primary stress (1+1)
        return 1; // unstressed vowel (0+1)
    };
    for (size_t i = 0; i < n; ) {
        char c = lower[i];
        char c1 = (i + 1 < n) ? lower[i + 1] : 0;
        char c2 = (i + 2 < n) ? lower[i + 2] : 0;
        if (c == 't' && c1 == 'i' && c2 == 'o' && i + 3 < n && lower[i + 3] == 'n') {
            push(PH_SH); push(PH_AH, 1); push(PH_N); i += 4; continue;
        }
        if (c == 'c' && c1 == 'h') { push(PH_CH); i += 2; continue; }
        if (c == 's' && c1 == 'h') { push(PH_SH); i += 2; continue; }
        if (c == 't' && c1 == 'h') { push(PH_TH); i += 2; continue; }
        if (c == 'p' && c1 == 'h') { push(PH_F);  i += 2; continue; }
        if (c == 'n' && c1 == 'g') { push(PH_NG); i += 2; continue; }
        if (c == 'c' && c1 == 'k') { push(PH_K);  i += 2; continue; }
        if (c == 'q' && c1 == 'u') { push(PH_K); push(PH_W); i += 2; continue; }
        if (c == 'e' && c1 == 'e') { push(PH_IY, vowel_stress()); i += 2; continue; }
        if (c == 'e' && c1 == 'a') { push(PH_IY, vowel_stress()); i += 2; continue; }
        if (c == 'o' && c1 == 'o') { push(PH_UW, vowel_stress()); i += 2; continue; }
        if (c == 'o' && c1 == 'u') { push(PH_AW, vowel_stress()); i += 2; continue; }
        if (c == 'o' && c1 == 'w') { push(PH_OW, vowel_stress()); i += 2; continue; }
        if (c == 'o' && c1 == 'i') { push(PH_OY, vowel_stress()); i += 2; continue; }
        if (c == 'o' && c1 == 'y') { push(PH_OY, vowel_stress()); i += 2; continue; }
        if (c == 'a' && c1 == 'i') { push(PH_EY, vowel_stress()); i += 2; continue; }
        if (c == 'a' && c1 == 'y') { push(PH_EY, vowel_stress()); i += 2; continue; }
        if (c == 'a' && c1 == 'w') { push(PH_AO, vowel_stress()); i += 2; continue; }
        if (c == 'e' && c1 == 'r') { push(PH_ER, vowel_stress()); i += 2; continue; }
        if (c == 'i' && c1 == 'r') { push(PH_ER, vowel_stress()); i += 2; continue; }
        if (c == 'u' && c1 == 'r') { push(PH_ER, vowel_stress()); i += 2; continue; }
        if (c == 'a' && c1 == 'r') { push(PH_AA, vowel_stress()); push(PH_R); i += 2; continue; }
        if (c == 'o' && c1 == 'r') { push(PH_AO, vowel_stress()); push(PH_R); i += 2; continue; }
        if (c == c1 && c >= 'a' && c <= 'z' && c != 'e' && c != 'o') { i++; continue; } // skip double consonant
        switch (c) {
            case 'a': push(PH_AE, vowel_stress()); break;
            case 'b': push(PH_B); break;
            case 'c': push((c1 == 'e' || c1 == 'i' || c1 == 'y') ? PH_S : PH_K); break;
            case 'd': push(PH_D); break;
            case 'e':
                if (i + 1 == n && n > 2) break; // silent trailing e
                push(PH_EH, vowel_stress());
                break;
            case 'f': push(PH_F); break;
            case 'g': push((c1 == 'e' || c1 == 'i' || c1 == 'y') ? PH_JH : PH_G); break;
            case 'h': push(PH_HH); break;
            case 'i': push(PH_IH, vowel_stress()); break;
            case 'j': push(PH_JH); break;
            case 'k': push(PH_K); break;
            case 'l': push(PH_L); break;
            case 'm': push(PH_M); break;
            case 'n': push(PH_N); break;
            case 'o': push(PH_AA, vowel_stress()); break;
            case 'p': push(PH_P); break;
            case 'q': push(PH_K); break;
            case 'r': push(PH_R); break;
            case 's': push(PH_S); break;
            case 't': push(PH_T); break;
            case 'u': push(PH_AH, vowel_stress()); break;
            case 'v': push(PH_V); break;
            case 'w': push(PH_W); break;
            case 'x': push(PH_K); push(PH_S); break;
            case 'y': push((i == 0) ? PH_Y : PH_IY, (i == 0) ? 0 : vowel_stress()); break;
            case 'z': push(PH_Z); break;
            default: break;
        }
        i++;
    }
}

PhonemeSeq TinyG2P::phonemize(const std::string &raw_text) const {
    std::string text = normalize_ascii_punct(raw_text);

    std::vector<uint8_t> syms;
    std::vector<uint8_t> tones;
    std::vector<std::pair<int, int>> raw_word_spans; // [start, end) in unblanked syms

    // Leading pad "_" (matches Python pad_start_end=True)
    syms.push_back(SYM_PAD);
    tones.push_back(TONE_OFF);

    size_t i = 0, n = text.size();
    while (i < n) {
        while (i < n && std::isspace((unsigned char)text[i])) i++;
        if (i >= n) break;
        size_t j = i;
        while (j < n && !std::isspace((unsigned char)text[j])) j++;
        std::string tok = text.substr(i, j - i);
        i = j;

        // Split leading/trailing punctuation
        size_t a = 0;
        while (a < tok.size() && !std::isalnum((unsigned char)tok[a])) a++;
        size_t b = tok.size();
        while (b > a && !std::isalnum((unsigned char)tok[b - 1]) && tok[b - 1] != '\'') b--;

        int span_start = (int)syms.size();

        // Leading punct
        for (size_t k = 0; k < a; k++) {
            uint8_t pm = map_punct_char(tok[k]);
            if (pm != 255) { syms.push_back(pm); tones.push_back(TONE_OFF); }
        }

        // Core word (may contain internal hyphens or apostrophes)
        if (b > a) {
            std::string core = tok.substr(a, b - a);
            std::string upper = core;
            for (char &ch : upper) ch = (char)std::toupper((unsigned char)ch);

            // Try direct CMU lookup first (handles words like DON'T, CAPTAIN'S directly if in CMU!)
            bool resolved = lookup_word(upper, syms, tones);

            // If not found and contains apostrophe, split on apostrophe (matches npm_index.js)
            if (!resolved && upper.find('\'') != std::string::npos) {
                std::vector<uint8_t> tmp_s, tmp_t;
                size_t p0 = 0;
                bool any_ok = false;
                while (p0 <= upper.size()) {
                    size_t p1 = upper.find('\'', p0);
                    if (p1 == std::string::npos) p1 = upper.size();
                    if (p0 > 0) {
                        tmp_s.push_back(SYM_APOS);
                        tmp_t.push_back(TONE_OFF);
                    }
                    if (p1 > p0) {
                        std::string part = upper.substr(p0, p1 - p0);
                        if (lookup_word(part, tmp_s, tmp_t)) {
                            any_ok = true;
                        } else {
                            std::string part_lo = part;
                            for (char &ch : part_lo) ch = (char)std::tolower((unsigned char)ch);
                            fallback_oov(part_lo, tmp_s, tmp_t);
                            any_ok = true;
                        }
                    }
                    if (p1 == upper.size()) break;
                    p0 = p1 + 1;
                }
                if (any_ok && !tmp_s.empty()) {
                    syms.insert(syms.end(), tmp_s.begin(), tmp_s.end());
                    tones.insert(tones.end(), tmp_t.begin(), tmp_t.end());
                    resolved = true;
                }
            }

            // If not found and contains hyphen, split on hyphen
            if (!resolved && upper.find('-') != std::string::npos) {
                size_t p0 = 0;
                while (p0 <= upper.size()) {
                    size_t p1 = upper.find('-', p0);
                    if (p1 == std::string::npos) p1 = upper.size();
                    if (p0 > 0) {
                        syms.push_back(SYM_DASH);
                        tones.push_back(TONE_OFF);
                    }
                    if (p1 > p0) {
                        std::string part = upper.substr(p0, p1 - p0);
                        if (!lookup_word(part, syms, tones)) {
                            std::string part_lo = part;
                            for (char &ch : part_lo) ch = (char)std::tolower((unsigned char)ch);
                            fallback_oov(part_lo, syms, tones);
                        }
                    }
                    if (p1 == upper.size()) break;
                    p0 = p1 + 1;
                }
                resolved = true;
            }

            // Simple suffix strip retry (-s, -ed, -ing, -ly) before OOV fallback
            if (!resolved) {
                std::string lo = core;
                for (char &ch : lo) ch = (char)std::tolower((unsigned char)ch);
                fallback_oov(lo, syms, tones);
            }
        }

        // Trailing punct (collapse "..." to ellipsis)
        for (size_t k = b; k < tok.size(); k++) {
            if (tok[k] == '.' && k + 2 < tok.size() && tok[k + 1] == '.' && tok[k + 2] == '.') {
                syms.push_back(SYM_ELLIP);
                tones.push_back(TONE_OFF);
                k += 2;
                continue;
            }
            uint8_t pm = map_punct_char(tok[k]);
            if (pm != 255) { syms.push_back(pm); tones.push_back(TONE_OFF); }
        }

        int span_end = (int)syms.size();
        if (b > a) {
            raw_word_spans.push_back({span_start, span_end});
        }
    }

    // Trailing pad "_"
    syms.push_back(SYM_PAD);
    tones.push_back(TONE_OFF);

    // Interleave blanks (matches commons.insert_blanks(ids, 0))
    const size_t M = syms.size();
    PhonemeSeq seq;
    seq.phone_ids.assign(M * 2 + 1, 0);
    seq.tone_ids.assign(M * 2 + 1, 0);
    seq.lang_ids.assign(M * 2 + 1, 0);
    for (size_t k = 0; k < M; k++) {
        seq.phone_ids[1 + k * 2] = syms[k];
        seq.tone_ids[1 + k * 2]  = tones[k];
        seq.lang_ids[1 + k * 2]  = LANG_EN;
    }

    // Map raw word spans into blank-interleaved indices (including trailing blank)
    for (size_t w = 0; w < raw_word_spans.size(); w++) {
        WordTokenSpan ws;
        ws.word_index  = (int)w;
        ws.token_start = 1 + raw_word_spans[w].first * 2;
        ws.token_end   = 1 + raw_word_spans[w].second * 2;
        seq.word_spans.push_back(ws);
    }

    return seq;
}

} // namespace tiny
} // namespace ereader
