#include "voca_g2p.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace ereader {
namespace voca {

namespace {

constexpr uint8_t TOK_PAD   = 0;
constexpr uint8_t TOK_BOS   = 1;
constexpr uint8_t TOK_EOS   = 2;
constexpr uint8_t TOK_SP    = 3;
constexpr uint8_t TOK_UNK   = 4;
constexpr uint8_t TOK_COMMA = 5;
constexpr uint8_t TOK_DOT   = 6;
constexpr uint8_t TOK_QUEST = 7;
constexpr uint8_t TOK_BANG  = 8;
constexpr uint8_t TOK_SEMI  = 9;
constexpr uint8_t TOK_COLON = 10;
constexpr uint8_t TOK_DQUOT = 11;
constexpr uint8_t TOK_SQUOT = 12;
constexpr uint8_t TOK_LPAR  = 13;
constexpr uint8_t TOK_RPAR  = 14;
constexpr uint8_t TOK_EMDSH = 15;
constexpr uint8_t TOK_ELLIP = 16;

/* Exact IPA token IDs from tiny-voca / micro-voca config.json (76 tokens) */
constexpr uint8_t ID_P = 17, ID_B = 18, ID_T = 19, ID_D = 20, ID_K = 21, ID_G = 22;
constexpr uint8_t ID_F = 23, ID_V = 24, ID_TH = 25, ID_DH = 26, ID_S = 27, ID_Z = 28;
constexpr uint8_t ID_SH = 29, ID_ZH = 30, ID_H = 31, ID_M = 32, ID_N = 33, ID_NG = 34;
constexpr uint8_t ID_L = 35, ID_R = 36, ID_J = 37, ID_W = 38, ID_CH = 39, ID_JH = 40;
constexpr uint8_t ID_SCHWA = 43, ID_ER = 45, ID_IH_RED = 46, ID_IH = 47, ID_I_SHORT = 48;
constexpr uint8_t ID_IY = 49, ID_EH = 50, ID_AE = 51, ID_AH = 52, ID_AA = 53;
constexpr uint8_t ID_AO = 55, ID_UH = 56, ID_UW = 57, ID_EY = 59, ID_AY = 60;
constexpr uint8_t ID_OY = 61, ID_OW = 62, ID_AW = 63, ID_AAR = 66, ID_AOR = 67, ID_SYL_L = 74;

inline bool is_sibilant(uint8_t id) {
    return id == ID_S || id == ID_Z || id == ID_SH || id == ID_ZH || id == ID_CH || id == ID_JH;
}
inline bool is_voiceless(uint8_t id) {
    return id == ID_P || id == ID_T || id == ID_K || id == ID_F || id == ID_TH ||
           id == ID_S || id == ID_SH || id == ID_CH;
}
inline bool is_vowel_ch(char c) {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

inline void append_plural_s(std::vector<uint8_t> &ids, std::vector<uint8_t> &str) {
    if (ids.empty()) { ids.push_back(ID_S); str.push_back(0); return; }
    uint8_t last = ids.back();
    if (is_sibilant(last)) {
        ids.push_back(ID_IH_RED); str.push_back(0);
        ids.push_back(ID_Z);      str.push_back(0);
    } else if (is_voiceless(last)) {
        ids.push_back(ID_S); str.push_back(0);
    } else {
        ids.push_back(ID_Z); str.push_back(0);
    }
}

inline void append_past_ed(std::vector<uint8_t> &ids, std::vector<uint8_t> &str) {
    if (ids.empty()) { ids.push_back(ID_D); str.push_back(0); return; }
    uint8_t last = ids.back();
    if (last == ID_T || last == ID_D) {
        ids.push_back(ID_IH_RED); str.push_back(0);
        ids.push_back(ID_D);      str.push_back(0);
    } else if (is_voiceless(last)) {
        ids.push_back(ID_T); str.push_back(0);
    } else {
        ids.push_back(ID_D); str.push_back(0);
    }
}

/* Fix known upstream lexicon.tsv errata & missing historical/nautical words */
bool lookup_errata(const std::string &lower,
                   std::vector<uint8_t> &out_ids,
                   std::vector<uint8_t> &out_stress) {
    struct Entry { const char *w; uint8_t len; uint8_t ids[12]; uint8_t st[12]; };
    static const Entry kFixes[] = {
        { "scythe",        3, { ID_S, ID_AY, ID_DH },                                                        { 0, 1, 0 } },
        { "scythes",       4, { ID_S, ID_AY, ID_DH, ID_Z },                                                  { 0, 1, 0, 0 } },
        { "scythed",       4, { ID_S, ID_AY, ID_DH, ID_D },                                                  { 0, 1, 0, 0 } },
        { "scything",      5, { ID_S, ID_AY, ID_DH, ID_IH, ID_NG },                                          { 0, 1, 0, 0, 0 } },
        { "gunwale",       4, { ID_G, ID_AH, ID_N, ID_SYL_L },                                               { 0, 1, 0, 0 } },
        { "gunwales",      5, { ID_G, ID_AH, ID_N, ID_SYL_L, ID_Z },                                         { 0, 1, 0, 0, 0 } },
        { "forecastle",    5, { ID_F, ID_OW, ID_K, ID_S, ID_SYL_L },                                         { 0, 1, 0, 0, 0 } },
        { "boatswain",     5, { ID_B, ID_OW, ID_S, ID_SCHWA, ID_N },                                         { 0, 1, 0, 0, 0 } },
        { "dragoon",       6, { ID_D, ID_R, ID_SCHWA, ID_G, ID_UW, ID_N },                                   { 0, 0, 0, 0, 1, 0 } },
        { "dragoons",      7, { ID_D, ID_R, ID_SCHWA, ID_G, ID_UW, ID_N, ID_Z },                             { 0, 0, 0, 0, 1, 0, 0 } },
        { "doubloon",      6, { ID_D, ID_AH, ID_B, ID_L, ID_UW, ID_N },                                      { 0, 0, 0, 0, 1, 0 } },
        { "doubloons",     7, { ID_D, ID_AH, ID_B, ID_L, ID_UW, ID_N, ID_Z },                                { 0, 0, 0, 0, 1, 0, 0 } },
        { "baccalaureate", 9, { ID_B, ID_AE, ID_K, ID_SCHWA, ID_L, ID_AOR, ID_I_SHORT, ID_SCHWA, ID_T },     { 0, 2, 0, 0, 0, 1, 0, 0, 0 } },
    };
    for (const auto &e : kFixes) {
        if (lower == e.w) {
            for (uint8_t i = 0; i < e.len; i++) {
                out_ids.push_back(e.ids[i]);
                out_stress.push_back(e.st[i]);
            }
            return true;
        }
    }
    return false;
}

/* Context-aware disambiguation for common English homographs whose default entry
 * in lexicon.tsv picks the less frequent literary reading (wound, wind, live, read, lead, tear). */
bool lookup_homograph(const std::string &w,
                      const std::string &prev_w,
                      const std::string &next_w,
                      std::vector<uint8_t> &out_ids,
                      std::vector<uint8_t> &out_stress) {
    auto emit = [&](std::initializer_list<uint8_t> ids, std::initializer_list<uint8_t> st) {
        out_ids.insert(out_ids.end(), ids.begin(), ids.end());
        out_stress.insert(out_stress.end(), st.begin(), st.end());
        return true;
    };
    auto is_aux = [](const std::string &s) {
        return s == "to" || s == "will" || s == "would" || s == "can" || s == "could" ||
               s == "may" || s == "might" || s == "must" || s == "shall" || s == "should" ||
               s == "did" || s == "do" || s == "does" || s == "not" || s == "don't" || s == "never";
    };
    if (w == "wound") {
        bool past_wind = (next_w == "up" || next_w == "down" || next_w == "around" ||
                          next_w == "round" || next_w == "back" || next_w == "through" ||
                          next_w == "itself" || next_w == "about");
        if (past_wind) return emit({ ID_W, ID_AW, ID_N, ID_D }, { 0, 1, 0, 0 });
        return emit({ ID_W, ID_UW, ID_N, ID_D }, { 0, 1, 0, 0 });
    }
    if (w == "wind") {
        bool verb_wind = is_aux(prev_w) || next_w == "up" || next_w == "down" || next_w == "around";
        if (verb_wind) return emit({ ID_W, ID_AY, ID_N, ID_D }, { 0, 1, 0, 0 });
        return emit({ ID_W, ID_IH, ID_N, ID_D }, { 0, 1, 0, 0 });
    }
    if (w == "live") {
        bool adj_live = (prev_w == "a" || prev_w == "an" || prev_w == "the" || prev_w == "some") &&
                        !(next_w == "in" || next_w == "at" || next_w == "on" || next_w == "with" ||
                          next_w == "by" || next_w == "for" || next_w == "to" || next_w == "here" || next_w == "there");
        if (adj_live) return emit({ ID_L, ID_AY, ID_V }, { 0, 1, 0 });
        return emit({ ID_L, ID_IH, ID_V }, { 0, 1, 0 });
    }
    if (w == "read") {
        bool pres_read = is_aux(prev_w) || prev_w == "i" || prev_w == "you" || prev_w == "we" ||
                         prev_w == "they" || prev_w == "please" || prev_w == "let";
        if (pres_read) return emit({ ID_R, ID_IY, ID_D }, { 0, 1, 0 });
        return emit({ ID_R, ID_EH, ID_D }, { 0, 1, 0 });
    }
    if (w == "lead") {
        bool metal = (prev_w == "of" || prev_w == "like" || prev_w == "as" || prev_w == "heavy" ||
                      prev_w == "molten" || prev_w == "hot" || prev_w == "cold" || prev_w == "solid" ||
                      prev_w == "grey" || prev_w == "gray" || prev_w == "black" || prev_w == "white");
        if (metal) return emit({ ID_L, ID_EH, ID_D }, { 0, 1, 0 });
        return emit({ ID_L, ID_IY, ID_D }, { 0, 1, 0 });
    }
    if (w == "tear") {
        bool noun_tear = (prev_w == "a" || prev_w == "one" || prev_w == "each" || prev_w == "single" ||
                          prev_w == "shed" || prev_w == "the" || prev_w == "her" || prev_w == "his") &&
                         !(next_w == "up" || next_w == "down" || next_w == "out" || next_w == "off" ||
                           next_w == "apart" || next_w == "away" || next_w == "open" || next_w == "through");
        if (noun_tear) return emit({ ID_T, 69 }, { 0, 1 }); /* 69 = ɪɹ */
        return emit({ ID_T, 70 }, { 0, 1 });                /* 70 = ɛɹ */
    }
    return false;
}

inline bool is_phone_or_unk(uint8_t id) {
    return id >= 17 || id == TOK_UNK;
}

uint8_t map_punct(char c) {
    switch (c) {
        case ',': return TOK_COMMA;
        case '.': return TOK_DOT;
        case '?': return TOK_QUEST;
        case '!': return TOK_BANG;
        case ';': return TOK_SEMI;
        case ':': return TOK_COLON;
        case '"': return TOK_DQUOT;
        case '(': case '[': case '{': return TOK_LPAR;
        case ')': case ']': case '}': return TOK_RPAR;
        default: return 255;
    }
}

std::string normalize_voca_text(const std::string &in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (size_t i = 0; i < in.size(); ) {
        unsigned char c = (unsigned char)in[i];
        if (c == 0xE2 && i + 2 < in.size() && (unsigned char)in[i + 1] == 0x80) {
            unsigned char b2 = (unsigned char)in[i + 2];
            if (b2 == 0x98 || b2 == 0x99) { out.push_back('\''); i += 3; continue; }
            if (b2 == 0x9C || b2 == 0x9D) { out.push_back('"'); i += 3; continue; }
            if (b2 == 0x93 || b2 == 0x94) { out.push_back(0x1F); i += 3; continue; } // em-dash marker
            if (b2 == 0xA6) { out.push_back(0x1E); i += 3; continue; } // ellipsis marker
        }
        if (c == '.' && i + 2 < in.size() && in[i + 1] == '.' && in[i + 2] == '.') {
            out.push_back(0x1E);
            i += 3;
            while (i < in.size() && in[i] == '.') i++;
            continue;
        }
        if (c == '-' && i + 1 < in.size() && in[i + 1] == '-') {
            out.push_back(0x1F);
            i += 2;
            while (i < in.size() && in[i] == '-') i++;
            continue;
        }
        out.push_back((char)c);
        i++;
    }
    return out;
}

} // namespace

bool VocaG2P::load(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t hdr[16];
    if (std::fread(hdr, 1, 16, f) != 16 || std::memcmp(hdr, "VLX1", 4) != 0) {
        std::fclose(f);
        return false;
    }
    uint32_t ver = 0, n_words = 0;
    std::memcpy(&ver, hdr + 4, 4);
    std::memcpy(&n_words, hdr + 8, 4);
    if (ver != 1 || n_words == 0 || n_words > 500000) {
        std::fclose(f);
        return false;
    }
    offsets_.resize(n_words);
    if (std::fread(offsets_.data(), 4, n_words, f) != n_words) {
        std::fclose(f);
        offsets_.clear();
        return false;
    }
    long cur = std::ftell(f);
    std::fseek(f, 0, SEEK_END);
    long end = std::ftell(f);
    std::fseek(f, cur, SEEK_SET);
    size_t bsz = (end > cur) ? (size_t)(end - cur) : 0;
    blob_.resize(bsz);
    if (bsz > 0 && std::fread(blob_.data(), 1, bsz, f) != bsz) {
        std::fclose(f);
        offsets_.clear();
        return false;
    }
    std::fclose(f);
    return true;
}

bool VocaG2P::lookup(const std::string &lower,
                     std::vector<uint8_t> &out_ids,
                     std::vector<uint8_t> &out_stress) const {
    if (offsets_.empty() || lower.empty()) return false;
    size_t lo = 0, hi = offsets_.size();
    const size_t llen = lower.size();
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        uint32_t off = offsets_[mid];
        if (off >= blob_.size()) return false;
        uint8_t wlen = blob_[off];
        const char *wp = (const char *)(blob_.data() + off + 1);
        size_t cl = std::min((size_t)wlen, llen);
        int cmp = std::memcmp(wp, lower.data(), cl);
        if (cmp == 0) {
            if (wlen == llen) {
                size_t poff = off + 1 + wlen;
                if (poff >= blob_.size()) return false;
                uint8_t plen = blob_[poff];
                if (poff + 1 + plen > blob_.size()) return false;
                for (uint8_t i = 0; i < plen; i++) {
                    uint8_t code = blob_[poff + 1 + i];
                    out_ids.push_back((uint8_t)(code % 76));
                    out_stress.push_back((uint8_t)(code / 76));
                }
                return true;
            }
            cmp = (wlen < llen) ? -1 : 1;
        }
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

bool VocaG2P::resolve_word(const std::string &lower,
                           std::vector<uint8_t> &out_ids,
                           std::vector<uint8_t> &out_stress,
                           int depth) const {
    if (lower.empty()) return false;
    if (lookup_errata(lower, out_ids, out_stress)) return true;
    if (lookup(lower, out_ids, out_stress)) return true;
    if (depth >= 2) return false;

    const size_t n = lower.size();
    auto ends = [&](const char *suf) -> bool {
        size_t sl = std::strlen(suf);
        return n > sl + 1 && lower.compare(n - sl, sl, suf) == 0;
    };
    auto try_stem = [&](const std::string &stem, std::vector<uint8_t> &si, std::vector<uint8_t> &ss) -> bool {
        if (stem.size() < 2) return false;
        si.clear(); ss.clear();
        return resolve_word(stem, si, ss, depth + 1);
    };
    auto commit = [&](const std::vector<uint8_t> &si, const std::vector<uint8_t> &ss,
                      const std::initializer_list<uint8_t> &add_ids) -> bool {
        out_ids.insert(out_ids.end(), si.begin(), si.end());
        out_stress.insert(out_stress.end(), ss.begin(), ss.end());
        for (uint8_t id : add_ids) { out_ids.push_back(id); out_stress.push_back(0); }
        return true;
    };

    std::vector<uint8_t> si, ss;

    /* 1. Possessive 's / s' */
    if (n > 2 && lower.compare(n - 2, 2, "'s") == 0) {
        if (try_stem(lower.substr(0, n - 2), si, ss)) {
            append_plural_s(si, ss);
            return commit(si, ss, {});
        }
    }

    /* 2. Plurals & 3rd-person singular (-ies, -ves, -es, -s) */
    if (ends("ies") && n >= 5) {
        if (try_stem(lower.substr(0, n - 3) + "y", si, ss)) {
            append_plural_s(si, ss);
            return commit(si, ss, {});
        }
    }
    if (ends("ves") && n >= 5) {
        std::string base = lower.substr(0, n - 3);
        if (try_stem(base + "fe", si, ss) || try_stem(base + "f", si, ss)) {
            if (!si.empty() && si.back() == ID_F) si.back() = ID_V;
            append_plural_s(si, ss);
            return commit(si, ss, {});
        }
    }
    if (ends("es") && n >= 4) {
        if (try_stem(lower.substr(0, n - 1), si, ss) || try_stem(lower.substr(0, n - 2), si, ss)) {
            append_plural_s(si, ss);
            return commit(si, ss, {});
        }
    }
    if (n >= 4 && lower.back() == 's' && lower[n - 2] != 's') {
        if (try_stem(lower.substr(0, n - 1), si, ss)) {
            append_plural_s(si, ss);
            return commit(si, ss, {});
        }
    }

    /* 3. Adverbs (-ally, -ily, -bly, -ly) -> fixes "caressingly", "unhurriedly", etc. */
    if (ends("ally") && n >= 6) {
        if (try_stem(lower.substr(0, n - 4), si, ss)) return commit(si, ss, { ID_SYL_L, ID_I_SHORT });
    }
    if (ends("ily") && n >= 5) {
        if (try_stem(lower.substr(0, n - 3) + "y", si, ss)) {
            if (!si.empty() && (si.back() == ID_I_SHORT || si.back() == ID_IY)) {
                si.back() = ID_IH_RED;
            }
            return commit(si, ss, { ID_L, ID_I_SHORT });
        }
    }
    if (ends("ly") && n >= 4) {
        if (try_stem(lower.substr(0, n - 2), si, ss)) {
            return commit(si, ss, { ID_L, ID_I_SHORT });
        }
        if (ends("bly") && try_stem(lower.substr(0, n - 1) + "e", si, ss)) {
            return commit(si, ss, { ID_I_SHORT });
        }
    }

    /* 4. Past / Participle (-ied, -ed, -d) */
    if (ends("ied") && n >= 5) {
        if (try_stem(lower.substr(0, n - 3) + "y", si, ss)) {
            append_past_ed(si, ss);
            return commit(si, ss, {});
        }
    }
    if (ends("ed") && n >= 4) {
        std::string st2 = lower.substr(0, n - 2);
        std::string st1 = lower.substr(0, n - 1);
        if (try_stem(st2, si, ss) || try_stem(st1, si, ss) ||
            (st2.size() >= 3 && st2[st2.size() - 1] == st2[st2.size() - 2] &&
             try_stem(st2.substr(0, st2.size() - 1), si, ss))) {
            append_past_ed(si, ss);
            return commit(si, ss, {});
        }
    }

    /* 5. Progressive (-ing) */
    if (ends("ing") && n >= 5) {
        std::string st = lower.substr(0, n - 3);
        if (try_stem(st, si, ss) || try_stem(st + "e", si, ss) ||
            (st.size() >= 3 && st[st.size() - 1] == st[st.size() - 2] &&
             try_stem(st.substr(0, st.size() - 1), si, ss)) ||
            (st.size() >= 2 && st.back() == 'y' && try_stem(st.substr(0, st.size() - 1) + "ie", si, ss))) {
            return commit(si, ss, { ID_IH, ID_NG });
        }
    }

    /* 6. Productive Derivational Suffixes */
    struct SufRule { const char *suf; uint8_t plen; uint8_t ph[4]; };
    static const SufRule kSufs[] = {
        { "ness",  3, { ID_N, ID_SCHWA, ID_S } },
        { "ment",  4, { ID_M, ID_SCHWA, ID_N, ID_T } },
        { "less",  3, { ID_L, ID_SCHWA, ID_S } },
        { "ful",   2, { ID_F, ID_SYL_L } },
        { "ship",  3, { ID_SH, ID_IH, ID_P } },
        { "like",  3, { ID_L, ID_AY, ID_K } },
        { "wards", 4, { ID_W, ID_ER, ID_D, ID_Z } },
        { "ward",  3, { ID_W, ID_ER, ID_D } },
        { "ish",   2, { ID_IH, ID_SH } },
        { "able",  3, { ID_SCHWA, ID_B, ID_SYL_L } },
        { "ible",  3, { ID_SCHWA, ID_B, ID_SYL_L } },
        { "eous",  2, { ID_SCHWA, ID_S } },
        { "ious",  2, { ID_SCHWA, ID_S } },
        { "ous",   2, { ID_SCHWA, ID_S } },
        { "est",   3, { ID_IH_RED, ID_S, ID_T } },
        { "er",    1, { ID_ER } },
    };
    for (const auto &sr : kSufs) {
        size_t sl = std::strlen(sr.suf);
        if (n <= sl + 2 || lower.compare(n - sl, sl, sr.suf) != 0) continue;
        std::string st = lower.substr(0, n - sl);
        bool hit = false;
        if (std::strcmp(sr.suf, "eous") == 0 || std::strcmp(sr.suf, "ious") == 0) {
            /* "piteous" -> "pity" + "əs", "bounteous" -> "bounty" + "əs", "plenteous" -> "plenty" + "əs" */
            hit = try_stem(st + "y", si, ss);
            if (!hit && try_stem(st, si, ss)) {
                si.push_back(ID_I_SHORT); ss.push_back(0);
                hit = true;
            }
        } else {
            hit = try_stem(st, si, ss) || try_stem(st + "e", si, ss);
            if (!hit && st.size() >= 3 && st.back() == 'i') {
                hit = try_stem(st.substr(0, st.size() - 1) + "y", si, ss);
            }
            if (!hit && st.size() >= 3 && st[st.size() - 1] == st[st.size() - 2]) {
                hit = try_stem(st.substr(0, st.size() - 1), si, ss);
            }
        }
        if (hit) {
            out_ids.insert(out_ids.end(), si.begin(), si.end());
            out_stress.insert(out_stress.end(), ss.begin(), ss.end());
            for (uint8_t k = 0; k < sr.plen; k++) { out_ids.push_back(sr.ph[k]); out_stress.push_back(0); }
            return true;
        }
    }

    /* 7. Productive Prefixes */
    struct PfxRule { const char *pfx; uint8_t plen; uint8_t ph[4]; uint8_t st[4]; };
    static const PfxRule kPfxs[] = {
        { "under", 4, { ID_AH, ID_N, ID_D, ID_ER }, { 2, 0, 0, 0 } },
        { "over",  3, { ID_OW, ID_V, ID_ER },       { 2, 0, 0 } },
        { "semi",  4, { ID_S, ID_EH, ID_M, ID_I_SHORT }, { 0, 2, 0, 0 } },
        { "self",  4, { ID_S, ID_EH, ID_L, ID_F },  { 0, 2, 0, 0 } },
        { "half",  3, { ID_H, ID_AE, ID_F },        { 0, 2, 0 } },
        { "fore",  2, { ID_F, ID_AOR },             { 0, 2 } },
        { "dis",   3, { ID_D, ID_IH, ID_S },        { 0, 0, 0 } },
        { "mis",   3, { ID_M, ID_IH, ID_S },        { 0, 0, 0 } },
        { "out",   2, { ID_AW, ID_T },              { 2, 0 } },
        { "non",   3, { ID_N, ID_AA, ID_N },        { 0, 2, 0 } },
        { "pre",   3, { ID_P, ID_R, ID_IY },        { 0, 0, 0 } },
        { "un",    2, { ID_AH, ID_N },              { 0, 0 } },
        { "re",    2, { ID_R, ID_IY },              { 0, 0 } },
    };
    for (const auto &pr : kPfxs) {
        size_t pl = std::strlen(pr.pfx);
        if (n <= pl + 3 || lower.compare(0, pl, pr.pfx) != 0) continue;
        if (try_stem(lower.substr(pl), si, ss)) {
            for (uint8_t k = 0; k < pr.plen; k++) { out_ids.push_back(pr.ph[k]); out_stress.push_back(pr.st[k]); }
            out_ids.insert(out_ids.end(), si.begin(), si.end());
            out_stress.insert(out_stress.end(), ss.begin(), ss.end());
            return true;
        }
    }

    /* 8. Compound Word Splitter (e.g. "swordsman" -> "swords" + "man", "quarterdeck" -> "quarter" + "deck") */
    if (n >= 7) {
        std::vector<uint8_t> li, ls, ri, rs;
        for (size_t sp = n - 3; sp >= 3; sp--) {
            li.clear(); ls.clear(); ri.clear(); rs.clear();
            if (lookup(lower.substr(0, sp), li, ls) && lookup(lower.substr(sp), ri, rs)) {
                /* Demote secondary part's primary stress -> secondary stress for natural English compounds */
                for (uint8_t &s : rs) if (s == 1) s = 2;
                out_ids.insert(out_ids.end(), li.begin(), li.end());
                out_stress.insert(out_stress.end(), ls.begin(), ls.end());
                out_ids.insert(out_ids.end(), ri.begin(), ri.end());
                out_stress.insert(out_stress.end(), rs.begin(), rs.end());
                return true;
            }
            if (sp == 3) break;
        }
    }
    return false;
}

void VocaG2P::fallback_oov(const std::string &lower,
                           std::vector<uint8_t> &out_ids,
                           std::vector<uint8_t> &out_stress) const {
    bool stressed = false;
    auto push = [&](uint8_t id, bool is_v = false) {
        out_ids.push_back(id);
        if (is_v && !stressed) { stressed = true; out_stress.push_back(1); }
        else out_stress.push_back(0);
    };
    const size_t n = lower.size();
    for (size_t i = 0; i < n; ) {
        char c  = lower[i];
        char c1 = (i + 1 < n) ? lower[i + 1] : 0;
        char c2 = (i + 2 < n) ? lower[i + 2] : 0;
        char c3 = (i + 3 < n) ? lower[i + 3] : 0;
        if (c == 't' && c1 == 'i' && c2 == 'o' && c3 == 'n') {
            push(ID_SH); push(ID_SCHWA); push(ID_N); i += 4; continue;
        }
        if (c == 's' && c1 == 'i' && c2 == 'o' && c3 == 'n') {
            push((i > 0 && is_vowel_ch(lower[i - 1])) ? ID_ZH : ID_SH);
            push(ID_SCHWA); push(ID_N); i += 4; continue;
        }
        if ((c == 'c' || c == 't') && c1 == 'i' && c2 == 'o' && c3 == 'u' && i + 4 < n && lower[i + 4] == 's') {
            push(ID_SH); push(ID_SCHWA); push(ID_S); i += 5; continue;
        }
        if ((c == 'e' || c == 'i') && c1 == 'o' && c2 == 'u' && c3 == 's') {
            push(ID_I_SHORT); push(ID_SCHWA); push(ID_S); i += 4; continue;
        }
        if (c == 'o' && c1 == 'u' && c2 == 's' && i + 3 == n) {
            push(ID_SCHWA); push(ID_S); i += 3; continue;
        }
        if (c == 'o' && c1 == 'o' && c2 == 'n' && (i + 3 == n || (i + 4 == n && c3 == 's'))) {
            /* Final-stressed -oon / -oons (e.g. "dragoon", "poltroon", "pantaloon") */
            for (uint8_t &s : out_stress) if (s == 1) s = 0;
            out_ids.push_back(ID_UW); out_stress.push_back(1); stressed = true;
            push(ID_N);
            i += 3; continue;
        }
        if (c == 'o' && c1 == 'u' && c2 == 'g' && c3 == 'h' && i + 4 < n && lower[i + 4] == 't') {
            push(ID_AO, true); push(ID_T); i += 5; continue;
        }
        if (c == 'o' && c1 == 'u' && c2 == 'l' && c3 == 'd') {
            push(ID_UH, true); push(ID_D); i += 4; continue;
        }
        if (c == 't' && c1 == 'c' && c2 == 'h') { push(ID_CH); i += 3; continue; }
        if (c == 'd' && c1 == 'g' && c2 == 'e') { push(ID_JH); i += 3; continue; }
        if (c == 'i' && c1 == 'g' && c2 == 'h') { push(ID_AY, true); i += 3; continue; }
        if (c == 's' && c1 == 'c' && (c2 == 'e' || c2 == 'i' || c2 == 'y')) { push(ID_S); i += 2; continue; }
        if (i == 0 && c == 'k' && c1 == 'n') { push(ID_N); i += 2; continue; }
        if (i == 0 && c == 'w' && c1 == 'r') { push(ID_R); i += 2; continue; }
        if (c == 'w' && c1 == 'h') { push((c2 == 'o') ? ID_H : ID_W); i += 2; continue; }
        if (c == 'c' && c1 == 'h') { push(ID_CH); i += 2; continue; }
        if (c == 's' && c1 == 'h') { push(ID_SH); i += 2; continue; }
        if (c == 't' && c1 == 'h') { push(ID_TH); i += 2; continue; }
        if (c == 'p' && c1 == 'h') { push(ID_F);  i += 2; continue; }
        if (c == 'n' && c1 == 'g') { push(ID_NG); i += 2; continue; }
        if (c == 'c' && c1 == 'k') { push(ID_K);  i += 2; continue; }
        if (c == 'q' && c1 == 'u') { push(ID_K); push(ID_W); i += 2; continue; }
        if (c == 'e' && (c1 == 'e' || c1 == 'a')) { push(ID_IY, true); i += 2; continue; }
        if (c == 'o' && c1 == 'o') { push(ID_UW, true); i += 2; continue; }
        if (c == 'o' && c1 == 'u') { push(ID_AW, true); i += 2; continue; }
        if (c == 'o' && c1 == 'w') { push(ID_OW, true); i += 2; continue; }
        if (c == 'o' && (c1 == 'i' || c1 == 'y')) { push(ID_OY, true); i += 2; continue; }
        if (c == 'a' && (c1 == 'i' || c1 == 'y')) { push(ID_EY, true); i += 2; continue; }
        if (c == 'a' && c1 == 'w') { push(ID_AO, true); i += 2; continue; }
        if (c == 'a' && c1 == 'r' && !is_vowel_ch(c2)) { push(ID_AAR, true); i += 2; continue; }
        if (c == 'o' && c1 == 'r' && !is_vowel_ch(c2)) { push(ID_AOR, true); i += 2; continue; }
        if ((c == 'e' || c == 'i' || c == 'u') && c1 == 'r' && !is_vowel_ch(c2)) { push(ID_ER, true); i += 2; continue; }
        if (i + 2 == n && c == 'l' && c1 == 'e' && i > 0 && !is_vowel_ch(lower[i - 1])) {
            push(ID_SYL_L); i += 2; continue;
        }
        if (c == c1 && c >= 'a' && c <= 'z' && c != 'e' && c != 'o') { i++; continue; }

        /* Silent-e vowel lengthening (VCe at end of word, e.g. "kane", "tove", "lyre") */
        const bool magic_e = (i + 3 == n && c1 != 0 && !is_vowel_ch(c1) && c2 == 'e');
        switch (c) {
            case 'a': push(magic_e ? ID_EY : ID_AE, true); break;
            case 'b': push(ID_B); break;
            case 'c': push((c1 == 'e' || c1 == 'i' || c1 == 'y') ? ID_S : ID_K); break;
            case 'd': push(ID_D); break;
            case 'e': if (i + 1 == n && n > 2) break; push(magic_e ? ID_IY : ID_EH, true); break;
            case 'f': push(ID_F); break;
            case 'g': push((c1 == 'e' || c1 == 'i' || c1 == 'y') ? ID_JH : ID_G); break;
            case 'h': push(ID_H); break;
            case 'i': push(magic_e ? ID_AY : ID_IH, true); break;
            case 'j': push(ID_JH); break;
            case 'k': push(ID_K); break;
            case 'l': push(ID_L); break;
            case 'm': push(ID_M); break;
            case 'n': push(ID_N); break;
            case 'o': push(magic_e ? ID_OW : ID_AA, true); break;
            case 'p': push(ID_P); break;
            case 'q': push(ID_K); break;
            case 'r': push(ID_R); break;
            case 's': push(ID_S); break;
            case 't': push(ID_T); break;
            case 'u': push(magic_e ? ID_UW : ID_AH, true); break;
            case 'v': push(ID_V); break;
            case 'w': push(ID_W); break;
            case 'x': push(ID_K); push(ID_S); break;
            case 'y':
                if (i == 0) push(ID_J);
                else if (i + 1 == n) push(n <= 3 ? ID_AY : ID_I_SHORT, n <= 3);
                else push(magic_e ? ID_AY : ID_IH, true);
                break;
            case 'z': push(ID_Z); break;
            default: break;
        }
        i++;
    }
}

VocaTokenSeq VocaG2P::phonemize(const std::string &raw_text) const {
    std::string text = normalize_voca_text(raw_text);
    VocaTokenSeq seq;
    seq.token_ids.push_back(TOK_BOS);
    seq.stress.push_back(0);

    auto push_punct = [&](uint8_t pt) {
        if (pt == 255) return;
        if (!seq.token_ids.empty() && seq.token_ids.back() == pt) return;
        seq.token_ids.push_back(pt);
        seq.stress.push_back(0);
    };

    int word_idx = 0;
    std::string prev_word;
    size_t i = 0, n = text.size();
    while (i < n) {
        while (i < n && std::isspace((unsigned char)text[i])) i++;
        if (i >= n) break;
        size_t j = i;
        while (j < n && !std::isspace((unsigned char)text[j])) j++;
        std::string tok = text.substr(i, j - i);
        i = j;

        /* Peek next clean lowercase word for homograph disambiguation */
        std::string next_word;
        {
            size_t ni = i;
            while (ni < n && std::isspace((unsigned char)text[ni])) ni++;
            size_t nj = ni;
            while (nj < n && !std::isspace((unsigned char)text[nj])) nj++;
            if (nj > ni) {
                size_t na = ni, nb = nj;
                while (na < nb && !std::isalnum((unsigned char)text[na]) && text[na] != '\'') na++;
                while (nb > na && !std::isalnum((unsigned char)text[nb - 1]) && text[nb - 1] != '\'') nb--;
                if (nb > na) {
                    next_word = text.substr(na, nb - na);
                    for (char &ch : next_word) ch = (char)std::tolower((unsigned char)ch);
                }
            }
        }

        size_t a = 0;
        while (a < tok.size() && !std::isalnum((unsigned char)tok[a]) && tok[a] != '\'') a++;
        size_t b = tok.size();
        while (b > a && !std::isalnum((unsigned char)tok[b - 1]) && tok[b - 1] != '\'') b--;

        /* Leading punctuation */
        for (size_t k = 0; k < a; k++) {
            if (tok[k] == 0x1F) push_punct(TOK_EMDSH);
            else if (tok[k] == 0x1E) push_punct(TOK_ELLIP);
            else push_punct(map_punct(tok[k]));
        }

        if (b > a) {
            std::string core = tok.substr(a, b - a);
            /* Trim stray outer apostrophes if not a known contraction */
            std::string lo = core;
            for (char &ch : lo) ch = (char)std::tolower((unsigned char)ch);

            if (!seq.token_ids.empty() && is_phone_or_unk((uint8_t)seq.token_ids.back())) {
                seq.token_ids.push_back(TOK_SP);
                seq.stress.push_back(0);
            }

            int span_start = (int)seq.token_ids.size();
            std::vector<uint8_t> pids, pstr;
            bool ok = lookup_homograph(lo, prev_word, next_word, pids, pstr) ||
                      resolve_word(lo, pids, pstr);
            if (!ok && lo.size() > 1 && (lo.front() == '\'' || lo.back() == '\'')) {
                std::string stripped = lo;
                while (!stripped.empty() && stripped.front() == '\'') stripped.erase(stripped.begin());
                while (!stripped.empty() && stripped.back() == '\'') stripped.pop_back();
                if (!stripped.empty()) {
                    ok = lookup_homograph(stripped, prev_word, next_word, pids, pstr) ||
                         resolve_word(stripped, pids, pstr);
                }
            }
            if (!ok && lo.find('-') != std::string::npos) {
                size_t p0 = 0;
                while (p0 <= lo.size()) {
                    size_t p1 = lo.find('-', p0);
                    if (p1 == std::string::npos) p1 = lo.size();
                    if (p1 > p0) {
                        std::string part = lo.substr(p0, p1 - p0);
                        if (!pids.empty()) { pids.push_back(TOK_SP); pstr.push_back(0); }
                        if (!resolve_word(part, pids, pstr)) fallback_oov(part, pids, pstr);
                    }
                    if (p1 == lo.size()) break;
                    p0 = p1 + 1;
                }
                ok = !pids.empty();
            }
            if (!ok) {
                fallback_oov(lo, pids, pstr);
            }
            for (size_t k = 0; k < pids.size(); k++) {
                seq.token_ids.push_back(pids[k]);
                seq.stress.push_back(pstr[k]);
            }
            int span_end = (int)seq.token_ids.size();
            seq.word_spans.push_back({word_idx++, span_start, span_end});
            prev_word = std::move(lo);
        }

        /* Trailing punctuation */
        for (size_t k = b; k < tok.size(); k++) {
            if (tok[k] == 0x1F) push_punct(TOK_EMDSH);
            else if (tok[k] == 0x1E) push_punct(TOK_ELLIP);
            else push_punct(map_punct(tok[k]));
        }
    }

    seq.token_ids.push_back(TOK_EOS);
    seq.stress.push_back(0);
    return seq;
}

} // namespace voca
} // namespace ereader
