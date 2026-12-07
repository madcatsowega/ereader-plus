#include "nano_g2p.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>

namespace ereader {
namespace nano {

namespace {

/* Exact Kokoro vocab IDs from drmhse/nano-edge-tts-standalone config.json */
constexpr uint8_t TOK_PAD   = 0;
constexpr uint8_t TOK_SEMI  = 1;
constexpr uint8_t TOK_COLON = 2;
constexpr uint8_t TOK_COMMA = 3;
constexpr uint8_t TOK_DOT   = 4;
constexpr uint8_t TOK_BANG  = 5;
constexpr uint8_t TOK_QUEST = 6;
constexpr uint8_t TOK_EMDSH = 9;
constexpr uint8_t TOK_ELLIP = 10;
constexpr uint8_t TOK_DQUOT = 11;
constexpr uint8_t TOK_LPAR  = 12;
constexpr uint8_t TOK_RPAR  = 13;
constexpr uint8_t TOK_LQUOT = 14;
constexpr uint8_t TOK_RQUOT = 15;
constexpr uint8_t TOK_SP    = 16;

constexpr uint8_t ID_A_DIP  = 24;  /* 'A' = eɪ */
constexpr uint8_t ID_I_DIP  = 25;  /* 'I' = aɪ */
constexpr uint8_t ID_O_DIP  = 31;  /* 'O' = oʊ (US) */
constexpr uint8_t ID_Q_DIP  = 33;  /* 'Q' = əʊ (GB) */
constexpr uint8_t ID_W_DIP  = 39;  /* 'W' = aʊ */
constexpr uint8_t ID_Y_DIP  = 41;  /* 'Y' = ɔɪ */
constexpr uint8_t ID_SYL    = 42;  /* 'ᵊ' */
constexpr uint8_t ID_A_GB   = 43;  /* 'a' (GB trap) */
constexpr uint8_t ID_B      = 44;
constexpr uint8_t ID_D      = 46;
constexpr uint8_t ID_F      = 48;
constexpr uint8_t ID_H      = 50;
constexpr uint8_t ID_I_LONG = 51;  /* 'i' */
constexpr uint8_t ID_J      = 52;
constexpr uint8_t ID_K      = 53;
constexpr uint8_t ID_L      = 54;
constexpr uint8_t ID_M      = 55;
constexpr uint8_t ID_N      = 56;
constexpr uint8_t ID_P      = 58;
constexpr uint8_t ID_S      = 61;
constexpr uint8_t ID_T      = 62;
constexpr uint8_t ID_U_LONG = 63;  /* 'u' */
constexpr uint8_t ID_V      = 64;
constexpr uint8_t ID_W      = 65;
constexpr uint8_t ID_Z      = 68;
constexpr uint8_t ID_AA     = 69;  /* 'ɑ' */
constexpr uint8_t ID_LOT_GB = 71;  /* 'ɒ' */
constexpr uint8_t ID_AE     = 72;  /* 'æ' */
constexpr uint8_t ID_AO     = 76;  /* 'ɔ' */
constexpr uint8_t ID_DH     = 81;  /* 'ð' */
constexpr uint8_t ID_JH     = 82;  /* 'ʤ' */
constexpr uint8_t ID_SCHWA  = 83;  /* 'ə' */
constexpr uint8_t ID_EH     = 86;  /* 'ɛ' */
constexpr uint8_t ID_ER     = 87;  /* 'ɜ' */
constexpr uint8_t ID_G      = 92;  /* 'ɡ' */
constexpr uint8_t ID_IH     = 102; /* 'ɪ' */
constexpr uint8_t ID_NG     = 112; /* 'ŋ' */
constexpr uint8_t ID_TH     = 119; /* 'θ' */
constexpr uint8_t ID_R      = 123; /* 'ɹ' */
constexpr uint8_t ID_SH     = 131; /* 'ʃ' */
constexpr uint8_t ID_CH     = 133; /* 'ʧ' */
constexpr uint8_t ID_UH     = 135; /* 'ʊ' */
constexpr uint8_t ID_AH     = 138; /* 'ʌ' */
constexpr uint8_t ID_ZH     = 147; /* 'ʒ' */
constexpr uint8_t ID_STR1   = 156; /* 'ˈ' */
constexpr uint8_t ID_STR2   = 157; /* 'ˌ' */
constexpr uint8_t ID_LEN    = 158; /* 'ː' */
constexpr uint8_t ID_IH_RED = 177; /* 'ᵻ' */

/* Exact Penn Treebank tag IDs from config.json */
constexpr uint8_t TAG_PAD   = 0;
constexpr uint8_t TAG_SP    = 1;
constexpr uint8_t TAG_LQUOT = 2;  /* `` */
constexpr uint8_t TAG_WP    = 3;
constexpr uint8_t TAG_DT    = 4;
constexpr uint8_t TAG_NN    = 5;
constexpr uint8_t TAG_DOT   = 6;  /* . */
constexpr uint8_t TAG_RQUOT = 7;  /* '' */
constexpr uint8_t TAG_VBD   = 8;
constexpr uint8_t TAG_NNP   = 9;
constexpr uint8_t TAG_COMMA = 10; /* , */
constexpr uint8_t TAG_JJ    = 11;
constexpr uint8_t TAG_VB    = 12;
constexpr uint8_t TAG_IN    = 13;
constexpr uint8_t TAG_RB    = 14;
constexpr uint8_t TAG_CD    = 15;
constexpr uint8_t TAG_MD    = 16;
constexpr uint8_t TAG_VBN   = 17;
constexpr uint8_t TAG_COLON = 18; /* : */
constexpr uint8_t TAG_CC    = 19;
constexpr uint8_t TAG_PRP   = 20;
constexpr uint8_t TAG_VBP   = 21;
constexpr uint8_t TAG_WRB   = 22;
constexpr uint8_t TAG_VBG   = 23;
constexpr uint8_t TAG_VBZ   = 24;
constexpr uint8_t TAG_EX    = 25;
constexpr uint8_t TAG_TO    = 26;
constexpr uint8_t TAG_NNS   = 27;
constexpr uint8_t TAG_PDT   = 28;
constexpr uint8_t TAG_JJR   = 29;
constexpr uint8_t TAG_PRPS  = 30; /* PRP$ */
constexpr uint8_t TAG_UH    = 31;
constexpr uint8_t TAG_JJS   = 32;
constexpr uint8_t TAG_WDT   = 34;
constexpr uint8_t TAG_RP    = 36;
constexpr uint8_t TAG_LRB   = 39;
constexpr uint8_t TAG_RRB   = 40;
constexpr uint8_t TAG_POS   = 50;

inline bool is_kokoro_vowel(uint8_t id) {
    switch (id) {
        case ID_A_DIP: case ID_I_DIP: case ID_O_DIP: case ID_Q_DIP:
        case ID_W_DIP: case ID_Y_DIP: case ID_A_GB:  case ID_I_LONG:
        case ID_U_LONG: case ID_AA:   case ID_LOT_GB: case ID_AE:
        case ID_AO:    case ID_SCHWA: case ID_EH:    case ID_ER:
        case ID_IH:    case ID_UH:    case ID_AH:    case ID_IH_RED:
            return true;
        default:
            return false;
    }
}

inline bool is_sibilant(uint8_t id) {
    return id == ID_S || id == ID_Z || id == ID_SH || id == ID_ZH || id == ID_CH || id == ID_JH;
}

inline bool is_voiceless(uint8_t id) {
    return id == ID_P || id == ID_T || id == ID_K || id == ID_F || id == ID_TH ||
           id == ID_S || id == ID_SH || id == ID_CH;
}

inline bool is_ascii_vowel(char c) {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

inline std::string to_lower_ascii(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back((char)std::tolower(c));
    return out;
}

inline bool ends_with(const std::string &s, const char *suf) {
    size_t sl = std::strlen(suf);
    return s.size() >= sl && std::memcmp(s.data() + s.size() - sl, suf, sl) == 0;
}

inline bool starts_with(const std::string &s, const char *pre) {
    size_t pl = std::strlen(pre);
    return s.size() >= pl && std::memcmp(s.data(), pre, pl) == 0;
}

inline void append_plural_s(std::vector<uint8_t> &ph, char accent) {
    if (ph.empty()) { ph.push_back(ID_S); return; }
    uint8_t last = ph.back();
    if (is_sibilant(last)) {
        ph.push_back(accent == 'b' ? ID_IH : ID_IH_RED);
        ph.push_back(ID_Z);
    } else if (is_voiceless(last)) {
        ph.push_back(ID_S);
    } else {
        ph.push_back(ID_Z);
    }
}

inline void append_past_ed(std::vector<uint8_t> &ph, char accent) {
    if (ph.empty()) { ph.push_back(ID_D); return; }
    uint8_t last = ph.back();
    if (last == ID_T || last == ID_D) {
        ph.push_back(accent == 'b' ? ID_IH : ID_IH_RED);
        ph.push_back(ID_D);
    } else if (is_voiceless(last)) {
        ph.push_back(ID_T);
    } else {
        ph.push_back(ID_D);
    }
}

/* Strip primary stress when attaching a secondary/unstressed compound piece or prefix */
inline void demote_primary_stress(std::vector<uint8_t> &ph) {
    for (uint8_t &id : ph) {
        if (id == ID_STR1) id = ID_STR2;
    }
}

/* Map Penn Treebank tag ID to lexicon POS override keys */
inline uint8_t tag_to_coarse_pos(uint8_t tag) {
    switch (tag) {
        case TAG_NN: case TAG_NNS: case TAG_NNP: return 1; /* NOUN */
        case TAG_VB: case TAG_VBD: case TAG_VBG: case TAG_VBN: case TAG_VBP: case TAG_VBZ: return 2; /* VERB */
        case TAG_JJ: case TAG_JJR: case TAG_JJS: return 3; /* ADJ */
        case TAG_RB: return 4; /* ADV */
        case TAG_DT: case TAG_PDT: return 8; /* DT */
        default: return 0;
    }
}

inline uint8_t tag_to_exact_pos(uint8_t tag) {
    if (tag == TAG_VBD) return 5;
    if (tag == TAG_VBN) return 6;
    if (tag == TAG_VBP) return 7;
    return 0;
}

/* Closed-class Penn Treebank POS lookup (~55% of prose words!) */
uint8_t closed_class_tag(const std::string &lo) {
    static const struct { const char *w; uint8_t tag; } kClosed[] = {
        /* Determiners */
        {"the", TAG_DT}, {"a", TAG_DT}, {"an", TAG_DT}, {"this", TAG_DT}, {"that", TAG_DT},
        {"these", TAG_DT}, {"those", TAG_DT}, {"every", TAG_DT}, {"each", TAG_DT},
        {"some", TAG_DT}, {"any", TAG_DT}, {"no", TAG_DT}, {"either", TAG_DT}, {"neither", TAG_DT},
        {"another", TAG_DT}, {"all", TAG_PDT}, {"both", TAG_DT}, {"half", TAG_PDT}, {"such", TAG_PDT},
        /* Pronouns */
        {"i", TAG_PRP}, {"me", TAG_PRP}, {"you", TAG_PRP}, {"he", TAG_PRP}, {"him", TAG_PRP},
        {"she", TAG_PRP}, {"her", TAG_PRP}, {"it", TAG_PRP}, {"we", TAG_PRP}, {"us", TAG_PRP},
        {"they", TAG_PRP}, {"them", TAG_PRP}, {"myself", TAG_PRP}, {"himself", TAG_PRP},
        {"herself", TAG_PRP}, {"itself", TAG_PRP}, {"ourselves", TAG_PRP}, {"themselves", TAG_PRP},
        {"yourself", TAG_PRP}, {"my", TAG_PRPS}, {"your", TAG_PRPS}, {"his", TAG_PRPS},
        {"its", TAG_PRPS}, {"our", TAG_PRPS}, {"their", TAG_PRPS},
        /* Conjunctions */
        {"and", TAG_CC}, {"but", TAG_CC}, {"or", TAG_CC}, {"nor", TAG_CC}, {"yet", TAG_CC},
        /* TO */
        {"to", TAG_TO},
        /* Prepositions / Subordinators */
        {"of", TAG_IN}, {"in", TAG_IN}, {"on", TAG_IN}, {"at", TAG_IN}, {"by", TAG_IN},
        {"for", TAG_IN}, {"with", TAG_IN}, {"about", TAG_IN}, {"against", TAG_IN},
        {"between", TAG_IN}, {"into", TAG_IN}, {"through", TAG_IN}, {"during", TAG_IN},
        {"before", TAG_IN}, {"after", TAG_IN}, {"above", TAG_IN}, {"below", TAG_IN},
        {"from", TAG_IN}, {"up", TAG_IN}, {"down", TAG_IN}, {"out", TAG_RP}, {"off", TAG_RP},
        {"over", TAG_IN}, {"under", TAG_IN}, {"until", TAG_IN}, {"while", TAG_IN},
        {"as", TAG_IN}, {"than", TAG_IN}, {"if", TAG_IN}, {"because", TAG_IN},
        {"though", TAG_IN}, {"although", TAG_IN}, {"since", TAG_IN}, {"unless", TAG_IN},
        {"upon", TAG_IN}, {"within", TAG_IN}, {"without", TAG_IN}, {"among", TAG_IN},
        {"amongst", TAG_IN}, {"toward", TAG_IN}, {"towards", TAG_IN}, {"across", TAG_IN},
        {"behind", TAG_IN}, {"beneath", TAG_IN}, {"beside", TAG_IN}, {"beyond", TAG_IN},
        {"except", TAG_IN}, {"near", TAG_IN}, {"throughout", TAG_IN}, {"whether", TAG_IN},
        /* Modals */
        {"can", TAG_MD}, {"could", TAG_MD}, {"may", TAG_MD}, {"might", TAG_MD},
        {"must", TAG_MD}, {"shall", TAG_MD}, {"should", TAG_MD}, {"will", TAG_MD},
        {"would", TAG_MD}, {"ought", TAG_MD},
        /* Common auxiliaries / verbs */
        {"be", TAG_VB}, {"am", TAG_VBP}, {"is", TAG_VBZ}, {"are", TAG_VBP},
        {"was", TAG_VBD}, {"were", TAG_VBD}, {"been", TAG_VBN}, {"being", TAG_VBG},
        {"have", TAG_VBP}, {"has", TAG_VBZ}, {"had", TAG_VBD}, {"having", TAG_VBG},
        {"do", TAG_VBP}, {"does", TAG_VBZ}, {"did", TAG_VBD}, {"done", TAG_VBN},
        {"said", TAG_VBD}, {"says", TAG_VBZ}, {"say", TAG_VB}, {"went", TAG_VBD},
        {"came", TAG_VBD}, {"saw", TAG_VBD}, {"knew", TAG_VBD}, {"took", TAG_VBD},
        {"made", TAG_VBD}, {"gave", TAG_VBD}, {"found", TAG_VBD}, {"told", TAG_VBD},
        {"thought", TAG_VBD}, {"felt", TAG_VBD}, {"became", TAG_VBD}, {"left", TAG_VBD},
        {"brought", TAG_VBD}, {"began", TAG_VBD}, {"kept", TAG_VBD}, {"held", TAG_VBD},
        {"wrote", TAG_VBD}, {"stood", TAG_VBD}, {"heard", TAG_VBD}, {"meant", TAG_VBD},
        {"met", TAG_VBD}, {"paid", TAG_VBD}, {"sat", TAG_VBD}, {"spoke", TAG_VBD},
        {"grew", TAG_VBD}, {"lost", TAG_VBD}, {"fell", TAG_VBD}, {"sent", TAG_VBD},
        {"built", TAG_VBD}, {"caught", TAG_VBD}, {"drew", TAG_VBD}, {"broke", TAG_VBD},
        {"spent", TAG_VBD}, {"rose", TAG_VBD}, {"drove", TAG_VBD}, {"wore", TAG_VBD},
        /* WH-words */
        {"who", TAG_WP}, {"whom", TAG_WP}, {"what", TAG_WP}, {"whose", TAG_WP},
        {"which", TAG_WDT}, {"where", TAG_WRB}, {"when", TAG_WRB}, {"why", TAG_WRB},
        {"how", TAG_WRB}, {"there", TAG_EX},
        /* Common adverbs */
        {"not", TAG_RB}, {"never", TAG_RB}, {"always", TAG_RB}, {"often", TAG_RB},
        {"very", TAG_RB}, {"too", TAG_RB}, {"also", TAG_RB}, {"just", TAG_RB},
        {"only", TAG_RB}, {"now", TAG_RB}, {"then", TAG_RB}, {"here", TAG_RB},
        {"still", TAG_RB}, {"already", TAG_RB}, {"again", TAG_RB}, {"ever", TAG_RB},
        {"almost", TAG_RB}, {"enough", TAG_RB}, {"perhaps", TAG_RB}, {"quite", TAG_RB},
        {"rather", TAG_RB}, {"soon", TAG_RB}, {"well", TAG_RB}, {"so", TAG_RB},
        {"away", TAG_RB}, {"back", TAG_RB}, {"even", TAG_RB}, {"once", TAG_RB},
        {"more", TAG_JJR}, {"most", TAG_JJS}, {"less", TAG_JJR}, {"least", TAG_JJS},
        /* Interjections */
        {"oh", TAG_UH}, {"ah", TAG_UH}, {"yes", TAG_UH}, {"alas", TAG_UH}, {"well", TAG_RB},
        /* Cardinal words */
        {"one", TAG_CD}, {"two", TAG_CD}, {"three", TAG_CD}, {"four", TAG_CD},
        {"five", TAG_CD}, {"six", TAG_CD}, {"seven", TAG_CD}, {"eight", TAG_CD},
        {"nine", TAG_CD}, {"ten", TAG_CD}, {"hundred", TAG_CD}, {"thousand", TAG_CD},
    };
    for (const auto &kv : kClosed) {
        if (lo == kv.w) return kv.tag;
    }
    return 0;
}

/* Number to English words (cardinals + years + ordinals) */
void number_to_words(uint64_t n, std::vector<std::string> &out) {
    static const char *kOnes[] = {
        "zero","one","two","three","four","five","six","seven","eight","nine",
        "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"
    };
    static const char *kTens[] = {
        "","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"
    };
    if (n < 20) {
        out.push_back(kOnes[n]);
        return;
    }
    if (n < 100) {
        out.push_back(kTens[n / 10]);
        if (n % 10) out.push_back(kOnes[n % 10]);
        return;
    }
    if (n >= 1100 && n <= 2099 && (n % 100) != 0) {
        /* Natural year reading: 1685 -> sixteen eighty five, 2005 -> two thousand five */
        if (n >= 2000 && n < 2010) {
            out.push_back("two");
            out.push_back("thousand");
            out.push_back(kOnes[n - 2000]);
            return;
        }
        number_to_words(n / 100, out);
        uint64_t rem = n % 100;
        if (rem < 10) {
            out.push_back("oh");
            out.push_back(kOnes[rem]);
        } else {
            number_to_words(rem, out);
        }
        return;
    }
    if (n < 1000) {
        out.push_back(kOnes[n / 100]);
        out.push_back("hundred");
        if (n % 100) number_to_words(n % 100, out);
        return;
    }
    if (n < 1000000) {
        number_to_words(n / 1000, out);
        out.push_back("thousand");
        if (n % 1000) number_to_words(n % 1000, out);
        return;
    }
    if (n < 1000000000ULL) {
        number_to_words(n / 1000000, out);
        out.push_back("million");
        if (n % 1000000) number_to_words(n % 1000000, out);
        return;
    }
    /* Very large: spell digit by digit */
    std::string s = std::to_string(n);
    for (char c : s) {
        if (c >= '0' && c <= '9') out.push_back(kOnes[c - '0']);
    }
}

/* English grapheme-to-Kokoro-IPA rule fallback for rare OOVs */
void fallback_oov_to_kokoro(const std::string &word, char accent, std::vector<uint8_t> &out) {
    std::string w = to_lower_ascii(word);
    size_t n = w.size();
    if (n == 0) return;

    size_t start_pos = out.size();
    bool stressed = false;
    auto push_v = [&](uint8_t id) {
        if (!stressed) { out.push_back(ID_STR1); stressed = true; }
        out.push_back(id);
    };

    for (size_t i = 0; i < n; ) {
        char c  = w[i];
        char c1 = (i + 1 < n) ? w[i + 1] : 0;
        char c2 = (i + 2 < n) ? w[i + 2] : 0;
        char c3 = (i + 3 < n) ? w[i + 3] : 0;

        if (i + 4 <= n && w.compare(i, 4, "tion") == 0) {
            out.push_back(ID_SH); out.push_back(ID_SCHWA); out.push_back(ID_N); i += 4; continue;
        }
        if (i + 4 <= n && w.compare(i, 4, "sion") == 0) {
            out.push_back(ID_ZH); out.push_back(ID_SCHWA); out.push_back(ID_N); i += 4; continue;
        }
        if (i + 4 <= n && w.compare(i, 4, "ough") == 0) {
            push_v(accent == 'b' ? ID_Q_DIP : ID_O_DIP); i += 4; continue;
        }
        if (i + 3 <= n && w.compare(i, 3, "igh") == 0) {
            push_v(ID_I_DIP); i += 3; continue;
        }
        if (i + 3 <= n && w.compare(i, 3, "tch") == 0) {
            out.push_back(ID_CH); i += 3; continue;
        }
        if (i + 3 <= n && w.compare(i, 3, "dge") == 0) {
            out.push_back(ID_JH); i += 3; continue;
        }
        if (i + 3 <= n && w.compare(i, 3, "ous") == 0 && i + 3 == n) {
            out.push_back(ID_SCHWA); out.push_back(ID_S); i += 3; continue;
        }

        /* Digraphs */
        if (c == 's' && c1 == 'h') { out.push_back(ID_SH); i += 2; continue; }
        if (c == 'c' && c1 == 'h') { out.push_back(ID_CH); i += 2; continue; }
        if (c == 't' && c1 == 'h') { out.push_back(ID_TH); i += 2; continue; }
        if (c == 'p' && c1 == 'h') { out.push_back(ID_F);  i += 2; continue; }
        if (c == 'w' && c1 == 'h') { out.push_back(ID_W);  i += 2; continue; }
        if (c == 'c' && c1 == 'k') { out.push_back(ID_K);  i += 2; continue; }
        if (c == 'n' && c1 == 'g') { out.push_back(ID_NG); i += 2; continue; }
        if (c == 'q' && c1 == 'u') { out.push_back(ID_K); out.push_back(ID_W); i += 2; continue; }
        if (c == 'g' && c1 == 'h') {
            if (i == 0) out.push_back(ID_G);
            i += 2; continue;
        }
        if (c == 'k' && c1 == 'n' && i == 0) { out.push_back(ID_N); i += 2; continue; }
        if (c == 'w' && c1 == 'r' && i == 0) { out.push_back(ID_R); i += 2; continue; }

        /* Vowel digraphs */
        if (c == 'e' && c1 == 'e') { push_v(ID_I_LONG); if (accent == 'b') out.push_back(ID_LEN); i += 2; continue; }
        if (c == 'e' && c1 == 'a') { push_v(ID_I_LONG); if (accent == 'b') out.push_back(ID_LEN); i += 2; continue; }
        if (c == 'o' && c1 == 'o') { push_v(ID_U_LONG); if (accent == 'b') out.push_back(ID_LEN); i += 2; continue; }
        if (c == 'a' && (c1 == 'i' || c1 == 'y')) { push_v(ID_A_DIP); i += 2; continue; }
        if (c == 'o' && (c1 == 'i' || c1 == 'y')) { push_v(ID_Y_DIP); i += 2; continue; }
        if (c == 'o' && (c1 == 'u' || c1 == 'w')) { push_v(ID_W_DIP); i += 2; continue; }
        if (c == 'a' && (c1 == 'u' || c1 == 'w')) { push_v(ID_AO); if (accent == 'b') out.push_back(ID_LEN); i += 2; continue; }
        if (c == 'o' && c1 == 'a') { push_v(accent == 'b' ? ID_Q_DIP : ID_O_DIP); i += 2; continue; }
        if ((c == 'e' || c == 'i' || c == 'u') && c1 == 'r' && !is_ascii_vowel(c2)) {
            push_v(ID_ER);
            if (accent == 'b') out.push_back(ID_LEN); else out.push_back(ID_R);
            i += 2; continue;
        }
        if (c == 'a' && c1 == 'r' && !is_ascii_vowel(c2)) {
            push_v(ID_AA);
            if (accent == 'b') out.push_back(ID_LEN); else out.push_back(ID_R);
            i += 2; continue;
        }
        if (c == 'o' && c1 == 'r' && !is_ascii_vowel(c2)) {
            push_v(ID_AO);
            if (accent == 'b') out.push_back(ID_LEN); else out.push_back(ID_R);
            i += 2; continue;
        }

        /* Double consonants */
        if (c == c1 && !is_ascii_vowel(c)) { i++; continue; }

        /* Silent final e */
        if (c == 'e' && i == n - 1 && n > 2) { i++; continue; }

        /* Magic-e heuristic for long vowels */
        bool magic_e = (i + 2 < n && !is_ascii_vowel(c1) && c2 == 'e' && (i + 3 == n || c3 == 's' || c3 == 'd'));

        switch (c) {
            case 'a': push_v(magic_e ? ID_A_DIP : (accent == 'b' ? ID_A_GB : ID_AE)); break;
            case 'e': push_v(magic_e ? ID_I_LONG : ID_EH); break;
            case 'i': push_v(magic_e ? ID_I_DIP : ID_IH); break;
            case 'o': push_v(magic_e ? (accent == 'b' ? ID_Q_DIP : ID_O_DIP) : (accent == 'b' ? ID_LOT_GB : ID_AA)); break;
            case 'u': push_v(magic_e ? ID_U_LONG : ID_AH); break;
            case 'y':
                if (i == 0) out.push_back(ID_J);
                else if (i == n - 1) out.push_back(ID_I_LONG);
                else push_v(ID_IH);
                break;
            case 'b': out.push_back(ID_B); break;
            case 'c': out.push_back((c1 == 'e' || c1 == 'i' || c1 == 'y') ? ID_S : ID_K); break;
            case 'd': out.push_back(ID_D); break;
            case 'f': out.push_back(ID_F); break;
            case 'g': out.push_back((c1 == 'e' || c1 == 'i' || c1 == 'y') ? ID_JH : ID_G); break;
            case 'h': out.push_back(ID_H); break;
            case 'j': out.push_back(ID_JH); break;
            case 'k': out.push_back(ID_K); break;
            case 'l': out.push_back(ID_L); break;
            case 'm': out.push_back(ID_M); break;
            case 'n': out.push_back(ID_N); break;
            case 'p': out.push_back(ID_P); break;
            case 'q': out.push_back(ID_K); break;
            case 'r': out.push_back(ID_R); break;
            case 's': out.push_back(ID_S); break;
            case 't': out.push_back(ID_T); break;
            case 'v': out.push_back(ID_V); break;
            case 'w': out.push_back(ID_W); break;
            case 'x': out.push_back(ID_K); out.push_back(ID_S); break;
            case 'z': out.push_back(ID_Z); break;
            default: break;
        }
        i++;
    }
    if (out.size() == start_pos) {
        out.push_back(ID_SCHWA);
    }
}

struct RawToken {
    std::string text;
    bool is_word = false;
    bool is_num = false;
    uint8_t punct_tok = 0;
    uint8_t tag = TAG_NN;
    bool space_after = false;
};

/* Lightweight UTF-8-aware tokenizer splitting punctuation cleanly */
std::vector<RawToken> tokenize_text(const std::string &text) {
    std::vector<RawToken> toks;
    size_t n = text.size();
    size_t i = 0;

    auto is_word_ch = [](unsigned char c) {
        return std::isalpha(c) != 0;
    };

    while (i < n) {
        unsigned char c = (unsigned char)text[i];
        if (std::isspace(c)) {
            if (!toks.empty()) toks.back().space_after = true;
            while (i < n && std::isspace((unsigned char)text[i])) i++;
            continue;
        }

        /* UTF-8 multi-byte punctuation: em-dash (E2 80 94), en-dash (E2 80 93),
         * ellipsis (E2 80 A6), smart quotes (E2 80 98/99/9C/9D) */
        if (c == 0xE2 && i + 2 < n && (unsigned char)text[i + 1] == 0x80) {
            unsigned char b2 = (unsigned char)text[i + 2];
            if (b2 == 0x94 || b2 == 0x93) { /* — or – */
                RawToken t; t.text = "—"; t.punct_tok = TOK_EMDSH; t.tag = TAG_COLON;
                toks.push_back(t); i += 3; continue;
            }
            if (b2 == 0xA6) { /* … */
                RawToken t; t.text = "…"; t.punct_tok = TOK_ELLIP; t.tag = TAG_COLON;
                toks.push_back(t); i += 3; continue;
            }
            if (b2 == 0x9C) { /* “ */
                RawToken t; t.text = "“"; t.punct_tok = TOK_LQUOT; t.tag = TAG_LQUOT;
                toks.push_back(t); i += 3; continue;
            }
            if (b2 == 0x9D) { /* ” */
                RawToken t; t.text = "”"; t.punct_tok = TOK_RQUOT; t.tag = TAG_RQUOT;
                toks.push_back(t); i += 3; continue;
            }
            if (b2 == 0x98 || b2 == 0x99) {
                /* Standalone smart single quote */
                i += 3; continue;
            }
        }

        /* ASCII ellipsis ... */
        if (c == '.' && i + 2 < n && text[i + 1] == '.' && text[i + 2] == '.') {
            RawToken t; t.text = "…"; t.punct_tok = TOK_ELLIP; t.tag = TAG_COLON;
            toks.push_back(t); i += 3; continue;
        }
        /* ASCII double dash -- */
        if (c == '-' && i + 1 < n && text[i + 1] == '-') {
            RawToken t; t.text = "—"; t.punct_tok = TOK_EMDSH; t.tag = TAG_COLON;
            toks.push_back(t); i += 2; continue;
        }

        /* Numbers (possibly with commas/decimals/ordinals like 1st, 2nd) */
        if (std::isdigit(c)) {
            size_t s = i;
            while (i < n && (std::isdigit((unsigned char)text[i]) ||
                             (text[i] == ',' && i + 1 < n && std::isdigit((unsigned char)text[i + 1])))) {
                i++;
            }
            RawToken t;
            t.text = text.substr(s, i - s);
            t.is_num = true;
            t.is_word = true;
            t.tag = TAG_CD;
            toks.push_back(t);
            continue;
        }

        /* Words (letters, internal ASCII/UTF-8 apostrophes, internal hyphens) */
        if (is_word_ch(c)) {
            size_t s = i;
            std::string w;
            while (i < n) {
                unsigned char ch = (unsigned char)text[i];
                if (is_word_ch(ch)) {
                    w.push_back((char)ch);
                    i++;
                } else if (ch == '\'' && i + 1 < n && is_word_ch((unsigned char)text[i + 1])) {
                    w.push_back('\'');
                    i++;
                } else if (ch == 0xE2 && i + 3 < n &&
                           (unsigned char)text[i + 1] == 0x80 &&
                           (unsigned char)text[i + 2] == 0x99 &&
                           is_word_ch((unsigned char)text[i + 3])) {
                    w.push_back('\'');
                    i += 3;
                } else if (ch == '-' && i + 1 < n && is_word_ch((unsigned char)text[i + 1])) {
                    w.push_back('-');
                    i++;
                } else {
                    break;
                }
            }
            (void)s;
            RawToken t;
            t.text = w;
            t.is_word = true;
            toks.push_back(t);
            continue;
        }

        /* Single-char punctuation */
        uint8_t pt = 0, tg = TAG_DOT;
        switch (c) {
            case '.': pt = TOK_DOT;   tg = TAG_DOT;   break;
            case ',': pt = TOK_COMMA; tg = TAG_COMMA; break;
            case ';': pt = TOK_SEMI;  tg = TAG_COLON; break;
            case ':': pt = TOK_COLON; tg = TAG_COLON; break;
            case '!': pt = TOK_BANG;  tg = TAG_DOT;   break;
            case '?': pt = TOK_QUEST; tg = TAG_DOT;   break;
            case '"': pt = TOK_DQUOT; tg = TAG_RQUOT; break;
            case '(': pt = TOK_LPAR;  tg = TAG_LRB;   break;
            case ')': pt = TOK_RPAR;  tg = TAG_RRB;   break;
            default:  break;
        }
        if (pt != 0) {
            RawToken t; t.text.push_back((char)c); t.punct_tok = pt; t.tag = tg;
            toks.push_back(t);
        }
        i++;
    }

    /* Trim trailing whitespace flag */
    if (!toks.empty()) toks.back().space_after = false;
    return toks;
}

/* Rule + context Penn Treebank POS tagger */
void assign_pos_tags(std::vector<RawToken> &toks) {
    bool at_sent_start = true;
    uint8_t prev_tag = TAG_DOT;

    for (size_t i = 0; i < toks.size(); i++) {
        RawToken &t = toks[i];
        if (!t.is_word) {
            if (t.punct_tok == TOK_DOT || t.punct_tok == TOK_BANG || t.punct_tok == TOK_QUEST) {
                at_sent_start = true;
            }
            prev_tag = t.tag;
            continue;
        }
        if (t.is_num) {
            t.tag = TAG_CD;
            at_sent_start = false;
            prev_tag = t.tag;
            continue;
        }

        std::string lo = to_lower_ascii(t.text);
        uint8_t tag = closed_class_tag(lo);
        bool is_cap = !t.text.empty() && std::isupper((unsigned char)t.text[0]);

        /* Context disambiguation for key homographs (wound, read, live, wind, lead, tear, close, use, etc.) */
        if (tag == 0) {
            bool prev_det_adj = (prev_tag == TAG_DT || prev_tag == TAG_PRPS || prev_tag == TAG_JJ ||
                                 prev_tag == TAG_JJR || prev_tag == TAG_JJS || prev_tag == TAG_IN ||
                                 prev_tag == TAG_CD);
            bool prev_verb_aux = (prev_tag == TAG_TO || prev_tag == TAG_MD || prev_tag == TAG_PRP ||
                                  prev_tag == TAG_RB);
            bool prev_have = false;
            if (i > 0 && toks[i - 1].is_word) {
                std::string plo = to_lower_ascii(toks[i - 1].text);
                if (plo == "had" || plo == "has" || plo == "have" || plo == "was" || plo == "were" || plo == "been") {
                    prev_have = true;
                }
            }

            if (lo == "wound") {
                /* "a wound", "his wound", "the wound" -> NN; "wound up", "had wound", "he wound" -> VBD/VBN */
                bool next_prep = (i + 1 < toks.size() && toks[i + 1].is_word &&
                                  (to_lower_ascii(toks[i + 1].text) == "up" ||
                                   to_lower_ascii(toks[i + 1].text) == "around" ||
                                   to_lower_ascii(toks[i + 1].text) == "through" ||
                                   to_lower_ascii(toks[i + 1].text) == "its" ||
                                   to_lower_ascii(toks[i + 1].text) == "the"));
                if (prev_det_adj) tag = TAG_NN;
                else if (prev_have) tag = TAG_VBN;
                else if (prev_tag == TAG_PRP || next_prep) tag = TAG_VBD;
                else tag = TAG_NN;
            } else if (lo == "read") {
                if (prev_have) tag = TAG_VBN;
                else if (prev_tag == TAG_TO || prev_tag == TAG_MD) tag = TAG_VB;
                else if (prev_tag == TAG_PRP) tag = TAG_VBD;
                else tag = TAG_VB;
            } else if (lo == "live") {
                if (prev_det_adj) tag = TAG_JJ;
                else tag = TAG_VB;
            } else if (lo == "wind") {
                if (prev_det_adj) tag = TAG_NN;
                else if (prev_verb_aux) tag = TAG_VB;
                else tag = TAG_NN;
            } else if (lo == "tear" || lo == "bow" || lo == "close" || lo == "use" || lo == "lead") {
                if (prev_det_adj) tag = TAG_NN;
                else if (prev_verb_aux) tag = TAG_VB;
                else tag = TAG_NN;
            }
        }

        if (tag == 0) {
            /* Morphological + contextual rules */
            if (is_cap && !at_sent_start) {
                tag = TAG_NNP;
            } else if (ends_with(lo, "ly") && lo.size() > 4) {
                tag = TAG_RB;
            } else if (ends_with(lo, "ing") && lo.size() > 4) {
                tag = (prev_tag == TAG_DT || prev_tag == TAG_PRPS) ? TAG_NN : TAG_VBG;
            } else if (ends_with(lo, "ed") && lo.size() > 3) {
                if (prev_tag == TAG_DT || prev_tag == TAG_PRPS) tag = TAG_JJ;
                else if (prev_tag == TAG_VBD || prev_tag == TAG_VBZ || prev_tag == TAG_VBP) tag = TAG_VBN;
                else tag = TAG_VBD;
            } else if (ends_with(lo, "tion") || ends_with(lo, "sion") || ends_with(lo, "ment") ||
                       ends_with(lo, "ness") || ends_with(lo, "ity") || ends_with(lo, "ance") ||
                       ends_with(lo, "ence") || ends_with(lo, "ship") || ends_with(lo, "hood")) {
                tag = TAG_NN;
            } else if (ends_with(lo, "ous") || ends_with(lo, "ful") || ends_with(lo, "less") ||
                       ends_with(lo, "able") || ends_with(lo, "ible") || ends_with(lo, "ive") ||
                       ends_with(lo, "ish") || ends_with(lo, "al") || ends_with(lo, "ic")) {
                tag = TAG_JJ;
            } else if (ends_with(lo, "est") && lo.size() > 4) {
                tag = TAG_JJS;
            } else if (ends_with(lo, "s") && !ends_with(lo, "ss") && !ends_with(lo, "us") &&
                       !ends_with(lo, "is") && lo.size() > 2) {
                tag = (prev_tag == TAG_PRP || prev_tag == TAG_NN || prev_tag == TAG_NNP) ? TAG_VBZ : TAG_NNS;
            } else if (prev_tag == TAG_TO || prev_tag == TAG_MD) {
                tag = TAG_VB;
            } else if (prev_tag == TAG_DT || prev_tag == TAG_PRPS || prev_tag == TAG_JJ) {
                tag = TAG_NN;
            } else if (prev_tag == TAG_PRP) {
                tag = TAG_VBP;
            } else {
                tag = TAG_NN;
            }
        }

        t.tag = tag;
        at_sent_start = false;
        prev_tag = tag;
    }
}

} // namespace

/* ============================================================================
 * NanoLexicon (File-backed block-indexed binary search + in-RAM POS homographs)
 * ========================================================================== */

bool NanoLexicon::load(const std::string &path) {
    close();
    fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;

    uint32_t hdr[9];
    if (std::fread(hdr, 4, 9, fp) != 9 || std::memcmp(&hdr[0], "NL01", 4) != 0 || hdr[1] != 1) {
        close();
        return false;
    }
    n_words    = hdr[2];
    block_size = hdr[3];
    n_blocks   = hdr[4];
    uint32_t index_off = hdr[5];
    data_off   = hdr[6];
    uint32_t pos_count = hdr[7];
    uint32_t pos_off   = hdr[8];

    if (n_words == 0 || n_blocks == 0 || block_size == 0) {
        close();
        return false;
    }

    block_offsets.resize(n_blocks);
    if (std::fseek(fp, (long)index_off, SEEK_SET) != 0 ||
        std::fread(block_offsets.data(), 4, n_blocks, fp) != n_blocks) {
        close();
        return false;
    }

    /* Load compact POS homograph table (~25 KB) into RAM */
    pos_table.clear();
    pos_table.reserve(pos_count);
    if (pos_count > 0) {
        if (std::fseek(fp, (long)pos_off, SEEK_SET) != 0) {
            close();
            return false;
        }
        for (uint32_t i = 0; i < pos_count; i++) {
            uint8_t meta[2];
            if (std::fread(meta, 1, 2, fp) != 2) { close(); return false; }
            uint8_t wlen = meta[0], n_ov = meta[1];
            PosEntry e;
            e.word.resize(wlen);
            if (std::fread(&e.word[0], 1, wlen, fp) != wlen) { close(); return false; }
            e.overrides.resize(n_ov);
            for (uint8_t j = 0; j < n_ov; j++) {
                uint8_t om[2];
                if (std::fread(om, 1, 2, fp) != 2) { close(); return false; }
                e.overrides[j].pos_id = om[0];
                e.overrides[j].phones.resize(om[1]);
                if (std::fread(e.overrides[j].phones.data(), 1, om[1], fp) != om[1]) {
                    close();
                    return false;
                }
            }
            pos_table.push_back(std::move(e));
        }
    }
    return true;
}

void NanoLexicon::close() {
    if (fp) {
        std::fclose(fp);
        fp = nullptr;
    }
    n_words = 0;
    n_blocks = 0;
    block_offsets.clear();
    pos_table.clear();
}

bool NanoLexicon::lookup_word(const std::string &word, std::vector<uint8_t> &out_phones) const {
    if (!fp || n_blocks == 0 || word.empty() || word.size() > 63) return false;

    /* Binary search blocks by comparing against each block's first word */
    auto read_first_word = [&](uint32_t blk, std::string &w) -> bool {
        uint32_t off = data_off + block_offsets[blk];
        if (std::fseek(fp, (long)off, SEEK_SET) != 0) return false;
        uint8_t meta[2];
        if (std::fread(meta, 1, 2, fp) != 2) return false;
        w.resize(meta[0]);
        return std::fread(&w[0], 1, meta[0], fp) == meta[0];
    };

    uint32_t lo = 0, hi = n_blocks;
    std::string probe;
    while (lo + 1 < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (!read_first_word(mid, probe)) return false;
        if (probe <= word) lo = mid;
        else hi = mid;
    }

    /* Linear scan inside block `lo` (at most 16 entries, ~350 bytes read!) */
    uint32_t blk_start = data_off + block_offsets[lo];
    uint32_t count = std::min<uint32_t>(block_size, n_words - lo * block_size);
    if (std::fseek(fp, (long)blk_start, SEEK_SET) != 0) return false;

    uint8_t buf[128];
    for (uint32_t i = 0; i < count; i++) {
        uint8_t meta[2];
        if (std::fread(meta, 1, 2, fp) != 2) return false;
        uint8_t wlen = meta[0], plen = meta[1];
        if (std::fread(buf, 1, (size_t)wlen + plen, fp) != (size_t)wlen + plen) return false;
        if (wlen == word.size() && std::memcmp(buf, word.data(), wlen) == 0) {
            out_phones.insert(out_phones.end(), buf + wlen, buf + wlen + plen);
            return true;
        }
        /* Early exit since sorted */
        int cmp = std::memcmp(buf, word.data(), std::min<size_t>(wlen, word.size()));
        if (cmp > 0 || (cmp == 0 && wlen > word.size())) return false;
    }
    return false;
}

bool NanoLexicon::lookup_pos(const std::string &word, uint8_t tag_id, std::vector<uint8_t> &out_phones) const {
    if (pos_table.empty() || word.empty()) return false;
    auto it = std::lower_bound(pos_table.begin(), pos_table.end(), word,
                               [](const PosEntry &e, const std::string &k) { return e.word < k; });
    if (it == pos_table.end() || it->word != word) return false;

    uint8_t exact_pos = tag_to_exact_pos(tag_id);
    if (exact_pos != 0) {
        for (const auto &ov : it->overrides) {
            if (ov.pos_id == exact_pos) {
                out_phones.insert(out_phones.end(), ov.phones.begin(), ov.phones.end());
                return true;
            }
        }
    }
    uint8_t coarse_pos = tag_to_coarse_pos(tag_id);
    if (coarse_pos != 0) {
        for (const auto &ov : it->overrides) {
            if (ov.pos_id == coarse_pos) {
                out_phones.insert(out_phones.end(), ov.phones.begin(), ov.phones.end());
                return true;
            }
        }
    }
    return false;
}

/* ============================================================================
 * NanoG2P
 * ========================================================================== */

bool NanoG2P::load(const std::string &us_lex_path, const std::string &gb_lex_path) {
    bool ok_us = lex_us_.load(us_lex_path);
    if (!gb_lex_path.empty()) {
        lex_gb_.load(gb_lex_path);
    }
    return ok_us;
}

bool NanoG2P::lookup_single(const NanoLexicon &lex,
                            const std::string &word,
                            uint8_t tag_id,
                            char accent,
                            std::vector<uint8_t> &out) const {
    if (word.empty()) return false;
    std::string lo = to_lower_ascii(word);

    /* 1. Exact case POS override, then lowercase POS override */
    if (lex.lookup_pos(word, tag_id, out)) return true;
    if (lo != word && lex.lookup_pos(lo, tag_id, out)) return true;

    /* 2. Exact case main lexicon, then lowercase main lexicon */
    if (lex.lookup_word(word, out)) return true;
    if (lo != word && lex.lookup_word(lo, out)) return true;

    /* 3. Contraction / possessive suffixes */
    size_t apo = lo.rfind('\'');
    if (apo != std::string::npos && apo > 0 && apo + 1 < lo.size()) {
        std::string head = lo.substr(0, apo);
        std::string tail = lo.substr(apo + 1);
        std::vector<uint8_t> stem;
        if (tail == "s" && lex.lookup_word(head, stem)) {
            append_plural_s(stem, accent);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
        if (tail == "d" && lex.lookup_word(head, stem)) {
            stem.push_back(ID_D);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
        if (tail == "ll" && lex.lookup_word(head, stem)) {
            stem.push_back(ID_L);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
        if (tail == "ve" && lex.lookup_word(head, stem)) {
            stem.push_back(ID_V);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
        if (tail == "re" && lex.lookup_word(head, stem)) {
            stem.push_back(ID_R);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
        if (tail == "m" && lex.lookup_word(head, stem)) {
            stem.push_back(ID_M);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
    }

    /* 4. Inflectional morphology (-s, -es, -ies, -ed, -ied, -ing, -ly, -ness, -ment, -ful, -less, -er, -est) */
    std::vector<uint8_t> stem;
    if (lo.size() > 3 && ends_with(lo, "s") && !ends_with(lo, "ss")) {
        if (ends_with(lo, "ies") && lo.size() > 4 && lex.lookup_word(lo.substr(0, lo.size() - 3) + "y", stem)) {
            stem.push_back(ID_Z);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
        if (ends_with(lo, "es") && lo.size() > 4 && lex.lookup_word(lo.substr(0, lo.size() - 2), stem)) {
            append_plural_s(stem, accent);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
        if (lex.lookup_word(lo.substr(0, lo.size() - 1), stem)) {
            append_plural_s(stem, accent);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
    }
    if (lo.size() > 4 && ends_with(lo, "ed")) {
        if (ends_with(lo, "ied") && lo.size() > 4 && lex.lookup_word(lo.substr(0, lo.size() - 3) + "y", stem)) {
            stem.push_back(ID_D);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
        if (lex.lookup_word(lo.substr(0, lo.size() - 2), stem) ||
            lex.lookup_word(lo.substr(0, lo.size() - 1), stem)) {
            append_past_ed(stem, accent);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
        /* Doubled consonant: stopped -> stop */
        if (lo.size() > 5 && lo[lo.size() - 3] == lo[lo.size() - 4] &&
            lex.lookup_word(lo.substr(0, lo.size() - 3), stem)) {
            append_past_ed(stem, accent);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
    }
    if (lo.size() > 5 && ends_with(lo, "ing")) {
        std::string base = lo.substr(0, lo.size() - 3);
        bool ok = lex.lookup_word(base, stem) || lex.lookup_word(base + "e", stem);
        if (!ok && base.size() > 2 && base[base.size() - 1] == base[base.size() - 2]) {
            ok = lex.lookup_word(base.substr(0, base.size() - 1), stem);
        }
        if (ok) {
            stem.push_back(ID_IH);
            stem.push_back(ID_NG);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
    }
    if (lo.size() > 4 && ends_with(lo, "ly")) {
        std::string base = lo.substr(0, lo.size() - 2);
        bool ok = lex.lookup_word(base, stem);
        if (!ok && ends_with(base, "i") && base.size() > 2) {
            ok = lex.lookup_word(base.substr(0, base.size() - 1) + "y", stem);
        }
        if (ok) {
            stem.push_back(ID_L);
            stem.push_back(ID_I_LONG);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
    }
    if (lo.size() > 6 && ends_with(lo, "ness")) {
        std::string base = lo.substr(0, lo.size() - 4);
        bool ok = lex.lookup_word(base, stem);
        if (!ok && ends_with(base, "i")) ok = lex.lookup_word(base.substr(0, base.size() - 1) + "y", stem);
        if (ok) {
            stem.push_back(ID_N); stem.push_back(ID_SCHWA); stem.push_back(ID_S);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
    }
    if (lo.size() > 6 && ends_with(lo, "ment") && lex.lookup_word(lo.substr(0, lo.size() - 4), stem)) {
        stem.push_back(ID_M); stem.push_back(ID_SCHWA); stem.push_back(ID_N); stem.push_back(ID_T);
        out.insert(out.end(), stem.begin(), stem.end());
        return true;
    }
    if (lo.size() > 5 && ends_with(lo, "ful") && lex.lookup_word(lo.substr(0, lo.size() - 3), stem)) {
        stem.push_back(ID_F); stem.push_back(ID_SCHWA); stem.push_back(ID_L);
        out.insert(out.end(), stem.begin(), stem.end());
        return true;
    }
    if (lo.size() > 6 && ends_with(lo, "less") && lex.lookup_word(lo.substr(0, lo.size() - 4), stem)) {
        stem.push_back(ID_L); stem.push_back(ID_SCHWA); stem.push_back(ID_S);
        out.insert(out.end(), stem.begin(), stem.end());
        return true;
    }

    /* 5. Prefix + stem (un-, re-, dis-, mis-, pre-, over-, under-, out-) */
    static const struct { const char *p; const uint8_t ph[5]; uint8_t len; } kPref[] = {
        {"un",    {ID_AH, ID_N}, 2},
        {"re",    {ID_R, ID_I_LONG}, 2},
        {"dis",   {ID_D, ID_IH, ID_S}, 3},
        {"mis",   {ID_M, ID_IH, ID_S}, 3},
        {"pre",   {ID_P, ID_R, ID_I_LONG}, 3},
        {"out",   {ID_W_DIP, ID_T}, 2},
    };
    for (const auto &pr : kPref) {
        size_t pl = std::strlen(pr.p);
        if (lo.size() > pl + 2 && starts_with(lo, pr.p) && lex.lookup_word(lo.substr(pl), stem)) {
            for (uint8_t k = 0; k < pr.len; k++) out.push_back(pr.ph[k]);
            out.insert(out.end(), stem.begin(), stem.end());
            return true;
        }
    }

    /* 6. Compound word split (len >= 6, both halves in lexicon, each >= 3 chars) */
    if (lo.size() >= 6) {
        for (size_t cut = 3; cut + 3 <= lo.size(); cut++) {
            std::vector<uint8_t> a, b;
            if (lex.lookup_word(lo.substr(0, cut), a) && lex.lookup_word(lo.substr(cut), b)) {
                demote_primary_stress(b);
                out.insert(out.end(), a.begin(), a.end());
                out.insert(out.end(), b.begin(), b.end());
                return true;
            }
        }
    }

    return false;
}

/* Encode a direct Kokoro IPA string (inside /.../) into exact Kokoro vocab IDs */
static void encode_kokoro_ipa(const std::string &ipa, std::vector<uint8_t> &out) {
    size_t i = 0;
    const size_t n = ipa.size();
    while (i < n) {
        unsigned char c = (unsigned char)ipa[i];
        if (c == ' ' || c == '\t') {
            if (!out.empty() && out.back() != TOK_SP) out.push_back(TOK_SP);
            i++;
            continue;
        }
        /* Check multi-byte UTF-8 IPA symbols first */
        if (c >= 0x80) {
            int len = ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : ((c & 0xF8) == 0xF0) ? 4 : 1;
            if (i + (size_t)len <= n) {
                std::string sym = ipa.substr(i, (size_t)len);
                i += (size_t)len;
                if      (sym == "\xCB\x88") out.push_back(ID_STR1);    /* ˈ */
                else if (sym == "\xCB\x8C") out.push_back(ID_STR2);    /* ˌ */
                else if (sym == "\xCB\x90") out.push_back(ID_LEN);     /* ː */
                else if (sym == "\xC9\x91") out.push_back(ID_AA);      /* ɑ */
                else if (sym == "\xC9\x92") out.push_back(ID_LOT_GB);  /* ɒ */
                else if (sym == "\xC3\xA6") out.push_back(ID_AE);      /* æ */
                else if (sym == "\xC9\x94") out.push_back(ID_AO);      /* ɔ */
                else if (sym == "\xC3\xB0") out.push_back(ID_DH);      /* ð */
                else if (sym == "\xCA\xA4") out.push_back(ID_JH);      /* ʤ */
                else if (sym == "\xC9\x99") out.push_back(ID_SCHWA);   /* ə */
                else if (sym == "\xC9\x9B") out.push_back(ID_EH);      /* ɛ */
                else if (sym == "\xC9\x9C") out.push_back(ID_ER);      /* ɜ */
                else if (sym == "\xC9\xA1") out.push_back(ID_G);       /* ɡ */
                else if (sym == "\xC9\xAA") out.push_back(ID_IH);      /* ɪ */
                else if (sym == "\xC5\x8B") out.push_back(ID_NG);      /* ŋ */
                else if (sym == "\xCE\xB8") out.push_back(ID_TH);      /* θ */
                else if (sym == "\xC9\xB9") out.push_back(ID_R);       /* ɹ */
                else if (sym == "\xCA\x83") out.push_back(ID_SH);      /* ʃ */
                else if (sym == "\xCA\xA7") out.push_back(ID_CH);      /* ʧ */
                else if (sym == "\xCA\x8A") out.push_back(ID_UH);      /* ʊ */
                else if (sym == "\xCA\x8C") out.push_back(ID_AH);      /* ʌ */
                else if (sym == "\xCA\x92") out.push_back(ID_ZH);      /* ʒ */
                else if (sym == "\xE1\xB5\x8A") out.push_back(ID_SYL); /* ᵊ */
                else if (sym == "\xE1\xB5\xBB") out.push_back(ID_IH_RED); /* ᵻ */
            } else {
                i++;
            }
            continue;
        }
        /* ASCII Kokoro symbols + convenient IPA aliases (g->ɡ, r->ɹ, eɪ/aɪ/oʊ/aʊ/ɔɪ/tʃ/dʒ) */
        i++;
        switch (c) {
            case 'A': out.push_back(ID_A_DIP); break;
            case 'I': out.push_back(ID_I_DIP); break;
            case 'O': out.push_back(ID_O_DIP); break;
            case 'Q': out.push_back(ID_Q_DIP); break;
            case 'W': out.push_back(ID_W_DIP); break;
            case 'Y': out.push_back(ID_Y_DIP); break;
            case 'a': out.push_back(ID_A_GB);  break;
            case 'b': out.push_back(ID_B);     break;
            case 'd': out.push_back(ID_D);     break;
            case 'f': out.push_back(ID_F);     break;
            case 'g': out.push_back(ID_G);     break;
            case 'h': out.push_back(ID_H);     break;
            case 'i': out.push_back(ID_I_LONG);break;
            case 'j': out.push_back(ID_J);     break;
            case 'k': out.push_back(ID_K);     break;
            case 'l': out.push_back(ID_L);     break;
            case 'm': out.push_back(ID_M);     break;
            case 'n': out.push_back(ID_N);     break;
            case 'p': out.push_back(ID_P);     break;
            case 'r': out.push_back(ID_R);     break;
            case 's': out.push_back(ID_S);     break;
            case 't': out.push_back(ID_T);     break;
            case 'u': out.push_back(ID_U_LONG);break;
            case 'v': out.push_back(ID_V);     break;
            case 'w': out.push_back(ID_W);     break;
            case 'z': out.push_back(ID_Z);     break;
            default: break;
        }
    }
}

static std::string trim_ws(const std::string &s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) a++;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

int NanoG2P::load_pronunciation_overrides(const std::string &path) {
    custom_overrides_.clear();
    pron_hash_ = 0;
    if (path.empty()) return 0;
    std::ifstream in(path);
    if (!in.is_open()) return 0;

    uint64_t h = 14695981039346656037ULL;
    auto hash_str = [&](const std::string &s) {
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    };

    std::string line;
    int count = 0;
    while (std::getline(in, line)) {
        std::string t = trim_ws(line);
        if (t.empty() || t[0] == '#') continue;
        size_t sep = t.find('=');
        if (sep == std::string::npos) sep = t.find('\t');
        if (sep == std::string::npos) continue;
        std::string k = to_lower_ascii(trim_ws(t.substr(0, sep)));
        std::string v = trim_ws(t.substr(sep + 1));
        if (k.empty() || v.empty()) continue;
        custom_overrides_[k] = v;
        hash_str(k); hash_str("="); hash_str(v); hash_str("\n");
        count++;
    }
    if (count > 0) pron_hash_ = (h == 0) ? 1ULL : h;
    return count;
}

bool NanoG2P::is_in_lexicon(const std::string &raw, char accent) const {
    if (raw.size() <= 1) return true;
    const NanoLexicon &lex = (accent == 'b' && lex_gb_.is_loaded()) ? lex_gb_ : lex_us_;
    std::vector<uint8_t> tmp;
    if (raw.find('-') != std::string::npos) {
        if (lookup_single(lex, raw, TAG_NN, accent, tmp)) return true;
        size_t start = 0;
        while (start < raw.size()) {
            size_t dash = raw.find('-', start);
            std::string part = (dash == std::string::npos) ? raw.substr(start) : raw.substr(start, dash - start);
            if (!part.empty() && !is_in_lexicon(part, accent)) return false;
            if (dash == std::string::npos) break;
            start = dash + 1;
        }
        return true;
    }
    if (lookup_single(lex, raw, TAG_NN, accent, tmp)) return true;
    if (accent == 'b' && &lex == &lex_gb_ && lex_us_.is_loaded()) {
        if (lookup_single(lex_us_, raw, TAG_NN, accent, tmp)) return true;
    }
    return false;
}

std::string NanoG2P::get_custom_override(const std::string &raw) const {
    if (custom_overrides_.empty() || raw.empty()) return "";
    std::string lw = to_lower_ascii(raw);
    auto it = custom_overrides_.find(lw);
    if (it != custom_overrides_.end()) return it->second;
    if (lw.size() > 2 && ends_with(lw, "'s")) {
        it = custom_overrides_.find(lw.substr(0, lw.size() - 2));
        if (it != custom_overrides_.end()) return it->second;
    }
    return "";
}

void NanoG2P::phonemize_word(const NanoLexicon &lex,
                             const std::string &raw,
                             uint8_t tag_id,
                             char accent,
                             std::vector<uint8_t> &out,
                             int depth) const {
    if (raw.empty()) return;

    /* Check user custom pronunciation overrides first (exact, possessive 's, or plural s) */
    if (!custom_overrides_.empty() && depth < 3) {
        std::string lw = to_lower_ascii(raw);
        bool add_s = false;
        auto it = custom_overrides_.find(lw);
        if (it == custom_overrides_.end() && lw.size() > 2 && ends_with(lw, "'s")) {
            it = custom_overrides_.find(lw.substr(0, lw.size() - 2));
            if (it != custom_overrides_.end()) add_s = true;
        }
        if (it == custom_overrides_.end() && lw.size() > 3 && lw.back() == 's') {
            it = custom_overrides_.find(lw.substr(0, lw.size() - 1));
            if (it != custom_overrides_.end()) add_s = true;
        }
        if (it != custom_overrides_.end()) {
            const std::string &rep = it->second;
            if (rep.size() >= 2 && rep.front() == '/' && rep.back() == '/') {
                encode_kokoro_ipa(rep.substr(1, rep.size() - 2), out);
            } else {
                size_t pos = 0;
                bool first = true;
                while (pos < rep.size()) {
                    while (pos < rep.size() && (std::isspace((unsigned char)rep[pos]) || rep[pos] == '-')) pos++;
                    size_t st = pos;
                    while (pos < rep.size() && !std::isspace((unsigned char)rep[pos]) && rep[pos] != '-') pos++;
                    if (pos > st) {
                        if (!first) out.push_back(TOK_SP);
                        phonemize_word(lex, rep.substr(st, pos - st), tag_id, accent, out, depth + 1);
                        first = false;
                    }
                }
            }
            if (add_s && !out.empty()) {
                uint8_t last = out.back();
                if (is_sibilant(last)) { out.push_back(ID_IH_RED); out.push_back(ID_Z); }
                else if (is_voiceless(last)) { out.push_back(ID_S); }
                else { out.push_back(ID_Z); }
            }
            return;
        }
    }

    /* Hyphenated word: try whole first, then split on '-' */
    if (raw.find('-') != std::string::npos) {
        if (lookup_single(lex, raw, tag_id, accent, out)) return;
        size_t start = 0;
        bool first = true;
        while (start < raw.size()) {
            size_t dash = raw.find('-', start);
            std::string part = (dash == std::string::npos) ? raw.substr(start) : raw.substr(start, dash - start);
            if (!part.empty()) {
                if (!first) out.push_back(TOK_SP);
                phonemize_word(lex, part, tag_id, accent, out, depth + 1);
                first = false;
            }
            if (dash == std::string::npos) break;
            start = dash + 1;
        }
        return;
    }

    if (lookup_single(lex, raw, tag_id, accent, out)) return;

    /* If British accent missed, try US lexicon as secondary lookup before OOV rules */
    if (accent == 'b' && &lex == &lex_gb_ && lex_us_.is_loaded()) {
        if (lookup_single(lex_us_, raw, tag_id, accent, out)) return;
    }

    fallback_oov_to_kokoro(raw, accent, out);
}

void NanoG2P::phonemize(const std::string &text,
                        char accent,
                        std::vector<uint8_t> &out_ids,
                        std::vector<uint8_t> &out_tags,
                        std::vector<int> *word_end_tok) const {
    out_ids.clear();
    out_tags.clear();
    if (word_end_tok) word_end_tok->clear();

    const NanoLexicon &lex = (accent == 'b' && lex_gb_.is_loaded()) ? lex_gb_ : lex_us_;

    std::vector<RawToken> toks = tokenize_text(text);
    assign_pos_tags(toks);

    /* Start boundary: 0 */
    out_ids.push_back(TOK_PAD);
    out_tags.push_back(TAG_PAD);

    /* Pre-phonemize each token so we can apply 'the' before vowel (ði vs ðə) cleanly */
    std::vector<std::vector<uint8_t>> tok_ph(toks.size());
    for (size_t i = 0; i < toks.size(); i++) {
        const RawToken &t = toks[i];
        if (!t.is_word) {
            if (t.punct_tok != 0) tok_ph[i].push_back(t.punct_tok);
            continue;
        }
        if (t.is_num) {
            std::string digits;
            for (char c : t.text) if (std::isdigit((unsigned char)c)) digits.push_back(c);
            uint64_t val = 0;
            for (char c : digits) val = val * 10 + (uint64_t)(c - '0');
            std::vector<std::string> nwords;
            number_to_words(val, nwords);
            for (size_t k = 0; k < nwords.size(); k++) {
                if (k > 0) tok_ph[i].push_back(TOK_SP);
                phonemize_word(lex, nwords[k], TAG_CD, accent, tok_ph[i]);
            }
            continue;
        }
        phonemize_word(lex, t.text, t.tag, accent, tok_ph[i]);
    }

    /* Context adjustment for 'the' before a vowel sound: ðə -> ði */
    for (size_t i = 0; i + 1 < toks.size(); i++) {
        if (toks[i].is_word && to_lower_ascii(toks[i].text) == "the" && toks[i + 1].is_word) {
            const auto &nxt = tok_ph[i + 1];
            uint8_t first_ph = 0;
            for (uint8_t id : nxt) {
                if (id != ID_STR1 && id != ID_STR2) { first_ph = id; break; }
            }
            if (is_kokoro_vowel(first_ph)) {
                tok_ph[i] = {ID_DH, ID_I_LONG};
            } else {
                tok_ph[i] = {ID_DH, ID_SCHWA};
            }
        }
    }

    /* Assemble final ids and tags (max 510 phonemes per Kokoro chunk limit) */
    for (size_t i = 0; i < toks.size(); i++) {
        const auto &ph = tok_ph[i];
        if (out_ids.size() + ph.size() + 2 > 512) break;

        for (uint8_t id : ph) {
            out_ids.push_back(id);
            out_tags.push_back(id == TOK_SP ? TAG_SP : toks[i].tag);
        }
        if (toks[i].is_word && word_end_tok) {
            word_end_tok->push_back((int)out_ids.size() - 1);
        }
        if (toks[i].space_after && !ph.empty() && out_ids.back() != TOK_SP) {
            if (out_ids.size() + 2 <= 512) {
                out_ids.push_back(TOK_SP);
                out_tags.push_back(TAG_SP);
            }
        }
    }

    /* Strip trailing spaces before end boundary */
    while (out_ids.size() > 1 && out_ids.back() == TOK_SP) {
        out_ids.pop_back();
        out_tags.pop_back();
    }

    /* End boundary: 0 */
    out_ids.push_back(TOK_PAD);
    out_tags.push_back(TAG_PAD);
}

} // namespace nano
} // namespace ereader
