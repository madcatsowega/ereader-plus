#include "prosody.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

namespace ereader {

ProsodyParser::ProsodyParser() = default;

static std::string to_lower_ascii(const std::string &s) {
    std::string out = s;
    for (char &c : out) {
        if ((unsigned char)c < 128) c = (char)std::tolower((unsigned char)c);
    }
    return out;
}

static std::string trim_ws(const std::string &s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) a++;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

bool ProsodyParser::load_pronunciation_dict(const std::string &path) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        line = trim_ws(line);
        if (line.empty() || line[0] == '#') continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = trim_ws(line.substr(0, eq));
        std::string val = trim_ws(line.substr(eq + 1));
        if (!key.empty() && !val.empty()) {
            pron_dict_[to_lower_ascii(key)] = val;
        }
    }
    return true;
}

void ProsodyParser::add_pronunciation(const std::string &word, const std::string &replacement) {
    if (!word.empty() && !replacement.empty()) {
        pron_dict_[to_lower_ascii(word)] = replacement;
    }
}

bool ProsodyParser::starts_with_quote(const std::string &s) {
    size_t i = 0;
    while (i < s.size() && std::isspace((unsigned char)s[i])) i++;
    if (i >= s.size()) return false;
    if (s[i] == '"') return true;
    /* UTF-8 left double curly quote E2 80 9C */
    if (i + 2 < s.size() && (unsigned char)s[i] == 0xE2 &&
        (unsigned char)s[i + 1] == 0x80 && (unsigned char)s[i + 2] == 0x9C) {
        return true;
    }
    return false;
}

bool ProsodyParser::ends_with_quote(const std::string &s) {
    size_t b = s.size();
    while (b > 0 && std::isspace((unsigned char)s[b - 1])) b--;
    if (b == 0) return false;
    if (s[b - 1] == '"') return true;
    /* UTF-8 right double curly quote E2 80 9D */
    if (b >= 3 && (unsigned char)s[b - 3] == 0xE2 &&
        (unsigned char)s[b - 2] == 0x80 && (unsigned char)s[b - 1] == 0x9D) {
        return true;
    }
    return false;
}

bool ProsodyParser::contains_dialogue_quote(const std::string &s) {
    if (s.find('"') != std::string::npos) return true;
    if (s.find("\xE2\x80\x9C") != std::string::npos) return true;
    if (s.find("\xE2\x80\x9D") != std::string::npos) return true;
    return false;
}

bool ProsodyParser::is_protected_abbrev(const std::string &text, size_t period_pos) {
    if (period_pos == 0) return false;
    /* Extract word immediately preceding the period */
    size_t start = period_pos;
    while (start > 0 && std::isalpha((unsigned char)text[start - 1])) {
        start--;
    }
    size_t wlen = period_pos - start;
    if (wlen == 0) return false;

    /* Single capital letter initial: "J. R. R. Tolkien", "U.S." */
    if (wlen == 1 && std::isupper((unsigned char)text[start])) {
        return true;
    }

    /* Digits before & after period (decimal number like 3.14) */
    if (period_pos > 0 && std::isdigit((unsigned char)text[period_pos - 1]) &&
        period_pos + 1 < text.size() && std::isdigit((unsigned char)text[period_pos + 1])) {
        return true;
    }

    std::string w = to_lower_ascii(text.substr(start, wlen));
    static const char *kAbbrevs[] = {
        "mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "rev", "gen",
        "col", "lt", "sgt", "capt", "cmdr", "hon", "pres", "gov",
        "vs", "etc", "fig", "no", "vol", "ch", "pp", "ed", "inc", "ltd",
        "jan", "feb", "mar", "apr", "aug", "sept", "sep", "oct", "nov", "dec",
        "a", "e", "i", "u"
    };
    for (const char *ab : kAbbrevs) {
        if (w == ab) return true;
    }
    return false;
}

static std::string int_to_words(int n) {
    static const char *kOnes[] = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"
    };
    static const char *kTens[] = {
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };
    if (n < 0) return "minus " + int_to_words(-n);
    if (n < 20) return kOnes[n];
    if (n < 100) {
        std::string s = kTens[n / 10];
        if (n % 10) { s += " "; s += kOnes[n % 10]; }
        return s;
    }
    if (n < 1000) {
        std::string s = std::string(kOnes[n / 100]) + " hundred";
        if (n % 100) s += " " + int_to_words(n % 100);
        return s;
    }
    if (n < 1000000) {
        std::string s = int_to_words(n / 1000) + " thousand";
        if (n % 1000) s += " " + int_to_words(n % 1000);
        return s;
    }
    return std::to_string(n);
}

static std::string ordinal_to_words(int n) {
    static const char *kOrdOnes[] = {
        "zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
        "seventeenth", "eighteenth", "nineteenth"
    };
    static const char *kOrdTens[] = {
        "", "", "twentieth", "thirtieth", "fortieth", "fiftieth",
        "sixtieth", "seventieth", "eightieth", "ninetieth"
    };
    if (n < 0 || n >= 1000) return int_to_words(n);
    if (n < 20) return kOrdOnes[n];
    if (n < 100) {
        if (n % 10 == 0) return kOrdTens[n / 10];
        return int_to_words((n / 10) * 10) + " " + kOrdOnes[n % 10];
    }
    if (n % 100 == 0) return int_to_words(n) + "th";
    return int_to_words((n / 100) * 100) + " " + ordinal_to_words(n % 100);
}

static std::string year_to_words(int y) {
    if (y >= 2000 && y <= 2009) {
        return (y == 2000) ? "two thousand" : ("two thousand " + int_to_words(y - 2000));
    }
    int hi = y / 100;
    int lo = y % 100;
    if (lo == 0) return int_to_words(hi) + " hundred";
    if (lo < 10) return int_to_words(hi) + " oh " + int_to_words(lo);
    return int_to_words(hi) + " " + int_to_words(lo);
}

static int parse_roman_numeral(const std::string &s) {
    if (s.empty() || s.size() > 10) return -1;
    int total = 0, prev = 0;
    for (int i = (int)s.size() - 1; i >= 0; i--) {
        int v = 0;
        switch (s[(size_t)i]) {
            case 'I': v = 1; break;
            case 'V': v = 5; break;
            case 'X': v = 10; break;
            case 'L': v = 50; break;
            case 'C': v = 100; break;
            case 'D': v = 500; break;
            case 'M': v = 1000; break;
            default: return -1;
        }
        if (v < prev) total -= v;
        else { total += v; prev = v; }
    }
    return (total > 0 && total <= 200) ? total : -1;
}

static bool is_roman_context_word(const std::string &w_low) {
    return w_low == "chapter" || w_low == "book" || w_low == "part" ||
           w_low == "volume" || w_low == "vol" || w_low == "act" ||
           w_low == "scene" || w_low == "section" || w_low == "canto" ||
           w_low == "king" || w_low == "queen" || w_low == "charles" ||
           w_low == "james" || w_low == "henry" || w_low == "louis" ||
           w_low == "george" || w_low == "edward" || w_low == "william" ||
           w_low == "richard" || w_low == "philip" || w_low == "pope";
}

std::string ProsodyParser::normalize_tts_text(const std::string &raw) const {
    std::string out;
    out.reserve(raw.size() + 32);

    for (size_t i = 0; i < raw.size(); ) {
        unsigned char c = (unsigned char)raw[i];

        /* Strip footnote bracketed numbers like [1], [23] */
        if (c == '[') {
            size_t j = i + 1;
            while (j < raw.size() && std::isdigit((unsigned char)raw[j])) j++;
            if (j > i + 1 && j < raw.size() && raw[j] == ']') {
                i = j + 1;
                continue;
            }
        }
        /* Strip standalone footnote asterisks/daggers/section signs */
        if (c == '*') { i++; continue; }
        /* UTF-8 2-byte symbols: £ (C2 A3), § (C2 A7), ¹²³ (C2 B9/B2/B3) */
        if (c == 0xC2 && i + 1 < raw.size()) {
            unsigned char b1 = (unsigned char)raw[i + 1];
            if (b1 == 0xA7 || b1 == 0xB2 || b1 == 0xB3 || b1 == 0xB9) { i += 2; continue; }
            if (b1 == 0xA3) {
                /* Currency: £500 -> five hundred pounds */
                size_t j = i + 2;
                int val = 0; bool has_d = false;
                while (j < raw.size() && (std::isdigit((unsigned char)raw[j]) || raw[j] == ',')) {
                    if (std::isdigit((unsigned char)raw[j])) { val = val * 10 + (raw[j] - '0'); has_d = true; }
                    j++;
                }
                if (has_d) {
                    out.append(int_to_words(val));
                    out.append(val == 1 ? " pound" : " pounds");
                    i = j;
                    continue;
                }
            }
        }
        /* UTF-8 3-byte punctuation & currency (€ = E2 82 AC, †/‡ = E2 80 A0/A1) */
        if (c == 0xE2 && i + 2 < raw.size()) {
            unsigned char b1 = (unsigned char)raw[i + 1];
            unsigned char b2 = (unsigned char)raw[i + 2];
            if (b1 == 0x82 && b2 == 0xAC) {
                size_t j = i + 3;
                int val = 0; bool has_d = false;
                while (j < raw.size() && (std::isdigit((unsigned char)raw[j]) || raw[j] == ',')) {
                    if (std::isdigit((unsigned char)raw[j])) { val = val * 10 + (raw[j] - '0'); has_d = true; }
                    j++;
                }
                if (has_d) {
                    out.append(int_to_words(val));
                    out.append(val == 1 ? " euro" : " euros");
                    i = j;
                    continue;
                }
            }
            if (b1 == 0x80 && (b2 == 0xA0 || b2 == 0xA1)) { i += 3; continue; } /* † ‡ */
            if (b1 == 0x80) {
                if (b2 == 0x9C || b2 == 0x9D) {
                    out.push_back('"');
                    i += 3;
                    continue;
                }
                if (b2 == 0x98 || b2 == 0x99) {
                    out.push_back('\'');
                    i += 3;
                    continue;
                }
                if (b2 == 0x94 || b2 == 0x93) {
                    if (!out.empty() && out.back() != ' ' && out.back() != ',')
                        out.append(", ");
                    else
                        out.append(" ");
                    i += 3;
                    continue;
                }
                if (b2 == 0xA6) {
                    size_t next = i + 3;
                    while (next < raw.size() && std::isspace((unsigned char)raw[next])) next++;
                    if (next >= raw.size() || raw[next] == '"' ||
                        ((unsigned char)raw[next] == 0xE2 && next + 2 < raw.size() &&
                         (unsigned char)raw[next + 1] == 0x80 && (unsigned char)raw[next + 2] == 0x9D)) {
                        out.push_back('.');
                    } else {
                        out.append(", ");
                    }
                    i += 3;
                    continue;
                }
            }
        }

        /* Currency: $20 -> twenty dollars */
        if (c == '$' && i + 1 < raw.size() && std::isdigit((unsigned char)raw[i + 1])) {
            size_t j = i + 1;
            int val = 0;
            while (j < raw.size() && (std::isdigit((unsigned char)raw[j]) || raw[j] == ',')) {
                if (std::isdigit((unsigned char)raw[j])) val = val * 10 + (raw[j] - '0');
                j++;
            }
            out.append(int_to_words(val));
            out.append(val == 1 ? " dollar" : " dollars");
            i = j;
            continue;
        }

        /* Numbers, years (1100..2099), and ordinals (21st, 3rd) */
        if (std::isdigit(c)) {
            size_t j = i;
            int val = 0;
            int digits = 0;
            bool has_comma = false;
            while (j < raw.size() && (std::isdigit((unsigned char)raw[j]) ||
                   (raw[j] == ',' && j + 1 < raw.size() && std::isdigit((unsigned char)raw[j + 1])))) {
                if (raw[j] == ',') { has_comma = true; j++; continue; }
                if (digits < 7) val = val * 10 + (raw[j] - '0');
                digits++;
                j++;
            }
            /* Check ordinal suffix st/nd/rd/th */
            std::string suf;
            if (j + 1 < raw.size() && std::isalpha((unsigned char)raw[j]) && std::isalpha((unsigned char)raw[j + 1])) {
                std::string s2 = to_lower_ascii(raw.substr(j, 2));
                if ((s2 == "st" || s2 == "nd" || s2 == "rd" || s2 == "th") &&
                    (j + 2 >= raw.size() || !std::isalpha((unsigned char)raw[j + 2]))) {
                    suf = s2;
                    j += 2;
                }
            }
            if (!suf.empty() && val > 0 && val < 1000) {
                out.append(ordinal_to_words(val));
            } else if (!has_comma && digits == 4 && val >= 1100 && val <= 2099) {
                out.append(year_to_words(val));
            } else if (digits <= 6) {
                out.append(int_to_words(val));
            } else {
                out.append(raw.substr(i, j - i));
            }
            i = j;
            continue;
        }

        /* ASCII double-dash "--" -> ", " */
        if (c == '-' && i + 1 < raw.size() && raw[i + 1] == '-') {
            if (!out.empty() && out.back() != ' ' && out.back() != ',')
                out.append(", ");
            i += 2;
            while (i < raw.size() && raw[i] == '-') i++;
            continue;
        }

        /* ASCII ellipsis "..." */
        if (c == '.' && i + 2 < raw.size() && raw[i + 1] == '.' && raw[i + 2] == '.') {
            size_t j = i + 3;
            while (j < raw.size() && raw[j] == '.') j++;
            size_t next = j;
            while (next < raw.size() && std::isspace((unsigned char)raw[next])) next++;
            if (next >= raw.size() || raw[next] == '"') {
                out.push_back('.');
            } else {
                out.append(", ");
            }
            i = j;
            continue;
        }

        /* Collapse control chars/newlines into spaces */
        if (c == '\r' || c == '\n' || c == '\t') {
            if (!out.empty() && out.back() != ' ') out.push_back(' ');
            i++;
            continue;
        }

        out.push_back((char)c);
        i++;
    }

    /* Expand common literary abbreviations + contextual Roman numerals + custom pron_dict */
    {
        std::string replaced;
        replaced.reserve(out.size() + 24);
        std::string prev_word_low;
        size_t i = 0;
        while (i < out.size()) {
            if (std::isalpha((unsigned char)out[i])) {
                size_t start = i;
                while (i < out.size() && (std::isalpha((unsigned char)out[i]) || out[i] == '\'')) {
                    i++;
                }
                std::string tok = out.substr(start, i - start);
                std::string low = to_lower_ascii(tok);
                bool has_dot = (i < out.size() && out[i] == '.');

                auto it = pron_dict_.find(low);
                if (it != pron_dict_.end()) {
                    replaced.append(it->second);
                } else if (has_dot && (low == "mr" || low == "mrs" || low == "dr" || low == "st" ||
                                       low == "capt" || low == "col" || low == "gen" || low == "lt" ||
                                       low == "rev" || low == "prof" || low == "etc")) {
                    if (low == "mr")        replaced.append("Mister");
                    else if (low == "mrs")  replaced.append("Missus");
                    else if (low == "dr")   replaced.append("Doctor");
                    else if (low == "st")   replaced.append("Saint");
                    else if (low == "capt") replaced.append("Captain");
                    else if (low == "col")  replaced.append("Colonel");
                    else if (low == "gen")  replaced.append("General");
                    else if (low == "lt")   replaced.append("Lieutenant");
                    else if (low == "rev")  replaced.append("Reverend");
                    else if (low == "prof") replaced.append("Professor");
                    else if (low == "etc")  replaced.append("et cetera");
                    i++; /* consume abbreviation period */
                } else if (is_roman_context_word(prev_word_low)) {
                    int rv = parse_roman_numeral(tok);
                    if (rv > 0) {
                        if (prev_word_low == "king" || prev_word_low == "queen" ||
                            prev_word_low == "charles" || prev_word_low == "james" ||
                            prev_word_low == "henry" || prev_word_low == "louis" ||
                            prev_word_low == "george" || prev_word_low == "edward" ||
                            prev_word_low == "william" || prev_word_low == "richard" ||
                            prev_word_low == "philip" || prev_word_low == "pope") {
                            replaced.append("the ");
                            replaced.append(ordinal_to_words(rv));
                        } else {
                            replaced.append(int_to_words(rv));
                        }
                    } else {
                        replaced.append(tok);
                    }
                } else {
                    replaced.append(tok);
                }
                prev_word_low = low;
            } else {
                replaced.push_back(out[i++]);
            }
        }
        out.swap(replaced);
    }

    /* Collapse repeated spaces */
    std::string clean;
    clean.reserve(out.size());
    bool prev_sp = true;
    for (char c : out) {
        if (c == ' ') {
            if (!prev_sp) clean.push_back(' ');
            prev_sp = true;
        } else {
            clean.push_back(c);
            prev_sp = false;
        }
    }
    if (!clean.empty() && clean.back() == ' ') clean.pop_back();
    return clean;
}

static uint16_t pause_for_boundary(BoundaryType b) {
    switch (b) {
        case BoundaryType::MID_PHRASE_WRAP:  return 0;
        case BoundaryType::CLAUSE_COMMA:     return 80;
        case BoundaryType::SEMICOLON_COLON:  return 240;
        case BoundaryType::SENTENCE_END:     return 480;
        case BoundaryType::QUESTION_EXCLAIM: return 580;
        case BoundaryType::DIALOGUE_TURN:    return 680;
        case BoundaryType::PARAGRAPH_BREAK:  return 950;
        case BoundaryType::CHAPTER_HEADER:   return 1400;
    }
    return 480;
}

std::vector<SpeechChunk> ProsodyParser::parse_paragraph(const Paragraph &para,
                                                        int chapter_idx,
                                                        int para_idx,
                                                        bool next_starts_with_quote) const {
    std::vector<SpeechChunk> out;
    if (para.kind == ParaKind::SCENE_BREAK || para.kind == ParaKind::IMAGE) {
        return out;
    }

    const std::string &src = para.text;
    if (src.empty()) return out;

    const bool is_header = (para.kind == ParaKind::CHAPTER_TITLE || para.kind == ParaKind::HEADING);
    const bool para_ends_quote = ends_with_quote(src);

    /* Collect raw sentence/clause split ranges [start, end) in src byte coords */
    struct RawSeg {
        size_t start;
        size_t end;
        BoundaryType btype;
    };
    std::vector<RawSeg> segs;

    if (is_header) {
        segs.push_back({0, src.size(), BoundaryType::CHAPTER_HEADER});
    } else {
        size_t seg_start = 0;
        while (seg_start < src.size() && std::isspace((unsigned char)src[seg_start])) seg_start++;

        size_t i = seg_start;
        while (i < src.size()) {
            char c = src[i];
            size_t seg_len = i - seg_start;

            bool is_term = false;
            BoundaryType btype = BoundaryType::SENTENCE_END;

            if (c == '?' || c == '!') {
                /* Keep lowercase dialogue tags attached: '"Are you sure?" she whispered.' */
                size_t probe = i + 1;
                bool had_close_q = false;
                if (probe < src.size() && src[probe] == '"') { had_close_q = true; probe++; }
                else if (probe + 2 < src.size() && (unsigned char)src[probe] == 0xE2 &&
                         (unsigned char)src[probe + 1] == 0x80 && (unsigned char)src[probe + 2] == 0x9D) {
                    had_close_q = true;
                    probe += 3;
                }
                while (probe < src.size() && std::isspace((unsigned char)src[probe])) probe++;
                if (had_close_q && probe < src.size() && std::islower((unsigned char)src[probe]) && seg_len < 160) {
                    is_term = false;
                } else {
                    is_term = true;
                    btype = BoundaryType::QUESTION_EXCLAIM;
                }
            } else if (c == '.') {
                /* Check ellipsis "..." */
                if (i + 2 < src.size() && src[i + 1] == '.' && src[i + 2] == '.') {
                    i += 2;
                    /* Ellipsis splits only if long or end of sentence */
                    if (seg_len >= 120) {
                        is_term = true;
                        btype = BoundaryType::CLAUSE_COMMA;
                    }
                } else if (!is_protected_abbrev(src, i)) {
                    is_term = true;
                    btype = BoundaryType::SENTENCE_END;
                }
            } else if ((c == ';' || c == ':') && seg_len >= 45) {
                is_term = true;
                btype = BoundaryType::SEMICOLON_COLON;
            } else if (c == ',' && seg_len >= 72) {
                /* Split only longer comma clauses so short natural phrases stay intact! */
                is_term = true;
                btype = BoundaryType::CLAUSE_COMMA;
            } else if (seg_len >= 130 && std::isspace((unsigned char)c)) {
                /* Rare safety wrap for very long unpunctuated runs (0 ms extra pause!) */
                is_term = true;
                btype = BoundaryType::MID_PHRASE_WRAP;
            }

            if (is_term) {
                size_t seg_end = i + 1;
                /* Include trailing closing quotes/parens inside the chunk */
                while (seg_end < src.size()) {
                    unsigned char nc = (unsigned char)src[seg_end];
                    if (nc == '"' || nc == '\'' || nc == ')' || nc == ']') {
                        seg_end++;
                    } else if (nc == 0xE2 && seg_end + 2 < src.size() &&
                               (unsigned char)src[seg_end + 1] == 0x80 &&
                               ((unsigned char)src[seg_end + 2] == 0x9D ||
                                (unsigned char)src[seg_end + 2] == 0x99)) {
                        seg_end += 3;
                    } else {
                        break;
                    }
                }
                if (seg_end > seg_start) {
                    segs.push_back({seg_start, seg_end, btype});
                }
                i = seg_end;
                while (i < src.size() && std::isspace((unsigned char)src[i])) i++;
                seg_start = i;
                continue;
            }
            i++;
        }

        if (seg_start < src.size()) {
            segs.push_back({seg_start, src.size(), BoundaryType::PARAGRAPH_BREAK});
        }
    }

    /* Upgrade final segment boundary of paragraph */
    if (!segs.empty() && !is_header) {
        if ((para_ends_quote || starts_with_quote(src)) && next_starts_with_quote) {
            segs.back().btype = BoundaryType::DIALOGUE_TURN;
        } else {
            segs.back().btype = BoundaryType::PARAGRAPH_BREAK;
        }
    }

    /* Build SpeechChunk structs with word-level offset maps */
    for (const auto &seg : segs) {
        std::string raw_slice = src.substr(seg.start, seg.end - seg.start);
        std::string norm = normalize_tts_text(raw_slice);
        if (norm.empty()) continue;

        SpeechChunk ch;
        ch.chapter_idx    = chapter_idx;
        ch.para_idx       = para_idx;
        ch.text_offset    = para.chapter_byte_offset + (uint32_t)seg.start;
        ch.text_length    = (uint16_t)std::min<size_t>(seg.end - seg.start, 65535);
        ch.text           = std::move(norm);
        ch.boundary       = seg.btype;
        ch.pause_after_ms = pause_for_boundary(seg.btype);
        ch.is_header      = is_header;
        ch.is_dialogue    = !is_header && contains_dialogue_quote(raw_slice);

        if (ch.is_header) {
            ch.length_scale  = 1.15f;
            ch.noise_scale   = 0.62f;
            ch.noise_scale_w = 0.75f;
        } else if (ch.is_dialogue) {
            ch.length_scale  = 1.02f;
            ch.noise_scale   = 0.74f;
            ch.noise_scale_w = 0.82f;
        } else {
            ch.length_scale  = 1.08f;
            ch.noise_scale   = 0.65f;
            ch.noise_scale_w = 0.80f;
        }

        /* Extract original word byte offsets inside raw_slice for karaoke highlighting */
        size_t w = 0;
        while (w < raw_slice.size()) {
            while (w < raw_slice.size() && std::isspace((unsigned char)raw_slice[w])) w++;
            if (w >= raw_slice.size()) break;
            size_t ws = w;
            while (w < raw_slice.size() && !std::isspace((unsigned char)raw_slice[w])) w++;
            WordSpanTiming wt;
            wt.chapter_byte_offset = para.chapter_byte_offset + (uint32_t)(seg.start + ws);
            wt.byte_len            = (uint16_t)(w - ws);
            wt.word                = raw_slice.substr(ws, w - ws);
            ch.words.push_back(std::move(wt));
        }

        out.push_back(std::move(ch));
    }

    return out;
}

std::vector<SpeechChunk> ProsodyParser::parse_chapter(const Chapter &chapter, int chapter_idx) const {
    std::vector<SpeechChunk> all;
    const size_t n = chapter.paragraphs.size();
    for (size_t i = 0; i < n; i++) {
        bool next_q = (i + 1 < n) && starts_with_quote(chapter.paragraphs[i + 1].text);
        auto chunks = parse_paragraph(chapter.paragraphs[i], chapter_idx, (int)i, next_q);
        for (auto &c : chunks) all.push_back(std::move(c));
    }
    return all;
}

uint32_t ProsodyParser::trim_leading_silence(std::vector<int16_t> &pcm,
                                             int sample_rate,
                                             int16_t amp_threshold,
                                             int keep_lead_ms) {
    if (pcm.empty() || sample_rate <= 0) return 0;
    size_t first_active = 0;
    while (first_active < pcm.size()) {
        int v = pcm[first_active];
        if (v < 0) v = -v;
        if (v > amp_threshold) break;
        first_active++;
    }
    size_t keep = (size_t)((sample_rate * keep_lead_ms) / 1000);
    if (first_active <= keep || first_active >= pcm.size()) return 0;
    size_t drop = first_active - keep;
    pcm.erase(pcm.begin(), pcm.begin() + (ptrdiff_t)drop);
    return (uint32_t)(((uint64_t)drop * 1000ULL) / (uint64_t)sample_rate);
}

void ProsodyParser::trim_vocoder_tail(std::vector<int16_t> &pcm,
                                      int sample_rate,
                                      int16_t amp_threshold,
                                      int keep_decay_ms) {
    if (pcm.empty() || sample_rate <= 0) return;
    size_t last_active = pcm.size();
    for (size_t i = pcm.size(); i > 0; i--) {
        int v = pcm[i - 1];
        if (v < 0) v = -v;
        if (v > amp_threshold) {
            last_active = i;
            break;
        }
    }
    if (last_active == pcm.size()) return;
    size_t keep = (size_t)((sample_rate * keep_decay_ms) / 1000);
    size_t target = std::min(pcm.size(), last_active + keep);
    pcm.resize(target);
}

void ProsodyParser::apply_cosine_edges(std::vector<int16_t> &pcm,
                                       int sample_rate,
                                       int fade_ms) {
    if (pcm.empty() || sample_rate <= 0 || fade_ms <= 0) return;
    size_t fade_samples = (size_t)((sample_rate * fade_ms) / 1000);
    if (fade_samples * 2 > pcm.size()) fade_samples = pcm.size() / 2;
    if (fade_samples == 0) return;

    const float pi = 3.14159265358979323846f;
    for (size_t i = 0; i < fade_samples; i++) {
        float t = (float)i / (float)fade_samples;
        float gain = 0.5f * (1.0f - std::cos(pi * t));
        pcm[i] = (int16_t)(pcm[i] * gain);
        size_t ri = pcm.size() - 1 - i;
        pcm[ri] = (int16_t)(pcm[ri] * gain);
    }
}

void ProsodyParser::append_silence(std::vector<int16_t> &pcm,
                                   int sample_rate,
                                   int pause_ms) {
    if (sample_rate <= 0 || pause_ms <= 0) return;
    size_t samples = (size_t)(((int64_t)sample_rate * pause_ms) / 1000);
    pcm.insert(pcm.end(), samples, 0);
}

void ProsodyParser::populate_estimated_word_timings(SpeechChunk &chunk, uint32_t speech_ms) {
    if (chunk.words.empty() || speech_ms == 0) return;

    /* Weight each word by phonetic syllable proxy (alpha chars + clause punctuation pause) */
    std::vector<float> weights(chunk.words.size(), 1.0f);
    float total_w = 0.0f;
    for (size_t i = 0; i < chunk.words.size(); i++) {
        const std::string &w = chunk.words[i].word;
        float wt = 1.6f;
        for (char c : w) {
            if (std::isalpha((unsigned char)c)) wt += 1.0f;
            else if (c == ',' || c == ';' || c == ':') wt += 2.8f;
            else if (c == '.' || c == '?' || c == '!') wt += 2.0f;
        }
        weights[i] = wt;
        total_w += wt;
    }

    float cur = 0.0f;
    for (size_t i = 0; i < chunk.words.size(); i++) {
        float dur = ((float)speech_ms * weights[i]) / total_w;
        chunk.words[i].start_ms = (uint32_t)cur;
        cur += dur;
        chunk.words[i].end_ms = (i + 1 == chunk.words.size()) ? speech_ms : (uint32_t)cur;
    }
}

} /* namespace ereader */
