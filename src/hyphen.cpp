#include "hyphen.h"

#include <algorithm>
#include <cctype>
#include <cstring>

namespace ereader {

static inline bool is_ascii_alpha(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static inline bool is_vowel(char c) {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

static bool is_inseparable_pair(char a, char b) {
    static const char *kPairs[] = {
        "ch", "sh", "th", "ph", "wh", "gh", "ck", "ng", "qu",
        "bl", "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr",
        "pl", "pr", "sc", "sk", "sl", "sm", "sn", "sp", "st",
        "sw", "tr", "tw", "wr", "kn"
    };
    for (const char *p : kPairs) {
        if (p[0] == a && p[1] == b) return true;
    }
    return false;
}

std::vector<size_t> hyphenate_english(const std::string &word) {
    std::vector<size_t> pts;
    /* Strip leading/trailing punctuation to inspect pure alphabetic core */
    size_t lead = 0;
    while (lead < word.size() && !is_ascii_alpha((unsigned char)word[lead])) lead++;
    size_t tail = word.size();
    while (tail > lead && !is_ascii_alpha((unsigned char)word[tail - 1])) tail--;

    size_t len = tail - lead;
    if (len < 6) return pts; /* Never hyphenate very short words */

    std::string low;
    low.reserve(len);
    for (size_t i = lead; i < tail; i++) {
        unsigned char c = (unsigned char)word[i];
        if (!is_ascii_alpha(c)) return pts; /* Skip contractions/numbers/UTF-8 */
        low.push_back((char)std::tolower(c));
    }

    auto add_pt = [&](size_t idx) {
        /* Enforce TeX standard: at least 2 chars before, 3 chars after */
        if (idx >= 2 && (len - idx) >= 3) {
            pts.push_back(lead + idx);
        }
    };

    /* 1. High-confidence English prefixes */
    static const char *kPrefixes[] = {
        "anti", "auto", "counter", "dis", "extra", "hyper", "inter",
        "micro", "multi", "non", "over", "post", "pre", "pro",
        "semi", "sub", "super", "trans", "ultra", "under", "un"
    };
    for (const char *pre : kPrefixes) {
        size_t plen = std::strlen(pre);
        if (len > plen + 3 && low.compare(0, plen, pre) == 0) {
            add_pt(plen);
        }
    }

    /* 2. High-confidence English suffixes */
    static const char *kSuffixes[] = {
        "tion", "sion", "ment", "ness", "less", "able", "ible",
        "ful", "ing", "ous", "ive", "ize", "ise", "ity", "ally", "ical"
    };
    for (const char *suf : kSuffixes) {
        size_t slen = std::strlen(suf);
        if (len > slen + 2 && low.compare(len - slen, slen, suf) == 0) {
            size_t cut = len - slen;
            /* Avoid breaking double-consonant -ing awkwardly like "runn-ing" -> "run-ning" */
            if (slen == 3 && std::strcmp(suf, "ing") == 0 && cut >= 2 &&
                low[cut - 1] == low[cut - 2] && !is_vowel(low[cut - 1])) {
                add_pt(cut - 1);
            } else {
                add_pt(cut);
            }
        }
    }

    /* 3. VC-CV and V-CV phonological boundaries */
    for (size_t i = 2; i + 3 <= len; i++) {
        bool v_prev = is_vowel(low[i - 1]);
        bool v_curr = is_vowel(low[i]);
        bool v_next = is_vowel(low[i + 1]);

        /* Double consonant split: "bet-ter", "hap-py", "sud-den" */
        if (!v_prev && !v_curr && low[i - 1] == low[i]) {
            add_pt(i);
            continue;
        }
        /* VC-CV where consonant pair is separable: "un-der", "con-tent", "cap-tain" */
        if (i >= 2 && is_vowel(low[i - 2]) && !v_prev && !v_curr && v_next &&
            !is_inseparable_pair(low[i - 1], low[i])) {
            add_pt(i);
            continue;
        }
        /* V-CV open syllable split (avoid splitting silent trailing 'e') */
        if (v_prev && !v_curr && v_next && (i + 2 < len || low[i + 1] != 'e')) {
            add_pt(i);
        }
    }

    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    return pts;
}

} /* namespace ereader */
