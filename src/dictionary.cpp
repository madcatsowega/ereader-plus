#include "dictionary.h"

#include <cctype>
#include <fstream>

namespace ereader {

OfflineDictionary::OfflineDictionary() {
    seed_builtin_entries();
}

static std::string clean_alpha_lower(const std::string &raw) {
    std::string out;
    for (unsigned char c : raw) {
        if (std::isalpha(c)) out.push_back((char)std::tolower(c));
    }
    return out;
}

void OfflineDictionary::seed_builtin_entries() {
    entries_["astrolabe"]     = "(n.) An ancient astronomical instrument used to measure the altitude of stars and determine latitude.";
    entries_["observatory"]   = "(n.) A room or building housing optical or astronomical instruments for observing celestial events.";
    entries_["amber"]         = "(n./adj.) A warm honey-gold color or fossilized tree resin prized for its golden clarity.";
    entries_["hyphenated"]    = "(adj.) Joined or divided cleanly across lines with a hyphen to balance page margins.";
    entries_["inscription"]   = "(n.) Words carved, engraved, or written as a lasting record upon stone, metal, or a book page.";
    entries_["candlelight"]   = "(n.) The soft, warm-spectrum glow emitted by a candle flame.";
    entries_["lantern"]       = "(n.) A portable lamp with a protective glass enclosure, used to light the way in darkness.";
    entries_["cadence"]       = "(n.) The natural rhythmic flow, inflection, or modulation of a spoken voice.";
    entries_["prosody"]       = "(n.) The patterns of rhythm, stress, and intonation that make spoken language sound expressive and human.";
    entries_["paperback"]     = "(n.) A compact, flexible-bound book designed for comfortable portable reading.";
    entries_["unhurried"]     = "(adj.) Calm, deliberate, and free from rush or haste.";
    entries_["effortless"]    = "(adj.) Achieved with natural grace and minimal apparent exertion.";
    entries_["dialogue"]      = "(n.) Spoken conversation between two or more characters in a book or story.";
    entries_["conversational"]= "(adj.) Natural, warm, and informal, resembling everyday human speech.";
    entries_["arched"]        = "(adj.) Curved gracefully in the form of an arch.";
    entries_["antique"]       = "(adj./n.) Belonging to an earlier era; cherished for its age and craftsmanship.";
    entries_["synchronized"]  = "(adj.) Occurring or moving in exact harmony and timing with another event.";
    entries_["calibrated"]    = "(v./adj.) Precisely adjusted or tuned against a known standard.";
}

bool OfflineDictionary::load_file(const std::string &path) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        size_t t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        std::string w = clean_alpha_lower(line.substr(0, t1));
        std::string def = line.substr(t1 + 1);
        /* Replace second tab with space if pos\tdef format */
        for (char &c : def) {
            if (c == '\t') c = ' ';
        }
        if (!w.empty() && !def.empty()) {
            entries_[w] = def;
        }
    }
    return true;
}

bool OfflineDictionary::lookup(const std::string &raw_word,
                               std::string &out_headword,
                               std::string &out_def) const {
    std::string w = clean_alpha_lower(raw_word);
    if (w.empty()) return false;

    auto try_key = [&](const std::string &k) -> bool {
        auto it = entries_.find(k);
        if (it != entries_.end()) {
            out_headword = k;
            out_def = it->second;
            return true;
        }
        return false;
    };

    if (try_key(w)) return true;

    /* Simple English inflection fallback (-s, -es, -ed, -ing, -ly) */
    if (w.size() > 3 && w.back() == 's' && try_key(w.substr(0, w.size() - 1))) return true;
    if (w.size() > 4 && w.compare(w.size() - 2, 2, "es") == 0 && try_key(w.substr(0, w.size() - 2))) return true;
    if (w.size() > 4 && w.compare(w.size() - 2, 2, "ed") == 0) {
        if (try_key(w.substr(0, w.size() - 2))) return true;
        if (try_key(w.substr(0, w.size() - 1))) return true;
    }
    if (w.size() > 5 && w.compare(w.size() - 3, 3, "ing") == 0) {
        if (try_key(w.substr(0, w.size() - 3))) return true;
        if (try_key(w.substr(0, w.size() - 3) + "e")) return true;
    }
    if (w.size() > 4 && w.compare(w.size() - 2, 2, "ly") == 0 && try_key(w.substr(0, w.size() - 2))) return true;

    out_headword = w;
    out_def = "No definition in built-in starter dictionary. Drop a TSV dictionary at "
              "/media/RETROFW/.ereader-plus/dict.tsv for full 50,000+ word offline lookup.";
    return false;
}

} /* namespace ereader */
