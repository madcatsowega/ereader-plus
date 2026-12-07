#pragma once

#include <string>
#include <unordered_map>

namespace ereader {

class OfflineDictionary {
public:
    OfflineDictionary();

    /* Load optional TSV dictionary ("word\tpos\tdefinition") from SD card */
    bool load_file(const std::string &path);

    /* Lookup word (auto-strips punctuation & tries basic English lemmatization) */
    bool lookup(const std::string &raw_word, std::string &out_headword, std::string &out_def) const;

private:
    std::unordered_map<std::string, std::string> entries_;
    void seed_builtin_entries();
};

} /* namespace ereader */
