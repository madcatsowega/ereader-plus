#pragma once

#include "types.h"
#include <string>
#include <vector>

namespace ereader {

class LibraryManager {
public:
    void init_paths();

    const std::string &data_dir()  const { return data_dir_; }
    const std::string &books_dir() const { return books_dir_; }
    const std::string &fonts_dir() const { return user_fonts_dir_; }
    const std::string &voice_dir() const { return voices_dir_; }
    const std::string &dict_path() const { return dict_path_; }
    const std::string &pron_path() const { return pron_path_; }

    /* Load/save global ReaderConfig */
    void load_config(ReaderConfig &cfg) const;
    void save_config(const ReaderConfig &cfg) const;

    /* Scan book directories and merge with saved reading progress */
    void scan_library(std::vector<LibraryEntry> &entries) const;

    /* Save single book reading progress, bookmarks & highlights */
    void save_book_state(const LibraryEntry &entry) const;
    void load_book_state(LibraryEntry &entry) const;

    /* Append a saved quote/highlight to highlights.md on SD */
    bool append_highlight(const std::string &book_title,
                          const std::string &chapter_title,
                          const std::string &quote_text) const;

    /* Ensure starter pronunciations.txt exists; append/update an override entry */
    void ensure_pronunciation_template() const;
    bool upsert_pronunciation(const std::string &word, const std::string &replacement) const;

private:
    std::string data_dir_;
    std::string books_dir_;
    std::string user_fonts_dir_;
    std::string voices_dir_;
    std::string dict_path_;
    std::string pron_path_;

    static void ensure_dir(const std::string &p);
    void scan_dir_recursive(const std::string &dir, std::vector<std::string> &files, int depth) const;
};

} /* namespace ereader */
