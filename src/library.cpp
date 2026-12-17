#include "library.h"
#include "book_parser.h"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>

namespace ereader {

void LibraryManager::ensure_dir(const std::string &p) {
    if (p.empty()) return;
    struct stat st{};
    if (stat(p.c_str(), &st) == 0) return;
    mkdir(p.c_str(), 0755);
}

void LibraryManager::init_paths() {
#ifdef RETROFW
    data_dir_  = "/media/RETROFW/.ereader-plus";
    books_dir_ = "/media/RETROFW/ebooks";
    struct stat st{};
    if (stat("/media/RETROFW", &st) != 0) {
        data_dir_  = "/home/retrofw/.ereader-plus";
        books_dir_ = "/home/retrofw/ebooks";
    }
#else
    data_dir_  = "./.ereader-plus";
    books_dir_ = "./books";
#endif
    user_fonts_dir_ = data_dir_ + "/fonts";
    voices_dir_     = data_dir_ + "/voices";
    dict_path_      = data_dir_ + "/dict.tsv";
    pron_path_      = data_dir_ + "/pronunciations.txt";

    ensure_dir(data_dir_);
    ensure_dir(data_dir_ + "/books_state");
    ensure_dir(user_fonts_dir_);
    ensure_dir(voices_dir_);
    ensure_dir(books_dir_);
    ensure_pronunciation_template();
}

void LibraryManager::ensure_pronunciation_template() const {
    struct stat st{};
    if (stat(pron_path_.c_str(), &st) == 0) return;
    std::ofstream out(pron_path_);
    if (!out.is_open()) return;
    out << "# E-Reader+ Custom Pronunciation Overrides (Kokoro Nano + Micro-Voca)\n"
        << "# Format:  Word = phonetic respelling   OR   Word = /kokoro_ipa/\n"
        << "# Lines starting with # are comments. Matches are case-insensitive.\n"
        << "# You can also add overrides in-app: Start -> Word Dictionary Lookup -> X!\n"
        << "#\n"
        << "# Examples (uncomment or add your own):\n"
        << "# Barsoom = bar soom\n"
        << "# Dejah = day zhah\n"
        << "# Thoris = thor iss\n"
        << "# Thoat = thoht\n"
        << "# Mnementh = muh nemth\n"
        << "# F'lar = fuh lar\n"
        << "# Cthulhu = /kəθˈuːluː/\n";
}

bool LibraryManager::upsert_pronunciation(const std::string &word, const std::string &replacement) const {
    if (word.empty() || replacement.empty()) return false;
    ensure_pronunciation_template();
    auto lower_s = [](const std::string &s) {
        std::string r;
        r.reserve(s.size());
        for (unsigned char c : s) r.push_back((char)std::tolower(c));
        return r;
    };
    auto trim_s = [](const std::string &s) {
        size_t a = 0;
        while (a < s.size() && std::isspace((unsigned char)s[a])) a++;
        size_t b = s.size();
        while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
        return s.substr(a, b - a);
    };
    std::string key_l = lower_s(trim_s(word));
    std::string rep_t = trim_s(replacement);
    if (key_l.empty() || rep_t.empty()) return false;

    std::vector<std::string> lines;
    bool updated = false;
    {
        std::ifstream in(pron_path_);
        std::string line;
        while (std::getline(in, line)) {
            std::string t = trim_s(line);
            if (!t.empty() && t[0] != '#') {
                size_t sep = t.find('=');
                if (sep == std::string::npos) sep = t.find('\t');
                if (sep != std::string::npos) {
                    if (lower_s(trim_s(t.substr(0, sep))) == key_l) {
                        lines.push_back(trim_s(word) + " = " + rep_t);
                        updated = true;
                        continue;
                    }
                }
            }
            lines.push_back(line);
        }
    }
    if (!updated) {
        lines.push_back(trim_s(word) + " = " + rep_t);
    }
    std::ofstream out(pron_path_);
    if (!out.is_open()) return false;
    for (const auto &l : lines) out << l << "\n";
    return true;
}

void LibraryManager::load_config(ReaderConfig &cfg) const {
    std::ifstream in(data_dir_ + "/config.ini");
    if (!in.is_open()) return;
    std::string line;
    while (std::getline(in, line)) {
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        int v = std::atoi(line.substr(eq + 1).c_str());
        if (k == "theme")            cfg.theme = (ThemeId)std::max(0, std::min((int)ThemeId::COUNT - 1, v));
        else if (k == "warmth_pct")  cfg.warmth_pct = std::max(0, std::min(100, v));
        else if (k == "brightness")  cfg.brightness_pct = std::max(5, std::min(100, v));
        else if (k == "font_index")  cfg.font_index = std::max(0, v);
        else if (k == "font_size")   cfg.font_size_pt = std::max(14, std::min(26, v));
        else if (k == "line_space")  cfg.line_spacing_pct = std::max(115, std::min(170, v));
        else if (k == "margin_px")   cfg.margin_px = std::max(8, std::min(36, v));
        else if (k == "justified")   cfg.justified = (v != 0);
        else if (k == "hyphenate")   cfg.hyphenate = (v != 0);
        else if (k == "paper_grain") cfg.paper_grain = (v != 0);
        else if (k == "page_anim")   cfg.page_anim = (v != 0);
        else if (k == "orientation") cfg.orientation = (Orientation)std::max(0, std::min(2, v));
        else if (k == "swap_lr")     cfg.swap_lr_portrait = (v != 0);
        else if (k == "footer_mode") cfg.footer_mode = (FooterMode)std::max(0, std::min((int)FooterMode::COUNT - 1, v));
        else if (k == "tts_voice")   cfg.tts_voice_idx = std::max(0, std::min(7, v));
        else if (k == "tts_speed")   cfg.tts_speed_pct = std::max(75, std::min(200, v));
        else if (k == "tts_word_hl") cfg.tts_word_hl = (v != 0);
        else if (k == "tts_sleep")   cfg.tts_sleep_min = v;
        else if (k == "tts_prebuf")  cfg.tts_idle_prebuffer = (v != 0);
        else if (k == "lib_grid")    cfg.lib_grid_view = (v != 0);
        else if (k == "lib_sort")    cfg.lib_sort_mode = std::max(0, std::min(3, v));
    }
}

void LibraryManager::save_config(const ReaderConfig &cfg) const {
    std::ofstream out(data_dir_ + "/config.ini");
    if (!out.is_open()) return;
    out << "theme="       << (int)cfg.theme << "\n"
        << "warmth_pct="  << cfg.warmth_pct << "\n"
        << "brightness="  << cfg.brightness_pct << "\n"
        << "font_index="  << cfg.font_index << "\n"
        << "font_size="   << cfg.font_size_pt << "\n"
        << "line_space="  << cfg.line_spacing_pct << "\n"
        << "margin_px="   << cfg.margin_px << "\n"
        << "justified="   << (cfg.justified ? 1 : 0) << "\n"
        << "hyphenate="   << (cfg.hyphenate ? 1 : 0) << "\n"
        << "paper_grain=" << (cfg.paper_grain ? 1 : 0) << "\n"
        << "page_anim="   << (cfg.page_anim ? 1 : 0) << "\n"
        << "orientation=" << (int)cfg.orientation << "\n"
        << "swap_lr="     << (cfg.swap_lr_portrait ? 1 : 0) << "\n"
        << "footer_mode=" << (int)cfg.footer_mode << "\n"
        << "tts_voice="   << cfg.tts_voice_idx << "\n"
        << "tts_speed="   << cfg.tts_speed_pct << "\n"
        << "tts_word_hl=" << (cfg.tts_word_hl ? 1 : 0) << "\n"
        << "tts_sleep="   << cfg.tts_sleep_min << "\n"
        << "tts_prebuf="  << (cfg.tts_idle_prebuffer ? 1 : 0) << "\n"
        << "lib_grid="    << (cfg.lib_grid_view ? 1 : 0) << "\n"
        << "lib_sort="    << cfg.lib_sort_mode << "\n";
}

void LibraryManager::load_book_state(LibraryEntry &entry) const {
    std::ifstream in(data_dir_ + "/books_state/" + entry.id + ".ini");
    if (!in.is_open()) return;
    entry.bookmarks.clear();
    entry.highlights.clear();
    std::string line;
    while (std::getline(in, line)) {
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        if (k == "chapter")       entry.last_chapter = std::atoi(v.c_str());
        else if (k == "offset")   entry.last_offset  = (uint32_t)std::strtoul(v.c_str(), nullptr, 10);
        else if (k == "progress") entry.progress_pct = std::strtof(v.c_str(), nullptr);
        else if (k == "opened")   entry.last_opened  = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "read_sec") entry.read_seconds = (uint32_t)std::strtoul(v.c_str(), nullptr, 10);
        else if (k == "finished") entry.finished     = (std::atoi(v.c_str()) != 0);
        else if (k == "bm") {
            /* Format: chapter|offset|label */
            size_t p1 = v.find('|');
            size_t p2 = (p1 != std::string::npos) ? v.find('|', p1 + 1) : std::string::npos;
            if (p1 != std::string::npos && p2 != std::string::npos) {
                Bookmark bm;
                bm.chapter_idx = std::atoi(v.substr(0, p1).c_str());
                bm.byte_offset = (uint32_t)std::strtoul(v.substr(p1 + 1, p2 - p1 - 1).c_str(), nullptr, 10);
                bm.label       = v.substr(p2 + 1);
                entry.bookmarks.push_back(std::move(bm));
            }
        } else if (k == "hl") {
            /* Format: chapter|start|end|ts|ch_title|text */
            size_t p1 = v.find('|');
            size_t p2 = (p1 != std::string::npos) ? v.find('|', p1 + 1) : std::string::npos;
            size_t p3 = (p2 != std::string::npos) ? v.find('|', p2 + 1) : std::string::npos;
            size_t p4 = (p3 != std::string::npos) ? v.find('|', p3 + 1) : std::string::npos;
            size_t p5 = (p4 != std::string::npos) ? v.find('|', p4 + 1) : std::string::npos;
            if (p5 != std::string::npos) {
                Highlight hl;
                hl.book_id       = entry.id;
                hl.book_title    = entry.title;
                hl.chapter_idx   = std::atoi(v.substr(0, p1).c_str());
                hl.start_offset  = (uint32_t)std::strtoul(v.substr(p1 + 1, p2 - p1 - 1).c_str(), nullptr, 10);
                hl.end_offset    = (uint32_t)std::strtoul(v.substr(p2 + 1, p3 - p2 - 1).c_str(), nullptr, 10);
                hl.created_at    = std::strtoull(v.substr(p3 + 1, p4 - p3 - 1).c_str(), nullptr, 10);
                hl.chapter_title = v.substr(p4 + 1, p5 - p4 - 1);
                hl.text          = v.substr(p5 + 1);
                entry.highlights.push_back(std::move(hl));
            }
        }
    }
}

void LibraryManager::save_book_state(const LibraryEntry &entry) const {
    auto sanitize = [](std::string s) {
        for (char &c : s) {
            if (c == '|' || c == '\r' || c == '\n') c = ' ';
        }
        return s;
    };
    std::ofstream out(data_dir_ + "/books_state/" + entry.id + ".ini");
    if (!out.is_open()) return;
    out << "chapter="  << entry.last_chapter << "\n"
        << "offset="   << entry.last_offset << "\n"
        << "progress=" << entry.progress_pct << "\n"
        << "opened="   << entry.last_opened << "\n"
        << "read_sec=" << entry.read_seconds << "\n"
        << "finished=" << (entry.finished ? 1 : 0) << "\n";
    for (const auto &bm : entry.bookmarks) {
        out << "bm=" << bm.chapter_idx << "|" << bm.byte_offset << "|" << sanitize(bm.label) << "\n";
    }
    for (const auto &hl : entry.highlights) {
        out << "hl=" << hl.chapter_idx << "|" << hl.start_offset << "|" << hl.end_offset
            << "|" << hl.created_at << "|" << sanitize(hl.chapter_title)
            << "|" << sanitize(hl.text) << "\n";
    }
}

void LibraryManager::scan_dir_recursive(const std::string &dir, std::vector<std::string> &files, int depth) const {
    if (depth > 3) return;
    DIR *d = opendir(dir.c_str());
    if (!d) return;
    while (struct dirent *ent = readdir(d)) {
        if (ent->d_name[0] == '.') continue;
        std::string full = dir + "/" + ent->d_name;
        struct stat st{};
        if (stat(full.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            scan_dir_recursive(full, files, depth + 1);
        } else if (S_ISREG(st.st_mode)) {
            if (detect_book_format(full) != BookFormat::UNKNOWN) {
                files.push_back(full);
            }
        }
    }
    closedir(d);
}

void LibraryManager::scan_library(std::vector<LibraryEntry> &entries) const {
    entries.clear();
    std::vector<std::string> files;
    scan_dir_recursive(books_dir_, files, 0);
#ifdef RETROFW
    const char *extra_dirs[] = {
        "/media/RETROFW/books",
        "/home/retrofw/ebooks",
        "/home/retrofw/books"
    };
    for (const char *ed : extra_dirs) {
        if (books_dir_ != ed) scan_dir_recursive(ed, files, 0);
    }
#endif
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());

    for (const auto &f : files) {
        LibraryEntry e;
        if (scan_book_metadata(f, e)) {
            load_book_state(e);
            /* Fast O(1) check if this book has pre-baked audiobook clips in audiobooks/<id>/ */
            std::string ab_dir = data_dir_ + "/audiobooks/" + e.id;
            DIR *ad = opendir(ab_dir.c_str());
            if (ad) {
                while (struct dirent *ae = readdir(ad)) {
                    if (ae->d_name[0] != '.') {
                        e.has_baked_audio = true;
                        break;
                    }
                }
                closedir(ad);
            }
            entries.push_back(std::move(e));
        }
    }

    /* Always include the built-in showcase classic book if library is empty */
    if (entries.empty()) {
        LibraryEntry demo;
        demo.path   = "builtin://sample";
        demo.id     = "builtin_sample_001";
        demo.format = BookFormat::TXT;
        demo.title  = "The Lantern of Aethelgard";
        demo.author = "E-Reader+ Showcase Edition";
        load_book_state(demo);
        entries.push_back(std::move(demo));
    }

    /* Sort most recently opened first, then alphabetically by title */
    std::sort(entries.begin(), entries.end(), [](const LibraryEntry &a, const LibraryEntry &b) {
        if (a.last_opened != b.last_opened) return a.last_opened > b.last_opened;
        return a.title < b.title;
    });
}

bool LibraryManager::append_highlight(const std::string &book_title,
                                      const std::string &chapter_title,
                                      const std::string &quote_text) const {
    std::ofstream out(data_dir_ + "/highlights.md", std::ios::app);
    if (!out.is_open()) return false;
    std::time_t now = std::time(nullptr);
    char tbuf[32];
    std::strftime(tbuf, sizeof(tbuf), "%Y-%m-%d %H:%M", std::localtime(&now));
    out << "### " << book_title << " — *" << chapter_title << "* (" << tbuf << ")\n"
        << "> " << quote_text << "\n\n";
    return true;
}

} /* namespace ereader */
