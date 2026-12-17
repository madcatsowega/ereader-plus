#include "book_parser.h"
#include "dictionary.h"
#include "font_mgr.h"
#include "gfx.h"
#include "layout.h"
#include "library.h"
#include "prosody.h"
#include "tiny_aux_host.h"
#include "tts_engine.h"
#include "types.h"
#include <rs97_resume.h>

#include <SDL.h>
#include <algorithm>
#include <cstdio>
#include <ctime>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

using namespace ereader;

static bool dir_exists_p(const std::string &p) {
    struct stat st{};
    return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string resolve_assets_dir(const char *argv0) {
    /* 1. Try /proc/self/exe parent directory (works reliably under RetroFW opkrun!) */
    char exe_buf[512];
    ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        std::string p(exe_buf);
        size_t sl = p.find_last_of('/');
        if (sl != std::string::npos) {
            std::string cand = p.substr(0, sl) + "/assets";
            if (dir_exists_p(cand)) return cand;
        }
    }
    /* 2. Try argv[0] parent directory */
    if (argv0 && argv0[0]) {
        std::string p(argv0);
        size_t sl = p.find_last_of('/');
        if (sl != std::string::npos) {
            std::string cand = p.substr(0, sl) + "/assets";
            if (dir_exists_p(cand)) return cand;
        }
    }
    /* 3. Explicit RetroFW OPK mount point & CWD fallbacks */
    if (dir_exists_p("/mnt/assets")) return "/mnt/assets";
    return "assets";
}

/* =========================================================================
 * Normalized Handheld Input (Auto-Rotated D-Pad + Tactile L/R)
 * ========================================================================= */

enum class Act {
    NONE = 0,
    UP, DOWN, LEFT, RIGHT,
    PAGE_NEXT, PAGE_PREV,
    A, B, X, Y,
    START, SELECT,
    QUIT
};

static Act map_sdl_key(SDL_Keycode k, Orientation orient, bool swap_lr) {
    /* First map raw D-pad into visual screen-aligned UP/DOWN/LEFT/RIGHT */
    if (k == SDLK_UP || k == SDLK_DOWN || k == SDLK_LEFT || k == SDLK_RIGHT) {
        if (orient == Orientation::LANDSCAPE_0) {
            if (k == SDLK_UP)    return Act::UP;
            if (k == SDLK_DOWN)  return Act::DOWN;
            if (k == SDLK_LEFT)  return Act::LEFT;
            if (k == SDLK_RIGHT) return Act::RIGHT;
        } else if (orient == Orientation::PORTRAIT_90) {
            /* Held vertically rotated 90 deg CW: physical RIGHT is visual DOWN */
            if (k == SDLK_LEFT)  return Act::UP;
            if (k == SDLK_RIGHT) return Act::DOWN;
            if (k == SDLK_DOWN)  return Act::LEFT;
            if (k == SDLK_UP)    return Act::RIGHT;
        } else {
            /* Held vertically rotated 270 deg CCW: physical LEFT is visual DOWN */
            if (k == SDLK_RIGHT) return Act::UP;
            if (k == SDLK_LEFT)  return Act::DOWN;
            if (k == SDLK_UP)    return Act::LEFT;
            if (k == SDLK_DOWN)  return Act::RIGHT;
        }
    }

    /* Shoulder buttons (L = TAB, R = BACKSPACE on RetroFW; PgUp/PgDn on Host) */
    bool is_l = (k == SDLK_TAB || k == SDLK_PAGEUP || k == SDLK_LEFTBRACKET);
    bool is_r = (k == SDLK_BACKSPACE || k == SDLK_PAGEDOWN || k == SDLK_RIGHTBRACKET);
    if (is_l || is_r) {
        bool eff_next = is_r;
        if (orient != Orientation::LANDSCAPE_0 && swap_lr) eff_next = !eff_next;
        return eff_next ? Act::PAGE_NEXT : Act::PAGE_PREV;
    }

#ifdef RETROFW
    switch (k) {
        case SDLK_LCTRL:  return Act::A;
        case SDLK_LALT:   return Act::B;
        case SDLK_SPACE:  return Act::X;
        case SDLK_LSHIFT: return Act::Y;
        case SDLK_RETURN: return Act::START;
        case SDLK_ESCAPE: return Act::SELECT;
        default: break;
    }
#else
    switch (k) {
        case SDLK_z:
        case SDLK_LCTRL:  return Act::A;
        case SDLK_x:
        case SDLK_LALT:   return Act::B;
        case SDLK_SPACE:
        case SDLK_c:      return Act::X;
        case SDLK_v:
        case SDLK_LSHIFT: return Act::Y;
        case SDLK_RETURN:
        case SDLK_m:      return Act::START;
        case SDLK_ESCAPE:
        case SDLK_s:      return Act::SELECT;
        case SDLK_q:      return Act::QUIT;
        default: break;
    }
#endif
    return Act::NONE;
}

/* =========================================================================
 * App State
 * ========================================================================= */

enum class ScreenMode { LIBRARY, READER };
enum class OverlayMode {
    NONE = 0,
    QUICK_DRAWER,
    LIB_MENU,
    BOOK_INFO,
    BOOK_MENU,
    BOOK_STATS,
    TOC,
    BOOKMARKS,
    SCRUBBER,
    FOOTNOTE,
    DICTIONARY,
    HIGHLIGHT_PICK,
    HIGHLIGHTS,
    SEARCH_RESULTS,
    OOV_SCANNER,
    BAKE_PROGRESS,
    OSK
};

enum class OskPurpose {
    BOOK_SEARCH = 0,
    HIGHLIGHT_FILTER,
    PRON_OVERRIDE,
    LIBRARY_SEARCH
};

struct PageSentenceSpan {
    int first_word = 0;
    int last_word  = 0;
    uint32_t start_offset = 0;
    uint32_t end_offset   = 0;
    std::string text;
};

struct SearchHit {
    int chapter_idx = 0;
    uint32_t byte_offset = 0;
    uint32_t match_len = 0;
    std::string chapter_title;
    std::string snippet;
};

enum class LibraryFilter { ALL = 0, READING, UNREAD, FINISHED, COUNT };

struct App {
    Gfx               gfx;
    FontManager       fonts;
    LibraryManager    lib;
    OfflineDictionary dict;
    TtsEngine         tts;
    ReaderConfig      cfg;

    bool running = true;
    ScreenMode  screen  = ScreenMode::LIBRARY;
    OverlayMode overlay = OverlayMode::NONE;

    /* Library state */
    std::vector<LibraryEntry> library;
    std::vector<int> filtered_indices;
    LibraryFilter lib_filter = LibraryFilter::ALL;
    std::string lib_search_query;
    int lib_sel = 0;
    int lib_scroll = 0;
    int book_info_idx = -1;
    int book_info_baked_cnt = 0;
    uint64_t book_info_baked_bytes = 0;
    bool book_info_reset_armed = false;
    std::unordered_map<std::string, DecodedImage> cover_cache;

    /* Active book state */
    Book book;
    int  active_lib_idx = -1;
    int  cur_chapter    = 0;
    int  cur_page       = 0;
    std::vector<LayoutPage> pages;
    std::unordered_map<std::string, DecodedImage> inline_img_cache;

    /* Page Flip return breadcrumb */
    bool has_return_crumb = false;
    int  crumb_chapter = 0;
    uint32_t crumb_offset = 0;

    /* Overlay cursors */
    int drawer_sel = 0;
    int lib_menu_sel = 0;
    int menu_sel   = 0;
    int menu_scroll = 0;
    int toc_sel    = 0;
    int toc_scroll = 0;
    int bm_sel     = 0;
    int dict_word_idx = 0;
    std::string active_footnote_text;
    std::string toast_msg;
    uint32_t    toast_until = 0;

    /* Interactive Highlight Picker state */
    std::vector<PageSentenceSpan> page_sents;
    int hl_pick_anchor = 0;
    int hl_pick_end    = 0;

    /* Highlights Browser & Filter state */
    bool hl_browse_all_books = false;
    std::string hl_filter_query;
    struct HighlightRef {
        int lib_idx = -1;
        int hl_idx  = -1;
    };
    std::vector<HighlightRef> hl_view_refs;
    int hl_sel    = 0;
    int hl_scroll = 0;

    /* In-Book Full-Text Search state */
    std::string search_query;
    std::vector<SearchHit> search_hits;
    int search_sel    = 0;
    int search_scroll = 0;
    int search_hl_ch  = -1;
    uint32_t search_hl_off = 0;
    uint32_t search_hl_len = 0;

    /* Handheld On-Screen Keyboard (OSK) state */
    OskPurpose osk_purpose = OskPurpose::BOOK_SEARCH;
    OverlayMode osk_return_overlay = OverlayMode::NONE;
    std::string osk_title;
    std::string osk_target_word;
    std::string osk_text;
    int osk_row = 0;
    int osk_col = 0;

    /* Pocket Audiobook Mode (backlight=0 + Key-Lock!) */
    bool     screen_off_audio       = false;
    uint32_t pocket_unlock_armed_ms = 0;

    /* Book OOV Name Scanner state */
    std::vector<UnknownWordEntry> oov_words;
    int oov_sel    = 0;
    int oov_scroll = 0;

    /* Pre-Bake Progress Overlay + Auto-Dim state */
    std::string bake_label;
    bool     bake_screen_dimmed  = false;
    uint32_t bake_dim_due_ms     = 0;
    uint32_t bake_last_draw_ms   = 0;

    /* Page transition animation */
    bool     anim_active = false;
    uint32_t anim_start  = 0;
    int      anim_dir    = 0;
    static constexpr uint32_t ANIM_MS = 140;

    /* Reading session timer & idle pre-buffer debounce */
    uint32_t last_stat_tick   = 0;
    uint32_t last_hl_word_off = 0xFFFFFFFFU;
    uint32_t last_hl_sent_off = 0xFFFFFFFFU;
    uint32_t last_hl_draw_ms  = 0;
    bool     last_buffering   = false;
    bool     last_aux_badge   = false;
    uint32_t prebuf_due_ms    = 0;
    bool     dirty            = true;

    /* Physical width/height of 1 framebuffer pixel on RS-97 Plus 320x480 4:3 IPS */
    float phys_px_aspect() const {
#ifdef RETROFW
        return (cfg.orientation == Orientation::LANDSCAPE_0) ? 2.0f : 0.5f;
#else
        return 1.0f;
#endif
    }

    static const char *format_name_short(BookFormat f) {
        switch (f) {
            case BookFormat::EPUB:     return "EPUB";
            case BookFormat::MOBI:     return "MOBI";
            case BookFormat::FB2:      return "FB2";
            case BookFormat::MARKDOWN: return "MD";
            case BookFormat::HTML:     return "HTML";
            case BookFormat::TXT:      return "TXT";
            default:                   return "BOOK";
        }
    }

    static std::string format_duration_hm(uint32_t total_sec) {
        uint32_t mins = (total_sec + 30U) / 60U;
        char buf[32];
        if (mins >= 60U) std::snprintf(buf, sizeof(buf), "%uh %um", mins / 60U, mins % 60U);
        else             std::snprintf(buf, sizeof(buf), "%um", std::max(1U, mins));
        return std::string(buf);
    }

    /* Personalized reading speed in chars/minute (falls back cleanly to ~230 WPM = 1,250 cpm) */
    float estimate_reading_cpm() const {
        if (active_lib_idx >= 0 && active_lib_idx < (int)library.size()) {
            const auto &e = library[active_lib_idx];
            if (e.read_seconds >= 180 && book.total_book_chars > 5000 && e.progress_pct >= 1.5f) {
                float chars_done = (e.progress_pct / 100.0f) * (float)book.total_book_chars;
                float mins_done  = (float)e.read_seconds / 60.0f;
                float cpm = chars_done / std::max(1.0f, mins_done);
                if (cpm >= 700.0f && cpm <= 2400.0f) return cpm;
            }
        }
        return 1250.0f;
    }

    /* Native 320x480 2:1-pixel UI chrome scale helpers (keeps physical UI identical!) */
    int sx(int px) const {
#ifdef RETROFW
        return (cfg.orientation == Orientation::LANDSCAPE_0) ? ((px * 3 + 2) / 4) : ((px * 3 + 1) / 2);
#else
        return px;
#endif
    }
    int sy(int px) const {
#ifdef RETROFW
        return (cfg.orientation == Orientation::LANDSCAPE_0) ? ((px * 3 + 1) / 2) : ((px * 3 + 2) / 4);
#else
        return px;
#endif
    }

    void schedule_idle_prebuffer() {
        if (cfg.tts_idle_prebuffer && screen == ScreenMode::READER && !tts.is_playing()) {
            prebuf_due_ms = SDL_GetTicks() + 1800;
        } else {
            prebuf_due_ms = 0;
        }
    }

    void show_toast(const std::string &msg, uint32_t ms = 1800) {
        toast_msg = msg;
        toast_until = SDL_GetTicks() + ms;
        dirty = true;
    }

    static std::string to_lower_copy(const std::string &s) {
        std::string r;
        r.reserve(s.size());
        for (unsigned char c : s) r.push_back((char)std::tolower(c));
        return r;
    }

    static const char *sort_mode_name(int mode) {
        static const char *kNames[4] = { "Recent", "Title", "Author", "Progress" };
        return kNames[std::max(0, std::min(3, mode))];
    }

    void rebuild_library_filter() {
        filtered_indices.clear();
        std::string ql = to_lower_copy(lib_search_query);
        for (int i = 0; i < (int)library.size(); i++) {
            const auto &e = library[i];
            if (lib_filter == LibraryFilter::READING && (e.progress_pct <= 0.1f || e.finished)) continue;
            if (lib_filter == LibraryFilter::UNREAD  && (e.progress_pct > 0.1f || e.finished)) continue;
            if (lib_filter == LibraryFilter::FINISHED && !e.finished) continue;
            if (!ql.empty()) {
                if (to_lower_copy(e.title).find(ql) == std::string::npos &&
                    to_lower_copy(e.author).find(ql) == std::string::npos) {
                    continue;
                }
            }
            filtered_indices.push_back(i);
        }
        std::sort(filtered_indices.begin(), filtered_indices.end(), [&](int ia, int ib) {
            const auto &a = library[ia];
            const auto &b = library[ib];
            switch (cfg.lib_sort_mode) {
                case 1: { /* Title */
                    std::string ta = to_lower_copy(a.title), tb = to_lower_copy(b.title);
                    if (ta != tb) return ta < tb;
                    return a.path < b.path;
                }
                case 2: { /* Author */
                    std::string aa = to_lower_copy(a.author), ab = to_lower_copy(b.author);
                    if (aa != ab) return aa < ab;
                    return to_lower_copy(a.title) < to_lower_copy(b.title);
                }
                case 3: { /* Progress */
                    if (std::abs(a.progress_pct - b.progress_pct) > 0.05f) return a.progress_pct > b.progress_pct;
                    return to_lower_copy(a.title) < to_lower_copy(b.title);
                }
                default: { /* 0 = Recent */
                    if (a.last_opened != b.last_opened) return a.last_opened > b.last_opened;
                    return to_lower_copy(a.title) < to_lower_copy(b.title);
                }
            }
        });
        if (filtered_indices.empty()) {
            lib_sel = 0;
        } else {
            lib_sel = std::max(0, std::min((int)filtered_indices.size() - 1, lib_sel));
        }
        lib_scroll = 0;
    }

    void build_page_sentences() {
        page_sents.clear();
        if (cur_page < 0 || cur_page >= (int)pages.size()) return;
        const auto &pg = pages[cur_page];
        if (pg.words.empty()) return;

        auto ends_sentence = [](const std::string &w) -> bool {
            if (w.empty()) return false;
            size_t i = w.size();
            while (i > 0 && (w[i - 1] == '"' || w[i - 1] == '\'' || w[i - 1] == ')' || w[i - 1] == ']')) i--;
            /* Strip trailing UTF-8 right curly quote E2 80 9D / E2 80 99 */
            while (i >= 3 && (unsigned char)w[i - 3] == 0xE2 && (unsigned char)w[i - 2] == 0x80 &&
                   ((unsigned char)w[i - 1] == 0x9D || (unsigned char)w[i - 1] == 0x99)) {
                i -= 3;
            }
            if (i == 0) return false;
            char c = w[i - 1];
            return (c == '.' || c == '!' || c == '?');
        };

        int start_w = 0;
        for (int i = 0; i < (int)pg.words.size(); i++) {
            bool split = (i == (int)pg.words.size() - 1) ||
                         (pg.words[i + 1].para_idx != pg.words[i].para_idx) ||
                         ends_sentence(pg.words[i].display_text);
            if (split) {
                PageSentenceSpan sp;
                sp.first_word   = start_w;
                sp.last_word    = i;
                sp.start_offset = pg.words[start_w].byte_offset;
                sp.end_offset   = pg.words[i].byte_offset + pg.words[i].byte_len;
                for (int k = start_w; k <= i; k++) {
                    if (!sp.text.empty()) sp.text.push_back(' ');
                    std::string tok = pg.words[k].display_text;
                    if (!tok.empty() && tok.back() == '-' && k < i &&
                        pg.words[k + 1].para_idx == pg.words[k].para_idx) {
                        tok.pop_back();
                        sp.text += tok;
                        if (k + 1 <= i) {
                            /* Avoid space after soft hyphenation break */
                            continue;
                        }
                    }
                    sp.text += tok;
                }
                page_sents.push_back(std::move(sp));
                start_w = i + 1;
            }
        }
    }

    bool toggle_highlight_range(uint32_t start_off, uint32_t end_off, const std::string &quote) {
        if (active_lib_idx < 0 || active_lib_idx >= (int)library.size()) return false;
        auto &hls = library[active_lib_idx].highlights;
        for (auto it = hls.begin(); it != hls.end(); ++it) {
            if (it->chapter_idx == cur_chapter &&
                it->start_offset <= end_off && it->end_offset >= start_off) {
                hls.erase(it);
                persist_active_book();
                show_toast("Highlight removed", 1300);
                return false;
            }
        }
        Highlight hl;
        hl.book_id       = library[active_lib_idx].id;
        hl.book_title    = library[active_lib_idx].title;
        hl.chapter_idx   = cur_chapter;
        hl.chapter_title = (cur_chapter >= 0 && cur_chapter < (int)book.chapters.size())
                           ? book.chapters[cur_chapter].title : "Chapter";
        hl.start_offset  = start_off;
        hl.end_offset    = end_off;
        hl.text          = quote;
        hl.created_at    = (uint64_t)std::time(nullptr);
        hls.push_back(hl);
        persist_active_book();
        lib.append_highlight(hl.book_title, hl.chapter_title, hl.text);
        show_toast("Highlight saved!", 1300);
        return true;
    }

    void rebuild_highlights_view() {
        hl_view_refs.clear();
        std::string ql = to_lower_copy(hl_filter_query);
        for (int li = 0; li < (int)library.size(); li++) {
            if (!hl_browse_all_books && screen == ScreenMode::READER && li != active_lib_idx) continue;
            const auto &e = library[li];
            for (int hi = (int)e.highlights.size() - 1; hi >= 0; hi--) {
                const auto &h = e.highlights[hi];
                if (!ql.empty()) {
                    if (to_lower_copy(h.text).find(ql) == std::string::npos &&
                        to_lower_copy(h.chapter_title).find(ql) == std::string::npos &&
                        to_lower_copy(e.title).find(ql) == std::string::npos) {
                        continue;
                    }
                }
                hl_view_refs.push_back({li, hi});
            }
        }
        hl_sel = std::max(0, std::min((int)hl_view_refs.size() - 1, hl_sel));
        hl_scroll = 0;
    }

    void run_book_search(const std::string &query) {
        search_query = query;
        search_hits.clear();
        search_sel = 0;
        search_scroll = 0;
        std::string ql = to_lower_copy(query);
        if (ql.empty()) return;

        for (int ci = 0; ci < (int)book.chapters.size() && search_hits.size() < 120; ci++) {
            ensure_chapter_loaded(book, ci);
            const Chapter &ch = book.chapters[ci];
            for (const auto &p : ch.paragraphs) {
                if (p.text.empty()) continue;
                std::string tl = to_lower_copy(p.text);
                size_t pos = 0;
                while ((pos = tl.find(ql, pos)) != std::string::npos) {
                    SearchHit hit;
                    hit.chapter_idx   = ci;
                    hit.byte_offset   = p.chapter_byte_offset + (uint32_t)pos;
                    hit.match_len     = (uint32_t)ql.size();
                    hit.chapter_title = ch.title;
                    size_t s0 = (pos > 22) ? (pos - 22) : 0;
                    while (s0 > 0 && ((unsigned char)p.text[s0] & 0xC0) == 0x80) s0--;
                    size_t s1 = std::min(p.text.size(), pos + ql.size() + 42);
                    while (s1 < p.text.size() && ((unsigned char)p.text[s1] & 0xC0) == 0x80) s1++;
                    std::string sn;
                    if (s0 > 0) sn += "...";
                    sn += p.text.substr(s0, s1 - s0);
                    if (s1 < p.text.size()) sn += "...";
                    for (char &c : sn) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
                    hit.snippet = std::move(sn);
                    search_hits.push_back(std::move(hit));
                    if (search_hits.size() >= 120) break;
                    pos += ql.size();
                }
                if (search_hits.size() >= 120) break;
            }
        }
    }

    void open_osk(OskPurpose purpose, const std::string &title,
                  const std::string &initial_text, OverlayMode ret_ov,
                  const std::string &target_word = "") {
        osk_purpose = purpose;
        osk_title = title;
        osk_text = initial_text;
        osk_target_word = target_word;
        osk_return_overlay = ret_ov;
        osk_row = 0;
        osk_col = 0;
        overlay = OverlayMode::OSK;
        dirty = true;
    }

    void repaginate_preserve_offset(uint32_t anchor_offset) {
        if (cur_chapter < 0 || cur_chapter >= (int)book.chapters.size()) return;
        ensure_chapter_loaded(book, cur_chapter);
        fonts.select_family(cfg.font_index);
        fonts.set_orientation(cfg.orientation);

        LayoutMetrics m;
        m.canvas_w         = gfx.width();
        m.canvas_h         = gfx.height();
        m.top_margin       = (cfg.footer_mode == FooterMode::ZEN_HIDDEN) ? sy(16) : sy(26);
        m.bottom_margin    = (cfg.footer_mode == FooterMode::ZEN_HIDDEN) ? sy(16) : sy(33);
        m.side_margin      = sx(cfg.margin_px);
        m.font_size_pt     = cfg.font_size_pt;
        m.line_spacing_pct = cfg.line_spacing_pct;
        m.justified        = cfg.justified;
        m.hyphenate        = cfg.hyphenate;

        pages = paginate_chapter(book.chapters[cur_chapter], cur_chapter, fonts, m);
        cur_page = find_page_for_offset(pages, anchor_offset);
        dirty = true;
    }

    uint32_t current_offset() const {
        if (cur_page >= 0 && cur_page < (int)pages.size()) return pages[cur_page].start_offset;
        return 0;
    }

    float compute_book_progress() const {
        if (book.total_book_chars == 0 || book.chapters.empty()) return 0.0f;
        uint64_t before = 0;
        for (int i = 0; i < cur_chapter && i < (int)book.chapters.size(); i++) {
            before += book.chapters[i].total_chars;
        }
        uint32_t in_ch = current_offset();
        if (cur_page == (int)pages.size() - 1 && cur_chapter < (int)book.chapters.size()) {
            in_ch = book.chapters[cur_chapter].total_chars;
        }
        float pct = (100.0f * (float)(before + in_ch)) / (float)std::max<uint32_t>(1, book.total_book_chars);
        return std::max(0.0f, std::min(100.0f, pct));
    }

    void persist_active_book() {
        if (active_lib_idx < 0 || active_lib_idx >= (int)library.size()) return;
        LibraryEntry &e = library[active_lib_idx];
        e.last_chapter = cur_chapter;
        e.last_offset  = current_offset();
        e.progress_pct = compute_book_progress();
        e.last_opened  = (uint64_t)std::time(nullptr);
        if (e.progress_pct >= 99.0f) e.finished = true;
        lib.save_book_state(e);
    }

    bool open_book(int lib_idx) {
        if (lib_idx < 0 || lib_idx >= (int)library.size()) return false;
        tts.stop();
        inline_img_cache.clear();
        const LibraryEntry &e = library[lib_idx];
        bool ok = false;
        if (e.path == "builtin://sample") {
            build_builtin_sample_book(book);
            ok = true;
        } else {
            ok = load_book(e.path, book);
        }
        if (!ok || book.chapters.empty()) {
            show_toast("Could not open book");
            return false;
        }
        active_lib_idx = lib_idx;
        cur_chapter = std::max(0, std::min((int)book.chapters.size() - 1, e.last_chapter));
        search_hl_ch = -1;
        search_hl_len = 0;
        menu_scroll = 0;
        tts.set_active_book_id(book.id);
        repaginate_preserve_offset(e.last_offset);
        screen = ScreenMode::READER;
        overlay = OverlayMode::NONE;
        has_return_crumb = false;
        persist_active_book();
        schedule_idle_prebuffer();
        dirty = true;
        return true;
    }

    void trigger_page_anim(int dir) {
        if (!cfg.page_anim) return;
        gfx.capture_prev_page();
        anim_active = true;
        anim_start = SDL_GetTicks();
        anim_dir = dir;
    }

    void turn_page(int delta) {
        if (pages.empty()) return;
        int np = cur_page + delta;
        if (np >= 0 && np < (int)pages.size()) {
            trigger_page_anim(delta > 0 ? 1 : -1);
            cur_page = np;
            persist_active_book();
            schedule_idle_prebuffer();
            dirty = true;
        } else if (delta > 0 && cur_chapter + 1 < (int)book.chapters.size()) {
            trigger_page_anim(1);
            cur_chapter++;
            repaginate_preserve_offset(0);
            persist_active_book();
            schedule_idle_prebuffer();
        } else if (delta < 0 && cur_chapter > 0) {
            trigger_page_anim(-1);
            cur_chapter--;
            repaginate_preserve_offset(0xFFFFFFFFU);
            cur_page = std::max(0, (int)pages.size() - 1);
            persist_active_book();
            schedule_idle_prebuffer();
        }
    }

    bool is_current_page_bookmarked() const {
        if (active_lib_idx < 0 || active_lib_idx >= (int)library.size()) return false;
        const auto &bms = library[active_lib_idx].bookmarks;
        if (cur_page < 0 || cur_page >= (int)pages.size()) return false;
        const auto &pg = pages[cur_page];
        for (const auto &bm : bms) {
            if (bm.chapter_idx == cur_chapter &&
                bm.byte_offset >= pg.start_offset && bm.byte_offset <= pg.end_offset) {
                return true;
            }
        }
        return false;
    }

    void toggle_bookmark() {
        if (active_lib_idx < 0 || active_lib_idx >= (int)library.size()) return;
        auto &bms = library[active_lib_idx].bookmarks;
        const auto &pg = pages[cur_page];
        for (auto it = bms.begin(); it != bms.end(); ++it) {
            if (it->chapter_idx == cur_chapter &&
                it->byte_offset >= pg.start_offset && it->byte_offset <= pg.end_offset) {
                bms.erase(it);
                persist_active_book();
                show_toast("Bookmark removed");
                return;
            }
        }
        Bookmark bm;
        bm.chapter_idx = cur_chapter;
        bm.byte_offset = pg.start_offset;
        bm.label = book.chapters[cur_chapter].title + " (p." + std::to_string(cur_page + 1) + ")";
        bms.push_back(std::move(bm));
        persist_active_book();
        show_toast("Bookmark added");
    }

    void save_current_quote() {
        if (cur_page < 0 || cur_page >= (int)pages.size()) return;
        const auto &pg = pages[cur_page];
        std::string quote;
        auto hl = tts.get_active_highlight();
        if (hl.active && hl.chapter_idx == cur_chapter) {
            for (const auto &w : pg.words) {
                if (w.byte_offset >= hl.sent_offset && w.byte_offset < hl.sent_offset + hl.sent_len) {
                    if (!quote.empty()) quote.push_back(' ');
                    quote += w.display_text;
                }
            }
        }
        if (quote.empty()) {
            /* Grab first ~24 words on current page */
            for (size_t i = 0; i < pg.words.size() && i < 24; i++) {
                if (!quote.empty()) quote.push_back(' ');
                quote += pg.words[i].display_text;
            }
        }
        if (!quote.empty()) {
            lib.append_highlight(book.title, book.chapters[cur_chapter].title, quote);
            show_toast("Saved quote to highlights.md");
        }
    }

    void toggle_day_night() {
        const auto &pal = get_theme_palette(cfg.theme);
        if (pal.is_dark) {
            cfg.last_night_theme = cfg.theme;
            cfg.theme = cfg.last_day_theme;
        } else {
            cfg.last_day_theme = cfg.theme;
            cfg.theme = cfg.last_night_theme;
        }
        lib.save_config(cfg);
        show_toast(std::string("Theme: ") + get_theme_palette(cfg.theme).name, 1200);
    }

    void toggle_tts_play() {
        ensure_tts_initialized();
        if (tts.is_playing()) {
            tts.toggle_pause();
            show_toast(tts.is_paused() ? "Audio Paused" : "Audio Resumed", 1100);
        } else {
            ensure_chapter_loaded(book, cur_chapter);
            if (tts.start_chapter(book.chapters[cur_chapter], cur_chapter, current_offset(),
                                  cfg.tts_voice_idx, cfg.tts_speed_pct, cfg.tts_sleep_min)) {
                std::string label = std::string("Reading: ") + TtsEngine::voice_name(cfg.tts_voice_idx);
                if (tts.is_aux_active()) label += " (Dual-Core AUX)";
                show_toast(label, 1500);
            }
        }
        dirty = true;
    }

    void enter_pocket_audiobook_mode() {
        if (!tts.is_playing()) {
            toggle_tts_play();
        } else if (tts.is_paused()) {
            tts.resume();
        }
        screen_off_audio = true;
        pocket_unlock_armed_ms = 0;
        Gfx::set_backlight(0); /* Kernel+ true PWM-off LEDs + Pocket Key-Lock! */
    }

    void wake_from_pocket_audio() {
        if (!screen_off_audio) return;
        screen_off_audio = false;
        pocket_unlock_armed_ms = 0;
        Gfx::set_backlight(cfg.brightness_pct);
        show_toast("Pocket Unlocked", 1000);
        dirty = true;
    }

    /* =====================================================================
     * Rendering: Library Bookshelf (Cover-Art Shelf Grid + List + Sort)
     * ===================================================================== */
    int library_grid_cols() const {
        return (cfg.orientation == Orientation::LANDSCAPE_0) ? 4 : 3;
    }

    void draw_cover_thumb(const LibraryEntry &e, int x, int y, int w, int h, const ThemePalette &pal) {
        const float px_asp = phys_px_aspect();
        int dx = x, dy = y, dw = w, dh = h;
        bool drew_img = false;

        if (!e.cover_bytes.empty()) {
            auto it = cover_cache.find(e.id);
            if (it == cover_cache.end()) {
                DecodedImage img;
                if (Gfx::decode_image_bytes(e.cover_bytes, img, 160)) {
                    it = cover_cache.emplace(e.id, std::move(img)).first;
                }
            }
            if (it != cover_cache.end() && it->second.w > 0 && it->second.h > 0) {
                /* Preserve true physical cover aspect ratio on 2:1 / 1:2 non-square pixels! */
                float nat = (float)it->second.w / (float)it->second.h;
                float fb_ratio = nat / px_asp;
                dw = w;
                dh = (int)((float)w / fb_ratio + 0.5f);
                if (dh > h) {
                    dh = h;
                    dw = (int)((float)h * fb_ratio + 0.5f);
                }
                dw = std::max(8, std::min(w, dw));
                dh = std::max(8, std::min(h, dh));
                dx = x + (w - dw) / 2;
                dy = y + (h - dh) / 2;
                gfx.fill_rounded_rect(dx + sx(2), dy + sy(2), dw, dh, 4, {0, 0, 0}, pal.is_dark ? 95 : 55);
                gfx.blit_image_scaled(it->second, dx, dy, dw, dh, pal.is_dark, pal.bg, 4);
                gfx.draw_rounded_border(dx, dy, dw, dh, 4, pal.border, 175);
                drew_img = true;
            }
        }
        if (!drew_img) {
            /* Authentic 2:3 physical paperback proportion even for minimalist cloth covers */
            float fb_ratio = 0.667f / px_asp;
            dw = w;
            dh = (int)((float)w / fb_ratio + 0.5f);
            if (dh > h) {
                dh = h;
                dw = (int)((float)h * fb_ratio + 0.5f);
            }
            dw = std::max(8, std::min(w, dw));
            dh = std::max(8, std::min(h, dh));
            dx = x + (w - dw) / 2;
            dy = y + (h - dh) / 2;
            gfx.fill_rounded_rect(dx + sx(2), dy + sy(2), dw, dh, 4, {0, 0, 0}, pal.is_dark ? 95 : 55);
            gfx.draw_cloth_cover_bg(dx, dy, dw, dh, e.title);
            if (dw >= sx(36)) {
                fonts.draw_text(gfx, dx + sx(5), dy + sy(7), e.title, 9, {246, 238, 220}, STYLE_BOLD, 240, false, dw - sx(9));
                fonts.draw_text(gfx, dx + sx(5), dy + dh - sy(15), e.author, 8, {220, 206, 178}, STYLE_ITALIC, 210, false, dw - sx(9));
            }
        }
        /* Crisp green "AUD" badge when a pre-baked 0%-CPU audiobook is ready on SD! */
        if (e.has_baked_audio && dw >= sx(32) && dh >= sy(28)) {
            int bw = sx(26), bh = sy(12);
            int bx = dx + dw - bw - sx(2);
            int by = dy + sy(2);
            gfx.fill_rounded_rect(bx, by, bw, bh, 3, {46, 138, 92}, 235);
            fonts.draw_text(gfx, bx + sx(3), by + sy(1), "AUD", 8, {255, 255, 255}, STYLE_BOLD, 255, true);
        }
    }

    void render_library(FrostedRegion &frosted) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        gfx.clear(pal.bg, cfg.paper_grain, pal.is_dark);

        /* Top Header Bar */
        gfx.fill_rect(0, 0, W, sy(34), pal.bg_alt, 240);
        gfx.draw_hline(0, sy(34), W, pal.border, 180);
        fonts.draw_text(gfx, sx(14), sy(9), "E-Reader+", 15, pal.text, STYLE_BOLD, 255, true);

        int batt = Gfx::get_battery_percent();
        char bbuf[12];
        if (batt < 0) std::snprintf(bbuf, sizeof(bbuf), "CHG");
        else          std::snprintf(bbuf, sizeof(bbuf), "%d%%", batt);
        int btw = fonts.measure_text(bbuf, 11, STYLE_BOLD, true);
        int biw = std::max(14, sx(20));
        int bih = std::max(9,  sy(11));
        int btx = W - sx(10) - btw;
        int bix = btx - biw - sx(4);
        gfx.draw_battery_icon(bix, sy(11), batt, pal.text_muted, pal.accent, biw, bih);
        fonts.draw_text(gfx, btx, sy(10), bbuf, 11, pal.text_muted, STYLE_BOLD, 230, true);
        std::time_t now = std::time(nullptr);
        char clk[16];
        std::strftime(clk, sizeof(clk), "%H:%M", std::localtime(&now));
        int cw = fonts.measure_text(clk, 11, STYLE_REGULAR, true);
        fonts.draw_text(gfx, bix - cw - sx(8), sy(10), clk, 11, pal.text_muted, STYLE_REGULAR, 230, true);

        /* Filter Pills Row + Sort Badge */
        static const char *kFilters[] = { "All", "Reading", "Unread", "Finished" };
        int px = sx(10);
        int py = sy(40);
        int ph = sy(21);
        for (int f = 0; f < (int)LibraryFilter::COUNT; f++) {
            bool act = (f == (int)lib_filter);
            int tw = fonts.measure_text(kFilters[f], 10, STYLE_BOLD, true);
            int pw = tw + sx(12);
            gfx.fill_rounded_rect(px, py, pw, ph, std::min(10, ph / 2), act ? pal.accent : pal.bg_alt, act ? 245 : 220);
            if (!act) gfx.draw_rounded_border(px, py, pw, ph, std::min(10, ph / 2), pal.border, 160);
            ColorRGB tc = act ? ColorRGB{255, 255, 255} : pal.text_muted;
            fonts.draw_text(gfx, px + sx(6), py + sy(4), kFilters[f], 10, tc, act ? STYLE_BOLD : STYLE_REGULAR, 255, true);
            px += pw + sx(4);
        }
        std::string sort_lbl = lib_search_query.empty()
            ? (std::string("Sort:") + sort_mode_name(cfg.lib_sort_mode))
            : ("\"" + lib_search_query + "\"");
        int sw = fonts.measure_text(sort_lbl, 9, STYLE_BOLD, true) + sx(10);
        if (W - sx(10) - sw > px + sx(4)) {
            int sbx = W - sx(10) - sw;
            gfx.fill_rounded_rect(sbx, py, sw, ph, std::min(10, ph / 2),
                                  lib_search_query.empty() ? pal.bg_alt : pal.accent, 235);
            if (lib_search_query.empty()) gfx.draw_rounded_border(sbx, py, sw, ph, std::min(10, ph / 2), pal.border, 160);
            fonts.draw_text(gfx, sbx + sx(5), py + sy(5), sort_lbl, 9,
                            lib_search_query.empty() ? pal.accent : ColorRGB{255, 255, 255}, STYLE_BOLD, 245, true);
        }

        int y = sy(68);
        if (filtered_indices.empty()) {
            fonts.draw_text(gfx, sx(18), y + sy(24), "No books in this shelf yet.", 14, pal.text_muted, STYLE_REGULAR, 240, true);
            fonts.draw_text(gfx, sx(18), y + sy(48), "Press L/R to switch filters, or drop EPUB/TXT", 11, pal.text_muted, STYLE_REGULAR, 210, true);
            fonts.draw_text(gfx, sx(18), y + sy(64), "into /media/RETROFW/ebooks/", 11, pal.accent, STYLE_BOLD, 230, true);
        } else if (cfg.lib_grid_view) {
            /* Cover-Art Shelf Grid View */
            const int cols = library_grid_cols();
            const int vis_rows = (cfg.orientation == Orientation::LANDSCAPE_0) ? 2 : 3;
            const int detail_h = sy(26);
            const int footer_h = sy(22);
            const int grid_h = H - y - detail_h - footer_h - sy(4);
            const int pad_x = sx(10);
            const int gap_x = sx(8);
            const int gap_y = sy(6);
            const int cell_w = (W - 2 * pad_x - (cols - 1) * gap_x) / cols;
            const int cell_h = std::max(sy(54), (grid_h - (vis_rows - 1) * gap_y) / vis_rows);

            int sel_row = lib_sel / cols;
            int total_rows = ((int)filtered_indices.size() + cols - 1) / cols;
            if (sel_row < lib_scroll) lib_scroll = sel_row;
            if (sel_row >= lib_scroll + vis_rows) lib_scroll = sel_row - vis_rows + 1;
            if (lib_scroll > std::max(0, total_rows - vis_rows)) lib_scroll = std::max(0, total_rows - vis_rows);

            for (int r = 0; r < vis_rows; r++) {
                int gr = lib_scroll + r;
                if (gr >= total_rows) break;
                int ry = y + r * (cell_h + gap_y);
                for (int c = 0; c < cols; c++) {
                    int fi = gr * cols + c;
                    if (fi >= (int)filtered_indices.size()) break;
                    const LibraryEntry &e = library[filtered_indices[fi]];
                    bool sel = (fi == lib_sel);
                    int cx = pad_x + c * (cell_w + gap_x);

                    gfx.fill_rounded_rect(cx, ry, cell_w, cell_h, 7, pal.bg_alt, sel ? 255 : 195);
                    if (sel) {
                        gfx.draw_rounded_border(cx, ry, cell_w, cell_h, 7, pal.accent, 255);
                        gfx.draw_rounded_border(cx + 1, ry + 1, cell_w - 2, cell_h - 2, 6, pal.accent, 180);
                    } else {
                        gfx.draw_rounded_border(cx, ry, cell_w, cell_h, 7, pal.border, 140);
                    }

                    int title_band = sy(18);
                    int cov_h = std::max(sy(28), cell_h - title_band - sy(8));
                    int cov_w = cell_w - sx(10);
                    int cov_x = cx + (cell_w - cov_w) / 2;
                    int cov_y = ry + sy(4);
                    draw_cover_thumb(e, cov_x, cov_y, cov_w, cov_h, pal);

                    /* Thin progress bar along bottom edge of cover */
                    if (e.progress_pct > 0.2f) {
                        int pb_h = std::max(2, sy(3));
                        gfx.fill_rect(cov_x + 1, cov_y + cov_h - pb_h - 1, cov_w - 2, pb_h, pal.bg, 190);
                        int fw = (int)(((float)(cov_w - 2) * std::min(100.0f, e.progress_pct)) / 100.0f);
                        if (fw > 0) gfx.fill_rect(cov_x + 1, cov_y + cov_h - pb_h - 1, std::max(2, fw), pb_h, pal.accent, 255);
                    }

                    /* Compact title caption below cover */
                    fonts.draw_text(gfx, cx + sx(4), ry + cell_h - title_band + sy(1), e.title, 9,
                                    sel ? pal.accent : pal.text, sel ? STYLE_BOLD : STYLE_REGULAR, 245, true, cell_w - sx(8));
                }
            }

            /* Selected book detail bar above hints */
            const LibraryEntry &se = library[filtered_indices[lib_sel]];
            int dy = H - footer_h - detail_h;
            gfx.fill_rect(0, dy, W, detail_h, pal.bg_alt, 225);
            gfx.draw_hline(0, dy, W, pal.border, 150);
            char info[192];
            if (!se.highlights.empty()) {
                std::snprintf(info, sizeof(info), "%s — %s  •  %d%% (%zu hl)",
                              se.title.c_str(), se.author.c_str(),
                              (int)(se.progress_pct + 0.5f), se.highlights.size());
            } else {
                std::snprintf(info, sizeof(info), "%s — %s  •  %d%%",
                              se.title.c_str(), se.author.c_str(), (int)(se.progress_pct + 0.5f));
            }
            fonts.draw_text(gfx, sx(10), dy + sy(6), info, 10, pal.text, STYLE_BOLD, 245, true, W - sx(20));
        } else {
            /* Classic Hero + List View */
            int hero_idx = filtered_indices[0];
            bool hero_sel = (lib_sel == 0);
            const LibraryEntry &he = library[hero_idx];
            int hero_h = sy(94);
            int pad_x = sx(12);
            gfx.fill_rounded_rect(pad_x, y, W - 2 * pad_x, hero_h, 10, pal.bg_alt, 255);
            gfx.draw_rounded_border(pad_x, y, W - 2 * pad_x, hero_h, 10, hero_sel ? pal.accent : pal.border, hero_sel ? 255 : 180);
            if (hero_sel) gfx.draw_rounded_border(pad_x + 1, y + 1, W - 2 * pad_x - 2, hero_h - 2, 9, pal.accent, 140);

            draw_cover_thumb(he, sx(20), y + sy(9), sx(54), sy(76), pal);
            int tx = sx(84);
            int tw = W - tx - sx(22);
            fonts.draw_text(gfx, tx, y + sy(9), he.last_opened > 0 ? "CONTINUE READING" : "FEATURED BOOK",
                            9, pal.accent, STYLE_BOLD, 240, true);
            fonts.draw_text(gfx, tx, y + sy(23), he.title, 14, pal.text, STYLE_BOLD, 255, false, tw);
            fonts.draw_text(gfx, tx, y + sy(44), he.author, 11, pal.text_muted, STYLE_ITALIC, 230, false, tw);

            int bar_y = y + sy(68);
            int bar_h = std::max(3, sy(5));
            gfx.fill_rounded_rect(tx, bar_y, tw - sx(42), bar_h, 2, pal.border, 160);
            int fill_w = (int)(((float)(tw - sx(42)) * he.progress_pct) / 100.0f);
            if (fill_w > 0) gfx.fill_rounded_rect(tx, bar_y, std::max(4, fill_w), bar_h, 2, pal.accent, 255);
            char pbuf[16];
            std::snprintf(pbuf, sizeof(pbuf), "%d%%", (int)(he.progress_pct + 0.5f));
            fonts.draw_text(gfx, tx + tw - sx(36), bar_y - sy(4), pbuf, 10, pal.text_muted, STYLE_BOLD, 230, true);

            y += hero_h + sy(8);

            int row_h = sy(52);
            int avail_h = H - y - sy(26);
            int vis_rows = std::max(1, avail_h / row_h);
            int list_sel = lib_sel - 1;
            if (list_sel >= 0) {
                if (list_sel < lib_scroll) lib_scroll = list_sel;
                if (list_sel >= lib_scroll + vis_rows) lib_scroll = list_sel - vis_rows + 1;
            } else {
                lib_scroll = 0;
            }

            for (int r = 0; r < vis_rows; r++) {
                int fi = 1 + lib_scroll + r;
                if (fi >= (int)filtered_indices.size()) break;
                const LibraryEntry &e = library[filtered_indices[fi]];
                bool sel = (fi == lib_sel);
                int ry = y + r * row_h;

                gfx.fill_rounded_rect(pad_x, ry, W - 2 * pad_x, row_h - sy(6), 8, pal.bg_alt, sel ? 255 : 190);
                gfx.draw_rounded_border(pad_x, ry, W - 2 * pad_x, row_h - sy(6), 8, sel ? pal.accent : pal.border, sel ? 255 : 140);
                draw_cover_thumb(e, sx(18), ry + sy(4), sx(28), sy(38), pal);

                int ltx = sx(54);
                int ltw = W - ltx - sx(24);
                fonts.draw_text(gfx, ltx, ry + sy(6), e.title, 12, pal.text, STYLE_BOLD, 255, false, ltw);
                fonts.draw_text(gfx, ltx, ry + sy(24), e.author, 10, pal.text_muted, STYLE_REGULAR, 220, true, ltw - sx(44));
                std::snprintf(pbuf, sizeof(pbuf), "%d%%", (int)(e.progress_pct + 0.5f));
                fonts.draw_text(gfx, W - sx(50), ry + sy(24), pbuf, 10, pal.accent, STYLE_BOLD, 230, true);
            }
        }

        /* Subtle Bottom Hints Bar */
        gfx.fill_rect(0, H - sy(22), W, sy(22), pal.bg_alt, 235);
        gfx.draw_hline(0, H - sy(22), W, pal.border, 160);
        fonts.draw_text(gfx, sx(10), H - sy(17),
                        "A:Open  L/R:Shelf  Sel:Grid/List  X:Style  Y:Night  Start:Menu",
                        10, pal.text_muted, STYLE_REGULAR, 230, true, W - sx(20));

        if (overlay == OverlayMode::QUICK_DRAWER)    render_quick_drawer(frosted);
        else if (overlay == OverlayMode::LIB_MENU)   render_lib_menu(frosted);
        else if (overlay == OverlayMode::BOOK_INFO)  render_book_info(frosted);
        else if (overlay == OverlayMode::HIGHLIGHTS) render_highlights(frosted);
        else if (overlay == OverlayMode::OSK)        render_osk(frosted);
    }

    /* =====================================================================
     * Rendering: Reader Page + Karaoke Word Highlight + Smart Footer
     * ===================================================================== */
    void render_reader(FrostedRegion &frosted) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        gfx.clear(pal.bg, cfg.paper_grain, pal.is_dark);

        if (cur_page < 0 || cur_page >= (int)pages.size()) return;
        const LayoutPage &pg = pages[cur_page];

        /* Subtle Top Chapter Header (hidden in Zen Mode) */
        const int side_m = sx(cfg.margin_px);
        if (cfg.footer_mode != FooterMode::ZEN_HIDDEN) {
            fonts.draw_text(gfx, side_m, sy(6), pg.chapter_heading, 11, pal.text_muted,
                            STYLE_REGULAR, 195, true, W - 2 * side_m - sx(26));
        }

        /* Corner Bookmark Ribbon */
        if (is_current_page_bookmarked()) {
            gfx.draw_bookmark_ribbon(W - sx(22), 0, sx(12), sy(22), pal.ribbon);
        }

        /* Inline EPUB Illustrations (Night-safe soft dimming!) */
        for (const auto &im : pg.images) {
            auto it = inline_img_cache.find(im.href);
            if (it == inline_img_cache.end()) {
                std::vector<uint8_t> raw;
                if (load_book_resource(book, im.href, raw)) {
                    DecodedImage dec;
                    if (Gfx::decode_image_bytes(raw, dec, 480)) {
                        if (inline_img_cache.size() >= 8) inline_img_cache.clear();
                        it = inline_img_cache.emplace(im.href, std::move(dec)).first;
                    }
                }
            }
            if (it != inline_img_cache.end() && it->second.w > 0 && it->second.h > 0) {
                const DecodedImage &img = it->second;
                /* Preserve true physical aspect ratio on 2:1 / 1:2 non-square pixels! */
                float nat = (float)img.w / (float)img.h;
                float fb_ratio = nat / phys_px_aspect();
                int dw = im.w;
                int dh = (int)((float)im.w / fb_ratio + 0.5f);
                if (dh > im.h) {
                    dh = im.h;
                    dw = (int)((float)im.h * fb_ratio + 0.5f);
                }
                dw = std::max(8, std::min<int>(im.w, dw));
                dh = std::max(8, std::min<int>(im.h, dh));
                int dx = im.x + (im.w - dw) / 2;
                int dy = im.y + (im.h - dh) / 2;
                gfx.blit_image_scaled(img, dx, dy, dw, dh, pal.is_dark, pal.bg, 4);
            }
        }

        /* Chapter Opener Hairlines & Dividers */
        for (const auto &dv : pg.dividers) {
            gfx.draw_hline(dv.x, dv.y, dv.w, pal.accent, dv.is_chapter_rule ? 160 : 110);
        }

        /* Active TTS Highlight + Saved User Highlights + Dictionary/Picker Cursor */
        ActiveSpeechHighlight hl = tts.get_active_highlight();
        bool show_hl = hl.active && hl.chapter_idx == cur_chapter;
        const std::vector<Highlight> *book_hls =
            (active_lib_idx >= 0 && active_lib_idx < (int)library.size())
            ? &library[active_lib_idx].highlights : nullptr;
        uint32_t pick_lo = 0xFFFFFFFFU, pick_hi = 0;
        if (overlay == OverlayMode::HIGHLIGHT_PICK && !page_sents.empty()) {
            int a = std::max(0, std::min((int)page_sents.size() - 1, std::min(hl_pick_anchor, hl_pick_end)));
            int b = std::max(0, std::min((int)page_sents.size() - 1, std::max(hl_pick_anchor, hl_pick_end)));
            pick_lo = page_sents[a].start_offset;
            pick_hi = page_sents[b].end_offset;
        }
        const ColorRGB user_hl_bg = pal.is_dark ? ColorRGB{88, 72, 28} : ColorRGB{250, 234, 152};

        /* Draw Words */
        for (size_t wi = 0; wi < pg.words.size(); wi++) {
            const WordBox &wb = pg.words[wi];
            bool in_sent = show_hl && (wb.byte_offset >= hl.sent_offset &&
                                       wb.byte_offset < hl.sent_offset + hl.sent_len);
            bool in_word = show_hl && cfg.tts_word_hl &&
                           (wb.byte_offset <= hl.word_offset + hl.word_len &&
                            wb.byte_offset + wb.byte_len >= hl.word_offset &&
                            wb.byte_offset >= hl.word_offset);
            bool is_dict_sel = (overlay == OverlayMode::DICTIONARY && (int)wi == dict_word_idx);
            bool in_pick = (overlay == OverlayMode::HIGHLIGHT_PICK &&
                            wb.byte_offset >= pick_lo && wb.byte_offset < pick_hi);
            bool in_search = (search_hl_ch == cur_chapter && search_hl_len > 0 &&
                              wb.byte_offset + wb.byte_len > search_hl_off &&
                              wb.byte_offset < search_hl_off + search_hl_len);
            bool in_user_hl = false;
            if (book_hls) {
                for (const auto &uh : *book_hls) {
                    if (uh.chapter_idx == cur_chapter &&
                        wb.byte_offset >= uh.start_offset && wb.byte_offset < uh.end_offset) {
                        in_user_hl = true;
                        break;
                    }
                }
            }

            const int pill_h = sy(wb.h + 5);
            const int ul_y   = wb.y + sy(wb.h + 3);
            if (in_user_hl && !is_dict_sel && !in_pick) {
                gfx.fill_rounded_rect(wb.x - sx(2), wb.y - sy(1), wb.w + sx(4), pill_h, 3, user_hl_bg, 200);
            }
            if (in_search && !is_dict_sel) {
                gfx.fill_rounded_rect(wb.x - sx(2), wb.y - sy(1), wb.w + sx(4), pill_h, 3, pal.accent, 110);
            }
            if (in_pick) {
                gfx.fill_rounded_rect(wb.x - sx(2), wb.y - sy(1), wb.w + sx(4), pill_h, 3, pal.accent, 210);
            } else if (is_dict_sel) {
                gfx.fill_rounded_rect(wb.x - sx(3), wb.y - sy(1), wb.w + sx(6), pill_h, 4, pal.accent, 235);
            } else if (in_word) {
                /* Silky word-by-word karaoke highlight pill! */
                gfx.fill_rounded_rect(wb.x - sx(3), wb.y - sy(1), wb.w + sx(6), pill_h, 4, pal.highlight_bg, 245);
                gfx.draw_rounded_border(wb.x - sx(3), wb.y - sy(1), wb.w + sx(6), pill_h, 4, pal.accent, 110);
            } else if (in_sent) {
                /* Subtle sentence guide underline */
                gfx.draw_hline(wb.x, ul_y, wb.w, pal.accent, 85);
            }

            ColorRGB tc = pal.text;
            if (is_dict_sel || in_pick) tc = {255, 255, 255};
            else if (in_word) tc = pal.highlight_fg;
            else if (wb.style & STYLE_FOOTNOTE) tc = pal.accent;

            fonts.draw_text(gfx, wb.x, wb.y, wb.display_text, wb.h, tc, wb.style, 255, false);
        }

        /* Smart Kindle/Kobo Bottom Footer + Crisp Progress Bar + Battery % */
        if (cfg.footer_mode != FooterMode::ZEN_HIDDEN) {
            float book_pct = compute_book_progress();
            int bar_h = std::max(3, sy(3));
            int bar_y = H - sy(6);
            gfx.fill_rect(side_m, bar_y, W - 2 * side_m, bar_h, pal.border, 145);
            int bar_w = W - 2 * side_m;
            int fill_w = (int)((bar_w * book_pct) / 100.0f);
            if (fill_w > 0) gfx.fill_rect(side_m, bar_y, fill_w, bar_h, pal.accent, 240);

            /* Tiny chapter tick marks along progress bar */
            if (book.chapters.size() > 1 && book.total_book_chars > 0) {
                uint64_t acc = 0;
                for (size_t ci = 0; ci + 1 < book.chapters.size(); ci++) {
                    acc += book.chapters[ci].total_chars;
                    int tx = side_m + (int)((bar_w * acc) / book.total_book_chars);
                    gfx.fill_rect(tx, bar_y - 1, 1, bar_h + 2, pal.text_muted, 175);
                }
            }

            /* Left footer metric */
            char fbuf[96];
            if (tts.is_playing()) {
                if (tts.is_buffering()) {
                    std::snprintf(fbuf, sizeof(fbuf), "Synthesizing%s...",
                                  tts.is_aux_active() ? " [AUX]" : "");
                } else {
                    int rem_s = tts.estimated_remaining_sec();
                    std::snprintf(fbuf, sizeof(fbuf), "%s %s • %dm %02ds left",
                                  tts.is_paused() ? "||" : ">",
                                  TtsEngine::voice_name(cfg.tts_voice_idx),
                                  rem_s / 60, rem_s % 60);
                }
            } else if (cfg.footer_mode == FooterMode::TIME_LEFT) {
                /* Dynamic character-accurate Kobo/Kindle ETA using personalized reading pace! */
                float cpm = estimate_reading_cpm();
                uint32_t ch_tot = (cur_chapter >= 0 && cur_chapter < (int)book.chapters.size())
                                  ? book.chapters[cur_chapter].total_chars : 0;
                uint32_t ch_pos = (cur_page >= 0 && cur_page < (int)pages.size())
                                  ? pages[cur_page].start_offset : 0;
                uint32_t rem_ch = (ch_tot > ch_pos) ? (ch_tot - ch_pos) : 0;
                int mins_ch = std::max(1, (int)((float)rem_ch / cpm + 0.5f));
                uint64_t rem_chars = (uint64_t)((100.0f - book_pct) * (float)book.total_book_chars / 100.0f);
                int mins_book = std::max(mins_ch, (int)((float)rem_chars / cpm + 0.5f));
                if (mins_book >= 60) {
                    std::snprintf(fbuf, sizeof(fbuf), "%dm left in ch • %dh %dm book",
                                  mins_ch, mins_book / 60, mins_book % 60);
                } else {
                    std::snprintf(fbuf, sizeof(fbuf), "%dm left in ch • %dm book", mins_ch, mins_book);
                }
            } else if (cfg.footer_mode == FooterMode::PAGE_NUM) {
                std::snprintf(fbuf, sizeof(fbuf), "Page %d of %d • %d%%",
                              cur_page + 1, (int)pages.size(), (int)(book_pct + 0.5f));
            } else {
                std::snprintf(fbuf, sizeof(fbuf), "%.1f%% • Ch %d/%d",
                              book_pct, cur_chapter + 1, (int)book.chapters.size());
            }
            int batt = Gfx::get_battery_percent();
            char bbuf[12];
            if (batt < 0) std::snprintf(bbuf, sizeof(bbuf), "CHG");
            else          std::snprintf(bbuf, sizeof(bbuf), "%d%%", batt);
            int btw = fonts.measure_text(bbuf, 11, STYLE_BOLD, true);
            int biw = std::max(14, sx(20));
            int bih = std::max(9,  sy(11));
            int btx = W - side_m - btw;
            int bix = btx - biw - sx(4);
            int right_reserve = (W - bix) + sx(6) - side_m;

            fonts.draw_text(gfx, side_m, H - sy(24), fbuf, 12,
                            tts.is_playing() ? pal.accent : pal.text_muted,
                            tts.is_playing() ? STYLE_BOLD : STYLE_REGULAR, 235, true,
                            std::max(40, W - 2 * side_m - right_reserve));

            /* Crisp scaled battery icon + percentage on right */
            gfx.draw_battery_icon(bix, H - sy(21), batt, pal.text_muted, pal.accent, biw, bih);
            fonts.draw_text(gfx, btx, H - sy(23), bbuf, 11, pal.text_muted, STYLE_BOLD, 225, true);
        }

        /* Active Overlays (All backed by GC200 9-Tap Frosted Glass!) */
        if (overlay == OverlayMode::QUICK_DRAWER)        render_quick_drawer(frosted);
        else if (overlay == OverlayMode::BOOK_MENU)      render_book_menu(frosted);
        else if (overlay == OverlayMode::BOOK_STATS)     render_book_stats(frosted);
        else if (overlay == OverlayMode::TOC)            render_toc(frosted);
        else if (overlay == OverlayMode::BOOKMARKS)      render_bookmarks(frosted);
        else if (overlay == OverlayMode::SCRUBBER)       render_scrubber(frosted);
        else if (overlay == OverlayMode::FOOTNOTE)       render_footnote(frosted);
        else if (overlay == OverlayMode::DICTIONARY)     render_dictionary_card(frosted);
        else if (overlay == OverlayMode::HIGHLIGHT_PICK) render_highlight_picker_bar(frosted);
        else if (overlay == OverlayMode::HIGHLIGHTS)     render_highlights(frosted);
        else if (overlay == OverlayMode::SEARCH_RESULTS) render_search_results(frosted);
        else if (overlay == OverlayMode::OOV_SCANNER)    render_oov_scanner(frosted);
        else if (overlay == OverlayMode::BAKE_PROGRESS)  render_bake_progress(frosted);
        else if (overlay == OverlayMode::OSK)            render_osk(frosted);
    }

    /* =====================================================================
     * Frosted-Glass Overlays
     * ===================================================================== */
    void setup_frosted_box(FrostedRegion &fr, int x, int y, int w, int h, const ThemePalette &pal) {
        fr.active = true;
        fr.x = x; fr.y = y; fr.w = w; fr.h = h;
        fr.tint = pal.is_dark ? ColorRGB{22, 26, 34} : ColorRGB{246, 243, 236};
        fr.tint_alpha = pal.is_dark ? 225 : 232;
        gfx.draw_frosted_panel(x, y, w, h, 12, fr.tint, fr.tint_alpha, pal.border);
    }

    void render_quick_drawer(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int dw = W - sx(16);
        int dh = std::min(H - sy(24), sy(294));
        int dx = sx(8);
        int dy = H - dh - sy(8);
        setup_frosted_box(fr, dx, dy, dw, dh, pal);

        fonts.draw_text(gfx, dx + sx(14), dy + sy(10), "Quick Reader Settings", 13, pal.text, STYLE_BOLD, 255, true);
        fonts.draw_text(gfx, dx + dw - sx(92), dy + sy(12), "L/R: Adjust", 10, pal.text_muted, STYLE_REGULAR, 220, true);
        gfx.draw_hline(dx + sx(10), dy + sy(30), dw - sx(20), pal.border, 150);

        static const char *kOrientNames[] = { "Landscape (0)", "Portrait Right (90)", "Portrait Left (270)" };
        auto fmt_sleep = [](int m) -> std::string {
            if (m == 0) return "Off";
            if (m < 0)  return "End of Chapter";
            return std::to_string(m) + " min";
        };

        struct Row { std::string label; std::string val; int pct_bar; };
        std::vector<Row> rows = {
            { "Theme",       pal.name, -1 },
            { "Blue Light",  std::to_string(cfg.warmth_pct) + "% Warm", cfg.warmth_pct },
            { "Brightness",  std::to_string(cfg.brightness_pct) + "%", cfg.brightness_pct },
            { "Font",        fonts.family_name(cfg.font_index), -1 },
            { "Font Size",   std::to_string(cfg.font_size_pt) + " pt", ((cfg.font_size_pt - 14) * 100) / 12 },
            { "Spacing",     std::to_string(cfg.line_spacing_pct) + "%", -1 },
            { "Layout",      std::string(cfg.justified ? "Justified" : "Left") + (cfg.hyphenate ? " + Hyph" : ""), -1 },
            { "Rotate",      kOrientNames[(int)cfg.orientation], -1 },
            { "Swap L/R",    cfg.swap_lr_portrait ? "Swapped" : "Standard", -1 },
            { "TTS Voice",   TtsEngine::voice_name(cfg.tts_voice_idx), -1 },
            { "TTS Speed",   std::to_string(cfg.tts_speed_pct) + "%", ((cfg.tts_speed_pct - 75) * 100) / 125 },
            { "Word Highlight", cfg.tts_word_hl ? "On" : "Off", -1 },
            { "Sleep Timer", fmt_sleep(cfg.tts_sleep_min), -1 },
            { "Idle Pre-Buf", cfg.tts_idle_prebuffer ? "On" : "Off", -1 },
        };

        int row_h = sy(22);
        int vis = std::max(1, (dh - sy(42)) / row_h);
        int scroll = std::max(0, std::min((int)rows.size() - vis, drawer_sel - vis / 2));

        for (int i = 0; i < vis && (scroll + i) < (int)rows.size(); i++) {
            int idx = scroll + i;
            int ry = dy + sy(36) + i * row_h;
            bool sel = (idx == drawer_sel);
            if (sel) {
                gfx.fill_rounded_rect(dx + sx(8), ry - 1, dw - sx(16), row_h, 6, pal.accent, 225);
            }
            ColorRGB lc = sel ? ColorRGB{255, 255, 255} : pal.text;
            ColorRGB vc = sel ? ColorRGB{255, 255, 255} : pal.accent;
            fonts.draw_text(gfx, dx + sx(14), ry + sy(3), rows[idx].label, 11, lc, sel ? STYLE_BOLD : STYLE_REGULAR, 255, true);

            if (rows[idx].pct_bar >= 0) {
                int bw = sx(72);
                int bx = dx + dw - bw - sx(68);
                int bh = std::max(3, sy(5));
                gfx.fill_rounded_rect(bx, ry + sy(8), bw, bh, 2, sel ? ColorRGB{255,255,255} : pal.border, sel ? 110 : 180);
                int fw = (bw * std::max(0, std::min(100, rows[idx].pct_bar))) / 100;
                gfx.fill_rounded_rect(bx, ry + sy(8), std::max(3, fw), bh, 2, sel ? ColorRGB{255,255,255} : pal.accent, 255);
            }
            int vw = fonts.measure_text(rows[idx].val, 11, STYLE_BOLD, true);
            fonts.draw_text(gfx, dx + dw - sx(14) - vw, ry + sy(3), rows[idx].val, 11, vc, STYLE_BOLD, 255, true);
        }
    }

    void render_lib_menu(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mw = std::min(W - sx(24), sx(286));
        int mh = std::min(H - sy(20), sy(216));
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        fonts.draw_text(gfx, mx + sx(14), my + sy(10), "Library Menu", 13, pal.text, STYLE_BOLD, 255, true);
        gfx.draw_hline(mx + sx(10), my + sy(30), mw - sx(20), pal.border, 150);

        std::string items[7] = {
            lib_search_query.empty() ? "Search Library (Title / Author)" : ("Clear Search (\"" + lib_search_query + "\")"),
            "Book Details & Status",
            std::string("View: ") + (cfg.lib_grid_view ? "Cover Shelf Grid" : "Classic List"),
            std::string("Sort By: ") + sort_mode_name(cfg.lib_sort_mode),
            "Browse All Highlights",
            "Quick Reader Settings",
            "Quit E-Reader+"
        };
        int row_h = sy(24);
        for (int i = 0; i < 7; i++) {
            int ry = my + sy(36) + i * row_h;
            bool sel = (i == lib_menu_sel);
            if (sel) gfx.fill_rounded_rect(mx + sx(8), ry - 1, mw - sx(16), row_h - 2, 6, pal.accent, 230);
            fonts.draw_text(gfx, mx + sx(16), ry + sy(3), items[i], 11,
                            sel ? ColorRGB{255,255,255} : pal.text,
                            sel ? STYLE_BOLD : STYLE_REGULAR, 255, true, mw - sx(32));
        }
    }

    void render_book_info(FrostedRegion &fr) {
        if (book_info_idx < 0 || book_info_idx >= (int)library.size()) return;
        const auto &e = library[book_info_idx];
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mw = std::min(W - sx(18), sx(340));
        int mh = std::min(H - sy(18), sy(224));
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        int cov_w = sx(74), cov_h = sy(108);
        draw_cover_thumb(e, mx + sx(14), my + sy(14), cov_w, cov_h, pal);

        int tx = mx + sx(14) + cov_w + sx(12);
        int tw = mx + mw - tx - sx(12);
        fonts.draw_text(gfx, tx, my + sy(14), e.title, 13, pal.text, STYLE_BOLD, 255, false, tw);
        fonts.draw_text(gfx, tx, my + sy(34), e.author, 11, pal.text_muted, STYLE_ITALIC, 235, false, tw);

        char l1[96], l2[96], l3[96];
        std::snprintf(l1, sizeof(l1), "%s  •  %d%% %s",
                      format_name_short(e.format), (int)(e.progress_pct + 0.5f),
                      e.finished ? "(Finished)" : (e.progress_pct > 0.1f ? "(Reading)" : "(Unread)"));
        std::snprintf(l2, sizeof(l2), "Time Read: %s  •  %zu hl  %zu bm",
                      e.read_seconds > 0 ? format_duration_hm(e.read_seconds).c_str() : "0m",
                      e.highlights.size(), e.bookmarks.size());
        if (book_info_baked_cnt > 0) {
            std::snprintf(l3, sizeof(l3), "Baked Audio: %d clips (%.1f MB)",
                          book_info_baked_cnt, (double)book_info_baked_bytes / 1048576.0);
        } else {
            std::snprintf(l3, sizeof(l3), "Audio: Live Dual-Core Kokoro Nano");
        }
        fonts.draw_text(gfx, tx, my + sy(56), l1, 10, pal.accent, STYLE_BOLD, 245, true, tw);
        fonts.draw_text(gfx, tx, my + sy(74), l2, 10, pal.text, STYLE_REGULAR, 235, true, tw);
        fonts.draw_text(gfx, tx, my + sy(92), l3, 10,
                        book_info_baked_cnt > 0 ? ColorRGB{76, 175, 118} : pal.text_muted, STYLE_BOLD, 240, true, tw);

        /* Progress Bar */
        int pby = my + sy(134);
        int pbh = std::max(4, sy(6));
        gfx.fill_rounded_rect(mx + sx(14), pby, mw - sx(28), pbh, 3, pal.border, 170);
        int fw = (int)(((float)(mw - sx(28)) * std::min(100.0f, e.progress_pct)) / 100.0f);
        if (fw > 0) gfx.fill_rounded_rect(mx + sx(14), pby, std::max(4, fw), pbh, 3, pal.accent, 255);

        gfx.draw_hline(mx + sx(10), my + mh - sy(54), mw - sx(20), pal.border, 145);
        fonts.draw_text(gfx, mx + sx(14), my + mh - sy(46),
                        "A: Open Book    Y: Toggle Finished", 10, pal.text, STYLE_BOLD, 245, true, mw - sx(28));
        fonts.draw_text(gfx, mx + sx(14), my + mh - sy(26),
                        book_info_reset_armed ? "Press X again to RESET progress to 0%!" : "X: Reset Progress    B: Close",
                        10, book_info_reset_armed ? pal.ribbon : pal.text_muted, STYLE_BOLD, 235, true, mw - sx(28));
    }

    void render_book_stats(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mw = std::min(W - sx(20), sx(320));
        int mh = std::min(H - sy(20), sy(214));
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        fonts.draw_text(gfx, mx + sx(14), my + sy(10), "Reading Stats", 13, pal.text, STYLE_BOLD, 255, true);
        gfx.draw_hline(mx + sx(10), my + sy(30), mw - sx(20), pal.border, 150);

        float pct = compute_book_progress();
        float cpm = estimate_reading_cpm();
        int wpm = std::max(80, (int)(cpm / 5.4f + 0.5f));
        uint32_t ch_tot = (cur_chapter >= 0 && cur_chapter < (int)book.chapters.size())
                          ? book.chapters[cur_chapter].total_chars : 0;
        uint32_t ch_pos = (cur_page >= 0 && cur_page < (int)pages.size()) ? pages[cur_page].start_offset : 0;
        uint32_t rem_ch = (ch_tot > ch_pos) ? (ch_tot - ch_pos) : 0;
        uint32_t ch_sec = (uint32_t)((float)rem_ch / (cpm / 60.0f));
        uint64_t rem_bk = (uint64_t)((100.0f - pct) * (float)book.total_book_chars / 100.0f);
        uint32_t bk_sec = (uint32_t)((float)rem_bk / (cpm / 60.0f));

        uint32_t rsec = 0;
        size_t n_hl = 0, n_bm = 0;
        if (active_lib_idx >= 0 && active_lib_idx < (int)library.size()) {
            rsec = library[active_lib_idx].read_seconds;
            n_hl = library[active_lib_idx].highlights.size();
            n_bm = library[active_lib_idx].bookmarks.size();
        }

        char r1[96], r2[96], r3[96], r4[96], r5[96], r6[96];
        std::snprintf(r1, sizeof(r1), "Progress: %.1f%%  (Ch %d/%zu, Pg %d/%zu)",
                      pct, cur_chapter + 1, book.chapters.size(), cur_page + 1, pages.size());
        std::snprintf(r2, sizeof(r2), "Time Read: %s  •  Pace: ~%d WPM",
                      rsec > 0 ? format_duration_hm(rsec).c_str() : "<1m", wpm);
        std::snprintf(r3, sizeof(r3), "Left in Chapter: ~%s", format_duration_hm(ch_sec).c_str());
        std::snprintf(r4, sizeof(r4), "Left in Book: ~%s", format_duration_hm(bk_sec).c_str());
        std::snprintf(r5, sizeof(r5), "Saved: %zu highlights • %zu bookmarks", n_hl, n_bm);
        if (book_info_baked_cnt > 0) {
            std::snprintf(r6, sizeof(r6), "Baked Audio: %d clips (%.1f MB)",
                          book_info_baked_cnt, (double)book_info_baked_bytes / 1048576.0);
        } else {
            std::snprintf(r6, sizeof(r6), "Baked Audio: None (Live Kokoro Nano)");
        }

        const char *lines[6] = { r1, r2, r3, r4, r5, r6 };
        int ry = my + sy(38);
        for (int i = 0; i < 6; i++) {
            ColorRGB c = (i == 0) ? pal.accent : ((i == 5 && book_info_baked_cnt > 0) ? ColorRGB{76, 175, 118} : pal.text);
            fonts.draw_text(gfx, mx + sx(14), ry + i * sy(22), lines[i], 11, c,
                            (i == 0 || i == 5) ? STYLE_BOLD : STYLE_REGULAR, 245, true, mw - sx(28));
        }

        gfx.draw_hline(mx + sx(10), my + mh - sy(24), mw - sx(20), pal.border, 140);
        fonts.draw_text(gfx, mx + sx(14), my + mh - sy(18), "Press A or B to return to book", 10, pal.text_muted, STYLE_REGULAR, 230, true);
    }

    void render_book_menu(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mw = std::min(W - sx(24), sx(292));
        int mh = std::min(H - sy(20), sy(264));
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        fonts.draw_text(gfx, mx + sx(14), my + sy(10), book.title, 13, pal.text, STYLE_BOLD, 255, false, mw - sx(28));
        gfx.draw_hline(mx + sx(10), my + sy(30), mw - sx(20), pal.border, 150);

        static const char *kItems[] = {
            "Search in Book",
            "Highlight Passage",
            "Browse Highlights",
            "Reading Stats & ETA",
            "Scan Unfamiliar Names",
            "Pre-Bake Current Chapter",
            "Pre-Bake Whole Book",
            "Delete Baked Audio",
            "Table of Contents",
            "Page Flip Scrubber",
            "Bookmarks",
            "Toggle Bookmark Here",
            "Dictionary / Pronounce",
            "Peek Page Footnote",
            "Pocket Audio (Key-Locked)",
            "Return to Library",
            "Quit E-Reader+"
        };
        int n = (int)(sizeof(kItems) / sizeof(kItems[0]));
        int row_h = sy(21);
        int vis = std::max(1, (mh - sy(42)) / row_h);
        if (menu_sel < menu_scroll) menu_scroll = menu_sel;
        if (menu_sel >= menu_scroll + vis) menu_scroll = menu_sel - vis + 1;

        for (int i = 0; i < vis && (menu_scroll + i) < n; i++) {
            int idx = menu_scroll + i;
            int ry = my + sy(36) + i * row_h;
            bool sel = (idx == menu_sel);
            if (sel) gfx.fill_rounded_rect(mx + sx(8), ry - 1, mw - sx(16), row_h, 6, pal.accent, 230);
            fonts.draw_text(gfx, mx + sx(16), ry + sy(3), kItems[idx], 11,
                            sel ? ColorRGB{255,255,255} : pal.text,
                            sel ? STYLE_BOLD : STYLE_REGULAR, 255, true, mw - sx(32));
        }
    }

    void render_highlight_picker_bar(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int bh = sy(52);
        /* Place opposite selected sentence so it never obscures the highlighted passage */
        int anchor_y = 0;
        if (!page_sents.empty()) {
            int a = std::max(0, std::min((int)page_sents.size() - 1, hl_pick_anchor));
            int fw = page_sents[a].first_word;
            if (fw >= 0 && fw < (int)pages[cur_page].words.size()) anchor_y = pages[cur_page].words[fw].y;
        }
        int by = (anchor_y > H / 2) ? sy(8) : (H - bh - sy(8));
        int bx = sx(8), bw = W - sx(16);
        setup_frosted_box(fr, bx, by, bw, bh, pal);

        int a = std::min(hl_pick_anchor, hl_pick_end);
        int b = std::max(hl_pick_anchor, hl_pick_end);
        char hdr[96];
        if (a == b) {
            std::snprintf(hdr, sizeof(hdr), "Highlight Sentence %d/%zu", a + 1, page_sents.size());
        } else {
            std::snprintf(hdr, sizeof(hdr), "Highlight Sentences %d-%d/%zu", a + 1, b + 1, page_sents.size());
        }
        fonts.draw_text(gfx, bx + sx(12), by + sy(8), hdr, 11, pal.accent, STYLE_BOLD, 255, true);
        fonts.draw_text(gfx, bx + sx(12), by + sy(28),
                        "Up/Dn: Sentence  L/R: Expand  A: Save/Remove  B: Done",
                        9, pal.text_muted, STYLE_REGULAR, 235, true, bw - sx(24));
    }

    void render_highlights(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mx = sx(10), my = sy(12), mw = W - sx(20), mh = H - sy(24);
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        char hdr[128];
        const char *scope = (hl_browse_all_books || screen == ScreenMode::LIBRARY) ? "All Books" : "This Book";
        if (hl_filter_query.empty()) {
            std::snprintf(hdr, sizeof(hdr), "Highlights (%s • %zu)", scope, hl_view_refs.size());
        } else {
            std::snprintf(hdr, sizeof(hdr), "Highlights \"%s\" (%zu)", hl_filter_query.c_str(), hl_view_refs.size());
        }
        fonts.draw_text(gfx, mx + sx(12), my + sy(9), hdr, 12, pal.text, STYLE_BOLD, 255, true, mw - sx(24));
        gfx.draw_hline(mx + sx(8), my + sy(28), mw - sx(16), pal.border, 150);

        int body_y = my + sy(33);
        int body_h = mh - sy(56);
        if (hl_view_refs.empty()) {
            fonts.draw_text(gfx, mx + sx(14), body_y + sy(16),
                            hl_filter_query.empty() ? "No highlights saved yet." : "No matching highlights.",
                            12, pal.text_muted, STYLE_REGULAR, 230, true);
            fonts.draw_text(gfx, mx + sx(14), body_y + sy(38),
                            "Use Start -> Highlight Passage while reading.",
                            10, pal.text_muted, STYLE_REGULAR, 210, true, mw - sx(28));
        } else {
            int row_h = sy(42);
            int vis = std::max(1, body_h / row_h);
            if (hl_sel < hl_scroll) hl_scroll = hl_sel;
            if (hl_sel >= hl_scroll + vis) hl_scroll = hl_sel - vis + 1;
            for (int i = 0; i < vis && (hl_scroll + i) < (int)hl_view_refs.size(); i++) {
                int idx = hl_scroll + i;
                const auto &ref = hl_view_refs[idx];
                const auto &e = library[ref.lib_idx];
                const auto &h = e.highlights[ref.hl_idx];
                int ry = body_y + i * row_h;
                bool sel = (idx == hl_sel);
                if (sel) gfx.fill_rounded_rect(mx + sx(6), ry, mw - sx(12), row_h - sy(4), 6, pal.accent, 230);
                else     gfx.fill_rounded_rect(mx + sx(6), ry, mw - sx(12), row_h - sy(4), 6, pal.bg_alt, 145);

                std::string meta = (hl_browse_all_books || screen == ScreenMode::LIBRARY)
                                   ? (e.title + " • " + h.chapter_title) : h.chapter_title;
                fonts.draw_text(gfx, mx + sx(12), ry + sy(4), meta, 9,
                                sel ? ColorRGB{235, 245, 255} : pal.accent, STYLE_BOLD, 245, true, mw - sx(24));
                fonts.draw_text(gfx, mx + sx(12), ry + sy(18), "\"" + h.text + "\"", 10,
                                sel ? ColorRGB{255, 255, 255} : pal.text, STYLE_REGULAR, 255, false, mw - sx(24));
            }
        }
        gfx.draw_hline(mx + sx(8), my + mh - sy(22), mw - sx(16), pal.border, 140);
        fonts.draw_text(gfx, mx + sx(12), my + mh - sy(17),
                        "A:Jump  X:Search  L/R:Scope  Y:Del  B:Close",
                        9, pal.text_muted, STYLE_REGULAR, 235, true, mw - sx(24));
    }

    void render_search_results(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mx = sx(10), my = sy(12), mw = W - sx(20), mh = H - sy(24);
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        char hdr[128];
        std::snprintf(hdr, sizeof(hdr), "Search \"%s\" (%zu hits)", search_query.c_str(), search_hits.size());
        fonts.draw_text(gfx, mx + sx(12), my + sy(9), hdr, 12, pal.text, STYLE_BOLD, 255, true, mw - sx(24));
        gfx.draw_hline(mx + sx(8), my + sy(28), mw - sx(16), pal.border, 150);

        int body_y = my + sy(33);
        int body_h = mh - sy(56);
        if (search_hits.empty()) {
            fonts.draw_text(gfx, mx + sx(14), body_y + sy(18), "No matches found in this book.", 12, pal.text_muted, STYLE_REGULAR, 235, true);
            fonts.draw_text(gfx, mx + sx(14), body_y + sy(40), "Press X to try another search term.", 10, pal.accent, STYLE_BOLD, 230, true);
        } else {
            int row_h = sy(40);
            int vis = std::max(1, body_h / row_h);
            if (search_sel < search_scroll) search_scroll = search_sel;
            if (search_sel >= search_scroll + vis) search_scroll = search_sel - vis + 1;
            for (int i = 0; i < vis && (search_scroll + i) < (int)search_hits.size(); i++) {
                int idx = search_scroll + i;
                const auto &hit = search_hits[idx];
                int ry = body_y + i * row_h;
                bool sel = (idx == search_sel);
                if (sel) gfx.fill_rounded_rect(mx + sx(6), ry, mw - sx(12), row_h - sy(4), 6, pal.accent, 230);
                else     gfx.fill_rounded_rect(mx + sx(6), ry, mw - sx(12), row_h - sy(4), 6, pal.bg_alt, 145);

                fonts.draw_text(gfx, mx + sx(12), ry + sy(4), hit.chapter_title, 9,
                                sel ? ColorRGB{235, 245, 255} : pal.accent, STYLE_BOLD, 245, true, mw - sx(24));
                fonts.draw_text(gfx, mx + sx(12), ry + sy(18), hit.snippet, 10,
                                sel ? ColorRGB{255, 255, 255} : pal.text, STYLE_REGULAR, 255, false, mw - sx(24));
            }
        }
        gfx.draw_hline(mx + sx(8), my + mh - sy(22), mw - sx(16), pal.border, 140);
        fonts.draw_text(gfx, mx + sx(12), my + mh - sy(17),
                        "A: Jump to Page   X: New Search   B: Close",
                        9, pal.text_muted, STYLE_REGULAR, 235, true, mw - sx(24));
    }

    void render_oov_scanner(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mx = sx(10), my = sy(12), mw = W - sx(20), mh = H - sy(24);
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        char hdr[128];
        std::snprintf(hdr, sizeof(hdr), "Unfamiliar Names (%zu found)", oov_words.size());
        fonts.draw_text(gfx, mx + sx(12), my + sy(9), hdr, 12, pal.text, STYLE_BOLD, 255, true, mw - sx(24));
        gfx.draw_hline(mx + sx(8), my + sy(28), mw - sx(16), pal.border, 150);

        int body_y = my + sy(33);
        int body_h = mh - sy(56);
        if (oov_words.empty()) {
            fonts.draw_text(gfx, mx + sx(14), body_y + sy(18),
                            "All words in this book are already in Kokoro's lexicon!",
                            11, pal.text_muted, STYLE_REGULAR, 235, true, mw - sx(28));
        } else {
            int row_h = sy(24);
            int vis = std::max(1, body_h / row_h);
            if (oov_sel < oov_scroll) oov_scroll = oov_sel;
            if (oov_sel >= oov_scroll + vis) oov_scroll = oov_sel - vis + 1;
            for (int i = 0; i < vis && (oov_scroll + i) < (int)oov_words.size(); i++) {
                int idx = oov_scroll + i;
                const auto &u = oov_words[idx];
                int ry = body_y + i * row_h;
                bool sel = (idx == oov_sel);
                if (sel) gfx.fill_rounded_rect(mx + sx(6), ry, mw - sx(12), row_h - 2, 6, pal.accent, 230);

                char left[96];
                std::snprintf(left, sizeof(left), "%s (%dx)", u.word.c_str(), u.count);
                fonts.draw_text(gfx, mx + sx(12), ry + sy(4), left, 11,
                                sel ? ColorRGB{255,255,255} : pal.text,
                                sel ? STYLE_BOLD : STYLE_REGULAR, 255, true, mw / 2);

                std::string right = u.custom_override.empty()
                                    ? (u.is_proper ? "[auto]" : "[oov]")
                                    : ("-> " + u.custom_override);
                int rw = fonts.measure_text(right, 10, STYLE_BOLD, true);
                ColorRGB rc = sel ? ColorRGB{240,248,255} : (u.custom_override.empty() ? pal.text_muted : pal.accent);
                fonts.draw_text(gfx, mx + mw - sx(12) - std::min(rw, mw / 2 - sx(16)), ry + sy(5),
                                right, 10, rc, STYLE_BOLD, 240, true, mw / 2 - sx(16));
            }
        }
        gfx.draw_hline(mx + sx(8), my + mh - sy(22), mw - sx(16), pal.border, 140);
        fonts.draw_text(gfx, mx + sx(12), my + mh - sy(17),
                        "Y:Hear  A:Pronounce  X:Export SD  B:Close",
                        9, pal.text_muted, STYLE_REGULAR, 235, true, mw - sx(24));
    }

    void render_bake_progress(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mw = std::min(W - sx(20), sx(340));
        int mh = sy(156);
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        BakeStatus bs = tts.get_bake_status();
        fonts.draw_text(gfx, mx + sx(14), my + sy(10), bake_label, 12, pal.text, STYLE_BOLD, 255, true, mw - sx(28));
        char sub[128];
        std::snprintf(sub, sizeof(sub), "%s • %d%% Speed (4:1 ADPCM)",
                      TtsEngine::voice_name(cfg.tts_voice_idx), cfg.tts_speed_pct);
        fonts.draw_text(gfx, mx + sx(14), my + sy(28), sub, 10, pal.accent, STYLE_BOLD, 240, true, mw - sx(28));
        gfx.draw_hline(mx + sx(10), my + sy(45), mw - sx(20), pal.border, 150);

        float pct = (bs.total_chunks > 0) ? (100.0f * (float)bs.done_chunks / (float)bs.total_chunks) : 0.0f;
        int bx = mx + sx(14), by = my + sy(56), bw = mw - sx(28), bh = std::max(6, sy(10));
        gfx.fill_rounded_rect(bx, by, bw, bh, 4, pal.border, 180);
        int fw = (int)((bw * std::min(100.0f, pct)) / 100.0f);
        if (fw > 0) gfx.fill_rounded_rect(bx, by, std::max(6, fw), bh, 4, pal.accent, 255);

        char l1[128], l2[128];
        if (bs.finished) {
            std::snprintf(l1, sizeof(l1), "Complete! %d/%d sentences (%d already cached)",
                          bs.done_chunks, bs.total_chunks, bs.skipped_cached);
            std::snprintf(l2, sizeof(l2), "Saved to SD audiobooks/ — plays at <2%% CPU!");
        } else {
            std::snprintf(l1, sizeof(l1), "Ch %d/%d • %d/%d sentences (%.0f%%) • %d skipped",
                          bs.cur_chapter + 1, std::max(1, bs.total_chapters),
                          bs.done_chunks, bs.total_chunks, pct, bs.skipped_cached);
            int rem_chunks = std::max(0, bs.total_chunks - bs.done_chunks);
            uint32_t est_ms = (bs.avg_ms_synth > 0) ? (uint32_t)((uint64_t)rem_chunks * bs.avg_ms_synth) : 0;
            uint32_t el_s = bs.elapsed_ms / 1000U;
            if (est_ms > 0) {
                uint32_t eta_s = est_ms / 1000U;
                std::snprintf(l2, sizeof(l2), "Elapsed %um %02us • ETA ~%uh %02um (auto-dims in 10s)",
                              el_s / 60U, el_s % 60U, eta_s / 3600U, (eta_s % 3600U) / 60U);
            } else {
                std::snprintf(l2, sizeof(l2), "Elapsed %um %02us • Baking with 330 MHz AUX...",
                              el_s / 60U, el_s % 60U);
            }
        }
        fonts.draw_text(gfx, mx + sx(14), my + sy(76), l1, 10, pal.text, STYLE_REGULAR, 245, true, mw - sx(28));
        fonts.draw_text(gfx, mx + sx(14), my + sy(96), l2, 10, pal.text_muted, STYLE_REGULAR, 235, true, mw - sx(28));

        gfx.draw_hline(mx + sx(10), my + mh - sy(26), mw - sx(20), pal.border, 140);
        fonts.draw_text(gfx, mx + sx(14), my + mh - sy(20),
                        bs.finished ? "Press A or B to close" : "B: Stop (resumable!) • Any key: Wake screen",
                        9, pal.text_muted, STYLE_REGULAR, 235, true, mw - sx(28));
    }

    static const char *osk_row_keys(int r) {
        static const char *kRows[4] = {
            "1234567890",
            "qwertyuiop",
            "asdfghjkl'",
            "zxcvbnm -/"
        };
        return kRows[std::max(0, std::min(3, r))];
    }

    void render_osk(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int ow = W - sx(14);
        int oh = sy(210);
        int ox = sx(7);
        int oy = (H - oh) / 2;
        setup_frosted_box(fr, ox, oy, ow, oh, pal);

        fonts.draw_text(gfx, ox + sx(12), oy + sy(9), osk_title, 12, pal.accent, STYLE_BOLD, 255, true, ow - sx(24));
        /* Input box */
        int ibx = ox + sx(10), iby = oy + sy(28), ibw = ow - sx(20), ibh = sy(26);
        gfx.fill_rounded_rect(ibx, iby, ibw, ibh, 6, pal.bg, 250);
        gfx.draw_rounded_border(ibx, iby, ibw, ibh, 6, pal.accent, 210);
        fonts.draw_text(gfx, ibx + sx(8), iby + sy(6), osk_text + "_", 12, pal.text, STYLE_BOLD, 255, true, ibw - sx(16));

        /* 4 x 10 character grid + 5th action row (SPACE | BKSP | CLEAR | OK) */
        const int pad = sx(10);
        const int gap = sx(3);
        const int kw = (ow - 2 * pad - 9 * gap) / 10;
        const int kh = sy(24);
        int gy = iby + ibh + sy(8);
        for (int r = 0; r < 4; r++) {
            const char *keys = osk_row_keys(r);
            int ry = gy + r * (kh + sy(3));
            for (int c = 0; c < 10; c++) {
                int kx = ox + pad + c * (kw + gap);
                bool sel = (osk_row == r && osk_col == c);
                gfx.fill_rounded_rect(kx, ry, kw, kh, 4, sel ? pal.accent : pal.bg_alt, sel ? 250 : 220);
                gfx.draw_rounded_border(kx, ry, kw, kh, 4, sel ? pal.accent : pal.border, sel ? 255 : 150);
                std::string lbl(1, keys[c]);
                if (keys[c] == ' ') lbl = "_";
                int tw = fonts.measure_text(lbl, 11, STYLE_BOLD, true);
                fonts.draw_text(gfx, kx + (kw - tw) / 2, ry + sy(5), lbl, 11,
                                sel ? ColorRGB{255,255,255} : pal.text, STYLE_BOLD, 255, true);
            }
        }
        /* Action Row (row 4, cols 0..3) */
        static const char *kActs[4] = { "SPACE", "BKSP", "CLEAR", "OK" };
        int ay = gy + 4 * (kh + sy(3));
        int aw = (ow - 2 * pad - 3 * sx(6)) / 4;
        for (int c = 0; c < 4; c++) {
            int ax = ox + pad + c * (aw + sx(6));
            bool sel = (osk_row == 4 && osk_col == c);
            bool is_ok = (c == 3);
            ColorRGB bg = sel ? pal.accent : (is_ok ? pal.highlight_bg : pal.bg_alt);
            gfx.fill_rounded_rect(ax, ay, aw, kh, 5, bg, sel ? 255 : 230);
            gfx.draw_rounded_border(ax, ay, aw, kh, 5, sel ? pal.accent : pal.border, 190);
            int tw = fonts.measure_text(kActs[c], 10, STYLE_BOLD, true);
            fonts.draw_text(gfx, ax + (aw - tw) / 2, ay + sy(5), kActs[c], 10,
                            sel ? ColorRGB{255,255,255} : pal.text, STYLE_BOLD, 255, true);
        }
        fonts.draw_text(gfx, ox + sx(10), oy + oh - sy(15),
                        "A:Type  B:Bksp  Start:Submit  Sel:Cancel",
                        9, pal.text_muted, STYLE_REGULAR, 225, true, ow - sx(20));
    }

    void render_toc(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mx = sx(12), my = sy(16), mw = W - sx(24), mh = H - sy(32);
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        fonts.draw_text(gfx, mx + sx(14), my + sy(10), "Table of Contents", 13, pal.text, STYLE_BOLD, 255, true);
        gfx.draw_hline(mx + sx(10), my + sy(30), mw - sx(20), pal.border, 150);

        int row_h = sy(24);
        int vis = std::max(1, (mh - sy(46)) / row_h);
        if (toc_sel < toc_scroll) toc_scroll = toc_sel;
        if (toc_sel >= toc_scroll + vis) toc_scroll = toc_sel - vis + 1;

        for (int i = 0; i < vis && (toc_scroll + i) < (int)book.chapters.size(); i++) {
            int ci = toc_scroll + i;
            int ry = my + sy(36) + i * row_h;
            bool sel = (ci == toc_sel);
            bool cur = (ci == cur_chapter);
            if (sel) gfx.fill_rounded_rect(mx + sx(8), ry, mw - sx(16), row_h - 2, 6, pal.accent, 230);
            /* Subtle progress dot (filled for past/current chapter) */
            ColorRGB dot_c = sel ? ColorRGB{255,255,255} : (ci <= cur_chapter ? pal.accent : pal.border);
            gfx.fill_rounded_rect(mx + sx(14), ry + sy(8), std::max(4, sx(6)), std::max(4, sy(6)), 2, dot_c, 240);
            fonts.draw_text(gfx, mx + sx(26), ry + sy(4), book.chapters[ci].title, 11,
                            sel ? ColorRGB{255,255,255} : (cur ? pal.accent : pal.text),
                            (sel || cur) ? STYLE_BOLD : STYLE_REGULAR, 255, false, mw - sx(42));
        }
    }

    void render_bookmarks(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mx = sx(14), my = sy(24), mw = W - sx(28), mh = H - sy(48);
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        fonts.draw_text(gfx, mx + sx(14), my + sy(10), "Bookmarks", 13, pal.text, STYLE_BOLD, 255, true);
        gfx.draw_hline(mx + sx(10), my + sy(30), mw - sx(20), pal.border, 150);

        const auto &bms = library[active_lib_idx].bookmarks;
        if (bms.empty()) {
            fonts.draw_text(gfx, mx + sx(16), my + sy(48), "No bookmarks saved yet.", 12, pal.text_muted, STYLE_REGULAR, 230, true);
            return;
        }
        int row_h = sy(24);
        for (size_t i = 0; i < bms.size() && (int)(my + sy(38) + (i + 1) * row_h) < my + mh; i++) {
            int ry = my + sy(38) + (int)i * row_h;
            bool sel = ((int)i == bm_sel);
            if (sel) gfx.fill_rounded_rect(mx + sx(8), ry, mw - sx(16), row_h - 2, 6, pal.accent, 230);
            fonts.draw_text(gfx, mx + sx(16), ry + sy(4), bms[i].label, 11,
                            sel ? ColorRGB{255,255,255} : pal.text, STYLE_REGULAR, 255, true, mw - sx(32));
        }
    }

    void render_scrubber(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int sh = sy(86);
        int sx0 = sx(10), sy0 = H - sh - sy(10), sw = W - sx(20);
        setup_frosted_box(fr, sx0, sy0, sw, sh, pal);

        char hdr[96];
        std::snprintf(hdr, sizeof(hdr), "Page Flip  •  Page %d of %d (Ch %d/%d)",
                      cur_page + 1, (int)pages.size(), cur_chapter + 1, (int)book.chapters.size());
        fonts.draw_text(gfx, sx0 + sx(14), sy0 + sy(10), hdr, 12, pal.text, STYLE_BOLD, 255, true, sw - sx(28));

        int bx = sx0 + sx(14), by = sy0 + sy(38), bw = sw - sx(28);
        int bh = std::max(4, sy(6));
        gfx.fill_rounded_rect(bx, by, bw, bh, 3, pal.border, 180);
        float frac = pages.size() > 1 ? (float)cur_page / (float)(pages.size() - 1) : 1.0f;
        int kw = std::max(8, sx(14)), kh = std::max(8, sy(14));
        int kx = bx + (int)(frac * (float)(bw - kw));
        gfx.fill_rounded_rect(bx, by, std::max(6, kx - bx + kw / 2), bh, 3, pal.accent, 255);
        gfx.fill_rounded_rect(kx, by - (kh - bh) / 2, kw, kh, std::min(kw, kh) / 2, pal.accent, 255);

        fonts.draw_text(gfx, sx0 + sx(14), sy0 + sy(60), "Left/Right: Scrub   A: Stay Here   B: Snap Back",
                        10, pal.text_muted, STYLE_REGULAR, 230, true, sw - sx(28));
    }

    void render_footnote(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int fh = sy(120);
        int fx = sx(10), fy = H - fh - sy(10), fw = W - sx(20);
        setup_frosted_box(fr, fx, fy, fw, fh, pal);

        fonts.draw_text(gfx, fx + sx(14), fy + sy(10), "Footnote Peek", 12, pal.accent, STYLE_BOLD, 255, true);
        gfx.draw_hline(fx + sx(10), fy + sy(28), fw - sx(20), pal.border, 150);

        /* Wrap footnote text cleanly into lines */
        int y = fy + sy(36);
        int lh = fonts.line_height(11, 130, false);
        std::string cur;
        size_t i = 0;
        while (i < active_footnote_text.size() && y < fy + fh - sy(22)) {
            size_t sp = active_footnote_text.find(' ', i);
            if (sp == std::string::npos) sp = active_footnote_text.size();
            std::string w = active_footnote_text.substr(i, sp - i);
            std::string cand = cur.empty() ? w : (cur + " " + w);
            if (fonts.measure_text(cand, 11, STYLE_REGULAR, false) > fw - sx(28) && !cur.empty()) {
                fonts.draw_text(gfx, fx + sx(14), y, cur, 11, pal.text, STYLE_REGULAR, 255, false);
                y += lh;
                cur = w;
            } else {
                cur = cand;
            }
            i = sp + 1;
        }
        if (!cur.empty() && y < fy + fh - sy(14)) {
            fonts.draw_text(gfx, fx + sx(14), y, cur, 11, pal.text, STYLE_REGULAR, 255, false);
        }
    }

    void render_dictionary_card(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        const auto &pg = pages[cur_page];
        if (pg.words.empty()) return;
        dict_word_idx = std::max(0, std::min((int)pg.words.size() - 1, dict_word_idx));

        std::string head, def;
        dict.lookup(pg.words[dict_word_idx].clean_word, head, def);

        int dh = sy(114);
        /* Place card opposite to the highlighted word so it never covers the word! */
        bool word_in_lower = (pg.words[dict_word_idx].y > H / 2);
        int dy = word_in_lower ? sy(10) : (H - dh - sy(10));
        int dx = sx(10), dw = W - sx(20);
        setup_frosted_box(fr, dx, dy, dw, dh, pal);

        fonts.draw_text(gfx, dx + sx(14), dy + sy(10), head.empty() ? "(word)" : head, 13, pal.accent, STYLE_BOLD, 255, false);
        fonts.draw_text(gfx, dx + dw - sx(164), dy + sy(12), "X:Pronounce  Y:Highlight  B:Close", 9, pal.text_muted, STYLE_REGULAR, 220, true);
        gfx.draw_hline(dx + sx(10), dy + sy(29), dw - sx(20), pal.border, 150);

        int y = dy + sy(36);
        int lh = fonts.line_height(11, 130, false);
        std::string cur;
        size_t i = 0;
        while (i < def.size() && y < dy + dh - sy(16)) {
            size_t sp = def.find(' ', i);
            if (sp == std::string::npos) sp = def.size();
            std::string w = def.substr(i, sp - i);
            std::string cand = cur.empty() ? w : (cur + " " + w);
            if (fonts.measure_text(cand, 11, STYLE_REGULAR, false) > dw - sx(28) && !cur.empty()) {
                fonts.draw_text(gfx, dx + sx(14), y, cur, 11, pal.text, STYLE_REGULAR, 255, false);
                y += lh;
                cur = w;
            } else {
                cur = cand;
            }
            i = sp + 1;
        }
        if (!cur.empty() && y < dy + dh - sy(12)) {
            fonts.draw_text(gfx, dx + sx(14), y, cur, 11, pal.text, STYLE_REGULAR, 255, false);
        }
    }

    /* =====================================================================
     * Input Handlers
     * ===================================================================== */
    void adjust_drawer_item(int delta) {
        uint32_t anchor = current_offset();
        bool need_reflow = false;
        switch (drawer_sel) {
            case 0: {
                int t = ((int)cfg.theme + delta + (int)ThemeId::COUNT) % (int)ThemeId::COUNT;
                cfg.theme = (ThemeId)t;
                break;
            }
            case 1:
                cfg.warmth_pct = std::max(0, std::min(100, cfg.warmth_pct + delta * 10));
                gfx.set_warmth(cfg.warmth_pct);
                break;
            case 2:
                cfg.brightness_pct = std::max(5, std::min(100, cfg.brightness_pct + delta * 10));
                Gfx::set_backlight(cfg.brightness_pct);
                break;
            case 3:
                if (fonts.family_count() > 0) {
                    cfg.font_index = (cfg.font_index + delta + fonts.family_count()) % fonts.family_count();
                    need_reflow = true;
                }
                break;
            case 4:
                cfg.font_size_pt = std::max(14, std::min(26, cfg.font_size_pt + delta * 2));
                need_reflow = true;
                break;
            case 5: {
                static const int kSp[3] = {120, 138, 158};
                int si = (cfg.line_spacing_pct <= 125) ? 0 : (cfg.line_spacing_pct <= 145 ? 1 : 2);
                si = (si + delta + 3) % 3;
                cfg.line_spacing_pct = kSp[si];
                need_reflow = true;
                break;
            }
            case 6:
                if (cfg.justified && cfg.hyphenate)      { cfg.justified = true;  cfg.hyphenate = false; }
                else if (cfg.justified && !cfg.hyphenate){ cfg.justified = false; cfg.hyphenate = false; }
                else                                     { cfg.justified = true;  cfg.hyphenate = true;  }
                need_reflow = true;
                break;
            case 7: {
                int o = ((int)cfg.orientation + delta + 3) % 3;
                cfg.orientation = (Orientation)o;
                gfx.set_orientation(cfg.orientation);
                fonts.set_orientation(cfg.orientation);
                need_reflow = true;
                break;
            }
            case 8:
                cfg.swap_lr_portrait = !cfg.swap_lr_portrait;
                break;
            case 9:
                cfg.tts_voice_idx = (cfg.tts_voice_idx + delta + TtsEngine::voice_count()) % TtsEngine::voice_count();
                tts.set_voice(cfg.tts_voice_idx);
                if (cfg.tts_idle_prebuffer && !tts.is_playing()) schedule_idle_prebuffer();
                break;
            case 10:
                cfg.tts_speed_pct = std::max(75, std::min(200, cfg.tts_speed_pct + delta * 10));
                tts.set_speed(cfg.tts_speed_pct);
                if (cfg.tts_idle_prebuffer && !tts.is_playing()) schedule_idle_prebuffer();
                break;
            case 11:
                cfg.tts_word_hl = !cfg.tts_word_hl;
                break;
            case 12: {
                static const int kSl[5] = {0, 15, 30, 60, -1};
                int si = 0;
                for (int k = 0; k < 5; k++) if (kSl[k] == cfg.tts_sleep_min) si = k;
                si = (si + delta + 5) % 5;
                cfg.tts_sleep_min = kSl[si];
                tts.set_sleep_timer(cfg.tts_sleep_min);
                break;
            }
            case 13:
                cfg.tts_idle_prebuffer = !cfg.tts_idle_prebuffer;
                tts.set_idle_prebuffer(cfg.tts_idle_prebuffer);
                if (cfg.tts_idle_prebuffer) schedule_idle_prebuffer();
                break;
        }
        lib.save_config(cfg);
        if (need_reflow && screen == ScreenMode::READER) {
            repaginate_preserve_offset(anchor);
        }
        dirty = true;
    }

    void submit_osk() {
        std::string val = osk_text;
        overlay = osk_return_overlay;
        if (osk_purpose == OskPurpose::BOOK_SEARCH) {
            if (val.empty()) {
                overlay = OverlayMode::NONE;
            } else {
                show_toast("Searching...", 800);
                run_book_search(val);
                overlay = OverlayMode::SEARCH_RESULTS;
            }
        } else if (osk_purpose == OskPurpose::HIGHLIGHT_FILTER) {
            hl_filter_query = val;
            rebuild_highlights_view();
            overlay = OverlayMode::HIGHLIGHTS;
        } else if (osk_purpose == OskPurpose::LIBRARY_SEARCH) {
            lib_search_query = val;
            rebuild_library_filter();
            overlay = OverlayMode::NONE;
            if (!val.empty()) {
                show_toast("Found " + std::to_string(filtered_indices.size()) + " book(s)", 1300);
            }
        } else if (osk_purpose == OskPurpose::PRON_OVERRIDE) {
            if (!val.empty() && !osk_target_word.empty()) {
                if (lib.upsert_pronunciation(osk_target_word, val)) {
                    ensure_tts_initialized(true);
                    int n = tts.reload_pronunciations();
                    for (auto &u : oov_words) {
                        if (to_lower_copy(u.word) == to_lower_copy(osk_target_word)) {
                            u.custom_override = val;
                        }
                    }
                    show_toast("Pronunciation saved (" + std::to_string(n) + " rules) — Y to hear!", 2000);
                } else {
                    show_toast("Could not save pronunciation", 1500);
                }
            }
        }
        dirty = true;
    }

    void handle_action(Act a) {
        if (a == Act::NONE) return;
        if (a == Act::QUIT) { running = false; return; }

        /* In Pocket Audiobook Mode (screen off), ALL stray buttons are locked out!
         * Double-tap START within 2.0 s to unlock cleanly (zero accidental pocket bumps). */
        if (screen_off_audio) {
            if (a == Act::START) {
                uint32_t now = SDL_GetTicks();
                if (pocket_unlock_armed_ms != 0 && now < pocket_unlock_armed_ms) {
                    wake_from_pocket_audio();
                } else {
                    pocket_unlock_armed_ms = now + 2000U;
                    Gfx::set_backlight(std::min(cfg.brightness_pct, 30));
                    show_toast("Pocket Locked — Press START again to unlock", 1950);
                    dirty = true;
                }
            }
            return;
        }

        /* Reusable Handheld On-Screen Keyboard (OSK) */
        if (overlay == OverlayMode::OSK) {
            if (a == Act::UP) {
                osk_row = (osk_row + 4) % 5;
                if (osk_row == 4 && osk_col > 3) osk_col = (osk_col * 4) / 10;
                dirty = true;
            } else if (a == Act::DOWN) {
                osk_row = (osk_row + 1) % 5;
                if (osk_row == 4 && osk_col > 3) osk_col = (osk_col * 4) / 10;
                dirty = true;
            } else if (a == Act::LEFT) {
                int nc = (osk_row == 4) ? 4 : 10;
                osk_col = (osk_col + nc - 1) % nc;
                dirty = true;
            } else if (a == Act::RIGHT) {
                int nc = (osk_row == 4) ? 4 : 10;
                osk_col = (osk_col + 1) % nc;
                dirty = true;
            } else if (a == Act::PAGE_PREV) {
                if (osk_text.size() < 40) osk_text.push_back(' ');
                dirty = true;
            } else if (a == Act::PAGE_NEXT) {
                if (!osk_text.empty()) osk_text.pop_back();
                dirty = true;
            } else if (a == Act::B) {
                if (!osk_text.empty()) {
                    osk_text.pop_back();
                } else {
                    overlay = osk_return_overlay;
                }
                dirty = true;
            } else if (a == Act::SELECT) {
                overlay = osk_return_overlay;
                dirty = true;
            } else if (a == Act::START) {
                submit_osk();
            } else if (a == Act::A) {
                if (osk_row < 4) {
                    if (osk_text.size() < 40) osk_text.push_back(osk_row_keys(osk_row)[osk_col]);
                } else {
                    if (osk_col == 0 && osk_text.size() < 40) osk_text.push_back(' ');
                    else if (osk_col == 1 && !osk_text.empty()) osk_text.pop_back();
                    else if (osk_col == 2) osk_text.clear();
                    else if (osk_col == 3) { submit_osk(); return; }
                }
                dirty = true;
            }
            return;
        }

        /* Highlights Browser & Search (works from both Library & Reader!) */
        if (overlay == OverlayMode::HIGHLIGHTS) {
            int n = (int)hl_view_refs.size();
            if (a == Act::UP && n > 0)   { hl_sel = (hl_sel + n - 1) % n; dirty = true; return; }
            if (a == Act::DOWN && n > 0) { hl_sel = (hl_sel + 1) % n; dirty = true; return; }
            if (a == Act::LEFT || a == Act::RIGHT || a == Act::PAGE_PREV || a == Act::PAGE_NEXT) {
                if (screen == ScreenMode::READER) {
                    hl_browse_all_books = !hl_browse_all_books;
                    rebuild_highlights_view();
                    dirty = true;
                }
                return;
            }
            if (a == Act::X) {
                open_osk(OskPurpose::HIGHLIGHT_FILTER, "Filter Highlights", hl_filter_query, OverlayMode::HIGHLIGHTS);
                return;
            }
            if (a == Act::Y && n > 0) {
                auto ref = hl_view_refs[hl_sel];
                auto &e = library[ref.lib_idx];
                if (ref.hl_idx >= 0 && ref.hl_idx < (int)e.highlights.size()) {
                    e.highlights.erase(e.highlights.begin() + ref.hl_idx);
                    lib.save_book_state(e);
                    rebuild_highlights_view();
                    show_toast("Highlight deleted", 1200);
                }
                dirty = true;
                return;
            }
            if (a == Act::A && n > 0) {
                auto ref = hl_view_refs[hl_sel];
                int target_li = ref.lib_idx;
                Highlight target_h = library[target_li].highlights[ref.hl_idx];
                overlay = OverlayMode::NONE;
                if (screen != ScreenMode::READER || active_lib_idx != target_li) {
                    if (!open_book(target_li)) return;
                }
                tts.stop();
                cur_chapter = std::max(0, std::min((int)book.chapters.size() - 1, target_h.chapter_idx));
                repaginate_preserve_offset(target_h.start_offset);
                persist_active_book();
                dirty = true;
                return;
            }
            if (a == Act::B || a == Act::START) { overlay = OverlayMode::NONE; dirty = true; return; }
            return;
        }

        /* Quick Drawer works in both Library & Reader */
        if (overlay == OverlayMode::QUICK_DRAWER) {
            if (a == Act::UP)    { drawer_sel = (drawer_sel + 13) % 14; dirty = true; return; }
            if (a == Act::DOWN)  { drawer_sel = (drawer_sel + 1) % 14; dirty = true; return; }
            if (a == Act::LEFT || a == Act::PAGE_PREV)  { adjust_drawer_item(-1); return; }
            if (a == Act::RIGHT || a == Act::PAGE_NEXT || a == Act::A) { adjust_drawer_item(+1); return; }
            if (a == Act::B || a == Act::X || a == Act::START) { overlay = OverlayMode::NONE; dirty = true; return; }
            return;
        }

        /* Shelf Book Details Card */
        if (overlay == OverlayMode::BOOK_INFO) {
            if (a == Act::B || a == Act::START) {
                book_info_reset_armed = false;
                overlay = OverlayMode::NONE;
                dirty = true;
                return;
            }
            if (book_info_idx >= 0 && book_info_idx < (int)library.size()) {
                auto &e = library[book_info_idx];
                if (a == Act::A) {
                    book_info_reset_armed = false;
                    overlay = OverlayMode::NONE;
                    open_book(book_info_idx);
                    return;
                }
                if (a == Act::Y) {
                    book_info_reset_armed = false;
                    e.finished = !e.finished;
                    if (e.finished) e.progress_pct = 100.0f;
                    else if (e.progress_pct >= 99.5f) e.progress_pct = 0.0f;
                    lib.save_book_state(e);
                    rebuild_library_filter();
                    show_toast(e.finished ? "Marked as Finished!" : "Marked as Unfinished", 1300);
                    dirty = true;
                    return;
                }
                if (a == Act::X) {
                    if (!book_info_reset_armed) {
                        book_info_reset_armed = true;
                        dirty = true;
                    } else {
                        book_info_reset_armed = false;
                        e.last_chapter = 0;
                        e.last_offset  = 0;
                        e.progress_pct = 0.0f;
                        e.finished     = false;
                        lib.save_book_state(e);
                        rebuild_library_filter();
                        show_toast("Progress reset to 0%", 1400);
                        dirty = true;
                    }
                    return;
                }
            }
            return;
        }

        /* Reader Reading Stats Modal */
        if (overlay == OverlayMode::BOOK_STATS) {
            if (a == Act::A || a == Act::B || a == Act::START) {
                overlay = OverlayMode::NONE;
                dirty = true;
            }
            return;
        }

        /* Library Menu */
        if (overlay == OverlayMode::LIB_MENU) {
            const int n = 7;
            if (a == Act::UP)   { lib_menu_sel = (lib_menu_sel + n - 1) % n; dirty = true; return; }
            if (a == Act::DOWN) { lib_menu_sel = (lib_menu_sel + 1) % n; dirty = true; return; }
            if (a == Act::B || a == Act::START) { overlay = OverlayMode::NONE; dirty = true; return; }
            if (a == Act::A || a == Act::LEFT || a == Act::RIGHT) {
                if (lib_menu_sel == 2) {
                    cfg.lib_grid_view = !cfg.lib_grid_view;
                    lib.save_config(cfg);
                    lib_scroll = 0;
                    dirty = true;
                } else if (lib_menu_sel == 3) {
                    int d = (a == Act::LEFT) ? -1 : +1;
                    cfg.lib_sort_mode = (cfg.lib_sort_mode + d + 4) % 4;
                    lib.save_config(cfg);
                    rebuild_library_filter();
                    dirty = true;
                } else if (a == Act::A) {
                    overlay = OverlayMode::NONE;
                    if (lib_menu_sel == 0) {
                        if (!lib_search_query.empty()) {
                            lib_search_query.clear();
                            rebuild_library_filter();
                            show_toast("Search cleared", 1000);
                        } else {
                            open_osk(OskPurpose::LIBRARY_SEARCH, "Search Books (Title / Author)", "", OverlayMode::NONE);
                        }
                    } else if (lib_menu_sel == 1) {
                        if (!filtered_indices.empty()) {
                            book_info_idx = filtered_indices[lib_sel];
                            book_info_reset_armed = false;
                            ensure_tts_initialized(true);
                            book_info_baked_bytes = 0;
                            book_info_baked_cnt = tts.count_baked_files(library[book_info_idx].id, &book_info_baked_bytes);
                            overlay = OverlayMode::BOOK_INFO;
                        }
                    } else if (lib_menu_sel == 4) {
                        hl_browse_all_books = true;
                        hl_filter_query.clear();
                        rebuild_highlights_view();
                        overlay = OverlayMode::HIGHLIGHTS;
                    } else if (lib_menu_sel == 5) {
                        overlay = OverlayMode::QUICK_DRAWER;
                    } else if (lib_menu_sel == 6) {
                        running = false;
                    }
                    dirty = true;
                }
            }
            return;
        }

        if (screen == ScreenMode::LIBRARY) {
            const int n = (int)filtered_indices.size();
            if (cfg.lib_grid_view && n > 0) {
                const int cols = library_grid_cols();
                if (a == Act::LEFT)  { lib_sel = (lib_sel + n - 1) % n; dirty = true; return; }
                if (a == Act::RIGHT) { lib_sel = (lib_sel + 1) % n; dirty = true; return; }
                if (a == Act::UP)    { lib_sel = (lib_sel >= cols) ? (lib_sel - cols) : (n - 1); dirty = true; return; }
                if (a == Act::DOWN)  { lib_sel = (lib_sel + cols < n) ? (lib_sel + cols) : 0; dirty = true; return; }
            } else {
                if (a == Act::UP && n > 0)   { lib_sel = (lib_sel + n - 1) % n; dirty = true; return; }
                if (a == Act::DOWN && n > 0) { lib_sel = (lib_sel + 1) % n; dirty = true; return; }
                if (a == Act::LEFT) {
                    lib_filter = (LibraryFilter)(((int)lib_filter + (int)LibraryFilter::COUNT - 1) % (int)LibraryFilter::COUNT);
                    rebuild_library_filter();
                    dirty = true;
                    return;
                }
                if (a == Act::RIGHT) {
                    lib_filter = (LibraryFilter)(((int)lib_filter + 1) % (int)LibraryFilter::COUNT);
                    rebuild_library_filter();
                    dirty = true;
                    return;
                }
            }
            if (a == Act::PAGE_PREV) {
                lib_filter = (LibraryFilter)(((int)lib_filter + (int)LibraryFilter::COUNT - 1) % (int)LibraryFilter::COUNT);
                rebuild_library_filter();
                dirty = true;
            } else if (a == Act::PAGE_NEXT) {
                lib_filter = (LibraryFilter)(((int)lib_filter + 1) % (int)LibraryFilter::COUNT);
                rebuild_library_filter();
                dirty = true;
            } else if (a == Act::SELECT) {
                cfg.lib_grid_view = !cfg.lib_grid_view;
                lib.save_config(cfg);
                lib_scroll = 0;
                show_toast(cfg.lib_grid_view ? "View: Cover Shelf" : "View: List", 900);
                dirty = true;
            } else if (a == Act::A && n > 0) {
                open_book(filtered_indices[lib_sel]);
            } else if (a == Act::X) {
                overlay = OverlayMode::QUICK_DRAWER;
                dirty = true;
            } else if (a == Act::Y) {
                toggle_day_night();
            } else if (a == Act::START) {
                lib_menu_sel = 0;
                overlay = OverlayMode::LIB_MENU;
                dirty = true;
            } else if (a == Act::B) {
                running = false;
            }
            return;
        }

        /* Pre-Bake Progress Overlay (auto-dims after 10s for safe overnight charging!) */
        if (overlay == OverlayMode::BAKE_PROGRESS) {
            if (bake_screen_dimmed) {
                bake_screen_dimmed = false;
                Gfx::set_backlight(cfg.brightness_pct);
                bake_dim_due_ms = SDL_GetTicks() + 10000U;
                dirty = true;
                return;
            }
            bake_dim_due_ms = SDL_GetTicks() + 10000U;
            BakeStatus bs = tts.get_bake_status();
            if (a == Act::B || (bs.finished && a == Act::A)) {
                if (tts.is_baking()) {
                    tts.stop_bake();
                    show_toast("Pre-bake paused (progress saved!)", 1600);
                }
                bake_dim_due_ms = 0;
                overlay = OverlayMode::NONE;
                dirty = true;
            }
            return;
        }

        /* Reader Overlays */
        if (overlay == OverlayMode::BOOK_MENU) {
            const int n = 17;
            if (a == Act::UP)   { menu_sel = (menu_sel + n - 1) % n; dirty = true; return; }
            if (a == Act::DOWN) { menu_sel = (menu_sel + 1) % n; dirty = true; return; }
            if (a == Act::B || a == Act::START) { overlay = OverlayMode::NONE; dirty = true; return; }
            if (a == Act::A) {
                overlay = OverlayMode::NONE;
                switch (menu_sel) {
                    case 0:
                        open_osk(OskPurpose::BOOK_SEARCH, "Search in Book", search_query, OverlayMode::NONE);
                        break;
                    case 1:
                        build_page_sentences();
                        if (page_sents.empty()) {
                            show_toast("No text on this page to highlight");
                        } else {
                            hl_pick_anchor = 0;
                            hl_pick_end    = 0;
                            overlay = OverlayMode::HIGHLIGHT_PICK;
                        }
                        break;
                    case 2:
                        hl_browse_all_books = false;
                        hl_filter_query.clear();
                        rebuild_highlights_view();
                        overlay = OverlayMode::HIGHLIGHTS;
                        break;
                    case 3:
                        ensure_tts_initialized(true);
                        book_info_baked_bytes = 0;
                        book_info_baked_cnt = tts.count_baked_files(book.id, &book_info_baked_bytes);
                        overlay = OverlayMode::BOOK_STATS;
                        break;
                    case 4: {
                        ensure_tts_initialized();
                        show_toast("Scanning book names...", 1000);
                        for (int ci = 0; ci < (int)book.chapters.size(); ci++) ensure_chapter_loaded(book, ci);
                        tts.scan_unknown_words(book, cfg.tts_voice_idx, oov_words);
                        oov_sel = 0;
                        oov_scroll = 0;
                        overlay = OverlayMode::OOV_SCANNER;
                        break;
                    }
                    case 5:
                    case 6: {
                        bool whole_book = (menu_sel == 6);
                        ensure_tts_initialized();
                        tts.set_active_book_id(book.id);
                        std::vector<SpeechChunk> all_chunks;
                        std::vector<int> chunk_chs;
                        int c0 = whole_book ? 0 : cur_chapter;
                        int c1 = whole_book ? ((int)book.chapters.size() - 1) : cur_chapter;
                        for (int ci = c0; ci <= c1; ci++) {
                            ensure_chapter_loaded(book, ci);
                            std::vector<SpeechChunk> ch_chunks;
                            tts.build_chapter_chunks(book.chapters[ci], ci, ch_chunks);
                            for (auto &sc : ch_chunks) {
                                all_chunks.push_back(std::move(sc));
                                chunk_chs.push_back(ci);
                            }
                        }
                        if (all_chunks.empty()) {
                            show_toast("No readable text to bake");
                        } else if (tts.start_bake(book.id, all_chunks, chunk_chs, (int)book.chapters.size(),
                                                  cfg.tts_voice_idx, cfg.tts_speed_pct)) {
                            bake_label = whole_book ? ("Baking Book: " + book.title)
                                                    : ("Baking Ch " + std::to_string(cur_chapter + 1) + ": " + book.chapters[cur_chapter].title);
                            bake_screen_dimmed = false;
                            bake_dim_due_ms = SDL_GetTicks() + 10000U;
                            bake_last_draw_ms = 0;
                            overlay = OverlayMode::BAKE_PROGRESS;
                        }
                        break;
                    }
                    case 7: {
                        ensure_tts_initialized(true);
                        uint64_t bytes = 0;
                        int cnt = tts.count_baked_files(book.id, &bytes);
                        if (cnt == 0) {
                            show_toast("No baked audio saved for this book");
                        } else {
                            int del = tts.delete_baked_book(book.id);
                            char msg[96];
                            std::snprintf(msg, sizeof(msg), "Deleted %d baked clips (%.1f MB freed)",
                                          del, (double)bytes / 1048576.0);
                            show_toast(msg, 2000);
                        }
                        break;
                    }
                    case 8: toc_sel = cur_chapter; overlay = OverlayMode::TOC; break;
                    case 9:
                        has_return_crumb = true;
                        crumb_chapter = cur_chapter;
                        crumb_offset  = current_offset();
                        overlay = OverlayMode::SCRUBBER;
                        break;
                    case 10: bm_sel = 0; overlay = OverlayMode::BOOKMARKS; break;
                    case 11: toggle_bookmark(); break;
                    case 12: dict_word_idx = 0; overlay = OverlayMode::DICTIONARY; break;
                    case 13: {
                        const auto &pg = pages[cur_page];
                        if (!pg.footnote_ids.empty()) {
                            auto it = book.footnotes.find(pg.footnote_ids[0]);
                            active_footnote_text = (it != book.footnotes.end())
                                ? it->second : "Footnote text not embedded in this chapter.";
                            overlay = OverlayMode::FOOTNOTE;
                        } else {
                            show_toast("No footnotes on this page");
                        }
                        break;
                    }
                    case 14: enter_pocket_audiobook_mode(); break;
                    case 15:
                        tts.stop();
                        persist_active_book();
                        screen = ScreenMode::LIBRARY;
                        lib.scan_library(library);
                        rebuild_library_filter();
                        break;
                    case 16: running = false; break;
                }
                dirty = true;
            }
            return;
        }

        if (overlay == OverlayMode::OOV_SCANNER) {
            int n = (int)oov_words.size();
            if (a == Act::UP && n > 0)   { oov_sel = (oov_sel + n - 1) % n; dirty = true; return; }
            if (a == Act::DOWN && n > 0) { oov_sel = (oov_sel + 1) % n; dirty = true; return; }
            if (a == Act::Y && n > 0) {
                ensure_tts_initialized();
                const auto &u = oov_words[oov_sel];
                tts.audition_word(u.word, cfg.tts_voice_idx, cfg.tts_speed_pct);
                show_toast("Auditioning: " + u.word, 1200);
                return;
            }
            if (a == Act::A && n > 0) {
                const auto &u = oov_words[oov_sel];
                open_osk(OskPurpose::PRON_OVERRIDE, "Pronounce '" + u.word + "' as:",
                         u.custom_override, OverlayMode::OOV_SCANNER, u.word);
                return;
            }
            if (a == Act::X && n > 0) {
                std::string path = lib.data_dir() + "/" + book.id + "_oov.txt";
                FILE *fp = std::fopen(path.c_str(), "w");
                if (fp) {
                    std::fprintf(fp, "# Unfamiliar words in %s (edit values & paste into pronunciations.txt)\n",
                                 book.title.c_str());
                    for (const auto &u : oov_words) {
                        if (!u.custom_override.empty()) {
                            std::fprintf(fp, "%s = %s  # (%dx)\n", u.word.c_str(), u.custom_override.c_str(), u.count);
                        } else {
                            std::fprintf(fp, "# %s =   # (%dx)\n", u.word.c_str(), u.count);
                        }
                    }
                    std::fclose(fp);
                    show_toast("Exported " + std::to_string(n) + " names to SD!", 1800);
                }
                return;
            }
            if (a == Act::B || a == Act::START) {
                tts.stop();
                overlay = OverlayMode::NONE;
                dirty = true;
                return;
            }
            return;
        }

        if (overlay == OverlayMode::HIGHLIGHT_PICK) {
            int n = (int)page_sents.size();
            if (n == 0 || a == Act::B || a == Act::START) {
                overlay = OverlayMode::NONE;
                dirty = true;
                return;
            }
            if (a == Act::UP) {
                hl_pick_anchor = (hl_pick_anchor + n - 1) % n;
                hl_pick_end = hl_pick_anchor;
                dirty = true;
            } else if (a == Act::DOWN) {
                hl_pick_anchor = (hl_pick_anchor + 1) % n;
                hl_pick_end = hl_pick_anchor;
                dirty = true;
            } else if (a == Act::RIGHT || a == Act::PAGE_NEXT) {
                hl_pick_end = std::min(n - 1, hl_pick_end + 1);
                dirty = true;
            } else if (a == Act::LEFT || a == Act::PAGE_PREV) {
                hl_pick_end = std::max(hl_pick_anchor, hl_pick_end - 1);
                dirty = true;
            } else if (a == Act::A) {
                int lo = std::min(hl_pick_anchor, hl_pick_end);
                int hi = std::max(hl_pick_anchor, hl_pick_end);
                std::string combined;
                for (int k = lo; k <= hi; k++) {
                    if (!combined.empty()) combined.push_back(' ');
                    combined += page_sents[k].text;
                }
                toggle_highlight_range(page_sents[lo].start_offset, page_sents[hi].end_offset, combined);
                dirty = true;
            }
            return;
        }

        if (overlay == OverlayMode::SEARCH_RESULTS) {
            int n = (int)search_hits.size();
            if (a == Act::UP && n > 0)   { search_sel = (search_sel + n - 1) % n; dirty = true; return; }
            if (a == Act::DOWN && n > 0) { search_sel = (search_sel + 1) % n; dirty = true; return; }
            if (a == Act::X) {
                open_osk(OskPurpose::BOOK_SEARCH, "Search in Book", search_query, OverlayMode::SEARCH_RESULTS);
                return;
            }
            if (a == Act::A && n > 0) {
                const auto &hit = search_hits[search_sel];
                tts.stop();
                cur_chapter = std::max(0, std::min((int)book.chapters.size() - 1, hit.chapter_idx));
                search_hl_ch  = cur_chapter;
                search_hl_off = hit.byte_offset;
                search_hl_len = hit.match_len;
                repaginate_preserve_offset(hit.byte_offset);
                persist_active_book();
                overlay = OverlayMode::NONE;
                dirty = true;
                return;
            }
            if (a == Act::B || a == Act::START) { overlay = OverlayMode::NONE; dirty = true; return; }
            return;
        }

        if (overlay == OverlayMode::TOC) {
            int n = (int)book.chapters.size();
            if (a == Act::UP && n > 0)   { toc_sel = (toc_sel + n - 1) % n; dirty = true; return; }
            if (a == Act::DOWN && n > 0) { toc_sel = (toc_sel + 1) % n; dirty = true; return; }
            if (a == Act::B) { overlay = OverlayMode::NONE; dirty = true; return; }
            if (a == Act::A && n > 0) {
                tts.stop();
                cur_chapter = toc_sel;
                repaginate_preserve_offset(0);
                persist_active_book();
                overlay = OverlayMode::NONE;
                dirty = true;
            }
            return;
        }

        if (overlay == OverlayMode::BOOKMARKS) {
            const auto &bms = library[active_lib_idx].bookmarks;
            int n = (int)bms.size();
            if (a == Act::UP && n > 0)   { bm_sel = (bm_sel + n - 1) % n; dirty = true; return; }
            if (a == Act::DOWN && n > 0) { bm_sel = (bm_sel + 1) % n; dirty = true; return; }
            if (a == Act::B) { overlay = OverlayMode::NONE; dirty = true; return; }
            if (a == Act::A && n > 0) {
                tts.stop();
                cur_chapter = std::max(0, std::min((int)book.chapters.size() - 1, bms[bm_sel].chapter_idx));
                repaginate_preserve_offset(bms[bm_sel].byte_offset);
                persist_active_book();
                overlay = OverlayMode::NONE;
                dirty = true;
            }
            return;
        }

        if (overlay == OverlayMode::SCRUBBER) {
            if (a == Act::LEFT || a == Act::PAGE_PREV)  { turn_page(-1); return; }
            if (a == Act::RIGHT || a == Act::PAGE_NEXT) { turn_page(+1); return; }
            if (a == Act::A) { overlay = OverlayMode::NONE; has_return_crumb = false; dirty = true; return; }
            if (a == Act::B) {
                if (has_return_crumb) {
                    cur_chapter = crumb_chapter;
                    repaginate_preserve_offset(crumb_offset);
                    persist_active_book();
                    has_return_crumb = false;
                    show_toast("Snapped back to previous page", 1100);
                }
                overlay = OverlayMode::NONE;
                dirty = true;
            }
            return;
        }

        if (overlay == OverlayMode::FOOTNOTE) {
            overlay = OverlayMode::NONE;
            dirty = true;
            return;
        }

        if (overlay == OverlayMode::DICTIONARY) {
            int nw = (int)pages[cur_page].words.size();
            if (a == Act::RIGHT || a == Act::PAGE_NEXT) { if (nw > 0) dict_word_idx = (dict_word_idx + 1) % nw; dirty = true; return; }
            if (a == Act::LEFT || a == Act::PAGE_PREV)  { if (nw > 0) dict_word_idx = (dict_word_idx + nw - 1) % nw; dirty = true; return; }
            if (a == Act::DOWN) { if (nw > 0) dict_word_idx = std::min(nw - 1, dict_word_idx + 6); dirty = true; return; }
            if (a == Act::UP)   { if (nw > 0) dict_word_idx = std::max(0, dict_word_idx - 6); dirty = true; return; }
            if (a == Act::X && nw > 0) {
                std::string w = pages[cur_page].words[dict_word_idx].clean_word;
                if (!w.empty()) {
                    open_osk(OskPurpose::PRON_OVERRIDE, "Pronounce '" + w + "' as:", "", OverlayMode::DICTIONARY, w);
                }
                return;
            }
            if (a == Act::Y && nw > 0) {
                build_page_sentences();
                for (const auto &sp : page_sents) {
                    if (dict_word_idx >= sp.first_word && dict_word_idx <= sp.last_word) {
                        toggle_highlight_range(sp.start_offset, sp.end_offset, sp.text);
                        break;
                    }
                }
                dirty = true;
                return;
            }
            if (a == Act::B || a == Act::A) { overlay = OverlayMode::NONE; dirty = true; return; }
            return;
        }

        /* Base Reader Controls */
        switch (a) {
            case Act::PAGE_NEXT:
            case Act::RIGHT:
            case Act::DOWN:
                if (tts.is_playing() && !tts.is_paused() && a == Act::PAGE_NEXT) {
                    tts.skip_sentences(+1);
                } else {
                    turn_page(+1);
                }
                break;
            case Act::PAGE_PREV:
            case Act::LEFT:
            case Act::UP:
                if (tts.is_playing() && !tts.is_paused() && a == Act::PAGE_PREV) {
                    tts.skip_sentences(-1);
                } else {
                    turn_page(-1);
                }
                break;
            case Act::A:
                toggle_tts_play();
                break;
            case Act::B:
                if (tts.is_playing()) {
                    tts.stop();
                    show_toast("Audio Stopped", 1000);
                } else {
                    toggle_bookmark();
                }
                dirty = true;
                break;
            case Act::X:
                overlay = OverlayMode::QUICK_DRAWER;
                dirty = true;
                break;
            case Act::Y:
                if (tts.is_playing() && !tts.is_paused()) {
                    enter_pocket_audiobook_mode();
                } else {
                    toggle_day_night();
                }
                break;
            case Act::START:
                menu_sel = 0;
                overlay = OverlayMode::BOOK_MENU;
                dirty = true;
                break;
            case Act::SELECT:
                cfg.footer_mode = (FooterMode)(((int)cfg.footer_mode + 1) % (int)FooterMode::COUNT);
                lib.save_config(cfg);
                repaginate_preserve_offset(current_offset());
                break;
            default:
                break;
        }
    }

    void update_live_tts_sync() {
        if (screen != ScreenMode::READER) return;

        if (tts.consume_chapter_finished()) {
            if (cur_chapter + 1 < (int)book.chapters.size()) {
                cur_chapter++;
                repaginate_preserve_offset(0);
                persist_active_book();
                tts.start_chapter(book.chapters[cur_chapter], cur_chapter, 0,
                                  cfg.tts_voice_idx, cfg.tts_speed_pct, cfg.tts_sleep_min);
            }
            dirty = true;
            return;
        }

        if (!tts.is_playing()) {
            last_buffering = false;
            return;
        }
        const bool buf_now = tts.is_buffering();
        const bool aux_now = tts.is_aux_active();
        if (buf_now) {
            /* Draw static "Synthesizing [AUX]..." ONCE (zero FreeType CPU theft while synthesizing!) */
            if (!last_buffering || aux_now != last_aux_badge) {
                last_buffering = true;
                last_aux_badge = aux_now;
                dirty = true;
            }
            return;
        }
        if (last_buffering) {
            last_buffering = false;
            dirty = true;
        }
        ActiveSpeechHighlight hl = tts.get_active_highlight();
        if (hl.active && hl.chapter_idx == cur_chapter) {
            if (hl.word_offset != last_hl_word_off) {
                last_hl_word_off = hl.word_offset;
                int target_pg = find_page_for_offset(pages, hl.word_offset);
                bool pg_turned = false;
                if (target_pg != cur_page) {
                    trigger_page_anim(target_pg > cur_page ? 1 : -1);
                    cur_page = target_pg;
                    persist_active_book();
                    pg_turned = true;
                }
                const bool sent_changed = (hl.sent_offset != last_hl_sent_off);
                const uint32_t now_ms = SDL_GetTicks();
                if (pg_turned || sent_changed ||
                    (cfg.tts_word_hl && (now_ms - last_hl_draw_ms >= 250U))) {
                    last_hl_sent_off = hl.sent_offset;
                    last_hl_draw_ms  = now_ms;
                    dirty = true;
                }
            }
        }
    }

    void render_toast() {
        if (toast_msg.empty()) return;
        if (SDL_GetTicks() >= toast_until) {
            toast_msg.clear();
            return;
        }
        const auto &pal = get_theme_palette(cfg.theme);
        int tw = fonts.measure_text(toast_msg, 11, STYLE_BOLD, true);
        int pw = std::min(gfx.width() - sx(24), tw + sx(24));
        int ph = sy(24);
        int px = (gfx.width() - pw) / 2;
        int py = sy(36);
        gfx.fill_rounded_rect(px, py, pw, ph, std::min(12, ph / 2), pal.accent, 238);
        fonts.draw_text(gfx, px + sx(12), py + sy(5), toast_msg, 11, {255, 255, 255}, STYLE_BOLD, 255, true, pw - sx(24));
    }

    std::string assets_dir = "assets";
    bool tts_initialized = false;

    void ensure_tts_initialized(bool silent = false) {
        if (tts_initialized) return;
        if (!silent) {
            show_toast("Loading Dual-Core Voice...", 2200);
            FrostedRegion fr{};
            if (screen == ScreenMode::LIBRARY) render_library(fr);
            else                               render_reader(fr);
            render_toast();
            gfx.present(fr.active ? &fr : nullptr, 1.0f, 0);
        }
        tts.init(lib.voice_dir(), assets_dir + "/tts", lib.pron_path(),
                 lib.data_dir() + "/tts_cache", lib.data_dir() + "/audiobooks");
        if (!book.id.empty()) tts.set_active_book_id(book.id);
        tts.set_idle_prebuffer(cfg.tts_idle_prebuffer);
        tts_initialized = true;
    }

    int run(const char *argv0) {
        lib.init_paths();
        lib.load_config(cfg);
        assets_dir = resolve_assets_dir(argv0);

        FILE *blog = std::fopen((lib.data_dir() + "/boot.log").c_str(), "w");
        auto logf = [&](const char *msg) {
            if (blog) { std::fprintf(blog, "%s\n", msg); std::fflush(blog); }
            std::fprintf(stderr, "ereader-plus: %s\n", msg);
        };
        logf(("start assets=" + assets_dir + " books=" + lib.books_dir()).c_str());

        /* Pre-reserve 4 contiguous DMA slots (3x1MB + 512KB = 3.5 MB) while DDR2 is clean (0% AUX power until TTS plays!) */
        tiny::TinyAuxCoprocessor::pre_reserve_global_dma(4);

        if (!gfx.init(cfg.orientation)) {
            logf("FAIL gfx.init");
            if (blog) std::fclose(blog);
            return 1;
        }
        logf(gfx.is_gc200() ? "OK gfx.init (GC200)" : "OK gfx.init (SW)");
        gfx.set_warmth(cfg.warmth_pct);
        Gfx::set_backlight(cfg.brightness_pct);

        if (!fonts.init(assets_dir + "/fonts", lib.fonts_dir())) {
            logf(("FAIL fonts.init in " + assets_dir + "/fonts").c_str());
            if (blog) std::fclose(blog);
            return 1;
        }
        logf("OK fonts.init");
        fonts.set_orientation(cfg.orientation);
        fonts.select_family(cfg.font_index);

        dict.load_file(lib.dict_path());
        lib.scan_library(library);
        rebuild_library_filter();
        logf(("OK library books=" + std::to_string(library.size())).c_str());
        if (blog) std::fclose(blog);
        last_stat_tick = SDL_GetTicks();

        rs97_resume_init();
        if (rs97_resume_is_auto_resume() && !library.empty()) {
            int best = -1;
            uint64_t best_ts = 0;
            for (int i = 0; i < (int)library.size(); ++i) {
                if (library[i].last_opened > best_ts) {
                    best_ts = library[i].last_opened;
                    best = i;
                }
            }
            if (best >= 0 && open_book(best)) {
                rs97_toast("Resumed Reading");
            }
        }

        while (running) {
            SDL_Event ev;
            bool active_loop = anim_active || tts.is_playing() || tts.is_baking() ||
                               (overlay == OverlayMode::BAKE_PROGRESS) ||
                               !toast_msg.empty() || (prebuf_due_ms != 0) || (pocket_unlock_armed_ms != 0);
            uint32_t wait_ms = anim_active ? 16U : (active_loop ? 60U : 250U);
            bool got_ev = (SDL_WaitEventTimeout(&ev, wait_ms) != 0);

            if (rs97_resume_consume_snapshot_req()) {
                running = false;
                break;
            }
            if (rs97_resume_consume_quicksave_req()) {
                persist_active_book();
                rs97_toast("Reading Spot Saved");
            }

            if (got_ev) {
                do {
                    if (ev.type == SDL_QUIT) {
                        running = false;
                    } else if (ev.type == SDL_KEYDOWN) {
                        Act a = map_sdl_key(ev.key.keysym.sym, cfg.orientation, cfg.swap_lr_portrait);
                        handle_action(a);
                    }
                } while (SDL_PollEvent(&ev));
            }

            update_live_tts_sync();

            /* Track reading minutes gently */
            uint32_t now = SDL_GetTicks();
            if (screen == ScreenMode::READER && now - last_stat_tick >= 10000) {
                if (active_lib_idx >= 0 && active_lib_idx < (int)library.size()) {
                    library[active_lib_idx].read_seconds += 10;
                }
                last_stat_tick = now;
            }

            /* Trigger silent idle pre-buffer once user settles on a page */
            if (prebuf_due_ms != 0 && now >= prebuf_due_ms) {
                prebuf_due_ms = 0;
                if (cfg.tts_idle_prebuffer && screen == ScreenMode::READER && !tts.is_playing() &&
                    cur_chapter >= 0 && cur_chapter < (int)book.chapters.size()) {
                    ensure_tts_initialized(true);
                    ensure_chapter_loaded(book, cur_chapter);
                    tts.hint_reading_position(book.chapters[cur_chapter], cur_chapter, current_offset(),
                                              cfg.tts_voice_idx, cfg.tts_speed_pct);
                }
            }

            if (screen_off_audio && pocket_unlock_armed_ms != 0 && now >= pocket_unlock_armed_ms) {
                pocket_unlock_armed_ms = 0;
                toast_msg.clear();
                Gfx::set_backlight(0);
            }

            if (!toast_msg.empty() && now >= toast_until) {
                toast_msg.clear();
                dirty = true;
            }

            float trans_t = 1.0f;
            if (anim_active) {
                uint32_t dt = now - anim_start;
                if (dt >= ANIM_MS) {
                    anim_active = false;
                    trans_t = 1.0f;
                } else {
                    trans_t = (float)dt / (float)ANIM_MS;
                }
                dirty = true;
            }

            if (overlay == OverlayMode::BAKE_PROGRESS) {
                BakeStatus bs = tts.get_bake_status();
                if (bs.active && !bake_screen_dimmed && bake_dim_due_ms != 0 && now >= bake_dim_due_ms) {
                    bake_screen_dimmed = true;
                    Gfx::set_backlight(0);
                }
                if (bs.finished && bake_screen_dimmed) {
                    bake_screen_dimmed = false;
                    Gfx::set_backlight(cfg.brightness_pct);
                    dirty = true;
                }
                if (!bake_screen_dimmed && (now - bake_last_draw_ms >= 500U)) {
                    bake_last_draw_ms = now;
                    dirty = true;
                }
            }

            if (dirty && (!screen_off_audio || pocket_unlock_armed_ms != 0) && !bake_screen_dimmed) {
                FrostedRegion fr{};
                if (screen == ScreenMode::LIBRARY) render_library(fr);
                else                               render_reader(fr);
                render_toast();
                gfx.present(fr.active ? &fr : nullptr, trans_t, anim_dir);
                dirty = false;
            }
        }

        if (screen_off_audio) Gfx::set_backlight(cfg.brightness_pct);
        persist_active_book();
        lib.save_config(cfg);
        tts.shutdown();
        tiny::TinyAuxCoprocessor::release_global_dma();
        fonts.shutdown();
        gfx.shutdown();
        return 0;
    }
};

int main(int argc, char **argv) {
    (void)argc;
    App app;
    return app.run(argc > 0 ? argv[0] : nullptr);
}
