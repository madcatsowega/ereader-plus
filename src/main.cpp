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
    BOOK_MENU,
    TOC,
    BOOKMARKS,
    SCRUBBER,
    FOOTNOTE,
    DICTIONARY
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
    int lib_sel = 0;
    int lib_scroll = 0;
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
    int menu_sel   = 0;
    int toc_sel    = 0;
    int toc_scroll = 0;
    int bm_sel     = 0;
    int dict_word_idx = 0;
    std::string active_footnote_text;
    std::string toast_msg;
    uint32_t    toast_until = 0;

    /* Pocket Audiobook Mode (backlight=0) */
    bool screen_off_audio = false;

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

    void rebuild_library_filter() {
        filtered_indices.clear();
        for (int i = 0; i < (int)library.size(); i++) {
            const auto &e = library[i];
            if (lib_filter == LibraryFilter::READING && (e.progress_pct <= 0.1f || e.finished)) continue;
            if (lib_filter == LibraryFilter::UNREAD  && (e.progress_pct > 0.1f || e.finished)) continue;
            if (lib_filter == LibraryFilter::FINISHED && !e.finished) continue;
            filtered_indices.push_back(i);
        }
        if (filtered_indices.empty() && lib_filter != LibraryFilter::ALL) {
            lib_sel = 0;
        } else {
            lib_sel = std::max(0, std::min((int)filtered_indices.size() - 1, lib_sel));
        }
        lib_scroll = 0;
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
        Gfx::set_backlight(0); /* Kernel+ true PWM-off LEDs! */
    }

    void wake_from_pocket_audio() {
        if (!screen_off_audio) return;
        screen_off_audio = false;
        Gfx::set_backlight(cfg.brightness_pct);
        show_toast("Screen On", 900);
        dirty = true;
    }

    /* =====================================================================
     * Rendering: Library Bookshelf
     * ===================================================================== */
    void draw_cover_thumb(const LibraryEntry &e, int x, int y, int w, int h, const ThemePalette &pal) {
        if (!e.cover_bytes.empty()) {
            auto it = cover_cache.find(e.id);
            if (it == cover_cache.end()) {
                DecodedImage img;
                if (Gfx::decode_image_bytes(e.cover_bytes, img)) {
                    it = cover_cache.emplace(e.id, std::move(img)).first;
                }
            }
            if (it != cover_cache.end()) {
                gfx.blit_image_scaled(it->second, x, y, w, h, pal.is_dark, pal.bg, 4);
                gfx.draw_rounded_border(x, y, w, h, 4, pal.border, 160);
                return;
            }
        }
        /* Minimalist typographic cloth cover */
        gfx.draw_cloth_cover_bg(x, y, w, h, e.title);
        fonts.draw_text(gfx, x + sx(8), y + sy(9), e.title, 10, {246, 238, 220}, STYLE_BOLD, 240, false, w - sx(14));
        fonts.draw_text(gfx, x + sx(8), y + h - sy(18), e.author, 8, {220, 206, 178}, STYLE_ITALIC, 210, false, w - sx(14));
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

        /* Filter Pills Row */
        static const char *kFilters[] = { "All", "Reading", "Unread", "Finished" };
        int px = sx(14);
        int py = sy(42);
        for (int f = 0; f < (int)LibraryFilter::COUNT; f++) {
            bool act = (f == (int)lib_filter);
            int tw = fonts.measure_text(kFilters[f], 11, STYLE_BOLD, true);
            int pw = tw + sx(16);
            int ph = sy(22);
            gfx.fill_rounded_rect(px, py, pw, ph, std::min(10, ph / 2), act ? pal.accent : pal.bg_alt, act ? 245 : 220);
            if (!act) gfx.draw_rounded_border(px, py, pw, ph, std::min(10, ph / 2), pal.border, 160);
            ColorRGB tc = act ? ColorRGB{255, 255, 255} : pal.text_muted;
            fonts.draw_text(gfx, px + sx(8), py + sy(4), kFilters[f], 11, tc, act ? STYLE_BOLD : STYLE_REGULAR, 255, true);
            px += pw + sx(6);
        }

        int y = sy(72);
        if (filtered_indices.empty()) {
            fonts.draw_text(gfx, sx(18), y + sy(24), "No books in this shelf yet.", 14, pal.text_muted, STYLE_REGULAR, 240, true);
            fonts.draw_text(gfx, sx(18), y + sy(48), "Press L/R to switch filters, or drop EPUB/TXT", 11, pal.text_muted, STYLE_REGULAR, 210, true);
            fonts.draw_text(gfx, sx(18), y + sy(64), "into /media/RETROFW/ebooks/", 11, pal.accent, STYLE_BOLD, 230, true);
        } else {
            /* "Continue Reading" Hero Card for first entry */
            int hero_idx = filtered_indices[0];
            bool hero_sel = (lib_sel == 0);
            const LibraryEntry &he = library[hero_idx];
            int hero_h = sy(98);
            int pad_x = sx(12);
            gfx.fill_rounded_rect(pad_x, y, W - 2 * pad_x, hero_h, 10, pal.bg_alt, 255);
            gfx.draw_rounded_border(pad_x, y, W - 2 * pad_x, hero_h, 10, hero_sel ? pal.accent : pal.border, hero_sel ? 255 : 180);
            if (hero_sel) gfx.draw_rounded_border(pad_x + 1, y + 1, W - 2 * pad_x - 2, hero_h - 2, 9, pal.accent, 140);

            draw_cover_thumb(he, sx(20), y + sy(10), sx(56), sy(78), pal);
            int tx = sx(86);
            int tw = W - tx - sx(22);
            fonts.draw_text(gfx, tx, y + sy(10), he.last_opened > 0 ? "CONTINUE READING" : "FEATURED BOOK",
                            9, pal.accent, STYLE_BOLD, 240, true);
            fonts.draw_text(gfx, tx, y + sy(25), he.title, 14, pal.text, STYLE_BOLD, 255, false, tw);
            fonts.draw_text(gfx, tx, y + sy(46), he.author, 11, pal.text_muted, STYLE_ITALIC, 230, false, tw);

            /* Progress bar inside Hero Card */
            int bar_y = y + sy(70);
            int bar_h = std::max(3, sy(5));
            gfx.fill_rounded_rect(tx, bar_y, tw - sx(42), bar_h, 2, pal.border, 160);
            int fill_w = (int)(((float)(tw - sx(42)) * he.progress_pct) / 100.0f);
            if (fill_w > 0) gfx.fill_rounded_rect(tx, bar_y, std::max(4, fill_w), bar_h, 2, pal.accent, 255);
            char pbuf[16];
            std::snprintf(pbuf, sizeof(pbuf), "%d%%", (int)(he.progress_pct + 0.5f));
            fonts.draw_text(gfx, tx + tw - sx(36), bar_y - sy(4), pbuf, 10, pal.text_muted, STYLE_BOLD, 230, true);

            y += hero_h + sy(10);

            /* Remaining Books List */
            int row_h = sy(54);
            int avail_h = H - y - sy(28);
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
                draw_cover_thumb(e, sx(18), ry + sy(5), sx(28), sy(38), pal);

                int ltx = sx(54);
                int ltw = W - ltx - sx(24);
                fonts.draw_text(gfx, ltx, ry + sy(7), e.title, 12, pal.text, STYLE_BOLD, 255, false, ltw);
                fonts.draw_text(gfx, ltx, ry + sy(25), e.author, 10, pal.text_muted, STYLE_REGULAR, 220, true, ltw - sx(44));
                std::snprintf(pbuf, sizeof(pbuf), "%d%%", (int)(e.progress_pct + 0.5f));
                fonts.draw_text(gfx, W - sx(50), ry + sy(25), pbuf, 10, pal.accent, STYLE_BOLD, 230, true);
            }
        }

        /* Subtle Bottom Hints Bar */
        gfx.fill_rect(0, H - sy(22), W, sy(22), pal.bg_alt, 235);
        gfx.draw_hline(0, H - sy(22), W, pal.border, 160);
        fonts.draw_text(gfx, sx(12), H - sy(17), "A: Open   L/R: Shelf   X: Style   Y: Day/Night   Start: Quit",
                        10, pal.text_muted, STYLE_REGULAR, 230, true, W - sx(24));

        if (overlay == OverlayMode::QUICK_DRAWER) {
            render_quick_drawer(frosted);
        }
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
                    if (Gfx::decode_image_bytes(raw, dec)) {
                        it = inline_img_cache.emplace(im.href, std::move(dec)).first;
                    }
                }
            }
            if (it != inline_img_cache.end()) {
                const DecodedImage &img = it->second;
                /* Preserve aspect ratio centered inside box */
                float sx = (float)im.w / (float)std::max(1, img.w);
                float sy = (float)im.h / (float)std::max(1, img.h);
                float sc = std::min(sx, sy);
                int dw = std::max(8, (int)(img.w * sc));
                int dh = std::max(8, (int)(img.h * sc));
                int dx = im.x + (im.w - dw) / 2;
                int dy = im.y + (im.h - dh) / 2;
                gfx.blit_image_scaled(img, dx, dy, dw, dh, pal.is_dark, pal.bg, 4);
            }
        }

        /* Chapter Opener Hairlines & Dividers */
        for (const auto &dv : pg.dividers) {
            gfx.draw_hline(dv.x, dv.y, dv.w, pal.accent, dv.is_chapter_rule ? 160 : 110);
        }

        /* Active TTS Highlight + Dictionary Word Cursor */
        ActiveSpeechHighlight hl = tts.get_active_highlight();
        bool show_hl = hl.active && hl.chapter_idx == cur_chapter;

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

            const int pill_h = sy(wb.h + 5);
            const int ul_y   = wb.y + sy(wb.h + 3);
            if (is_dict_sel) {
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
            if (is_dict_sel) tc = {255, 255, 255};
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
                /* Estimate ~1.1 min per portrait page at calm reading speed */
                int pages_left_ch = std::max(1, (int)pages.size() - cur_page);
                int mins_ch = std::max(1, (pages_left_ch * 11 + 5) / 10);
                uint64_t rem_chars = (uint64_t)((100.0f - book_pct) * (float)book.total_book_chars / 100.0f);
                int mins_book = std::max(mins_ch, (int)(rem_chars / 1150));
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
        if (overlay == OverlayMode::QUICK_DRAWER)      render_quick_drawer(frosted);
        else if (overlay == OverlayMode::BOOK_MENU)    render_book_menu(frosted);
        else if (overlay == OverlayMode::TOC)          render_toc(frosted);
        else if (overlay == OverlayMode::BOOKMARKS)    render_bookmarks(frosted);
        else if (overlay == OverlayMode::SCRUBBER)     render_scrubber(frosted);
        else if (overlay == OverlayMode::FOOTNOTE)     render_footnote(frosted);
        else if (overlay == OverlayMode::DICTIONARY)   render_dictionary_card(frosted);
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

    void render_book_menu(FrostedRegion &fr) {
        const auto &pal = get_theme_palette(cfg.theme);
        const int W = gfx.width();
        const int H = gfx.height();
        int mw = std::min(W - sx(24), sx(288));
        int mh = std::min(H - sy(20), sy(248));
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        setup_frosted_box(fr, mx, my, mw, mh, pal);

        fonts.draw_text(gfx, mx + sx(14), my + sy(10), book.title, 13, pal.text, STYLE_BOLD, 255, false, mw - sx(28));
        gfx.draw_hline(mx + sx(10), my + sy(30), mw - sx(20), pal.border, 150);

        static const char *kItems[] = {
            "Table of Contents",
            "Page Flip Scrubber",
            "Bookmarks",
            "Toggle Bookmark Here",
            "Save Quote / Highlight",
            "Word Dictionary Lookup",
            "Peek Page Footnote",
            "Pocket Audio (Screen Off)",
            "Return to Library",
            "Quit E-Reader+"
        };
        int n = (int)(sizeof(kItems) / sizeof(kItems[0]));
        int row_h = sy(20);
        for (int i = 0; i < n; i++) {
            int ry = my + sy(36) + i * row_h;
            bool sel = (i == menu_sel);
            if (sel) gfx.fill_rounded_rect(mx + sx(8), ry - 1, mw - sx(16), row_h, 6, pal.accent, 230);
            fonts.draw_text(gfx, mx + sx(16), ry + sy(2), kItems[i], 11,
                            sel ? ColorRGB{255,255,255} : pal.text,
                            sel ? STYLE_BOLD : STYLE_REGULAR, 255, true);
        }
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
        fonts.draw_text(gfx, dx + dw - sx(108), dy + sy(12), "D-Pad: Word  B: Close", 9, pal.text_muted, STYLE_REGULAR, 210, true);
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

    void handle_action(Act a) {
        if (a == Act::NONE) return;
        if (a == Act::QUIT) { running = false; return; }

        /* In Pocket Audiobook Mode (screen off), L/R scrub sentences, A pauses, anything else wakes screen */
        if (screen_off_audio) {
            if (a == Act::PAGE_NEXT) { tts.skip_sentences(+1); return; }
            if (a == Act::PAGE_PREV) { tts.skip_sentences(-1); return; }
            if (a == Act::A)         { tts.toggle_pause(); return; }
            wake_from_pocket_audio();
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

        if (screen == ScreenMode::LIBRARY) {
            if (a == Act::UP && !filtered_indices.empty()) {
                lib_sel = (lib_sel + (int)filtered_indices.size() - 1) % (int)filtered_indices.size();
                dirty = true;
            } else if (a == Act::DOWN && !filtered_indices.empty()) {
                lib_sel = (lib_sel + 1) % (int)filtered_indices.size();
                dirty = true;
            } else if (a == Act::PAGE_PREV || a == Act::LEFT) {
                lib_filter = (LibraryFilter)(((int)lib_filter + (int)LibraryFilter::COUNT - 1) % (int)LibraryFilter::COUNT);
                rebuild_library_filter();
                dirty = true;
            } else if (a == Act::PAGE_NEXT || a == Act::RIGHT) {
                lib_filter = (LibraryFilter)(((int)lib_filter + 1) % (int)LibraryFilter::COUNT);
                rebuild_library_filter();
                dirty = true;
            } else if (a == Act::A && !filtered_indices.empty()) {
                open_book(filtered_indices[lib_sel]);
            } else if (a == Act::X) {
                overlay = OverlayMode::QUICK_DRAWER;
                dirty = true;
            } else if (a == Act::Y) {
                toggle_day_night();
            } else if (a == Act::START || a == Act::B) {
                running = false;
            }
            return;
        }

        /* Reader Overlays */
        if (overlay == OverlayMode::BOOK_MENU) {
            const int n = 10;
            if (a == Act::UP)   { menu_sel = (menu_sel + n - 1) % n; dirty = true; return; }
            if (a == Act::DOWN) { menu_sel = (menu_sel + 1) % n; dirty = true; return; }
            if (a == Act::B || a == Act::START) { overlay = OverlayMode::NONE; dirty = true; return; }
            if (a == Act::A) {
                overlay = OverlayMode::NONE;
                switch (menu_sel) {
                    case 0: toc_sel = cur_chapter; overlay = OverlayMode::TOC; break;
                    case 1:
                        has_return_crumb = true;
                        crumb_chapter = cur_chapter;
                        crumb_offset  = current_offset();
                        overlay = OverlayMode::SCRUBBER;
                        break;
                    case 2: bm_sel = 0; overlay = OverlayMode::BOOKMARKS; break;
                    case 3: toggle_bookmark(); break;
                    case 4: save_current_quote(); break;
                    case 5: dict_word_idx = 0; overlay = OverlayMode::DICTIONARY; break;
                    case 6: {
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
                    case 7: enter_pocket_audiobook_mode(); break;
                    case 8:
                        tts.stop();
                        persist_active_book();
                        screen = ScreenMode::LIBRARY;
                        lib.scan_library(library);
                        rebuild_library_filter();
                        break;
                    case 9: running = false; break;
                }
                dirty = true;
            }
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
        tts.init(lib.voice_dir(), assets_dir + "/tts", lib.pron_path(), lib.data_dir() + "/tts_cache");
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

        while (running) {
            SDL_Event ev;
            bool active_loop = anim_active || tts.is_playing() || !toast_msg.empty() || (prebuf_due_ms != 0);
            uint32_t wait_ms = anim_active ? 16U : 60U;
            bool got_ev = active_loop ? (SDL_WaitEventTimeout(&ev, wait_ms) != 0) : (SDL_WaitEvent(&ev) != 0);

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

            if (dirty && !screen_off_audio) {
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
