#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace ereader {

/* =========================================================================
 * Display Orientation & Color Themes
 * ========================================================================= */

enum class Orientation : int {
    LANDSCAPE_0   = 0,  /* 480x320 wide handheld (4:3 physical) */
    PORTRAIT_90   = 1,  /* 320x480 tall paperback (90 deg CW, L/R on side) */
    PORTRAIT_270  = 2   /* 320x480 tall paperback (270 deg CCW, flipped hand) */
};

enum class ThemeId : int {
    DAY_PAPER   = 0,    /* Warm Paper (default daylight) */
    PURE_PAPER  = 1,    /* Pure Crisp White */
    SEPIA       = 2,    /* Vintage Parchment */
    NIGHT_SLATE = 3,    /* Low-Glare Slate Dark */
    NIGHT_BLACK = 4,    /* True Black Bedtime */
    SAGE_CALM   = 5,    /* Soft Muted Sage */
    COUNT       = 6
};

struct ColorRGB {
    uint8_t r, g, b;
};

struct ThemePalette {
    const char *name;
    bool is_dark;
    ColorRGB bg;
    ColorRGB bg_alt;        /* Cards / drawers / subtle surface */
    ColorRGB text;
    ColorRGB text_muted;    /* Footer / metadata */
    ColorRGB accent;        /* Progress bar / active controls */
    ColorRGB highlight_bg;  /* Word karaoke highlight pill */
    ColorRGB highlight_fg;  /* Word karaoke text */
    ColorRGB border;
    ColorRGB ribbon;        /* Bookmark corner ribbon */
};

inline const ThemePalette &get_theme_palette(ThemeId id) {
    static const ThemePalette kThemes[(int)ThemeId::COUNT] = {
        /* DAY_PAPER */
        { "Warm Paper", false,
          {248, 244, 236}, {238, 232, 221}, {32, 30, 27}, {118, 111, 100},
          {52, 108, 168},  {219, 234, 250}, {20, 44, 78}, {214, 206, 193}, {198, 72, 62} },
        /* PURE_PAPER */
        { "Pure White", false,
          {255, 255, 255}, {242, 244, 247}, {18, 18, 20}, {110, 115, 124},
          {37, 99, 235},   {219, 234, 254}, {18, 38, 84}, {220, 224, 230}, {212, 64, 58} },
        /* SEPIA */
        { "Sepia", false,
          {242, 229, 206}, {230, 214, 188}, {58, 42, 28}, {124, 101, 78},
          {164, 92, 46},   {236, 208, 166}, {56, 32, 14}, {206, 188, 160}, {176, 68, 44} },
        /* NIGHT_SLATE */
        { "Slate Dark", true,
          {22, 25, 31},    {32, 37, 46},    {216, 222, 233}, {132, 142, 160},
          {106, 169, 255}, {44, 70, 108},   {242, 246, 255}, {50, 58, 72},  {224, 108, 96} },
        /* NIGHT_BLACK */
        { "True Black", true,
          {8, 8, 10},      {20, 21, 25},    {184, 190, 200}, {108, 114, 126},
          {212, 155, 84},  {68, 50, 28},    {246, 224, 188}, {38, 40, 46},  {208, 118, 74} },
        /* SAGE_CALM */
        { "Sage Calm", false,
          {232, 239, 230}, {218, 229, 216}, {30, 44, 33}, {102, 120, 106},
          {58, 122, 82},   {196, 222, 202}, {20, 52, 32}, {192, 206, 190}, {182, 82, 66} },
    };
    int idx = (int)id;
    if (idx < 0 || idx >= (int)ThemeId::COUNT) idx = 0;
    return kThemes[idx];
}

/* =========================================================================
 * Reader Settings & Persistent Configuration
 * ========================================================================= */

enum class FooterMode : int {
    TIME_LEFT  = 0,   /* "12m left in ch • 3h 40m book" */
    PAGE_NUM   = 1,   /* "Page 4 / 18 • 24%" */
    PERCENT    = 2,   /* "24.6% • Ch 3/14" */
    ZEN_HIDDEN = 3,   /* Nothing on screen except words */
    COUNT      = 4
};

struct ReaderConfig {
    ThemeId     theme            = ThemeId::DAY_PAPER;
    ThemeId     last_day_theme   = ThemeId::DAY_PAPER;
    ThemeId     last_night_theme = ThemeId::NIGHT_SLATE;
    int         warmth_pct       = 15;    /* 0 (6500K neutral) .. 100 (2500K candlelight) */
    int         brightness_pct   = 65;    /* 1..100 (/proc/jz/backlight) */
    int         font_index       = 0;     /* Index into loaded font families */
    int         font_size_pt     = 17;    /* 14..26 pt */
    int         line_spacing_pct = 138;   /* 120, 138, 158 */
    int         margin_px        = 18;    /* 10 (narrow), 18 (medium), 28 (wide) */
    bool        justified        = true;
    bool        hyphenate        = true;
    bool        paper_grain      = true;
    bool        page_anim        = true;
    Orientation orientation      = Orientation::LANDSCAPE_0;
    bool        swap_lr_portrait = false;
    FooterMode  footer_mode      = FooterMode::TIME_LEFT;
    bool        instant_resume   = false;

    /* TTS settings */
    int         tts_voice_idx      = 0;     /* 0..7=Kokoro Nano US/UK, 8..9=Micro-Voca */
    int         tts_speed_pct      = 100;   /* 75..200 (%) */
    bool        tts_word_hl        = true;  /* Word-by-word karaoke highlight */
    int         tts_sleep_min      = 0;     /* 0=Off, 15, 30, 60, -1=End of Chapter */
    bool        tts_idle_prebuffer = true;  /* Quietly pre-cache current page while reading */

    /* Library view & sorting */
    bool        lib_grid_view      = true;  /* true=Cover-Art Shelf Grid, false=List View */
    int         lib_sort_mode      = 0;     /* 0=Recent, 1=Title, 2=Author, 3=Progress */
};

/* =========================================================================
 * Book Document Model
 * ========================================================================= */

enum class BookFormat : int {
    UNKNOWN = 0,
    EPUB,
    TXT,
    MARKDOWN,
    FB2,
    HTML,
    MOBI
};

enum StyleFlags : uint8_t {
    STYLE_REGULAR     = 0,
    STYLE_ITALIC      = 1 << 0,
    STYLE_BOLD        = 1 << 1,
    STYLE_MONOSPACE   = 1 << 2,
    STYLE_FOOTNOTE    = 1 << 3
};

enum class ParaKind : uint8_t {
    NORMAL = 0,
    CHAPTER_TITLE,
    HEADING,
    BLOCKQUOTE,
    SCENE_BREAK,
    IMAGE
};

struct TextSpan {
    uint32_t offset = 0;       /* Byte offset inside Paragraph::text */
    uint32_t length = 0;       /* Byte length */
    uint8_t  style  = STYLE_REGULAR;
    std::string footnote_id;   /* Non-empty if STYLE_FOOTNOTE */
};

struct Paragraph {
    ParaKind kind = ParaKind::NORMAL;
    std::string text;          /* Clean UTF-8 text */
    std::vector<TextSpan> spans;
    std::string image_href;    /* For ParaKind::IMAGE */
    uint32_t chapter_byte_offset = 0; /* Monotonic offset within chapter */
};

struct Chapter {
    std::string title;
    std::string href;
    std::vector<Paragraph> paragraphs;
    uint32_t total_chars = 0;
    bool loaded = false;
};

struct Bookmark {
    int chapter_idx = 0;
    uint32_t byte_offset = 0;
    std::string label;
    std::string excerpt;
};

struct Highlight {
    std::string book_id;
    std::string book_title;
    int         chapter_idx = 0;
    std::string chapter_title;
    uint32_t    start_offset = 0;
    uint32_t    end_offset   = 0;
    std::string text;
    uint64_t    created_at   = 0;
};

struct Book {
    std::string path;
    std::string id;            /* Stable hash/slug for save state */
    BookFormat  format = BookFormat::UNKNOWN;
    std::string title;
    std::string author;
    std::string language;
    std::string cover_href;
    std::vector<uint8_t> cover_bytes; /* Raw encoded PNG/JPEG if embedded */

    std::vector<Chapter> chapters;
    std::unordered_map<std::string, std::string> footnotes; /* id -> plain text */
    uint32_t total_book_chars = 0;
};

/* =========================================================================
 * Rendered Page & Word-Level Bounding Boxes (TTS Karaoke + Dictionary)
 * ========================================================================= */

struct WordBox {
    int      chapter_idx = 0;
    int      para_idx    = 0;
    uint32_t byte_offset = 0;  /* Offset inside chapter */
    uint16_t byte_len    = 0;
    int16_t  x = 0, y = 0, w = 0, h = 0;
    uint8_t  style = STYLE_REGULAR;
    std::string display_text;  /* May end with '-' if hyphenated */
    std::string clean_word;    /* Lowercase alpha word for dictionary */
    std::string footnote_id;   /* Non-empty if footnote ref */
};

struct PageImageBox {
    std::string href;
    int16_t x = 0, y = 0, w = 0, h = 0;
};

struct PageDivider {
    int16_t x = 0, y = 0, w = 0;
    bool is_chapter_rule = false;
};

struct LayoutPage {
    int      chapter_idx  = 0;
    uint32_t start_offset = 0;
    uint32_t end_offset   = 0;
    bool     is_chapter_start = false;
    std::string chapter_heading;
    std::vector<WordBox>      words;
    std::vector<PageImageBox> images;
    std::vector<PageDivider>  dividers;
    std::vector<std::string>  footnote_ids;
};

/* =========================================================================
 * Library Entry (Fast Bookshelf Index)
 * ========================================================================= */

struct LibraryEntry {
    std::string path;
    std::string id;
    BookFormat  format = BookFormat::UNKNOWN;
    std::string title;
    std::string author;
    int         last_chapter = 0;
    uint32_t    last_offset  = 0;
    float       progress_pct = 0.0f;
    uint64_t    last_opened  = 0;
    uint32_t    read_seconds = 0;
    bool        finished     = false;
    bool        has_baked_audio = false;
    std::vector<Bookmark>  bookmarks;
    std::vector<Highlight> highlights;
    std::vector<uint8_t>   cover_bytes;
};

} /* namespace ereader */
