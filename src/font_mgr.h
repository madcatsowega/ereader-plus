#pragma once

#include "gfx.h"
#include "types.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ereader {

struct FontFamilyInfo {
    std::string name;
    std::string path_regular;
    std::string path_italic;
    std::string path_bold;
    std::string path_bold_italic;
};

struct GlyphBitmap {
    int width   = 0;
    int height  = 0;
    int left    = 0;
    int top     = 0;
    int advance = 0;
    std::vector<uint8_t> alpha;
};

class FontManager {
public:
    FontManager();
    ~FontManager();

    bool init(const std::string &bundled_fonts_dir, const std::string &user_fonts_dir);
    void shutdown();

    void set_orientation(Orientation orient);
    int  family_count() const { return (int)families_.size(); }
    const char *family_name(int idx) const;

    /* Select active font family (0..family_count-1) */
    bool select_family(int idx);
    int  active_family() const { return active_family_idx_; }

    /* Measure UTF-8 string width in logical pixels */
    int measure_text(const std::string &utf8, int size_pt, uint8_t style = STYLE_REGULAR, bool ui_font = false);
    int line_height(int size_pt, int spacing_pct = 138, bool ui_font = false);
    int ascender(int size_pt, bool ui_font = false);

    /* Render UTF-8 text at baseline-top (x, y) onto Gfx canvas; returns x advance */
    int draw_text(Gfx &gfx, int x, int y, const std::string &utf8,
                  int size_pt, ColorRGB color, uint8_t style = STYLE_REGULAR,
                  uint8_t opacity = 255, bool ui_font = false, int max_w = 0);

    /* Decode next UTF-8 codepoint */
    static uint32_t next_utf8(const char *&p, const char *end);

private:
    struct Impl;
    Impl *impl_ = nullptr;

    std::vector<FontFamilyInfo> families_;
    int active_family_idx_ = 0;
    int ui_family_idx_     = 0;
    Orientation orient_    = Orientation::PORTRAIT_90;

    void clear_cache();
    const GlyphBitmap *get_glyph(int family_idx, uint8_t style, int size_pt, uint32_t cp);
};

} /* namespace ereader */
