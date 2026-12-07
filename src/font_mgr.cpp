#include "font_mgr.h"

#include <ft2build.h>
#include FT_FREETYPE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <dirent.h>
#include <sys/stat.h>

namespace ereader {

namespace {

/* Exact native 320x480 IPS DPI (2:1 physical pixels, ZERO IPU scaling!):
 *   LANDSCAPE_0 (320x480): h_dpi=54, v_dpi=108  (1:2 ratio -> 100% square glyphs!)
 *   PORTRAIT_90/270 (480x320): h_dpi=108, v_dpi=54 (2:1 ratio -> 100% square glyphs!) */
inline void get_optical_dpi(Orientation orient, FT_UInt &h_dpi, FT_UInt &v_dpi) {
#ifdef RETROFW
    if (orient == Orientation::LANDSCAPE_0) { h_dpi = 54;  v_dpi = 108; }
    else                                    { h_dpi = 108; v_dpi = 54;  }
#else
    (void)orient;
    h_dpi = 72; v_dpi = 72;
#endif
}

/* Perceptual gamma ink-contrast LUTs: compensates for linear sRGB alpha blending
 * so dark serif stems on warm/white paper stay crisp and ink-black (Kindle-style)! */
struct InkContrastLuts {
    uint8_t dark_ink[256];
    uint8_t light_ink[256];
    InkContrastLuts() {
        for (int i = 0; i < 256; i++) {
            double a = (double)i / 255.0;
            int d = (int)std::lround(255.0 * std::pow(a, 0.72));
            int l = (int)std::lround(255.0 * std::pow(a, 0.92));
            dark_ink[i]  = (uint8_t)std::max(0, std::min(255, d));
            light_ink[i] = (uint8_t)std::max(0, std::min(255, l));
        }
    }
};

const InkContrastLuts &ink_luts() { static InkContrastLuts luts; return luts; }

} // namespace

struct GlyphKey {
    uint64_t key;
    bool operator==(const GlyphKey &o) const { return key == o.key; }
};
struct GlyphKeyHash {
    size_t operator()(const GlyphKey &k) const { return (size_t)k.key; }
};

struct FaceSlot {
    FT_Face reg = nullptr;
    FT_Face ita = nullptr;
    FT_Face bld = nullptr;
    FT_Face bi  = nullptr;
};

struct FontManager::Impl {
    FT_Library ft = nullptr;
    std::vector<FaceSlot> faces;
    std::unordered_map<GlyphKey, GlyphBitmap, GlyphKeyHash> cache;
};

FontManager::FontManager() : impl_(new Impl()) {}
FontManager::~FontManager() { shutdown(); delete impl_; }

static bool file_exists(const std::string &p) {
    struct stat st{};
    return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static std::string first_existing(const std::vector<std::string> &cands) {
    for (const auto &c : cands) {
        if (file_exists(c)) return c;
    }
    return "";
}

bool FontManager::init(const std::string &bundled_dir, const std::string &user_dir) {
    if (FT_Init_FreeType(&impl_->ft) != 0) {
        std::fprintf(stderr, "FT_Init_FreeType failed\n");
        return false;
    }

    auto add_builtin = [&](const char *name,
                           const std::vector<std::string> &reg,
                           const std::vector<std::string> &ita,
                           const std::vector<std::string> &bld,
                           const std::vector<std::string> &bi) {
        std::string rp = first_existing(reg);
        if (rp.empty()) return;
        FontFamilyInfo fi;
        fi.name             = name;
        fi.path_regular     = rp;
        fi.path_italic      = first_existing(ita);
        fi.path_bold        = first_existing(bld);
        fi.path_bold_italic = first_existing(bi);
        families_.push_back(std::move(fi));
    };

    /* 1. Linux Libertine (Classic Literary Book Serif — full 4-style family!) */
    add_builtin("Libertine Serif",
        { bundled_dir + "/LinLibertine_R.otf",  "/usr/share/fonts/opentype/linux-libertine/LinLibertine_R.otf" },
        { bundled_dir + "/LinLibertine_RI.otf", "/usr/share/fonts/opentype/linux-libertine/LinLibertine_RI.otf" },
        { bundled_dir + "/LinLibertine_RB.otf", "/usr/share/fonts/opentype/linux-libertine/LinLibertine_RB.otf" },
        { bundled_dir + "/LinLibertine_RBI.otf","/usr/share/fonts/opentype/linux-libertine/LinLibertine_RBI.otf" });

    /* 2. Linux Biolinum (Clean Humanist Sans — super legible!) */
    add_builtin("Biolinum Sans",
        { bundled_dir + "/LinBiolinum_R.otf",  "/usr/share/fonts/opentype/linux-libertine/LinBiolinum_R.otf" },
        { bundled_dir + "/LinBiolinum_RI.otf", "/usr/share/fonts/opentype/linux-libertine/LinBiolinum_RI.otf" },
        { bundled_dir + "/LinBiolinum_RB.otf", "/usr/share/fonts/opentype/linux-libertine/LinBiolinum_RB.otf" },
        {});

    /* 3. DejaVu Serif (High-contrast crisp book serif) */
    add_builtin("DejaVu Serif",
        { bundled_dir + "/DejaVuSerif.ttf",           "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf" },
        { bundled_dir + "/DejaVuSerif-Italic.ttf",    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf" },
        { bundled_dir + "/DejaVuSerif-Bold.ttf",      "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" },
        { bundled_dir + "/DejaVuSerif-BoldItalic.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf" });

    /* 4. Liberation Sans (Modern crisp UI & clean reading sans) */
    add_builtin("Liberation Sans",
        { bundled_dir + "/LiberationSans-Regular.ttf",    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf" },
        { bundled_dir + "/LiberationSans-Italic.ttf",     "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf" },
        { bundled_dir + "/LiberationSans-Bold.ttf",       "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" },
        { bundled_dir + "/LiberationSans-BoldItalic.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf" });

    /* 5. DejaVu Mono (Technical / code reading) */
    add_builtin("DejaVu Mono",
        { bundled_dir + "/DejaVuSansMono.ttf",      "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf" },
        {},
        { bundled_dir + "/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" },
        {});

    /* Scan optional custom user fonts directory */
    if (!user_dir.empty()) {
        if (DIR *d = opendir(user_dir.c_str())) {
            while (struct dirent *ent = readdir(d)) {
                std::string fn = ent->d_name;
                if (fn.size() < 5) continue;
                std::string ext = fn.substr(fn.size() - 4);
                if (ext == ".ttf" || ext == ".otf" || ext == ".TTF" || ext == ".OTF") {
                    FontFamilyInfo fi;
                    fi.name = fn.substr(0, fn.size() - 4);
                    fi.path_regular = user_dir + "/" + fn;
                    families_.push_back(std::move(fi));
                }
            }
            closedir(d);
        }
    }

    if (families_.empty()) {
        std::fprintf(stderr, "FontManager: no fonts found!\n");
        return false;
    }

    impl_->faces.resize(families_.size());
    for (size_t i = 0; i < families_.size(); i++) {
        auto load_face = [&](const std::string &p, FT_Face &dst) {
            if (!p.empty()) FT_New_Face(impl_->ft, p.c_str(), 0, &dst);
        };
        load_face(families_[i].path_regular,     impl_->faces[i].reg);
        load_face(families_[i].path_italic,      impl_->faces[i].ita);
        load_face(families_[i].path_bold,        impl_->faces[i].bld);
        load_face(families_[i].path_bold_italic, impl_->faces[i].bi);
    }

    /* Prefer clean Sans for UI chrome */
    ui_family_idx_ = 0;
    for (size_t i = 0; i < families_.size(); i++) {
        if (families_[i].name.find("Liberation") != std::string::npos ||
            families_[i].name.find("Biolinum") != std::string::npos) {
            ui_family_idx_ = (int)i;
            break;
        }
    }
    active_family_idx_ = 0;
    return true;
}

void FontManager::shutdown() {
    clear_cache();
    if (impl_->ft) {
        for (auto &fs : impl_->faces) {
            if (fs.reg) FT_Done_Face(fs.reg);
            if (fs.ita) FT_Done_Face(fs.ita);
            if (fs.bld) FT_Done_Face(fs.bld);
            if (fs.bi)  FT_Done_Face(fs.bi);
        }
        impl_->faces.clear();
        FT_Done_FreeType(impl_->ft);
        impl_->ft = nullptr;
    }
}

void FontManager::clear_cache() {
    impl_->cache.clear();
}

void FontManager::set_orientation(Orientation orient) {
    if (orient_ != orient) {
        orient_ = orient;
        clear_cache(); /* Re-rasterize with exact optical 9:8 / 8:9 aspect DPI */
    }
}

const char *FontManager::family_name(int idx) const {
    if (idx < 0 || idx >= (int)families_.size()) return "Default";
    return families_[idx].name.c_str();
}

bool FontManager::select_family(int idx) {
    if (families_.empty()) return false;
    active_family_idx_ = std::max(0, std::min((int)families_.size() - 1, idx));
    return true;
}

uint32_t FontManager::next_utf8(const char *&p, const char *end) {
    if (p >= end) return 0;
    unsigned char c = (unsigned char)*p++;
    if (c < 0x80) return c;
    if ((c & 0xE0) == 0xC0 && p < end) {
        uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)*p++ & 0x3F);
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && p + 1 < end) {
        uint32_t cp = ((uint32_t)(c & 0x0F) << 12) |
                      (((unsigned char)p[0] & 0x3F) << 6) |
                      ((unsigned char)p[1] & 0x3F);
        p += 2;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && p + 2 < end) {
        uint32_t cp = ((uint32_t)(c & 0x07) << 18) |
                      (((unsigned char)p[0] & 0x3F) << 12) |
                      (((unsigned char)p[1] & 0x3F) << 6) |
                      ((unsigned char)p[2] & 0x3F);
        p += 3;
        return cp;
    }
    return '?';
}

const GlyphBitmap *FontManager::get_glyph(int family_idx, uint8_t style, int size_pt, uint32_t cp) {
    if (family_idx < 0 || family_idx >= (int)impl_->faces.size()) family_idx = 0;
    uint8_t s = style & (STYLE_ITALIC | STYLE_BOLD);
    uint64_t raw_key = ((uint64_t)(family_idx & 0x3F) << 44) |
                       ((uint64_t)(s & 0x03) << 40) |
                       ((uint64_t)(size_pt & 0xFF) << 32) |
                       (uint64_t)cp;
    GlyphKey gk{raw_key};
    auto it = impl_->cache.find(gk);
    if (it != impl_->cache.end()) return &it->second;

    if (impl_->cache.size() > 2400) {
        impl_->cache.clear(); /* Keep glyph cache compact in RAM */
    }

    const FaceSlot &fs = impl_->faces[family_idx];
    FT_Face face = fs.reg;
    if ((s == (STYLE_ITALIC | STYLE_BOLD)) && fs.bi) face = fs.bi;
    else if ((s & STYLE_BOLD) && fs.bld) face = fs.bld;
    else if ((s & STYLE_ITALIC) && fs.ita) face = fs.ita;
    if (!face) return nullptr;

    FT_UInt h_dpi = 72, v_dpi = 72;
    get_optical_dpi(orient_, h_dpi, v_dpi);
    FT_Set_Char_Size(face, 0, (FT_F26Dot6)(size_pt * 64), h_dpi, v_dpi);

    if (FT_Load_Char(face, cp, FT_LOAD_RENDER | FT_LOAD_TARGET_NORMAL) != 0) {
        return nullptr;
    }

    FT_GlyphSlot g = face->glyph;
    GlyphBitmap bmp;
    bmp.width   = (int)g->bitmap.width;
    bmp.height  = (int)g->bitmap.rows;
    bmp.left    = g->bitmap_left;
    bmp.top     = g->bitmap_top;
    bmp.advance = (int)((g->advance.x + 32) >> 6);
    bmp.alpha.resize((size_t)(bmp.width * bmp.height));
    for (int y = 0; y < bmp.height; y++) {
        const uint8_t *src = g->bitmap.buffer + y * g->bitmap.pitch;
        for (int x = 0; x < bmp.width; x++) {
            bmp.alpha[y * bmp.width + x] = src[x];
        }
    }
    auto res = impl_->cache.emplace(gk, std::move(bmp));
    return &res.first->second;
}

int FontManager::ascender(int size_pt, bool ui_font) {
    int fidx = ui_font ? ui_family_idx_ : active_family_idx_;
    FT_UInt h_dpi = 72, v_dpi = 72;
    get_optical_dpi(orient_, h_dpi, v_dpi);
    if (fidx < 0 || fidx >= (int)impl_->faces.size() || !impl_->faces[fidx].reg) {
        return (int)((size_pt * (int)v_dpi + 36) / 72);
    }
    FT_Face face = impl_->faces[fidx].reg;
    FT_Set_Char_Size(face, 0, (FT_F26Dot6)(size_pt * 64), h_dpi, v_dpi);
    return (int)((face->size->metrics.ascender + 32) >> 6);
}

int FontManager::line_height(int size_pt, int spacing_pct, bool ui_font) {
    FT_UInt h_dpi = 72, v_dpi = 72;
    get_optical_dpi(orient_, h_dpi, v_dpi);
    int scaled_pt = std::max(6, (size_pt * (int)v_dpi + 36) / 72);
    int base = scaled_pt;
    int fidx = ui_font ? ui_family_idx_ : active_family_idx_;
    if (fidx >= 0 && fidx < (int)impl_->faces.size() && impl_->faces[fidx].reg) {
        FT_Face face = impl_->faces[fidx].reg;
        FT_Set_Char_Size(face, 0, (FT_F26Dot6)(size_pt * 64), h_dpi, v_dpi);
        int h = (int)((face->size->metrics.height + 32) >> 6);
        if (h > 4) base = h;
    }
    return std::max(scaled_pt + 2, (base * spacing_pct) / 100);
}

int FontManager::measure_text(const std::string &utf8, int size_pt, uint8_t style, bool ui_font) {
    int fidx = ui_font ? ui_family_idx_ : active_family_idx_;
    int w = 0;
    const char *p = utf8.data();
    const char *end = p + utf8.size();
    while (p < end) {
        uint32_t cp = next_utf8(p, end);
        const GlyphBitmap *g = get_glyph(fidx, style, size_pt, cp);
        if (g) w += g->advance;
    }
    return w;
}

int FontManager::draw_text(Gfx &gfx, int x, int y, const std::string &utf8,
                           int size_pt, ColorRGB color, uint8_t style,
                           uint8_t opacity, bool ui_font, int max_w) {
    int fidx = ui_font ? ui_family_idx_ : active_family_idx_;
    int base_y = y + ascender(size_pt, ui_font);
    int cx = x;
    int ell_w = (max_w > 0) ? measure_text("...", size_pt, style, ui_font) : 0;

    const InkContrastLuts &luts = ink_luts();
    const int luma = ((int)color.r * 77 + (int)color.g * 150 + (int)color.b * 29) >> 8;
    const uint8_t *gamma_lut = (luma < 128) ? luts.dark_ink : luts.light_ink;

    const char *p = utf8.data();
    const char *end = p + utf8.size();
    while (p < end) {
        uint32_t cp = next_utf8(p, end);
        const GlyphBitmap *g = get_glyph(fidx, style, size_pt, cp);
        if (!g) continue;

        if (max_w > 0 && (cx - x) + g->advance > max_w - ell_w && p < end) {
            draw_text(gfx, cx, y, "...", size_pt, color, style, opacity, ui_font, 0);
            return max_w;
        }

        int gx = cx + g->left;
        int gy = base_y - g->top;
        for (int row = 0; row < g->height; row++) {
            int dy = gy + row;
            if (dy < 0 || dy >= gfx.height()) continue;
            const uint8_t *arow = g->alpha.data() + row * g->width;
            for (int col = 0; col < g->width; col++) {
                uint8_t a = gamma_lut[arow[col]];
                if (a == 0) continue;
                if (opacity < 255) a = (uint8_t)(((uint32_t)a * opacity) >> 8);
                gfx.blend_pixel(gx + col, dy, color, a);
            }
        }
        cx += g->advance;
    }
    return cx - x;
}

} /* namespace ereader */
