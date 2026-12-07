#pragma once

#include "types.h"
#include <cstdint>
#include <string>
#include <vector>

namespace ereader {

/*
 * Dual-backend renderer:
 *  - RETROFW: Native 480x320 SDL2 + Vivante GC200 2D GPU (9-tap Gaussian frosted
 *             glass, hardware BLEND_MOD blue-light warmth + 4x4 Bayer dithering,
 *             smooth page-turn transitions, direct /dev/fb0 backbuffer flip).
 *  - HOST:    SDL2 desktop window (scaled 2x) with matching visual effects.
 *
 * Logical canvas automatically adjusts for orientation:
 *  - LANDSCAPE_0:  480 x 320
 *  - PORTRAIT_90:  320 x 480
 *  - PORTRAIT_270: 320 x 480
 */

struct FrostedRegion {
    int x = 0, y = 0, w = 0, h = 0;
    ColorRGB tint{24, 26, 32};
    uint8_t  tint_alpha = 200;
    bool     active = false;
};

struct DecodedImage {
    int w = 0, h = 0;
    std::vector<uint32_t> argb; /* 0xAARRGGBB */
};

class Gfx {
public:
    Gfx();
    ~Gfx();

    bool init(Orientation orient);
    void shutdown();

    void set_orientation(Orientation orient);
    Orientation orientation() const { return orient_; }
    int width()  const { return logical_w_; }
    int height() const { return logical_h_; }
    bool is_gc200() const { return has_gc200_; }

    /* Begin / present frame */
    void clear(ColorRGB c, bool subtle_paper_grain = false, bool is_dark = false);
    void set_warmth(int warmth_pct) { warmth_pct_ = warmth_pct; }

    /* Capture current canvas into previous-page snapshot for smooth slide/fade transition */
    void capture_prev_page();
    void present(const FrostedRegion *frosted = nullptr,
                 float transition_t = 1.0f,
                 int transition_dir = 0);

    /* Direct logical canvas pixel access (0xFFRRGGBB) */
    uint32_t *pixels() { return canvas_.data(); }
    int stride_px() const { return logical_w_; }

    /* Crisp drawing primitives in logical canvas coordinates */
    void blend_pixel(int x, int y, ColorRGB c, uint8_t alpha);
    void fill_rect(int x, int y, int w, int h, ColorRGB c, uint8_t alpha = 255);
    void fill_rounded_rect(int x, int y, int w, int h, int radius, ColorRGB c, uint8_t alpha = 255);
    void draw_frosted_panel(int x, int y, int w, int h, int radius, ColorRGB tint, uint8_t tint_alpha, ColorRGB border);
    void draw_rounded_border(int x, int y, int w, int h, int radius, ColorRGB c, uint8_t alpha = 255);
    void draw_hline(int x, int y, int w, ColorRGB c, uint8_t alpha = 255);
    void draw_vline(int x, int y, int h, ColorRGB c, uint8_t alpha = 255);
    void draw_bookmark_ribbon(int x, int y, int w, int h, ColorRGB c);
    void draw_battery_icon(int x, int y, int pct, ColorRGB fg, ColorRGB accent, int w = 18, int h = 10);

    /* Image decoding (PNG/JPEG via SDL2_image) & scaled blit with Night/Sepia safety */
    static bool decode_image_bytes(const std::vector<uint8_t> &bytes, DecodedImage &out, int max_dim = 0);
    void blit_image_scaled(const DecodedImage &img, int dx, int dy, int dw, int dh,
                           bool night_dim, ColorRGB paper_tint, int radius = 0);

    /* Auto-generated minimalist cloth cover for coverless books */
    void draw_cloth_cover_bg(int x, int y, int w, int h, const std::string &title_seed);

    /* Hardware platform helpers (RS-97 Plus /proc/jz/backlight & /proc/jz/battery) */
    static void set_backlight(int pct); /* 0 = Kernel+ true PWM-off, 1..100 = brightness */
    static int  get_battery_percent();  /* -1 = AC/charging, 0..100 = Li-ion % */

private:
    void compute_warmth_rgb(int warmth_pct, uint8_t &rm, uint8_t &gm, uint8_t &bm) const;
    void rotate_to_hw_rgb565(const std::vector<uint32_t> &src, uint16_t *dst_rgb565, int dst_stride_bytes) const;
    void rotate_rect_to_hw(int lx, int ly, int lw, int lh, int &hx, int &hy, int &hw, int &hh) const;

    Orientation orient_ = Orientation::PORTRAIT_90;
    int logical_w_ = 320;
    int logical_h_ = 480;
    int warmth_pct_ = 15;
    bool has_gc200_ = false;

    std::vector<uint32_t> canvas_;     /* Logical XRGB8888 (480x320 or 320x480) */
    std::vector<uint32_t> prev_page_;  /* Previous page snapshot for slide transitions */

    struct Impl;
    Impl *impl_ = nullptr;
};

} /* namespace ereader */
