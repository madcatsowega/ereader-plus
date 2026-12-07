#include "gfx.h"

#include <SDL.h>
#include <SDL_image.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifdef RETROFW
#include <libgc200.h>
extern "C" {
int SDL_RetroFW_PrepareBackbuffer(SDL_Window *window,
                                  Uint32 *out_phys,
                                  void **out_virt,
                                  int *out_w,
                                  int *out_h,
                                  int *out_stride);
int SDL_RetroFW_FlipBackbuffer(SDL_Window *window);
}
#endif

namespace ereader {

#ifdef RETROFW
/* True 1:1 native RS-97 Plus Y030XX067A IPS framebuffer (ZERO IPU scaling blur!):
 *   Physical panel is 320 wide x 480 tall (2:1 wide pixels on 4:3 screen).
 *   LANDSCAPE_0  -> 320 x 480 logical (h_dpi=54,  v_dpi=108 -> exact square glyphs!)
 *   PORTRAIT_90/270 -> 480 x 320 logical (h_dpi=108, v_dpi=54 -> exact square glyphs!) */
static constexpr int HW_W = 320;
static constexpr int HW_H = 480;
#else
static constexpr int HW_W = 480;
static constexpr int HW_H = 320;
#endif

static const uint8_t kBayer4x4[4][4] = {
    {  0,  8,  2, 10 },
    { 12,  4, 14,  6 },
    {  3, 11,  1,  9 },
    { 15,  7, 13,  5 }
};

struct Gfx::Impl {
    SDL_Window *win = nullptr;
#ifdef RETROFW
    gc200_ctx_t     *gc = nullptr;
    gc200_surface_t  surf_cur{};     /* 480x320 RGB565 uploaded canvas */
    gc200_surface_t  surf_prev{};    /* 480x320 RGB565 previous page for slide anim */
    gc200_surface_t  surf_comp{};    /* 480x320 RGB565 intermediate composite */
    gc200_surface_t  surf_small{};   /* 80x56 RGB565 frosted downsample */
    gc200_surface_t  surf_blur_h{};  /* 480x56 RGB565 9-tap H-blur scratch */
    gc200_surface_t  surf_white{};   /* 4x4 RGB565 solid white for hardware warmth BLEND_MOD */
#else
    SDL_Renderer *ren = nullptr;
    SDL_Texture  *tex = nullptr;
    std::vector<uint32_t> hw_xrgb;
#endif
};

Gfx::Gfx() : impl_(new Impl()) {}
Gfx::~Gfx() { shutdown(); delete impl_; }

bool Gfx::init(Orientation orient) {
    orient_ = orient;
    logical_w_ = (orient_ == Orientation::LANDSCAPE_0) ? HW_W : HW_H;
    logical_h_ = (orient_ == Orientation::LANDSCAPE_0) ? HW_H : HW_W;
    canvas_.assign((size_t)(logical_w_ * logical_h_), 0xFFF8F4ECU);
    prev_page_.clear();

    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO | SDL_INIT_JOYSTICK) < 0) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return false;
    }
    IMG_Init(IMG_INIT_PNG | IMG_INIT_JPG);
    SDL_ShowCursor(SDL_DISABLE);
    SDL_StopTextInput();
    if (SDL_NumJoysticks() > 0) SDL_JoystickOpen(0);

#ifdef RETROFW
    impl_->win = SDL_CreateWindow("E-Reader+",
                                  SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
                                  HW_W, HW_H, SDL_WINDOW_SHOWN);
    if (!impl_->win) return false;

    impl_->gc = gc200_open();
    if (impl_->gc) {
        bool ok =
            gc200_alloc_surface(impl_->gc, HW_W, HW_H, GC200_FMT_RGB565, 0, &impl_->surf_cur) == 0 &&
            gc200_alloc_surface(impl_->gc, HW_W, HW_H, GC200_FMT_RGB565, 0, &impl_->surf_prev) == 0 &&
            gc200_alloc_surface(impl_->gc, HW_W, HW_H, GC200_FMT_RGB565, 0, &impl_->surf_comp) == 0 &&
            gc200_alloc_surface(impl_->gc, 80,   56,   GC200_FMT_RGB565, 0, &impl_->surf_small) == 0 &&
            gc200_alloc_surface(impl_->gc, HW_W, 56,   GC200_FMT_RGB565, 0, &impl_->surf_blur_h) == 0 &&
            gc200_alloc_surface(impl_->gc, 4,    4,    GC200_FMT_RGB565, 0, &impl_->surf_white) == 0;
        if (ok) {
            std::memset(impl_->surf_white.virt, 0xFF, impl_->surf_white.alloc_size);
            gc200_sync_surface(impl_->gc, &impl_->surf_white, GC200_SYNC_TO_DEVICE);
            has_gc200_ = true;
        } else {
            gc200_close(impl_->gc);
            impl_->gc = nullptr;
        }
    }
#else
    /* Desktop preview: show upright window matching orientation at 2x scale */
    impl_->win = SDL_CreateWindow("E-Reader+ (Host Preview)",
                                  SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                  logical_w_ * 2, logical_h_ * 2, SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE);
    if (!impl_->win) return false;
    impl_->ren = SDL_CreateRenderer(impl_->win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!impl_->ren) impl_->ren = SDL_CreateRenderer(impl_->win, -1, SDL_RENDERER_SOFTWARE);
    SDL_RenderSetLogicalSize(impl_->ren, logical_w_, logical_h_);
    impl_->tex = SDL_CreateTexture(impl_->ren, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING,
                                   logical_w_, logical_h_);
    impl_->hw_xrgb.resize((size_t)(logical_w_ * logical_h_));
#endif
    return true;
}

void Gfx::shutdown() {
#ifdef RETROFW
    if (impl_->gc) {
        gc200_free_surface(impl_->gc, &impl_->surf_white);
        gc200_free_surface(impl_->gc, &impl_->surf_blur_h);
        gc200_free_surface(impl_->gc, &impl_->surf_small);
        gc200_free_surface(impl_->gc, &impl_->surf_comp);
        gc200_free_surface(impl_->gc, &impl_->surf_prev);
        gc200_free_surface(impl_->gc, &impl_->surf_cur);
        gc200_close(impl_->gc);
        impl_->gc = nullptr;
    }
#else
    if (impl_->tex) { SDL_DestroyTexture(impl_->tex); impl_->tex = nullptr; }
    if (impl_->ren) { SDL_DestroyRenderer(impl_->ren); impl_->ren = nullptr; }
#endif
    if (impl_->win) { SDL_DestroyWindow(impl_->win); impl_->win = nullptr; }
    IMG_Quit();
    SDL_Quit();
}

void Gfx::set_orientation(Orientation orient) {
    if (orient_ == orient) return;
    orient_ = orient;
    logical_w_ = (orient_ == Orientation::LANDSCAPE_0) ? HW_W : HW_H;
    logical_h_ = (orient_ == Orientation::LANDSCAPE_0) ? HW_H : HW_W;
    canvas_.assign((size_t)(logical_w_ * logical_h_), 0xFFF8F4ECU);
    prev_page_.clear();

#ifndef RETROFW
    if (impl_->win && impl_->ren) {
        SDL_SetWindowSize(impl_->win, logical_w_ * 2, logical_h_ * 2);
        SDL_RenderSetLogicalSize(impl_->ren, logical_w_, logical_h_);
        if (impl_->tex) SDL_DestroyTexture(impl_->tex);
        impl_->tex = SDL_CreateTexture(impl_->ren, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING,
                                       logical_w_, logical_h_);
        impl_->hw_xrgb.resize((size_t)(logical_w_ * logical_h_));
    }
#endif
}

void Gfx::compute_warmth_rgb(int warmth_pct, uint8_t &rm, uint8_t &gm, uint8_t &bm) const {
    int w = std::max(0, std::min(100, warmth_pct));
    float t = (float)w / 100.0f;
    /* Smooth perceptual color-temperature curve: 6500K (1.0,1.0,1.0) -> 2500K (1.0,0.82,0.52) */
    rm = 255;
    gm = (uint8_t)std::round(255.0f * (1.0f - 0.18f * t));
    bm = (uint8_t)std::round(255.0f * (1.0f - 0.48f * t));
}

void Gfx::clear(ColorRGB c, bool subtle_paper_grain, bool is_dark) {
    uint32_t base = 0xFF000000U | ((uint32_t)c.r << 16) | ((uint32_t)c.g << 8) | c.b;
    if (!subtle_paper_grain || is_dark) {
        std::fill(canvas_.begin(), canvas_.end(), base);
        return;
    }

    /* Whisper-subtle organic paper grain + gentle outer margin vignette */
    const int W = logical_w_;
    const int H = logical_h_;
    for (int y = 0; y < H; y++) {
        uint32_t *row = canvas_.data() + y * W;
        uint32_t hy = (uint32_t)y * 2654435761U;
        int edge_y = std::min(y, H - 1 - y);
        int vig_y = (edge_y < 14) ? (14 - edge_y) / 4 : 0;
        for (int x = 0; x < W; x++) {
            uint32_t h = (hy ^ ((uint32_t)x * 2246822519U)) >> 28;
            int delta = -((int)(h & 1)) - vig_y;
            int edge_x = std::min(x, W - 1 - x);
            if (edge_x < 10) delta -= (10 - edge_x) / 4;
            int r = std::max(0, std::min(255, (int)c.r + delta));
            int g = std::max(0, std::min(255, (int)c.g + delta));
            int b = std::max(0, std::min(255, (int)c.b + delta));
            row[x] = 0xFF000000U | ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
        }
    }
}

void Gfx::capture_prev_page() {
    prev_page_ = canvas_;
#ifdef RETROFW
    if (has_gc200_) {
        rotate_to_hw_rgb565(prev_page_, (uint16_t *)impl_->surf_prev.virt, impl_->surf_prev.stride);
        gc200_sync_surface(impl_->gc, &impl_->surf_prev, GC200_SYNC_TO_DEVICE);
    }
#endif
}

static inline uint16_t pack_rgb565_clean(uint32_t xrgb) {
    /* Zero-speckle nearest-rounded RGB565 for razor-sharp native 1:1 typography */
    uint32_t r = (xrgb >> 16) & 0xFFU;
    uint32_t g = (xrgb >> 8)  & 0xFFU;
    uint32_t b =  xrgb        & 0xFFU;
    r = (r < 252U) ? (r + 4U) : 255U;
    g = (g < 254U) ? (g + 2U) : 255U;
    b = (b < 252U) ? (b + 4U) : 255U;
    return (uint16_t)(((r & 0xF8U) << 8) | ((g & 0xFCU) << 3) | (b >> 3));
}

void Gfx::rotate_to_hw_rgb565(const std::vector<uint32_t> &src, uint16_t *dst_rgb565, int dst_stride_bytes) const {
    const int dst_pitch = dst_stride_bytes / 2;
    if (orient_ == Orientation::LANDSCAPE_0) {
        for (int y = 0; y < HW_H; y++) {
            const uint32_t *srow = src.data() + y * HW_W;
            uint16_t *drow = dst_rgb565 + y * dst_pitch;
            for (int x = 0; x < HW_W; x++) {
                drow[x] = pack_rgb565_clean(srow[x]);
            }
        }
    } else if (orient_ == Orientation::PORTRAIT_90) {
        /* Portrait 90 deg CW: logical (lx: 0..HW_H-1, ly: 0..HW_W-1) -> hw (hx = ly, hy = HW_H - 1 - lx) */
        for (int hy = 0; hy < HW_H; hy++) {
            int lx = (HW_H - 1) - hy;
            uint16_t *drow = dst_rgb565 + hy * dst_pitch;
            for (int hx = 0; hx < HW_W; hx++) {
                drow[hx] = pack_rgb565_clean(src[hx * logical_w_ + lx]);
            }
        }
    } else {
        /* Portrait 270 deg CCW: logical (lx: 0..HW_H-1, ly: 0..HW_W-1) -> hw (hx = HW_W - 1 - ly, hy = lx) */
        for (int hy = 0; hy < HW_H; hy++) {
            int lx = hy;
            uint16_t *drow = dst_rgb565 + hy * dst_pitch;
            for (int hx = 0; hx < HW_W; hx++) {
                int ly = (HW_W - 1) - hx;
                drow[hx] = pack_rgb565_clean(src[ly * logical_w_ + lx]);
            }
        }
    }
}

void Gfx::rotate_rect_to_hw(int lx, int ly, int lw, int lh, int &hx, int &hy, int &hw, int &hh) const {
    if (orient_ == Orientation::LANDSCAPE_0) {
        hx = lx; hy = ly; hw = lw; hh = lh;
    } else if (orient_ == Orientation::PORTRAIT_90) {
        hx = ly;
        hy = HW_H - (lx + lw);
        hw = lh;
        hh = lw;
    } else {
        hx = HW_W - (ly + lh);
        hy = lx;
        hw = lh;
        hh = lw;
    }
    if (hx < 0) { hw += hx; hx = 0; }
    if (hy < 0) { hh += hy; hy = 0; }
    if (hx + hw > HW_W) hw = HW_W - hx;
    if (hy + hh > HW_H) hh = HW_H - hy;
}

void Gfx::present(const FrostedRegion * /*frosted*/, float transition_t, int transition_dir) {
    uint8_t rm, gm, bm;
    compute_warmth_rgb(warmth_pct_, rm, gm, bm);

#ifdef RETROFW
    if (has_gc200_) {
        rotate_to_hw_rgb565(canvas_, (uint16_t *)impl_->surf_cur.virt, impl_->surf_cur.stride);
        gc200_sync_surface(impl_->gc, &impl_->surf_cur, GC200_SYNC_TO_DEVICE);

        Uint32 fb_phys = 0;
        void  *fb_virt = nullptr;
        int fb_w = 0, fb_h = 0, fb_stride = 0;
        if (SDL_RetroFW_PrepareBackbuffer(impl_->win, &fb_phys, &fb_virt, &fb_w, &fb_h, &fb_stride) == 0 &&
            fb_phys != 0) {
            gc200_surface_t fb_surf{};
            gc200_wrap_external(fb_phys, fb_virt, fb_w, fb_h, fb_stride, GC200_FMT_RGB565, &fb_surf);

            gc200_begin(impl_->gc);
            gc200_set_dither(impl_->gc, 0); /* Crisp zero-speckle 1:1 text blit! */

            /* 1) Composite page (with optional eased slide transition) into surf_comp */
            gc200_set_dest(impl_->gc, &impl_->surf_comp);
            gc200_set_clip(impl_->gc, 0, 0, HW_W, HW_H);

            if (transition_t < 0.999f && !prev_page_.empty() && transition_dir != 0) {
                /* Cubic ease-out */
                float inv = 1.0f - transition_t;
                float ease = 1.0f - inv * inv * inv;
                int shift_px = (orient_ == Orientation::LANDSCAPE_0)
                    ? (int)(ease * HW_W) : (int)(ease * HW_H);
                int s = (transition_dir > 0) ? -1 : 1;

                if (orient_ == Orientation::LANDSCAPE_0) {
                    int px_off = s * shift_px;
                    int nx_off = px_off + (transition_dir > 0 ? HW_W : -HW_W);
                    gc200_blit(impl_->gc, &impl_->surf_prev, 0, 0, px_off, 0, HW_W, HW_H, GC200_BLEND_NONE, 255, 0xFFFFFFU);
                    gc200_blit(impl_->gc, &impl_->surf_cur,  0, 0, nx_off, 0, HW_W, HW_H, GC200_BLEND_NONE, 255, 0xFFFFFFU);
                } else {
                    int dir_hw = (orient_ == Orientation::PORTRAIT_90) ? -s : s;
                    int py_off = dir_hw * shift_px;
                    int ny_off = py_off + (dir_hw > 0 ? -HW_H : HW_H);
                    gc200_blit(impl_->gc, &impl_->surf_prev, 0, 0, 0, py_off, HW_W, HW_H, GC200_BLEND_NONE, 255, 0xFFFFFFU);
                    gc200_blit(impl_->gc, &impl_->surf_cur,  0, 0, 0, ny_off, HW_W, HW_H, GC200_BLEND_NONE, 255, 0xFFFFFFU);
                }
            } else {
                gc200_blit(impl_->gc, &impl_->surf_cur, 0, 0, 0, 0, HW_W, HW_H, GC200_BLEND_NONE, 255, 0xFFFFFFU);
            }

            /* 2) Copy to /dev/fb0 backbuffer & apply Scaling Blue-Light Warmth via hardware BLEND_MOD! */
            gc200_barrier(impl_->gc);
            gc200_set_dest(impl_->gc, &fb_surf);
            gc200_set_clip(impl_->gc, 0, 0, fb_w, fb_h);
            gc200_blit(impl_->gc, &impl_->surf_comp, 0, 0, 0, 0, HW_W, HW_H, GC200_BLEND_NONE, 255, 0xFFFFFFU);

            if (warmth_pct_ > 0) {
                uint32_t warm_mod = ((uint32_t)rm << 16) | ((uint32_t)gm << 8) | bm;
                gc200_barrier(impl_->gc);
                gc200_set_dither(impl_->gc, 1); /* Smooth dither only on subtle warmth tint */
                gc200_stretch_blit(impl_->gc, &impl_->surf_white, 0, 0, 4, 4,
                                   0, 0, HW_W, HW_H, GC200_BLEND_MOD, 255, warm_mod);
            }

            gc200_flush(impl_->gc);
            SDL_RetroFW_FlipBackbuffer(impl_->win);
            return;
        }
    }
    /* Fallback without GC200 */
    SDL_Surface *surf = SDL_GetWindowSurface(impl_->win);
    if (surf) {
        if (SDL_MUSTLOCK(surf)) SDL_LockSurface(surf);
        rotate_to_hw_rgb565(canvas_, (uint16_t *)surf->pixels, surf->pitch);
        if (SDL_MUSTLOCK(surf)) SDL_UnlockSurface(surf);
        SDL_UpdateWindowSurface(impl_->win);
    }
#else
    /* Host preview: apply slide transition + frosted tint + warmth color-mod */
    const int W = logical_w_;
    const int H = logical_h_;
    if (transition_t < 0.999f && prev_page_.size() == canvas_.size() && transition_dir != 0) {
        float inv = 1.0f - transition_t;
        float ease = 1.0f - inv * inv * inv;
        int shift = (int)(ease * W);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                uint32_t p;
                if (transition_dir > 0) {
                    int sx = x + shift;
                    p = (sx < W) ? prev_page_[y * W + sx] : canvas_[y * W + (sx - W)];
                } else {
                    int sx = x - shift;
                    p = (sx >= 0) ? prev_page_[y * W + sx] : canvas_[y * W + (sx + W)];
                }
                impl_->hw_xrgb[y * W + x] = p;
            }
        }
    } else {
        impl_->hw_xrgb = canvas_;
    }

    if (warmth_pct_ > 0) {
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                uint32_t p = impl_->hw_xrgb[y * W + x];
                uint32_t r = (((p >> 16) & 0xFF) * rm) >> 8;
                uint32_t g = (((p >> 8)  & 0xFF) * gm) >> 8;
                uint32_t b = ((p & 0xFF) * bm) >> 8;
                impl_->hw_xrgb[y * W + x] = 0xFF000000U | (r << 16) | (g << 8) | b;
            }
        }
    }

    SDL_UpdateTexture(impl_->tex, nullptr, impl_->hw_xrgb.data(), W * 4);
    SDL_RenderClear(impl_->ren);
    SDL_RenderCopy(impl_->ren, impl_->tex, nullptr, nullptr);
    SDL_RenderPresent(impl_->ren);
#endif
}

/* =========================================================================
 * 2D Drawing Primitives
 * ========================================================================= */

void Gfx::blend_pixel(int x, int y, ColorRGB c, uint8_t alpha) {
    if (x < 0 || y < 0 || x >= logical_w_ || y >= logical_h_ || alpha == 0) return;
    uint32_t &dst = canvas_[y * logical_w_ + x];
    if (alpha == 255) {
        dst = 0xFF000000U | ((uint32_t)c.r << 16) | ((uint32_t)c.g << 8) | c.b;
        return;
    }
    uint32_t inv = 255 - alpha;
    uint32_t dr = (dst >> 16) & 0xFF;
    uint32_t dg = (dst >> 8)  & 0xFF;
    uint32_t db =  dst        & 0xFF;
    uint32_t rr = (c.r * alpha + dr * inv + 127) / 255;
    uint32_t gg = (c.g * alpha + dg * inv + 127) / 255;
    uint32_t bb = (c.b * alpha + db * inv + 127) / 255;
    dst = 0xFF000000U | (rr << 16) | (gg << 8) | bb;
}

void Gfx::fill_rect(int x, int y, int w, int h, ColorRGB c, uint8_t alpha) {
    if (w <= 0 || h <= 0 || alpha == 0) return;
    int x0 = std::max(0, x);
    int y0 = std::max(0, y);
    int x1 = std::min(logical_w_, x + w);
    int y1 = std::min(logical_h_, y + h);
    if (x0 >= x1 || y0 >= y1) return;

    if (alpha == 255) {
        uint32_t pix = 0xFF000000U | ((uint32_t)c.r << 16) | ((uint32_t)c.g << 8) | c.b;
        for (int yy = y0; yy < y1; yy++) {
            uint32_t *row = canvas_.data() + yy * logical_w_;
            for (int xx = x0; xx < x1; xx++) row[xx] = pix;
        }
    } else {
        for (int yy = y0; yy < y1; yy++) {
            for (int xx = x0; xx < x1; xx++) blend_pixel(xx, yy, c, alpha);
        }
    }
}

void Gfx::fill_rounded_rect(int x, int y, int w, int h, int radius, ColorRGB c, uint8_t alpha) {
    if (w <= 0 || h <= 0 || alpha == 0) return;
    int r = std::min(radius, std::min(w / 2, h / 2));
    if (r <= 0) { fill_rect(x, y, w, h, c, alpha); return; }

    /* Center band */
    fill_rect(x, y + r, w, h - 2 * r, c, alpha);
    /* Top & bottom bands with anti-aliased rounded corners */
    for (int dy = 0; dy < r; dy++) {
        float fy = (float)(r - dy) - 0.5f;
        float dx_f = std::sqrt(std::max(0.0f, (float)(r * r) - fy * fy));
        int inset = r - (int)std::ceil(dx_f);
        int span_w = w - 2 * inset;
        if (span_w > 0) {
            fill_rect(x + inset, y + dy, span_w, 1, c, alpha);
            fill_rect(x + inset, y + h - 1 - dy, span_w, 1, c, alpha);
        }
    }
}

void Gfx::draw_frosted_panel(int x, int y, int w, int h, int radius, ColorRGB tint, uint8_t tint_alpha, ColorRGB border) {
    int x0 = std::max(0, x);
    int y0 = std::max(0, y);
    int x1 = std::min(logical_w_, x + w);
    int y1 = std::min(logical_h_, y + h);
    int bw = x1 - x0;
    int bh = y1 - y0;
    if (bw <= 4 || bh <= 4) return;

    /* Fast 2-pass separable box blur (radius=4) over live background pixels BEFORE drawing menu text! */
    std::vector<uint32_t> tmp((size_t)(bw * bh));
    const int rad = 4;
    const int span = rad * 2 + 1;

    /* Horizontal pass */
    for (int ry = 0; ry < bh; ry++) {
        const uint32_t *srow = canvas_.data() + (y0 + ry) * logical_w_ + x0;
        uint32_t *drow = tmp.data() + ry * bw;
        int sr = 0, sg = 0, sb = 0;
        for (int k = -rad; k <= rad; k++) {
            uint32_t p = srow[std::max(0, std::min(bw - 1, k))];
            sr += (int)((p >> 16) & 0xFF);
            sg += (int)((p >> 8)  & 0xFF);
            sb += (int)(p & 0xFF);
        }
        for (int rx = 0; rx < bw; rx++) {
            drow[rx] = 0xFF000000U | ((uint32_t)(sr / span) << 16) | ((uint32_t)(sg / span) << 8) | (uint32_t)(sb / span);
            uint32_t p_out = srow[std::max(0, rx - rad)];
            uint32_t p_in  = srow[std::min(bw - 1, rx + rad + 1)];
            sr += (int)((p_in >> 16) & 0xFF) - (int)((p_out >> 16) & 0xFF);
            sg += (int)((p_in >> 8)  & 0xFF) - (int)((p_out >> 8)  & 0xFF);
            sb += (int)(p_in & 0xFF)         - (int)(p_out & 0xFF);
        }
    }

    /* Vertical pass + rounded-corner mask + translucent tint blend */
    int r = std::min(radius, std::min(bw / 2, bh / 2));
    uint32_t inv_a = 255 - tint_alpha;
    for (int rx = 0; rx < bw; rx++) {
        int sr = 0, sg = 0, sb = 0;
        for (int k = -rad; k <= rad; k++) {
            uint32_t p = tmp[std::max(0, std::min(bh - 1, k)) * bw + rx];
            sr += (int)((p >> 16) & 0xFF);
            sg += (int)((p >> 8)  & 0xFF);
            sb += (int)(p & 0xFF);
        }
        for (int ry = 0; ry < bh; ry++) {
            int cx = (rx < r) ? (r - rx) : (rx >= bw - r ? (rx - (bw - 1 - r)) : 0);
            int cy = (ry < r) ? (r - ry) : (ry >= bh - r ? (ry - (bh - 1 - r)) : 0);
            if (cx <= 0 || cy <= 0 || cx * cx + cy * cy <= r * r) {
                uint32_t br = (uint32_t)(sr / span);
                uint32_t bg = (uint32_t)(sg / span);
                uint32_t bb = (uint32_t)(sb / span);
                uint32_t rr = (tint.r * tint_alpha + br * inv_a + 127) / 255;
                uint32_t gg = (tint.g * tint_alpha + bg * inv_a + 127) / 255;
                uint32_t bb2 = (tint.b * tint_alpha + bb * inv_a + 127) / 255;
                canvas_[(y0 + ry) * logical_w_ + (x0 + rx)] = 0xFF000000U | (rr << 16) | (gg << 8) | bb2;
            }
            uint32_t p_out = tmp[std::max(0, ry - rad) * bw + rx];
            uint32_t p_in  = tmp[std::min(bh - 1, ry + rad + 1) * bw + rx];
            sr += (int)((p_in >> 16) & 0xFF) - (int)((p_out >> 16) & 0xFF);
            sg += (int)((p_in >> 8)  & 0xFF) - (int)((p_out >> 8)  & 0xFF);
            sb += (int)(p_in & 0xFF)         - (int)(p_out & 0xFF);
        }
    }

    draw_rounded_border(x, y, w, h, radius, border, 235);
}

void Gfx::draw_rounded_border(int x, int y, int w, int h, int radius, ColorRGB c, uint8_t alpha) {
    if (w <= 2 || h <= 2) return;
    int r = std::min(radius, std::min(w / 2, h / 2));
    draw_hline(x + r, y, w - 2 * r, c, alpha);
    draw_hline(x + r, y + h - 1, w - 2 * r, c, alpha);
    draw_vline(x, y + r, h - 2 * r, c, alpha);
    draw_vline(x + w - 1, y + r, h - 2 * r, c, alpha);
    for (int dy = 0; dy < r; dy++) {
        float fy = (float)(r - dy) - 0.5f;
        int inset = r - (int)std::round(std::sqrt(std::max(0.0f, (float)(r * r) - fy * fy)));
        blend_pixel(x + inset, y + dy, c, alpha);
        blend_pixel(x + w - 1 - inset, y + dy, c, alpha);
        blend_pixel(x + inset, y + h - 1 - dy, c, alpha);
        blend_pixel(x + w - 1 - inset, y + h - 1 - dy, c, alpha);
    }
}

void Gfx::draw_hline(int x, int y, int w, ColorRGB c, uint8_t alpha) { fill_rect(x, y, w, 1, c, alpha); }
void Gfx::draw_vline(int x, int y, int h, ColorRGB c, uint8_t alpha) { fill_rect(x, y, 1, h, c, alpha); }

void Gfx::draw_bookmark_ribbon(int x, int y, int w, int h, ColorRGB c) {
    int notch = std::max(4, w / 2);
    for (int dy = 0; dy < h; dy++) {
        for (int dx = 0; dx < w; dx++) {
            int from_bot = h - 1 - dy;
            int dist_center = std::abs(dx - w / 2);
            if (from_bot < notch && dist_center < (notch - from_bot)) continue;
            blend_pixel(x + dx, y + dy, c, 235);
        }
    }
}

void Gfx::draw_battery_icon(int x, int y, int pct, ColorRGB fg, ColorRGB accent, int w, int h) {
    int bw = std::max(12, w - 2);
    int bh = std::max(8, h);
    draw_rounded_border(x, y, bw, bh, 2, fg, 210);
    int nub_h = std::max(4, bh / 2);
    fill_rect(x + bw, y + (bh - nub_h) / 2, 2, nub_h, fg, 210);
    int inner_w = std::max(2, bw - 4);
    int inner_h = std::max(2, bh - 4);
    int fill_w = (pct < 0) ? inner_w : std::max(1, (inner_w * std::min(100, pct)) / 100);
    ColorRGB fc = (pct >= 0 && pct <= 18) ? ColorRGB{215, 72, 64} : (pct < 0 ? accent : fg);
    fill_rect(x + 2, y + 2, fill_w, inner_h, fc, 225);
}

bool Gfx::decode_image_bytes(const std::vector<uint8_t> &bytes, DecodedImage &out, int max_dim) {
    if (bytes.empty()) return false;
    SDL_RWops *rw = SDL_RWFromConstMem(bytes.data(), (int)bytes.size());
    if (!rw) return false;
    SDL_Surface *raw = IMG_Load_RW(rw, 1);
    if (!raw) return false;
    SDL_Surface *conv = SDL_ConvertSurfaceFormat(raw, SDL_PIXELFORMAT_ARGB8888, 0);
    SDL_FreeSurface(raw);
    if (!conv) return false;

    const int sw = conv->w;
    const int sh = conv->h;
    if (max_dim > 0 && (sw > max_dim || sh > max_dim)) {
        float sc = std::min((float)max_dim / (float)sw, (float)max_dim / (float)sh);
        int dw = std::max(1, (int)(sw * sc + 0.5f));
        int dh = std::max(1, (int)(sh * sc + 0.5f));
        out.w = dw;
        out.h = dh;
        out.argb.resize((size_t)(dw * dh));
        for (int y = 0; y < dh; y++) {
            int sy0 = (y * sh) / dh;
            int sy1 = std::max(sy0 + 1, ((y + 1) * sh) / dh);
            if (sy1 > sh) sy1 = sh;
            for (int x = 0; x < dw; x++) {
                int sx0 = (x * sw) / dw;
                int sx1 = std::max(sx0 + 1, ((x + 1) * sw) / dw);
                if (sx1 > sw) sx1 = sw;
                uint32_t sa = 0, sr = 0, sg = 0, sb = 0, cnt = 0;
                for (int sy = sy0; sy < sy1; sy++) {
                    const uint32_t *row = (const uint32_t *)((const uint8_t *)conv->pixels + sy * conv->pitch);
                    for (int sx = sx0; sx < sx1; sx++) {
                        uint32_t p = row[sx];
                        sa += (p >> 24) & 0xFFU;
                        sr += (p >> 16) & 0xFFU;
                        sg += (p >> 8)  & 0xFFU;
                        sb += p & 0xFFU;
                        cnt++;
                    }
                }
                if (cnt == 0) cnt = 1;
                out.argb[(size_t)y * dw + x] =
                    ((sa / cnt) << 24) | ((sr / cnt) << 16) | ((sg / cnt) << 8) | (sb / cnt);
            }
        }
    } else {
        out.w = sw;
        out.h = sh;
        out.argb.resize((size_t)(out.w * out.h));
        for (int y = 0; y < out.h; y++) {
            std::memcpy(out.argb.data() + y * out.w,
                        (const uint8_t *)conv->pixels + y * conv->pitch,
                        (size_t)(out.w * 4));
        }
    }
    SDL_FreeSurface(conv);
    return true;
}

void Gfx::blit_image_scaled(const DecodedImage &img, int dx, int dy, int dw, int dh,
                            bool night_dim, ColorRGB paper_tint, int radius) {
    if (img.w <= 0 || img.h <= 0 || dw <= 0 || dh <= 0) return;
    for (int y = 0; y < dh; y++) {
        int py = dy + y;
        if (py < 0 || py >= logical_h_) continue;
        int sy = (y * img.h) / dh;
        const uint32_t *srow = img.argb.data() + sy * img.w;
        for (int x = 0; x < dw; x++) {
            int px = dx + x;
            if (px < 0 || px >= logical_w_) continue;
            if (radius > 0) {
                int cx = (x < radius) ? (radius - x) : (x >= dw - radius ? (x - (dw - 1 - radius)) : 0);
                int cy = (y < radius) ? (radius - y) : (y >= dh - radius ? (y - (dh - 1 - radius)) : 0);
                if (cx > 0 && cy > 0 && cx * cx + cy * cy > radius * radius) continue;
            }
            uint32_t sp = srow[(x * img.w) / dw];
            uint8_t sa = (uint8_t)(sp >> 24);
            if (sa == 0) continue;
            uint8_t sr = (uint8_t)((sp >> 16) & 0xFF);
            uint8_t sg = (uint8_t)((sp >> 8)  & 0xFF);
            uint8_t sb = (uint8_t)(sp & 0xFF);
            if (night_dim) {
                /* Gentle 72% brightness cap in Night mode so art doesn't blind you at 2 AM */
                sr = (uint8_t)((sr * 185) >> 8);
                sg = (uint8_t)((sg * 185) >> 8);
                sb = (uint8_t)((sb * 185) >> 8);
            } else {
                /* Subtle harmony blend with paper tone */
                sr = (uint8_t)((sr * 235 + paper_tint.r * 20) >> 8);
                sg = (uint8_t)((sg * 235 + paper_tint.g * 20) >> 8);
                sb = (uint8_t)((sb * 235 + paper_tint.b * 20) >> 8);
            }
            blend_pixel(px, py, {sr, sg, sb}, sa);
        }
    }
}

void Gfx::draw_cloth_cover_bg(int x, int y, int w, int h, const std::string &title_seed) {
    /* Curated Penguin/Folio muted cloth palettes */
    static const ColorRGB kCloth[] = {
        {42, 68, 92},   /* Deep Slate Navy */
        {118, 52, 46},  /* Oxblood Crimson */
        {46, 86, 68},   /* Forest Pine */
        {104, 78, 48},  /* Warm Ochre Leather */
        {76, 58, 92},   /* Muted Plum */
        {54, 78, 82},   /* Deep Teal */
        {96, 66, 62},   /* Terracotta Clay */
        {58, 62, 72}    /* Charcoal Linen */
    };
    uint32_t hval = 2166136261U;
    for (unsigned char c : title_seed) { hval ^= c; hval *= 16777619U; }
    ColorRGB base = kCloth[hval % (sizeof(kCloth) / sizeof(kCloth[0]))];

    fill_rounded_rect(x, y, w, h, 4, base, 255);
    /* Subtle spine crease & Bayer-dithered lighting gradient */
    for (int dy = 0; dy < h; dy++) {
        int shade = (dy * 18) / std::max(1, h) - 9;
        for (int dx = 0; dx < w; dx++) {
            int sp = (dx < 6) ? -18 + dx * 3 : (dx == 7 ? 14 : 0);
            int d = ((int)kBayer4x4[dy & 3][dx & 3] >> 2) - 2;
            int r = std::max(0, std::min(255, (int)base.r + sp - shade + d));
            int g = std::max(0, std::min(255, (int)base.g + sp - shade + d));
            int b = std::max(0, std::min(255, (int)base.b + sp - shade + d));
            /* Keep rounded corners clean by checking alpha/bounds via inset */
            if ((dx < 3 || dx >= w - 3) && (dy < 3 || dy >= h - 3)) continue;
            blend_pixel(x + dx, y + dy, {(uint8_t)r, (uint8_t)g, (uint8_t)b}, 255);
        }
    }
    /* Fine gold foil inner frame */
    draw_rounded_border(x + 6, y + 6, w - 12, h - 12, 2, {226, 206, 162}, 125);
}

void Gfx::set_backlight(int pct) {
#ifdef RETROFW
    int v = std::max(0, std::min(100, pct));
    if (FILE *f = std::fopen("/proc/jz/backlight", "w")) {
        std::fprintf(f, "%d\n", v);
        std::fclose(f);
    }
#else
    (void)pct;
#endif
}

int Gfx::get_battery_percent() {
#ifdef RETROFW
    int mv = -1;
    if (FILE *f = std::fopen("/proc/jz/battery", "r")) {
        if (std::fscanf(f, "%i", &mv) != 1) mv = -1;
        std::fclose(f);
    }
    if (mv > 10000 || mv < 0) return -1; /* Charging / AC */
    static const int mvPts[6]  = {3500, 3620, 3720, 3820, 3930, 4080};
    static const int pctPts[6] = {   0,   15,   40,   60,   80,  100};
    if (mv <= mvPts[0]) return 0;
    if (mv >= mvPts[5]) return 100;
    for (int i = 0; i < 5; i++) {
        if (mv <= mvPts[i + 1]) {
            return pctPts[i] + ((mv - mvPts[i]) * (pctPts[i + 1] - pctPts[i])) / (mvPts[i + 1] - mvPts[i]);
        }
    }
    return 100;
#else
    return 88;
#endif
}

} /* namespace ereader */
