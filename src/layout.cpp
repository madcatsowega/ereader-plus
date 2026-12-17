#include "layout.h"
#include "hyphen.h"

#include <algorithm>
#include <cctype>

namespace ereader {

struct RawToken {
    std::string text;
    uint32_t chapter_offset = 0;
    uint16_t byte_len = 0;
    uint8_t  style = STYLE_REGULAR;
    std::string footnote_id;
};

static std::string strip_clean_word(const std::string &s) {
    std::string out;
    for (unsigned char c : s) {
        if (std::isalpha(c)) out.push_back((char)std::tolower(c));
    }
    return out;
}

static uint8_t style_at_offset(const Paragraph &p, uint32_t off, std::string &fn_id) {
    uint8_t st = STYLE_REGULAR;
    fn_id.clear();
    for (const auto &sp : p.spans) {
        if (off >= sp.offset && off < sp.offset + sp.length) {
            st |= sp.style;
            if (!sp.footnote_id.empty()) fn_id = sp.footnote_id;
        }
    }
    return st;
}

static std::vector<RawToken> tokenize_paragraph(const Paragraph &p) {
    std::vector<RawToken> toks;
    const std::string &s = p.text;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && std::isspace((unsigned char)s[i])) i++;
        if (i >= s.size()) break;
        size_t start = i;
        while (i < s.size() && !std::isspace((unsigned char)s[i])) i++;
        RawToken t;
        t.text           = s.substr(start, i - start);
        t.chapter_offset = p.chapter_byte_offset + (uint32_t)start;
        t.byte_len       = (uint16_t)(i - start);
        t.style          = style_at_offset(p, (uint32_t)start, t.footnote_id);
        toks.push_back(std::move(t));
    }
    return toks;
}

struct PlacedLine {
    int para_idx = 0;
    int line_in_para = 0;
    int total_lines_in_para = 1;
    int font_pt = 17;
    int line_h = 22;
    int x_start = 0;
    int max_w = 0;
    bool justify_line = false;
    bool centered = false;
    bool is_divider = false;
    bool is_chapter_rule = false;
    bool is_image = false;
    std::string image_href;
    int image_h = 0;
    int extra_top_pad = 0;
    int extra_bot_pad = 0;
    std::vector<RawToken> tokens;
    std::vector<int> widths;
};

std::vector<LayoutPage> paginate_chapter(const Chapter &chapter,
                                         int chapter_idx,
                                         FontManager &fonts,
                                         const LayoutMetrics &m) {
    std::vector<PlacedLine> all_lines;
    const int content_w = std::max(80, m.canvas_w - 2 * m.side_margin);
    const int body_pt   = m.font_size_pt;
    const int body_lh   = fonts.line_height(body_pt, m.line_spacing_pct, false);
    const int space_w   = std::max(3, fonts.measure_text(" ", body_pt, STYLE_REGULAR, false));
    const int indent_w  = std::max(8, fonts.measure_text("M", body_pt, STYLE_REGULAR, false));

    for (size_t pi = 0; pi < chapter.paragraphs.size(); pi++) {
        const Paragraph &p = chapter.paragraphs[pi];

        if (p.kind == ParaKind::SCENE_BREAK) {
            PlacedLine pl;
            pl.para_idx = (int)pi;
            pl.line_h = body_lh;
            pl.centered = true;
            pl.extra_top_pad = body_lh / 2;
            pl.extra_bot_pad = body_lh / 2;
            pl.font_pt = body_pt;
            RawToken tok;
            tok.text = "*   *   *";
            tok.chapter_offset = p.chapter_byte_offset;
            tok.byte_len = (uint16_t)p.text.size();
            pl.widths.push_back(fonts.measure_text(tok.text, body_pt, STYLE_REGULAR, false));
            pl.tokens.push_back(std::move(tok));
            all_lines.push_back(std::move(pl));
            continue;
        }

        if (p.kind == ParaKind::IMAGE) {
            PlacedLine pl;
            pl.para_idx = (int)pi;
            pl.is_image = true;
            pl.image_href = p.image_href;
            pl.image_h = std::min(m.canvas_h - m.top_margin - m.bottom_margin - body_lh,
                                  std::max(60, (m.canvas_h * 45) / 100));
            pl.line_h = pl.image_h;
            pl.extra_top_pad = body_lh / 3;
            pl.extra_bot_pad = body_lh / 2;
            all_lines.push_back(std::move(pl));
            continue;
        }

        auto toks = tokenize_paragraph(p);
        if (toks.empty()) continue;

        bool is_ch_title = (p.kind == ParaKind::CHAPTER_TITLE);
        bool is_heading  = (p.kind == ParaKind::HEADING);
        bool is_quote    = (p.kind == ParaKind::BLOCKQUOTE);

        int pt = is_ch_title ? (body_pt + 4) : (is_heading ? (body_pt + 2) : (is_quote ? std::max(12, body_pt - 1) : body_pt));
        int lh = fonts.line_height(pt, is_ch_title ? 128 : m.line_spacing_pct, false);
        int sp_w = std::max(3, fonts.measure_text(" ", pt, STYLE_REGULAR, false));
        int x_base = m.side_margin + (is_quote ? 14 : 0);
        int avail_w = content_w - (is_quote ? 24 : 0);

        size_t first_line_idx = all_lines.size();
        size_t ti = 0;
        bool first_line = true;

        while (ti < toks.size()) {
            PlacedLine pl;
            pl.para_idx = (int)pi;
            pl.font_pt  = pt;
            pl.line_h   = lh;
            pl.centered = is_ch_title;
            bool do_indent = (first_line && p.kind == ParaKind::NORMAL && pi > 0 &&
                              chapter.paragraphs[pi - 1].kind == ParaKind::NORMAL);
            pl.x_start = x_base + (do_indent ? indent_w : 0);
            pl.max_w   = avail_w - (do_indent ? indent_w : 0);
            if (first_line) {
                if (is_ch_title) pl.extra_top_pad = (pi == 0) ? (body_lh * 3) / 2 : body_lh;
                else if (is_heading) pl.extra_top_pad = (body_lh * 2) / 3;
                else if (is_quote) pl.extra_top_pad = body_lh / 3;
            }

            int used_w = 0;
            while (ti < toks.size()) {
                RawToken &tk = toks[ti];
                uint8_t eff_style = tk.style | ((is_ch_title || is_heading) ? STYLE_BOLD : 0)
                                             | (is_quote ? STYLE_ITALIC : 0);
                int tw = fonts.measure_text(tk.text, pt, eff_style, false);
                int need = pl.tokens.empty() ? tw : (used_w + sp_w + tw);

                if (need <= pl.max_w) {
                    tk.style = eff_style;
                    pl.tokens.push_back(tk);
                    pl.widths.push_back(tw);
                    used_w = need;
                    ti++;
                    continue;
                }

                /* Try TeX-style English hyphenation to eliminate narrow-column gaps! */
                if (m.hyphenate && !is_ch_title && !is_heading && tk.text.size() >= 6) {
                    int rem_w = pl.tokens.empty() ? pl.max_w : (pl.max_w - used_w - sp_w);
                    if (rem_w > sp_w * 4) {
                        auto hpts = hyphenate_english(tk.text);
                        size_t best_split = 0;
                        int best_w = 0;
                        for (size_t cut : hpts) {
                            std::string left_part = tk.text.substr(0, cut) + "-";
                            int lw = fonts.measure_text(left_part, pt, eff_style, false);
                            if (lw <= rem_w) {
                                best_split = cut;
                                best_w = lw;
                            }
                        }
                        if (best_split > 0) {
                            RawToken head = tk;
                            head.text = tk.text.substr(0, best_split) + "-";
                            head.byte_len = (uint16_t)best_split;
                            head.style = eff_style;
                            pl.tokens.push_back(std::move(head));
                            pl.widths.push_back(best_w);

                            /* Mutate remaining tail in-place for the next line */
                            tk.text = tk.text.substr(best_split);
                            tk.chapter_offset += (uint32_t)best_split;
                            tk.byte_len = (uint16_t)(tk.byte_len > best_split ? tk.byte_len - best_split : 0);
                            break;
                        }
                    }
                }

                /* If even the first word overflows a line, force place it */
                if (pl.tokens.empty()) {
                    tk.style = eff_style;
                    pl.tokens.push_back(tk);
                    pl.widths.push_back(tw);
                    ti++;
                }
                break;
            }

            bool is_last = (ti >= toks.size());
            pl.justify_line = m.justified && !is_last && !is_ch_title && !is_heading &&
                              pl.tokens.size() >= 2;
            if (is_last) {
                if (is_ch_title) pl.extra_bot_pad = 14;
                else if (is_heading) pl.extra_bot_pad = 6;
                else if (is_quote) pl.extra_bot_pad = 8;
                else pl.extra_bot_pad = std::max(4, body_lh / 4);
            }
            all_lines.push_back(std::move(pl));
            first_line = false;
        }

        /* Tag line-in-paragraph indices for widow/orphan control */
        int p_lines = (int)(all_lines.size() - first_line_idx);
        for (int k = 0; k < p_lines; k++) {
            all_lines[first_line_idx + k].line_in_para = k;
            all_lines[first_line_idx + k].total_lines_in_para = p_lines;
        }

        /* Elegant subtle hairline rule under chapter opener titles */
        if (is_ch_title) {
            PlacedLine rule;
            rule.para_idx = (int)pi;
            rule.is_divider = true;
            rule.is_chapter_rule = true;
            rule.line_h = std::max(4, body_lh / 3);
            rule.extra_bot_pad = std::max(4, body_lh / 2);
            all_lines.push_back(std::move(rule));
        }
    }

    /* Pack PlacedLines into LayoutPages with Widow & Orphan Control */
    std::vector<LayoutPage> pages;
    const int page_top = m.top_margin;
    const int page_bot = m.canvas_h - m.bottom_margin;

    size_t li = 0;
    while (li < all_lines.size()) {
        LayoutPage page;
        page.chapter_idx = chapter_idx;
        page.is_chapter_start = pages.empty();
        page.chapter_heading = chapter.title;
        bool has_offset = false;

        int y = page_top;
        while (li < all_lines.size()) {
            const PlacedLine &pl = all_lines[li];
            int top_pad = (y == page_top && !pl.is_chapter_rule) ? (pl.centered ? pl.extra_top_pad : 0) : pl.extra_top_pad;
            int need_h = top_pad + pl.line_h;

            if (y > page_top && y + need_h > page_bot) {
                break;
            }

            /* Orphan guard: don't place ONLY the first line of a multi-line paragraph at bottom of page */
            if (y > page_top && pl.line_in_para == 0 && pl.total_lines_in_para >= 2 &&
                y + need_h + pl.line_h > page_bot) {
                break;
            }

            /* Widow guard: if only 1 line of paragraph remains AFTER this line, pull this line to next page too */
            if (y > page_top && pl.total_lines_in_para >= 3 &&
                pl.line_in_para == pl.total_lines_in_para - 2 &&
                li + 1 < all_lines.size() &&
                y + need_h + all_lines[li + 1].line_h > page_bot) {
                break;
            }

            y += top_pad;

            if (pl.is_divider) {
                int rw = pl.is_chapter_rule ? std::min(88, content_w / 3) : (content_w / 2);
                page.dividers.push_back({(int16_t)((m.canvas_w - rw) / 2), (int16_t)(y + 2), (int16_t)rw, pl.is_chapter_rule});
            } else if (pl.is_image) {
                page.images.push_back({pl.image_href, (int16_t)m.side_margin, (int16_t)y,
                                       (int16_t)content_w, (int16_t)pl.image_h});
            } else {
                int total_tok_w = 0;
                for (int w : pl.widths) total_tok_w += w;
                int ntok = (int)pl.tokens.size();

                float gap = (float)space_w;
                int x = pl.x_start;
                if (pl.centered) {
                    int line_w = total_tok_w + std::max(0, ntok - 1) * space_w;
                    x = (m.canvas_w - line_w) / 2;
                } else if (pl.justify_line && ntok >= 2) {
                    float extra = (float)(pl.max_w - total_tok_w);
                    float max_gap = (float)space_w * 3.4f; /* Cap excessive word stretch */
                    gap = std::min(max_gap, extra / (float)(ntok - 1));
                    if (gap < (float)space_w * 0.85f) gap = (float)space_w;
                }

                float fx = (float)x;
                for (int k = 0; k < ntok; k++) {
                    const RawToken &tk = pl.tokens[k];
                    WordBox wb;
                    wb.chapter_idx  = chapter_idx;
                    wb.para_idx     = pl.para_idx;
                    wb.byte_offset  = tk.chapter_offset;
                    wb.byte_len     = tk.byte_len;
                    wb.x            = (int16_t)(fx + 0.5f);
                    wb.y            = (int16_t)y;
                    wb.w            = (int16_t)pl.widths[k];
                    wb.h            = (int16_t)pl.font_pt;
                    wb.style        = tk.style;
                    wb.display_text = tk.text;
                    wb.clean_word   = strip_clean_word(tk.text);
                    wb.footnote_id  = tk.footnote_id;

                    if (!has_offset) {
                        page.start_offset = tk.chapter_offset;
                        has_offset = true;
                    }
                    page.end_offset = tk.chapter_offset + tk.byte_len;
                    if (!tk.footnote_id.empty()) {
                        if (std::find(page.footnote_ids.begin(), page.footnote_ids.end(), tk.footnote_id) ==
                            page.footnote_ids.end()) {
                            page.footnote_ids.push_back(tk.footnote_id);
                        }
                    }
                    page.words.push_back(std::move(wb));
                    fx += (float)pl.widths[k] + gap;
                }
            }

            y += pl.line_h + pl.extra_bot_pad;
            li++;
        }

        pages.push_back(std::move(page));
    }

    if (pages.empty()) {
        LayoutPage empty;
        empty.chapter_idx = chapter_idx;
        empty.chapter_heading = chapter.title;
        pages.push_back(std::move(empty));
    }
    return pages;
}

int find_page_for_offset(const std::vector<LayoutPage> &pages, uint32_t byte_offset) {
    if (pages.empty()) return 0;
    for (size_t i = 0; i < pages.size(); i++) {
        if (byte_offset >= pages[i].start_offset && byte_offset <= pages[i].end_offset) {
            return (int)i;
        }
        if (i + 1 < pages.size() && byte_offset < pages[i + 1].start_offset) {
            return (int)i;
        }
    }
    return (int)pages.size() - 1;
}

} /* namespace ereader */
