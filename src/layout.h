#pragma once

#include "font_mgr.h"
#include "types.h"
#include <vector>

namespace ereader {

struct LayoutMetrics {
    int canvas_w = 320;
    int canvas_h = 480;
    int top_margin = 24;
    int bottom_margin = 26;
    int side_margin = 18;
    int font_size_pt = 17;
    int line_spacing_pct = 138;
    bool justified = true;
    bool hyphenate = true;
};

/*
 * Paginate an entire Chapter into crisp LayoutPages with exact WordBox bounds,
 * TeX-style hyphenation, widow/orphan guards, chapter opener polish, inline
 * image placeholders, and footnote tracking.
 */
std::vector<LayoutPage> paginate_chapter(const Chapter &chapter,
                                         int chapter_idx,
                                         FontManager &fonts,
                                         const LayoutMetrics &m);

/* Find the exact page containing a given chapter byte offset (for zero-drift reflow) */
int find_page_for_offset(const std::vector<LayoutPage> &pages, uint32_t byte_offset);

} /* namespace ereader */
