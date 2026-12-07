#pragma once

#include <string>
#include <vector>

namespace ereader {

/*
 * Fast embedded English hyphenation engine for narrow 3:4 portrait layouts.
 * Uses Liang-inspired morphological prefix/suffix & CVCV syllable split rules
 * with strict minimum prefix (>= 2 chars) and suffix (>= 3 chars) guards.
 *
 * Returns sorted split indices into `word` (byte offsets where a '-' may be
 * inserted), e.g., for "reading" -> {4} ("read-ing").
 */
std::vector<size_t> hyphenate_english(const std::string &word);

} /* namespace ereader */
