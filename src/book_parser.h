#pragma once

#include "types.h"
#include <string>
#include <vector>

namespace ereader {

/* Detect book format from filename extension */
BookFormat detect_book_format(const std::string &path);

/* Compute a stable hex ID from file path */
std::string make_book_id(const std::string &path);

/* Fast metadata + cover scan for Library Bookshelf (does not parse full chapters) */
bool scan_book_metadata(const std::string &path, LibraryEntry &out_entry);

/* Load full book structure (TOC/chapters/metadata/footnotes/cover) */
bool load_book(const std::string &path, Book &out_book);

/* Lazy-load a single chapter's paragraphs (safe to call repeatedly) */
bool ensure_chapter_loaded(Book &book, int chapter_idx);

/* Extract an embedded image (e.g., EPUB inline illustration) into raw encoded bytes */
bool load_book_resource(const Book &book, const std::string &href, std::vector<uint8_t> &out_bytes);

/* Create a built-in multi-chapter sample classic book if the user's books folder is empty */
void build_builtin_sample_book(Book &out_book);

} /* namespace ereader */
