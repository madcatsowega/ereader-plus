#include "book_parser.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <expat.h>
#include <fstream>
#include <sstream>
#include <zip.h>

namespace ereader {

/* =========================================================================
 * String & Encoding Utilities
 * ========================================================================= */

static std::string to_lower(std::string s) {
    for (char &c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static std::string trim(const std::string &s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) a++;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

static std::string basename_no_ext(const std::string &path) {
    size_t sl = path.find_last_of("/\\");
    std::string base = (sl == std::string::npos) ? path : path.substr(sl + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0) base = base.substr(0, dot);
    for (char &c : base) {
        if (c == '_' || c == '-') c = ' ';
    }
    return trim(base);
}

static std::string dir_of(const std::string &p) {
    size_t sl = p.find_last_of('/');
    return (sl == std::string::npos) ? "" : p.substr(0, sl + 1);
}

static std::string normalize_zip_path(const std::string &base_dir, const std::string &rel) {
    std::string comb = (rel.size() > 0 && rel[0] == '/') ? rel.substr(1) : (base_dir + rel);
    /* Strip #fragment */
    size_t hash = comb.find('#');
    if (hash != std::string::npos) comb = comb.substr(0, hash);
    /* Resolve ".." segments */
    std::vector<std::string> parts;
    size_t i = 0;
    while (i < comb.size()) {
        size_t j = comb.find('/', i);
        if (j == std::string::npos) j = comb.size();
        std::string seg = comb.substr(i, j - i);
        if (seg == "..") {
            if (!parts.empty()) parts.pop_back();
        } else if (!seg.empty() && seg != ".") {
            parts.push_back(seg);
        }
        i = j + 1;
    }
    std::string out;
    for (size_t k = 0; k < parts.size(); k++) {
        if (k > 0) out.push_back('/');
        out += parts[k];
    }
    return out;
}

/* Ensure valid UTF-8 (convert Windows-1252 / Latin-1 bytes if invalid UTF-8 detected) */
static std::string ensure_utf8(const std::string &in) {
    bool valid = true;
    for (size_t i = 0; i < in.size(); ) {
        unsigned char c = (unsigned char)in[i];
        if (c < 0x80) { i++; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < in.size() && ((unsigned char)in[i+1] & 0xC0) == 0x80) { i += 2; }
        else if ((c & 0xF0) == 0xE0 && i + 2 < in.size() && ((unsigned char)in[i+1] & 0xC0) == 0x80 && ((unsigned char)in[i+2] & 0xC0) == 0x80) { i += 3; }
        else if ((c & 0xF8) == 0xF0 && i + 3 < in.size() && ((unsigned char)in[i+1] & 0xC0) == 0x80 && ((unsigned char)in[i+2] & 0xC0) == 0x80 && ((unsigned char)in[i+3] & 0xC0) == 0x80) { i += 4; }
        else { valid = false; break; }
    }
    if (valid) {
        /* Strip UTF-8 BOM if present */
        if (in.size() >= 3 && (unsigned char)in[0] == 0xEF &&
            (unsigned char)in[1] == 0xBB && (unsigned char)in[2] == 0xBF) {
            return in.substr(3);
        }
        return in;
    }
    std::string out;
    out.reserve(in.size() + 64);
    for (unsigned char c : in) {
        if (c < 0x80) {
            out.push_back((char)c);
        } else {
            /* Map key Windows-1252 typographic glyphs cleanly */
            switch (c) {
                case 0x91: out += "\xE2\x80\x98"; break; /* ‘ */
                case 0x92: out += "\xE2\x80\x99"; break; /* ’ */
                case 0x93: out += "\xE2\x80\x9C"; break; /* “ */
                case 0x94: out += "\xE2\x80\x9D"; break; /* ” */
                case 0x96: out += "\xE2\x80\x93"; break; /* – */
                case 0x97: out += "\xE2\x80\x94"; break; /* — */
                case 0x85: out += "\xE2\x80\xA6"; break; /* … */
                default:
                    out.push_back((char)(0xC0 | (c >> 6)));
                    out.push_back((char)(0x80 | (c & 0x3F)));
                    break;
            }
        }
    }
    return out;
}

static bool read_file_all(const std::string &path, std::string &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static bool read_zip_entry(zip_t *za, const std::string &name, std::vector<uint8_t> &out) {
    if (!za || name.empty()) return false;
    zip_stat_t st;
    zip_stat_init(&st);
    int idx = zip_name_locate(za, name.c_str(), ZIP_FL_NOCASE);
    if (idx < 0) return false;
    if (zip_stat_index(za, idx, 0, &st) != 0) return false;
    if (st.size > 32 * 1024 * 1024) return false; /* Guard 32MB single entry */
    zip_file_t *zf = zip_fopen_index(za, idx, 0);
    if (!zf) return false;
    out.resize((size_t)st.size);
    size_t got = 0;
    while (got < out.size()) {
        zip_int64_t r = zip_fread(zf, out.data() + got, out.size() - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    out.resize(got);
    zip_fclose(zf);
    return !out.empty();
}

static bool read_zip_text(zip_t *za, const std::string &name, std::string &out) {
    std::vector<uint8_t> buf;
    if (!read_zip_entry(za, name, buf)) return false;
    out.assign((const char *)buf.data(), buf.size());
    return true;
}

BookFormat detect_book_format(const std::string &path) {
    std::string low = to_lower(path);
    auto ends = [&](const char *ext) {
        size_t el = std::strlen(ext);
        return low.size() >= el && low.compare(low.size() - el, el, ext) == 0;
    };
    if (ends(".epub"))    return BookFormat::EPUB;
    if (ends(".txt"))     return BookFormat::TXT;
    if (ends(".md") || ends(".markdown")) return BookFormat::MARKDOWN;
    if (ends(".fb2") || ends(".fb2.zip")) return BookFormat::FB2;
    if (ends(".html") || ends(".htm") || ends(".xhtml")) return BookFormat::HTML;
    if (ends(".mobi") || ends(".prc") || ends(".azw"))   return BookFormat::MOBI;
    return BookFormat::UNKNOWN;
}

std::string make_book_id(const std::string &path) {
    /* FNV-1a 64-bit hash of path */
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : path) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
    return std::string(buf);
}

/* Assign monotonic byte offsets across a chapter's paragraphs */
static void finalize_chapter_offsets(Chapter &ch) {
    uint32_t off = 0;
    for (auto &p : ch.paragraphs) {
        p.chapter_byte_offset = off;
        off += (uint32_t)p.text.size() + 2;
    }
    ch.total_chars = off;
    ch.loaded = true;
}

/* =========================================================================
 * Lightweight HTML/XHTML -> Paragraphs Extractor (Tolerance for messy HTML!)
 * ========================================================================= */

static std::string decode_html_entities(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ) {
        if (s[i] == '&') {
            size_t semi = s.find(';', i + 1);
            if (semi != std::string::npos && semi - i <= 10) {
                std::string ent = s.substr(i + 1, semi - i - 1);
                if (ent == "amp")       out += "&";
                else if (ent == "lt")   out += "<";
                else if (ent == "gt")   out += ">";
                else if (ent == "quot") out += "\"";
                else if (ent == "apos" || ent == "#39") out += "'";
                else if (ent == "nbsp" || ent == "#160") out += " ";
                else if (ent == "mdash" || ent == "#8212") out += "\xE2\x80\x94";
                else if (ent == "ndash" || ent == "#8211") out += "\xE2\x80\x93";
                else if (ent == "hellip" || ent == "#8230") out += "\xE2\x80\xA6";
                else if (ent == "lsquo" || ent == "#8216") out += "\xE2\x80\x98";
                else if (ent == "rsquo" || ent == "#8217") out += "\xE2\x80\x99";
                else if (ent == "ldquo" || ent == "#8220") out += "\xE2\x80\x9C";
                else if (ent == "rdquo" || ent == "#8221") out += "\xE2\x80\x9D";
                else if (!ent.empty() && ent[0] == '#') {
                    unsigned long cp = 0;
                    if (ent.size() > 1 && (ent[1] == 'x' || ent[1] == 'X'))
                        cp = std::strtoul(ent.c_str() + 2, nullptr, 16);
                    else
                        cp = std::strtoul(ent.c_str() + 1, nullptr, 10);
                    if (cp > 0 && cp < 0x80) out.push_back((char)cp);
                    else if (cp < 0x800) {
                        out.push_back((char)(0xC0 | (cp >> 6)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        out.push_back((char)(0xE0 | (cp >> 12)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(' ');
                    }
                } else {
                    out += s.substr(i, semi - i + 1);
                }
                i = semi + 1;
                continue;
            }
        }
        out.push_back(s[i++]);
    }
    return out;
}

static std::string extract_attr(const std::string &tag_body, const char *attr_name) {
    std::string low = to_lower(tag_body);
    std::string needle = std::string(attr_name);
    size_t pos = 0;
    while ((pos = low.find(needle, pos)) != std::string::npos) {
        if (pos > 0 && std::isalnum((unsigned char)low[pos - 1])) {
            pos += needle.size();
            continue;
        }
        size_t eq = pos + needle.size();
        while (eq < low.size() && std::isspace((unsigned char)low[eq])) eq++;
        if (eq < low.size() && low[eq] == '=') {
            eq++;
            while (eq < tag_body.size() && std::isspace((unsigned char)tag_body[eq])) eq++;
            if (eq >= tag_body.size()) return "";
            char q = tag_body[eq];
            if (q == '"' || q == '\'') {
                size_t end = tag_body.find(q, eq + 1);
                if (end != std::string::npos) return tag_body.substr(eq + 1, end - eq - 1);
            } else {
                size_t end = eq;
                while (end < tag_body.size() && !std::isspace((unsigned char)tag_body[end]) && tag_body[end] != '>') end++;
                return tag_body.substr(eq, end - eq);
            }
        }
        pos += needle.size();
    }
    return "";
}

static void parse_html_into_chapter(const std::string &raw_html,
                                    const std::string &base_dir,
                                    Chapter &ch,
                                    std::unordered_map<std::string, std::string> &footnotes) {
    std::string html = ensure_utf8(raw_html);
    Paragraph cur;
    uint8_t cur_style = STYLE_REGULAR;
    int italic_depth = 0, bold_depth = 0, mono_depth = 0, quote_depth = 0;
    bool in_head = false, in_script = false, in_style = false;
    bool in_footnote_def = false;
    std::string cur_fn_def_id;
    std::string cur_fn_def_text;
    std::string active_fn_ref;

    auto flush_para = [&]() {
        /* Trim leading/trailing whitespace */
        std::string trimmed = trim(cur.text);
        if (!trimmed.empty()) {
            size_t lead_ws = cur.text.find_first_not_of(" \t\r\n");
            if (lead_ws == std::string::npos) lead_ws = 0;
            Paragraph p;
            p.kind = cur.kind;
            if (p.kind == ParaKind::NORMAL && quote_depth > 0) p.kind = ParaKind::BLOCKQUOTE;
            p.text = trimmed;
            for (auto sp : cur.spans) {
                if (sp.offset + sp.length <= lead_ws) continue;
                uint32_t s = (sp.offset > lead_ws) ? (sp.offset - (uint32_t)lead_ws) : 0;
                uint32_t e = (sp.offset + sp.length > lead_ws) ? (sp.offset + sp.length - (uint32_t)lead_ws) : 0;
                if (e > p.text.size()) e = (uint32_t)p.text.size();
                if (e > s) {
                    sp.offset = s;
                    sp.length = e - s;
                    p.spans.push_back(sp);
                }
            }
            /* Detect decorative scene breaks like "* * *" */
            if (p.kind == ParaKind::NORMAL && p.text.size() <= 16) {
                bool only_sep = true;
                for (char c : p.text) {
                    if (c != '*' && c != '-' && c != ' ' && c != '~' && c != '#') {
                        only_sep = false;
                        break;
                    }
                }
                if (only_sep && p.text.find_first_of("*-~#") != std::string::npos) {
                    p.kind = ParaKind::SCENE_BREAK;
                    p.text = "* * *";
                    p.spans.clear();
                }
            }
            ch.paragraphs.push_back(std::move(p));
        }
        cur = Paragraph();
        cur.kind = (quote_depth > 0) ? ParaKind::BLOCKQUOTE : ParaKind::NORMAL;
    };

    auto append_text = [&](const std::string &raw_txt) {
        if (in_head || in_script || in_style) return;
        std::string txt = decode_html_entities(raw_txt);
        /* Collapse runs of whitespace to single space */
        std::string collapsed;
        collapsed.reserve(txt.size());
        bool prev_sp = cur.text.empty() || std::isspace((unsigned char)cur.text.back());
        for (char c : txt) {
            if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
                if (!prev_sp) collapsed.push_back(' ');
                prev_sp = true;
            } else {
                collapsed.push_back(c);
                prev_sp = false;
            }
        }
        if (collapsed.empty()) return;

        if (in_footnote_def) {
            if (!cur_fn_def_text.empty() && cur_fn_def_text.back() != ' ' && collapsed[0] != ' ')
                cur_fn_def_text.push_back(' ');
            cur_fn_def_text += collapsed;
            return;
        }

        uint32_t off = (uint32_t)cur.text.size();
        cur.text += collapsed;
        uint8_t st = cur_style;
        if (!active_fn_ref.empty()) st |= STYLE_FOOTNOTE;
        if (st != STYLE_REGULAR) {
            cur.spans.push_back({off, (uint32_t)collapsed.size(), st, active_fn_ref});
        }
    };

    for (size_t i = 0; i < html.size(); ) {
        if (html[i] == '<') {
            /* Skip HTML comments */
            if (html.compare(i, 4, "<!--") == 0) {
                size_t endc = html.find("-->", i + 4);
                i = (endc == std::string::npos) ? html.size() : (endc + 3);
                continue;
            }
            size_t gt = html.find('>', i + 1);
            if (gt == std::string::npos) break;
            std::string tag_full = html.substr(i + 1, gt - i - 1);
            i = gt + 1;

            std::string ttrim = trim(tag_full);
            if (ttrim.empty() || ttrim[0] == '!' || ttrim[0] == '?') continue;
            bool closing = (ttrim[0] == '/');
            size_t ns = closing ? 1 : 0;
            size_t ne = ns;
            while (ne < ttrim.size() && !std::isspace((unsigned char)ttrim[ne]) && ttrim[ne] != '/') ne++;
            std::string tname = to_lower(ttrim.substr(ns, ne - ns));

            if (tname == "head")   { in_head = !closing; continue; }
            if (tname == "script") { in_script = !closing; continue; }
            if (tname == "style")  { in_style = !closing; continue; }
            if (in_head || in_script || in_style) continue;

            /* Footnote definition blocks (<aside epub:type="footnote" id="...">) */
            if (!closing && (tname == "aside" || tname == "li" || tname == "div")) {
                std::string etype = to_lower(extract_attr(ttrim, "epub:type"));
                std::string id = extract_attr(ttrim, "id");
                if (!id.empty() && (etype.find("footnote") != std::string::npos ||
                                    etype.find("endnote") != std::string::npos ||
                                    to_lower(id).rfind("fn", 0) == 0 ||
                                    to_lower(id).rfind("note", 0) == 0)) {
                    flush_para();
                    in_footnote_def = true;
                    cur_fn_def_id = id;
                    cur_fn_def_text.clear();
                    continue;
                }
            }
            if (closing && in_footnote_def && (tname == "aside" || tname == "li" || tname == "div")) {
                std::string ft = trim(cur_fn_def_text);
                if (!ft.empty() && !cur_fn_def_id.empty()) {
                    footnotes[cur_fn_def_id] = ft;
                }
                in_footnote_def = false;
                cur_fn_def_id.clear();
                cur_fn_def_text.clear();
                continue;
            }

            if (tname == "em" || tname == "i") {
                italic_depth += closing ? -1 : 1;
                if (italic_depth < 0) italic_depth = 0;
            } else if (tname == "strong" || tname == "b") {
                bold_depth += closing ? -1 : 1;
                if (bold_depth < 0) bold_depth = 0;
            } else if (tname == "code" || tname == "tt" || tname == "pre") {
                mono_depth += closing ? -1 : 1;
                if (mono_depth < 0) mono_depth = 0;
            } else if (tname == "blockquote") {
                flush_para();
                quote_depth += closing ? -1 : 1;
                if (quote_depth < 0) quote_depth = 0;
                cur.kind = (quote_depth > 0) ? ParaKind::BLOCKQUOTE : ParaKind::NORMAL;
            } else if (tname == "a") {
                if (!closing) {
                    std::string href = extract_attr(ttrim, "href");
                    size_t hash = href.find('#');
                    std::string etype = to_lower(extract_attr(ttrim, "epub:type"));
                    if (hash != std::string::npos &&
                        (etype.find("noteref") != std::string::npos ||
                         href.find("#fn") != std::string::npos ||
                         href.find("#note") != std::string::npos)) {
                        active_fn_ref = href.substr(hash + 1);
                    }
                } else {
                    active_fn_ref.clear();
                }
            } else if (tname == "h1" || tname == "h2") {
                flush_para();
                if (!closing) cur.kind = ParaKind::CHAPTER_TITLE;
            } else if (tname == "h3" || tname == "h4" || tname == "h5" || tname == "h6") {
                flush_para();
                if (!closing) cur.kind = ParaKind::HEADING;
            } else if (tname == "td" || tname == "th") {
                if (closing && !cur.text.empty()) {
                    std::string tr = trim(cur.text);
                    if (!tr.empty() && tr.back() != ':' && tr.back() != ';' && tr.back() != '.') {
                        cur.text += " \xE2\x80\x94 ";
                    } else if (!cur.text.empty() && cur.text.back() != ' ') {
                        cur.text += ' ';
                    }
                }
            } else if (tname == "tr") {
                if (closing) {
                    /* Trim trailing cell em-dash separator before flushing row */
                    const std::string sep = " \xE2\x80\x94 ";
                    if (cur.text.size() >= sep.size() &&
                        cur.text.compare(cur.text.size() - sep.size(), sep.size(), sep) == 0) {
                        cur.text.erase(cur.text.size() - sep.size());
                    }
                }
                flush_para();
            } else if (tname == "p" || tname == "div" || tname == "li") {
                flush_para();
            } else if (tname == "br") {
                flush_para();
            } else if (tname == "hr") {
                flush_para();
                Paragraph sb;
                sb.kind = ParaKind::SCENE_BREAK;
                sb.text = "* * *";
                ch.paragraphs.push_back(std::move(sb));
            } else if (!closing && (tname == "img" || tname == "image")) {
                std::string src = extract_attr(ttrim, "src");
                if (src.empty()) src = extract_attr(ttrim, "xlink:href");
                if (src.empty()) src = extract_attr(ttrim, "href");
                if (!src.empty()) {
                    flush_para();
                    Paragraph imgp;
                    imgp.kind = ParaKind::IMAGE;
                    imgp.image_href = normalize_zip_path(base_dir, src);
                    ch.paragraphs.push_back(std::move(imgp));
                }
            }

            cur_style = STYLE_REGULAR;
            if (italic_depth > 0) cur_style |= STYLE_ITALIC;
            if (bold_depth > 0)   cur_style |= STYLE_BOLD;
            if (mono_depth > 0)   cur_style |= STYLE_MONOSPACE;
        } else {
            size_t lt = html.find('<', i);
            if (lt == std::string::npos) lt = html.size();
            append_text(html.substr(i, lt - i));
            i = lt;
        }
    }
    flush_para();

    /* If chapter title wasn't set by TOC, promote first heading */
    if (ch.title.empty()) {
        for (const auto &p : ch.paragraphs) {
            if (p.kind == ParaKind::CHAPTER_TITLE || p.kind == ParaKind::HEADING) {
                ch.title = p.text;
                break;
            }
        }
    }
    finalize_chapter_offsets(ch);
}

/* =========================================================================
 * EPUB 2 & EPUB 3 Parser (libzip + libexpat)
 * ========================================================================= */

struct OpfParseState {
    std::string opf_dir;
    std::string title;
    std::string author;
    std::string language;
    std::string cover_id;
    std::string cover_href;
    std::string ncx_href;
    std::string nav_href;
    std::unordered_map<std::string, std::string> manifest; /* id -> href */
    std::vector<std::string> spine_ids;
    std::string cur_tag;
    std::string char_buf;
};

static void XMLCALL opf_start(void *ud, const XML_Char *name, const XML_Char **atts) {
    auto *st = (OpfParseState *)ud;
    std::string tag = to_lower(name);
    size_t col = tag.find(':');
    if (col != std::string::npos) tag = tag.substr(col + 1);
    st->cur_tag = tag;
    st->char_buf.clear();

    auto get_att = [&](const char *k) -> std::string {
        for (int i = 0; atts && atts[i]; i += 2) {
            if (to_lower(atts[i]) == k) return atts[i + 1];
        }
        return "";
    };

    if (tag == "meta") {
        if (to_lower(get_att("name")) == "cover") {
            st->cover_id = get_att("content");
        }
    } else if (tag == "item") {
        std::string id = get_att("id");
        std::string href = get_att("href");
        std::string props = to_lower(get_att("properties"));
        std::string mtype = to_lower(get_att("media-type"));
        if (!id.empty() && !href.empty()) {
            std::string full = normalize_zip_path(st->opf_dir, href);
            st->manifest[id] = full;
            if (props.find("cover-image") != std::string::npos) {
                st->cover_href = full;
            }
            if (props.find("nav") != std::string::npos) {
                st->nav_href = full;
            }
            if (mtype == "application/x-dtbncx+xml") {
                st->ncx_href = full;
            }
        }
    } else if (tag == "itemref") {
        std::string idref = get_att("idref");
        if (!idref.empty()) st->spine_ids.push_back(idref);
    }
}

static void XMLCALL opf_end(void *ud, const XML_Char *name) {
    auto *st = (OpfParseState *)ud;
    std::string tag = to_lower(name);
    size_t col = tag.find(':');
    if (col != std::string::npos) tag = tag.substr(col + 1);

    std::string val = trim(st->char_buf);
    if (!val.empty()) {
        if (tag == "title" && st->title.empty()) st->title = val;
        else if (tag == "creator" && st->author.empty()) st->author = val;
        else if (tag == "language" && st->language.empty()) st->language = val;
    }
    st->cur_tag.clear();
    st->char_buf.clear();
}

static void XMLCALL opf_chars(void *ud, const XML_Char *s, int len) {
    auto *st = (OpfParseState *)ud;
    if (st->cur_tag == "title" || st->cur_tag == "creator" || st->cur_tag == "language") {
        st->char_buf.append(s, len);
    }
}

struct ContainerState { std::string opf_path; };
static void XMLCALL container_start(void *ud, const XML_Char *name, const XML_Char **atts) {
    auto *st = (ContainerState *)ud;
    if (to_lower(name).find("rootfile") != std::string::npos) {
        for (int i = 0; atts && atts[i]; i += 2) {
            if (to_lower(atts[i]) == "full-path" && st->opf_path.empty()) {
                st->opf_path = atts[i + 1];
            }
        }
    }
}

struct NcxState {
    std::string base_dir;
    std::unordered_map<std::string, std::string> href_to_title;
    bool in_text = false;
    std::string cur_label;
};
static void XMLCALL ncx_start(void *ud, const XML_Char *name, const XML_Char **atts) {
    auto *st = (NcxState *)ud;
    std::string tag = to_lower(name);
    size_t col = tag.find(':');
    if (col != std::string::npos) tag = tag.substr(col + 1);
    if (tag == "text") {
        st->in_text = true;
        st->cur_label.clear();
    } else if (tag == "content") {
        for (int i = 0; atts && atts[i]; i += 2) {
            if (to_lower(atts[i]) == "src") {
                std::string norm = normalize_zip_path(st->base_dir, atts[i + 1]);
                if (!st->cur_label.empty() && st->href_to_title.find(norm) == st->href_to_title.end()) {
                    st->href_to_title[norm] = trim(st->cur_label);
                }
            }
        }
    }
}
static void XMLCALL ncx_end(void *ud, const XML_Char *name) {
    auto *st = (NcxState *)ud;
    std::string tag = to_lower(name);
    if (tag.find("text") != std::string::npos) st->in_text = false;
}
static void XMLCALL ncx_chars(void *ud, const XML_Char *s, int len) {
    auto *st = (NcxState *)ud;
    if (st->in_text) st->cur_label.append(s, len);
}

static bool parse_epub_opf(zip_t *za, OpfParseState &opf) {
    std::string container_xml;
    if (!read_zip_text(za, "META-INF/container.xml", container_xml)) return false;

    ContainerState cs;
    XML_Parser cp = XML_ParserCreate(nullptr);
    XML_SetUserData(cp, &cs);
    XML_SetElementHandler(cp, container_start, nullptr);
    XML_Parse(cp, container_xml.data(), (int)container_xml.size(), 1);
    XML_ParserFree(cp);
    if (cs.opf_path.empty()) return false;

    std::string opf_xml;
    if (!read_zip_text(za, cs.opf_path, opf_xml)) return false;

    opf.opf_dir = dir_of(cs.opf_path);
    XML_Parser op = XML_ParserCreate(nullptr);
    XML_SetUserData(op, &opf);
    XML_SetElementHandler(op, opf_start, opf_end);
    XML_SetCharacterDataHandler(op, opf_chars);
    XML_Parse(op, opf_xml.data(), (int)opf_xml.size(), 1);
    XML_ParserFree(op);

    if (opf.cover_href.empty() && !opf.cover_id.empty()) {
        auto it = opf.manifest.find(opf.cover_id);
        if (it != opf.manifest.end()) opf.cover_href = it->second;
    }
    /* Fallback: look for manifest item whose id/href contains "cover" and is an image */
    if (opf.cover_href.empty()) {
        for (const auto &kv : opf.manifest) {
            std::string low = to_lower(kv.second);
            if ((low.find("cover") != std::string::npos || to_lower(kv.first).find("cover") != std::string::npos) &&
                (low.find(".jpg") != std::string::npos || low.find(".jpeg") != std::string::npos ||
                 low.find(".png") != std::string::npos)) {
                opf.cover_href = kv.second;
                break;
            }
        }
    }
    return true;
}

static bool load_epub(const std::string &path, Book &book) {
    int err = 0;
    zip_t *za = zip_open(path.c_str(), ZIP_RDONLY, &err);
    if (!za) return false;

    OpfParseState opf;
    if (!parse_epub_opf(za, opf)) {
        zip_close(za);
        return false;
    }

    book.title      = opf.title.empty() ? basename_no_ext(path) : opf.title;
    book.author     = opf.author.empty() ? "Unknown Author" : opf.author;
    book.language   = opf.language;
    book.cover_href = opf.cover_href;
    if (!opf.cover_href.empty()) {
        read_zip_entry(za, opf.cover_href, book.cover_bytes);
    }

    /* Parse NCX TOC for friendly chapter titles */
    NcxState ncx;
    if (!opf.ncx_href.empty()) {
        std::string ncx_xml;
        if (read_zip_text(za, opf.ncx_href, ncx_xml)) {
            ncx.base_dir = dir_of(opf.ncx_href);
            XML_Parser np = XML_ParserCreate(nullptr);
            XML_SetUserData(np, &ncx);
            XML_SetElementHandler(np, ncx_start, ncx_end);
            XML_SetCharacterDataHandler(np, ncx_chars);
            XML_Parse(np, ncx_xml.data(), (int)ncx_xml.size(), 1);
            XML_ParserFree(np);
        }
    }

    int ch_num = 1;
    for (const auto &idref : opf.spine_ids) {
        auto it = opf.manifest.find(idref);
        if (it == opf.manifest.end()) continue;
        Chapter ch;
        ch.href = it->second;
        auto tit = ncx.href_to_title.find(ch.href);
        if (tit != ncx.href_to_title.end()) {
            ch.title = tit->second;
        } else {
            ch.title = "Section " + std::to_string(ch_num);
        }
        /* Estimate uncompressed size for fast book progress bar before lazy loading */
        zip_stat_t st;
        zip_stat_init(&st);
        int zidx = zip_name_locate(za, ch.href.c_str(), ZIP_FL_NOCASE);
        if (zidx >= 0 && zip_stat_index(za, zidx, 0, &st) == 0) {
            ch.total_chars = (uint32_t)(st.size / 2 + 128);
        } else {
            ch.total_chars = 1024;
        }
        book.total_book_chars += ch.total_chars;
        book.chapters.push_back(std::move(ch));
        ch_num++;
    }

    zip_close(za);
    return !book.chapters.empty();
}

/* =========================================================================
 * Plain Text (.txt) with Smart Gutenberg Unwrapping & Chapter Detection
 * ========================================================================= */

static bool looks_like_chapter_heading(const std::string &line) {
    if (line.empty() || line.size() > 72) return false;
    std::string low = to_lower(line);
    if (low.rfind("chapter ", 0) == 0 || low.rfind("part ", 0) == 0 ||
        low.rfind("book ", 0) == 0 || low == "prologue" || low == "epilogue" ||
        low == "introduction" || low == "preface") {
        return true;
    }
    /* Roman numeral standalone heading like "IV." or "XII" */
    bool roman = !line.empty() && line.size() <= 7;
    for (char c : line) {
        if (c != 'I' && c != 'V' && c != 'X' && c != 'L' && c != 'C' && c != '.') {
            roman = false;
            break;
        }
    }
    return roman && line != ".";
}

static bool load_txt_or_md(const std::string &path, Book &book, bool is_md) {
    std::string raw;
    if (!read_file_all(path, raw)) return false;
    std::string text = ensure_utf8(raw);

    book.title  = basename_no_ext(path);
    book.author = is_md ? "Markdown Document" : "Plain Text";

    Chapter cur;
    cur.title = book.title;

    std::istringstream ss(text);
    std::string line;
    std::string accum;
    bool in_quote = false;

    auto push_accum = [&]() {
        std::string t = trim(accum);
        accum.clear();
        if (t.empty()) { in_quote = false; return; }

        if (!is_md && looks_like_chapter_heading(t)) {
            if (!cur.paragraphs.empty()) {
                finalize_chapter_offsets(cur);
                book.total_book_chars += cur.total_chars;
                book.chapters.push_back(std::move(cur));
                cur = Chapter();
            }
            cur.title = t;
            Paragraph hp;
            hp.kind = ParaKind::CHAPTER_TITLE;
            hp.text = t;
            cur.paragraphs.push_back(std::move(hp));
            in_quote = false;
            return;
        }

        Paragraph p;
        p.kind = in_quote ? ParaKind::BLOCKQUOTE : ParaKind::NORMAL;
        if (is_md) {
            /* Strip simple inline **bold** and *italic* into TextSpans */
            std::string clean;
            clean.reserve(t.size());
            for (size_t i = 0; i < t.size(); ) {
                if (t.compare(i, 2, "**") == 0) {
                    size_t end = t.find("**", i + 2);
                    if (end != std::string::npos) {
                        uint32_t off = (uint32_t)clean.size();
                        std::string inner = t.substr(i + 2, end - i - 2);
                        clean += inner;
                        p.spans.push_back({off, (uint32_t)inner.size(), STYLE_BOLD, ""});
                        i = end + 2;
                        continue;
                    }
                }
                if (t[i] == '*' || t[i] == '_') {
                    char delim = t[i];
                    size_t end = t.find(delim, i + 1);
                    if (end != std::string::npos && end > i + 1) {
                        uint32_t off = (uint32_t)clean.size();
                        std::string inner = t.substr(i + 1, end - i - 1);
                        clean += inner;
                        p.spans.push_back({off, (uint32_t)inner.size(), STYLE_ITALIC, ""});
                        i = end + 1;
                        continue;
                    }
                }
                clean.push_back(t[i++]);
            }
            p.text = std::move(clean);
        } else {
            p.text = std::move(t);
        }
        cur.paragraphs.push_back(std::move(p));
        in_quote = false;
    };

    while (std::getline(ss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string t = trim(line);

        if (t.empty()) {
            push_accum();
            continue;
        }
        if (t == "---" || t == "***" || t == "* * *") {
            push_accum();
            Paragraph sb;
            sb.kind = ParaKind::SCENE_BREAK;
            sb.text = "* * *";
            cur.paragraphs.push_back(std::move(sb));
            continue;
        }
        if (is_md && t[0] == '#') {
            push_accum();
            size_t lvl = 0;
            while (lvl < t.size() && t[lvl] == '#') lvl++;
            std::string htxt = trim(t.substr(lvl));
            if (lvl <= 2 && !cur.paragraphs.empty()) {
                finalize_chapter_offsets(cur);
                book.total_book_chars += cur.total_chars;
                book.chapters.push_back(std::move(cur));
                cur = Chapter();
            }
            if (lvl <= 2) cur.title = htxt;
            if (book.chapters.empty() && lvl == 1) book.title = htxt;
            Paragraph hp;
            hp.kind = (lvl <= 2) ? ParaKind::CHAPTER_TITLE : ParaKind::HEADING;
            hp.text = htxt;
            cur.paragraphs.push_back(std::move(hp));
            continue;
        }
        if (is_md && t[0] == '>') {
            if (!in_quote) push_accum();
            in_quote = true;
            t = trim(t.substr(1));
        }

        /* Smart Gutenberg unwrap: join hard-wrapped lines with a space */
        if (!accum.empty()) {
            if (accum.back() == '-' && accum.size() >= 2 && std::isalpha((unsigned char)accum[accum.size()-2])) {
                accum.pop_back(); /* Rejoin line-break hyphenation */
            } else {
                accum.push_back(' ');
            }
        }
        accum += t;
    }
    push_accum();

    if (!cur.paragraphs.empty() || book.chapters.empty()) {
        finalize_chapter_offsets(cur);
        book.total_book_chars += cur.total_chars;
        book.chapters.push_back(std::move(cur));
    }
    return true;
}

/* =========================================================================
 * FB2 / FB2.ZIP Parser (libexpat + libzip)
 * ========================================================================= */

struct Fb2State {
    Book *book = nullptr;
    Chapter cur_ch;
    Paragraph cur_p;
    bool in_title_info = false, in_book_title = false, in_author = false;
    bool in_first = false, in_last = false, in_body = false, in_section_title = false;
    bool in_p = false, in_cite = false;
    int italic_d = 0, bold_d = 0;
    std::string author_first, author_last, tmp_buf;
};

static void XMLCALL fb2_start(void *ud, const XML_Char *name, const XML_Char **) {
    auto *st = (Fb2State *)ud;
    std::string t = to_lower(name);
    if (t == "title-info") st->in_title_info = true;
    else if (t == "book-title" && st->in_title_info) { st->in_book_title = true; st->tmp_buf.clear(); }
    else if (t == "author" && st->in_title_info) st->in_author = true;
    else if (t == "first-name" && st->in_author) { st->in_first = true; st->tmp_buf.clear(); }
    else if (t == "last-name" && st->in_author)  { st->in_last = true; st->tmp_buf.clear(); }
    else if (t == "body") st->in_body = true;
    else if (t == "section" && st->in_body) {
        if (!st->cur_ch.paragraphs.empty()) {
            finalize_chapter_offsets(st->cur_ch);
            st->book->total_book_chars += st->cur_ch.total_chars;
            st->book->chapters.push_back(std::move(st->cur_ch));
            st->cur_ch = Chapter();
        }
    } else if (t == "title" && st->in_body) st->in_section_title = true;
    else if (t == "cite" && st->in_body) st->in_cite = true;
    else if (t == "p" && st->in_body) {
        st->in_p = true;
        st->cur_p = Paragraph();
        st->cur_p.kind = st->in_section_title ? ParaKind::CHAPTER_TITLE :
                         (st->in_cite ? ParaKind::BLOCKQUOTE : ParaKind::NORMAL);
    } else if (t == "emphasis") st->italic_d++;
    else if (t == "strong") st->bold_d++;
    else if (t == "empty-line" && st->in_body) {
        Paragraph sb;
        sb.kind = ParaKind::SCENE_BREAK;
        sb.text = "* * *";
        st->cur_ch.paragraphs.push_back(std::move(sb));
    }
}

static void XMLCALL fb2_end(void *ud, const XML_Char *name) {
    auto *st = (Fb2State *)ud;
    std::string t = to_lower(name);
    if (t == "title-info") st->in_title_info = false;
    else if (t == "book-title") { st->in_book_title = false; if (st->book->title.empty()) st->book->title = trim(st->tmp_buf); }
    else if (t == "first-name") { st->in_first = false; st->author_first = trim(st->tmp_buf); }
    else if (t == "last-name")  { st->in_last = false; st->author_last = trim(st->tmp_buf); }
    else if (t == "author") {
        st->in_author = false;
        if (st->book->author.empty()) st->book->author = trim(st->author_first + " " + st->author_last);
    } else if (t == "body") st->in_body = false;
    else if (t == "title") st->in_section_title = false;
    else if (t == "cite") st->in_cite = false;
    else if (t == "emphasis") { if (st->italic_d > 0) st->italic_d--; }
    else if (t == "strong")   { if (st->bold_d > 0) st->bold_d--; }
    else if (t == "p" && st->in_p) {
        st->in_p = false;
        st->cur_p.text = trim(st->cur_p.text);
        if (!st->cur_p.text.empty()) {
            if (st->cur_p.kind == ParaKind::CHAPTER_TITLE && st->cur_ch.title.empty()) {
                st->cur_ch.title = st->cur_p.text;
            }
            st->cur_ch.paragraphs.push_back(std::move(st->cur_p));
        }
    }
}

static void XMLCALL fb2_chars(void *ud, const XML_Char *s, int len) {
    auto *st = (Fb2State *)ud;
    if (st->in_book_title || st->in_first || st->in_last) {
        st->tmp_buf.append(s, len);
    } else if (st->in_p) {
        uint32_t off = (uint32_t)st->cur_p.text.size();
        st->cur_p.text.append(s, len);
        uint8_t fl = (st->italic_d ? STYLE_ITALIC : 0) | (st->bold_d ? STYLE_BOLD : 0);
        if (fl) st->cur_p.spans.push_back({off, (uint32_t)len, fl, ""});
    }
}

static bool load_fb2(const std::string &path, Book &book) {
    std::string xml;
    if (to_lower(path).rfind(".zip") == path.size() - 4) {
        int err = 0;
        zip_t *za = zip_open(path.c_str(), ZIP_RDONLY, &err);
        if (!za) return false;
        zip_int64_t n = zip_get_num_entries(za, 0);
        for (zip_int64_t i = 0; i < n; i++) {
            const char *en = zip_get_name(za, i, 0);
            if (en && to_lower(en).find(".fb2") != std::string::npos) {
                read_zip_text(za, en, xml);
                break;
            }
        }
        zip_close(za);
    } else {
        read_file_all(path, xml);
    }
    if (xml.empty()) return false;

    Fb2State st;
    st.book = &book;
    XML_Parser xp = XML_ParserCreate(nullptr);
    XML_SetUserData(xp, &st);
    XML_SetElementHandler(xp, fb2_start, fb2_end);
    XML_SetCharacterDataHandler(xp, fb2_chars);
    XML_Parse(xp, xml.data(), (int)xml.size(), 1);
    XML_ParserFree(xp);

    if (!st.cur_ch.paragraphs.empty()) {
        if (st.cur_ch.title.empty()) st.cur_ch.title = "Section " + std::to_string(book.chapters.size() + 1);
        finalize_chapter_offsets(st.cur_ch);
        book.total_book_chars += st.cur_ch.total_chars;
        book.chapters.push_back(std::move(st.cur_ch));
    }
    if (book.title.empty()) book.title = basename_no_ext(path);
    if (book.author.empty()) book.author = "Unknown Author";
    return !book.chapters.empty();
}

/* =========================================================================
 * DRM-Free MOBI / PalmDOC Parser (Pure C++ PalmDB + LZ77 Decompression)
 * ========================================================================= */

static uint16_t be16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }
static uint32_t be32(const uint8_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }

static void palmdoc_lz77_decompress(const uint8_t *src, size_t len, std::string &out) {
    size_t i = 0;
    while (i < len) {
        uint8_t c = src[i++];
        if (c == 0) {
            out.push_back(0);
        } else if (c <= 8) {
            for (int k = 0; k < c && i < len; k++) out.push_back((char)src[i++]);
        } else if (c <= 0x7F) {
            out.push_back((char)c);
        } else if (c <= 0xBF) {
            if (i >= len) break;
            uint16_t pair = (uint16_t)((c << 8) | src[i++]);
            size_t dist = (pair >> 3) & 0x7FF;
            size_t mlen = (pair & 0x7) + 3;
            if (dist == 0 || dist > out.size()) continue;
            for (size_t k = 0; k < mlen; k++) {
                out.push_back(out[out.size() - dist]);
            }
        } else {
            out.push_back(' ');
            out.push_back((char)(c ^ 0x80));
        }
    }
}

struct MobiMeta {
    std::string title;
    std::string author;
    uint16_t compression = 0;
    uint16_t text_recs   = 0;
    uint16_t encryption  = 0;
    uint32_t first_img   = 0xFFFFFFFFU;
    uint32_t cover_off   = 0xFFFFFFFFU;
    uint32_t thumb_off   = 0xFFFFFFFFU;
    std::vector<uint32_t> rec_off;
};

static bool parse_mobi_meta_from_buf(const uint8_t *buf, size_t sz, const std::string &path, MobiMeta &m) {
    if (sz < 96) return false;
    uint16_t num_records = be16(buf + 76);
    if (num_records < 2 || 78 + (size_t)num_records * 8 > sz) return false;

    m.rec_off.resize(num_records + 1);
    for (int i = 0; i < num_records; i++) {
        m.rec_off[i] = be32(buf + 78 + i * 8);
    }
    m.rec_off[num_records] = (uint32_t)sz;

    if (m.rec_off[0] + 16 > sz) return false;
    const uint8_t *hdr0 = buf + m.rec_off[0];
    size_t hdr0_sz = (m.rec_off[1] > m.rec_off[0] && m.rec_off[1] <= sz)
                   ? (m.rec_off[1] - m.rec_off[0]) : (sz - m.rec_off[0]);

    m.compression = be16(hdr0 + 0);
    m.text_recs   = be16(hdr0 + 8);
    m.encryption  = be16(hdr0 + 12);

    char pdb_name[33];
    std::memcpy(pdb_name, buf, 32);
    pdb_name[32] = '\0';
    m.title = trim(pdb_name);
    for (char &c : m.title) if (c == '_') c = ' ';
    if (m.title.empty()) m.title = basename_no_ext(path);
    m.author = "MOBI Book";

    if (hdr0_sz >= 132 && std::memcmp(hdr0 + 16, "MOBI", 4) == 0) {
        uint32_t mobi_hdr_len = be32(hdr0 + 20);
        uint32_t fn_off       = be32(hdr0 + 84);
        uint32_t fn_len       = be32(hdr0 + 88);
        if (fn_len > 0 && fn_len < 256 && fn_off + fn_len <= hdr0_sz) {
            std::string ft = trim(ensure_utf8(std::string((const char *)(hdr0 + fn_off), fn_len)));
            if (!ft.empty()) m.title = ft;
        }
        m.first_img = be32(hdr0 + 108);
        uint32_t exth_flags = be32(hdr0 + 128);
        if ((exth_flags & 0x40U) && mobi_hdr_len >= 16 && 16 + mobi_hdr_len + 12 <= hdr0_sz) {
            const uint8_t *exth = hdr0 + 16 + mobi_hdr_len;
            size_t exth_avail = hdr0_sz - (16 + mobi_hdr_len);
            if (std::memcmp(exth, "EXTH", 4) == 0) {
                uint32_t exth_count = be32(exth + 8);
                size_t p = 12;
                for (uint32_t i = 0; i < exth_count && p + 8 <= exth_avail; i++) {
                    uint32_t rtype = be32(exth + p);
                    uint32_t rlen  = be32(exth + p + 4);
                    if (rlen < 8 || p + rlen > exth_avail) break;
                    const uint8_t *rdata = exth + p + 8;
                    size_t dlen = rlen - 8;
                    if (rtype == 100 && dlen > 0 && dlen < 256) {
                        std::string au = trim(ensure_utf8(std::string((const char *)rdata, dlen)));
                        if (!au.empty()) m.author = au;
                    } else if (rtype == 503 && dlen > 0 && dlen < 256) {
                        std::string ut = trim(ensure_utf8(std::string((const char *)rdata, dlen)));
                        if (!ut.empty()) m.title = ut;
                    } else if (rtype == 201 && dlen == 4) {
                        m.cover_off = be32(rdata);
                    } else if (rtype == 202 && dlen == 4) {
                        m.thumb_off = be32(rdata);
                    }
                    p += rlen;
                }
            }
        }
    }
    return true;
}

static bool extract_mobi_cover_bytes(FILE *fp, const MobiMeta &m, std::vector<uint8_t> &out) {
    if (!fp || m.first_img == 0xFFFFFFFFU) return false;
    uint32_t off = (m.cover_off != 0xFFFFFFFFU) ? m.cover_off : m.thumb_off;
    if (off == 0xFFFFFFFFU) return false;
    uint64_t ridx = (uint64_t)m.first_img + (uint64_t)off;
    if (ridx + 1 >= m.rec_off.size()) return false;
    uint32_t ro = m.rec_off[(size_t)ridx];
    uint32_t re = m.rec_off[(size_t)ridx + 1];
    if (re <= ro || (re - ro) < 32 || (re - ro) > 4 * 1024 * 1024) return false;
    std::vector<uint8_t> img(re - ro);
    if (std::fseek(fp, (long)ro, SEEK_SET) != 0) return false;
    if (std::fread(img.data(), 1, img.size(), fp) != img.size()) return false;
    /* Verify JPEG (FF D8), PNG (89 50 4E 47), or GIF (47 49 46) magic */
    bool valid_img = (img[0] == 0xFF && img[1] == 0xD8) ||
                     (img[0] == 0x89 && img[1] == 0x50 && img[2] == 0x4E && img[3] == 0x47) ||
                     (img[0] == 'G'  && img[1] == 'I'  && img[2] == 'F');
    if (!valid_img) return false;
    out = std::move(img);
    return true;
}

static bool scan_mobi_metadata(const std::string &path, LibraryEntry &out_entry) {
    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    std::fseek(fp, 0, SEEK_END);
    long fsz = std::ftell(fp);
    if (fsz < 96) { std::fclose(fp); return false; }
    /* Read header + record 0 (first min(fsz, 64 KB) is always plenty for PDB + EXTH) */
    size_t head_sz = (size_t)std::min<long>(fsz, 65536L);
    std::vector<uint8_t> head(head_sz);
    std::fseek(fp, 0, SEEK_SET);
    if (std::fread(head.data(), 1, head_sz, fp) != head_sz) { std::fclose(fp); return false; }

    MobiMeta m;
    /* Temporarily supply full file size for record bounds */
    uint16_t num_records = be16(head.data() + 76);
    if (num_records < 2 || 78 + (size_t)num_records * 8 > head_sz) {
        /* Large record table: read exact header up to record 1 */
        size_t need = 78 + (size_t)num_records * 8 + 8192;
        if (need > (size_t)fsz) need = (size_t)fsz;
        head.resize(need);
        std::fseek(fp, 0, SEEK_SET);
        if (std::fread(head.data(), 1, need, fp) != need) { std::fclose(fp); return false; }
    }
    if (!parse_mobi_meta_from_buf(head.data(), head.size(), path, m)) {
        std::fclose(fp);
        return false;
    }
    m.rec_off.back() = (uint32_t)fsz;
    if (!m.title.empty())  out_entry.title  = m.title;
    if (!m.author.empty()) out_entry.author = m.author;
    extract_mobi_cover_bytes(fp, m, out_entry.cover_bytes);
    std::fclose(fp);
    return true;
}

static bool load_mobi(const std::string &path, Book &book) {
    std::string raw;
    if (!read_file_all(path, raw) || raw.size() < 96) return false;
    const uint8_t *buf = (const uint8_t *)raw.data();

    MobiMeta m;
    if (!parse_mobi_meta_from_buf(buf, raw.size(), path, m)) return false;
    if (m.encryption != 0) return false; /* DRM encrypted MOBI not supported */
    if (m.compression != 1 && m.compression != 2) return false; /* Only Plain & PalmDOC LZ77 */

    book.title  = m.title;
    book.author = m.author;

    /* Extract embedded cover bytes directly from raw buffer */
    if (m.first_img != 0xFFFFFFFFU) {
        uint32_t off = (m.cover_off != 0xFFFFFFFFU) ? m.cover_off : m.thumb_off;
        if (off != 0xFFFFFFFFU) {
            uint64_t ridx = (uint64_t)m.first_img + (uint64_t)off;
            if (ridx + 1 < m.rec_off.size()) {
                uint32_t ro = m.rec_off[(size_t)ridx];
                uint32_t re = m.rec_off[(size_t)ridx + 1];
                if (re > ro && re <= raw.size() && (re - ro) >= 32) {
                    book.cover_bytes.assign(buf + ro, buf + re);
                }
            }
        }
    }

    std::string html;
    html.reserve(256 * 1024);
    int num_records = (int)m.rec_off.size() - 1;
    int max_rec = std::min<int>(m.text_recs, num_records - 1);
    for (int r = 1; r <= max_rec; r++) {
        if (m.rec_off[r] >= m.rec_off[r + 1] || m.rec_off[r + 1] > raw.size()) break;
        size_t rlen = m.rec_off[r + 1] - m.rec_off[r];
        if (m.compression == 1) {
            html.append((const char *)(buf + m.rec_off[r]), rlen);
        } else {
            palmdoc_lz77_decompress(buf + m.rec_off[r], rlen, html);
        }
    }

    /* Split MOBI HTML into chapters on <mbp:pagebreak ...> markers! */
    std::string low_html = to_lower(html);
    std::vector<std::string> sections;
    size_t pos = 0;
    while (pos < html.size()) {
        size_t pb = low_html.find("<mbp:pagebreak", pos);
        if (pb == std::string::npos) {
            sections.push_back(html.substr(pos));
            break;
        }
        sections.push_back(html.substr(pos, pb - pos));
        size_t gt = low_html.find('>', pb);
        pos = (gt == std::string::npos) ? html.size() : (gt + 1);
    }

    auto derive_ch_title = [](const Chapter &ch, int idx) -> std::string {
        for (const auto &p : ch.paragraphs) {
            if (p.kind == ParaKind::CHAPTER_TITLE || p.kind == ParaKind::HEADING) {
                std::string t = trim(p.text);
                if (!t.empty()) return (t.size() > 64) ? (t.substr(0, 61) + "...") : t;
            }
        }
        if (!ch.paragraphs.empty()) {
            std::string t = trim(ch.paragraphs[0].text);
            if (!t.empty() && t.size() <= 56) return t;
        }
        return "Section " + std::to_string(idx + 1);
    };

    if (sections.size() > 1 && sections.size() <= 400) {
        for (const auto &sec : sections) {
            Chapter ch;
            parse_html_into_chapter(sec, "", ch, book.footnotes);
            if (ch.paragraphs.empty()) continue;
            /* Merge tiny <= 40-char stub sections (e.g. lone pagebreak ornaments) into previous */
            if (!book.chapters.empty() && ch.total_chars < 40 && ch.paragraphs.size() <= 1 &&
                ch.paragraphs[0].kind != ParaKind::CHAPTER_TITLE) {
                continue;
            }
            ch.title = derive_ch_title(ch, (int)book.chapters.size());
            book.total_book_chars += ch.total_chars;
            book.chapters.push_back(std::move(ch));
        }
    }

    /* Fallback: if no <mbp:pagebreak> (or too many micro-splits), parse & split by CHAPTER_TITLE */
    if (book.chapters.empty()) {
        Chapter full;
        parse_html_into_chapter(html, "", full, book.footnotes);
        if (full.paragraphs.empty()) return false;

        int heading_count = 0;
        for (const auto &p : full.paragraphs) {
            if (p.kind == ParaKind::CHAPTER_TITLE) heading_count++;
        }
        if (heading_count >= 2 && heading_count <= 250) {
            Chapter cur;
            for (auto &p : full.paragraphs) {
                if (p.kind == ParaKind::CHAPTER_TITLE && !cur.paragraphs.empty() && cur.total_chars > 120) {
                    finalize_chapter_offsets(cur);
                    cur.title = derive_ch_title(cur, (int)book.chapters.size());
                    book.total_book_chars += cur.total_chars;
                    book.chapters.push_back(std::move(cur));
                    cur = Chapter();
                }
                cur.total_chars += (uint32_t)p.text.size() + 2;
                cur.paragraphs.push_back(std::move(p));
            }
            if (!cur.paragraphs.empty()) {
                finalize_chapter_offsets(cur);
                cur.title = derive_ch_title(cur, (int)book.chapters.size());
                book.total_book_chars += cur.total_chars;
                book.chapters.push_back(std::move(cur));
            }
        } else {
            full.title = book.title;
            book.total_book_chars = full.total_chars;
            book.chapters.push_back(std::move(full));
        }
    }
    return !book.chapters.empty();
}

/* =========================================================================
 * Public API
 * ========================================================================= */

bool scan_book_metadata(const std::string &path, LibraryEntry &out_entry) {
    BookFormat fmt = detect_book_format(path);
    if (fmt == BookFormat::UNKNOWN) return false;

    out_entry.path   = path;
    out_entry.id     = make_book_id(path);
    out_entry.format = fmt;
    out_entry.title  = basename_no_ext(path);
    out_entry.author = "Unknown Author";

    if (fmt == BookFormat::EPUB) {
        int err = 0;
        zip_t *za = zip_open(path.c_str(), ZIP_RDONLY, &err);
        if (!za) return false;
        OpfParseState opf;
        if (parse_epub_opf(za, opf)) {
            if (!opf.title.empty())  out_entry.title  = opf.title;
            if (!opf.author.empty()) out_entry.author = opf.author;
            if (!opf.cover_href.empty()) {
                read_zip_entry(za, opf.cover_href, out_entry.cover_bytes);
            }
        }
        zip_close(za);
        return true;
    }

    if (fmt == BookFormat::MOBI) {
        scan_mobi_metadata(path, out_entry);
        return true;
    }

    if (fmt == BookFormat::TXT)      out_entry.author = "Plain Text";
    if (fmt == BookFormat::MARKDOWN) out_entry.author = "Markdown";
    if (fmt == BookFormat::FB2)      out_entry.author = "FictionBook";
    if (fmt == BookFormat::HTML)     out_entry.author = "HTML Document";
    return true;
}

bool load_book(const std::string &path, Book &out_book) {
    out_book = Book();
    out_book.path   = path;
    out_book.id     = make_book_id(path);
    out_book.format = detect_book_format(path);

    switch (out_book.format) {
        case BookFormat::EPUB:
            return load_epub(path, out_book);
        case BookFormat::TXT:
            return load_txt_or_md(path, out_book, false);
        case BookFormat::MARKDOWN:
            return load_txt_or_md(path, out_book, true);
        case BookFormat::FB2:
            return load_fb2(path, out_book);
        case BookFormat::HTML: {
            std::string html;
            if (!read_file_all(path, html)) return false;
            out_book.title  = basename_no_ext(path);
            out_book.author = "HTML Document";
            Chapter ch;
            ch.title = out_book.title;
            parse_html_into_chapter(html, "", ch, out_book.footnotes);
            out_book.total_book_chars = ch.total_chars;
            out_book.chapters.push_back(std::move(ch));
            return true;
        }
        case BookFormat::MOBI:
            return load_mobi(path, out_book);
        default:
            return false;
    }
}

bool ensure_chapter_loaded(Book &book, int chapter_idx) {
    if (chapter_idx < 0 || chapter_idx >= (int)book.chapters.size()) return false;
    Chapter &ch = book.chapters[chapter_idx];
    if (ch.loaded) return true;

    if (book.format == BookFormat::EPUB) {
        int err = 0;
        zip_t *za = zip_open(book.path.c_str(), ZIP_RDONLY, &err);
        if (!za) return false;
        std::string html;
        bool ok = read_zip_text(za, ch.href, html);
        zip_close(za);
        if (!ok) return false;

        uint32_t old_est = ch.total_chars;
        parse_html_into_chapter(html, dir_of(ch.href), ch, book.footnotes);
        if (book.total_book_chars >= old_est) book.total_book_chars -= old_est;
        book.total_book_chars += ch.total_chars;
        return true;
    }
    ch.loaded = true;
    return true;
}

bool load_book_resource(const Book &book, const std::string &href, std::vector<uint8_t> &out_bytes) {
    if (book.format != BookFormat::EPUB || href.empty()) return false;
    int err = 0;
    zip_t *za = zip_open(book.path.c_str(), ZIP_RDONLY, &err);
    if (!za) return false;
    bool ok = read_zip_entry(za, href, out_bytes);
    zip_close(za);
    return ok;
}

void build_builtin_sample_book(Book &out_book) {
    out_book = Book();
    out_book.path   = "builtin://sample";
    out_book.id     = "builtin_sample_001";
    out_book.format = BookFormat::TXT;
    out_book.title  = "The Lantern of Aethelgard";
    out_book.author = "E-Reader+ Showcase Edition";

    out_book.footnotes["fn1"] =
        "The Brass Astrolabe was calibrated for the northern latitudes of the RS-97 Plus IPS display, "
        "demonstrating frosted-glass footnote peek cards without losing your page.";

    /* Chapter 1 */
    Chapter c1;
    c1.title = "Chapter I — The Quiet Library";
    c1.paragraphs.push_back({ParaKind::CHAPTER_TITLE, "Chapter I — The Quiet Library", {}, "", 0});
    c1.paragraphs.push_back({ParaKind::NORMAL,
        "Rain tapped softly against the tall arched windows of the observatory as Dr. Elena Vance "
        "adjusted the warm amber lamp beside her desk. Although the night was cold, she kept reading, "
        "turning each crisp page with effortless calm.", {}, "", 0});
    {
        Paragraph p;
        p.kind = ParaKind::NORMAL;
        p.text = "On the oak table rested an antique brass astrolabe [1], its engraved rings catching the "
                 "gentle candlelight. Every inscription had been carefully hyphenated and balanced for "
                 "unhurried evening study.";
        size_t pos = p.text.find("[1]");
        if (pos != std::string::npos) {
            p.spans.push_back({(uint32_t)pos, 3, STYLE_FOOTNOTE | STYLE_BOLD, "fn1"});
        }
        size_t it_pos = p.text.find("carefully hyphenated");
        if (it_pos != std::string::npos) {
            p.spans.push_back({(uint32_t)it_pos, 20, STYLE_ITALIC, ""});
        }
        c1.paragraphs.push_back(std::move(p));
    }
    c1.paragraphs.push_back({ParaKind::NORMAL,
        "\"Have you tried rotating the screen to portrait mode?\" asked Mr. Julian Brooks from the doorway.", {}, "", 0});
    c1.paragraphs.push_back({ParaKind::NORMAL,
        "\"I have indeed!\" Elena smiled. \"With the shoulder buttons turning every page and the "
        "blue-light warmth dialed up, it feels just like holding a pocket paperback.\"", {}, "", 0});
    c1.paragraphs.push_back({ParaKind::SCENE_BREAK, "* * *", {}, "", 0});
    c1.paragraphs.push_back({ParaKind::BLOCKQUOTE,
        "A good book is not merely text upon glass; it is light, rhythm, silence, and a voice that "
        "knows exactly when to pause.", {}, "", 0});
    c1.paragraphs.push_back({ParaKind::NORMAL,
        "Press X at any time to open the frosted-glass Quick Drawer — switch between Day and Night "
        "themes, glide the scaling blue-light warmth slider, pick your favorite font, or rotate "
        "between Landscape and Portrait. Press A to test synchronized word-by-word reading.", {}, "", 0});
    finalize_chapter_offsets(c1);

    /* Chapter 2 */
    Chapter c2;
    c2.title = "Chapter II — Voices in the Lantern";
    c2.paragraphs.push_back({ParaKind::CHAPTER_TITLE, "Chapter II — Voices in the Lantern", {}, "", 0});
    c2.paragraphs.push_back({ParaKind::NORMAL,
        "Drop your EPUB, TXT, Markdown, FB2, HTML, or DRM-free MOBI books into /media/RETROFW/books/ "
        "and E-Reader+ will automatically build your cover-art bookshelf, remember every page and "
        "bookmark, and track your estimated reading time per chapter.", {}, "", 0});
    c2.paragraphs.push_back({ParaKind::NORMAL,
        "When Neural Audio is active, each sentence is parsed with punctuation awareness — commas "
        "lift naturally, dialogue turns flow with conversational timing, and every single word "
        "highlights smoothly as it is spoken.", {}, "", 0});
    finalize_chapter_offsets(c2);

    out_book.total_book_chars = c1.total_chars + c2.total_chars;
    out_book.chapters.push_back(std::move(c1));
    out_book.chapters.push_back(std::move(c2));
}

} /* namespace ereader */
