#pragma once
/*
 * Lightweight read-only libzip compatibility shim backed by zlib.
 * Lets the host PC Companion Baker compile src/book_parser.cpp UNMODIFIED
 * (zero libzip-dev dependency) so EPUB/FB2.zip parsing and sentence chunking
 * are 100% byte-identical to E-Reader+ on the RS-97 Plus.
 */

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <zlib.h>

typedef int64_t zip_int64_t;
typedef uint64_t zip_uint64_t;
typedef uint32_t zip_flags_t;

#define ZIP_RDONLY    16
#define ZIP_FL_NOCASE 1

struct zip_stat {
    zip_uint64_t valid;
    const char *name;
    zip_uint64_t index;
    zip_uint64_t size;
    zip_uint64_t comp_size;
    uint16_t comp_method;
};
typedef struct zip_stat zip_stat_t;

struct zip_entry_meta {
    std::string name;
    uint16_t method = 0;
    uint32_t comp_size = 0;
    uint32_t uncomp_size = 0;
    uint32_t local_hdr_off = 0;
};

struct zip {
    FILE *fp = nullptr;
    std::vector<zip_entry_meta> entries;
};
typedef struct zip zip_t;

struct zip_file {
    std::vector<uint8_t> data;
    size_t pos = 0;
};
typedef struct zip_file zip_file_t;

static inline uint16_t zcompat_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t zcompat_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void zip_stat_init(zip_stat_t *sb) {
    if (sb) std::memset(sb, 0, sizeof(*sb));
}

static inline zip_t *zip_open(const char *path, int /*flags*/, int *errorp) {
    if (errorp) *errorp = 0;
    FILE *fp = std::fopen(path, "rb");
    if (!fp) {
        if (errorp) *errorp = 1;
        return nullptr;
    }
    std::fseek(fp, 0, SEEK_END);
    long fsz = std::ftell(fp);
    if (fsz < 22) {
        std::fclose(fp);
        if (errorp) *errorp = 2;
        return nullptr;
    }

    /* Search last min(fsz, 65557) bytes for End of Central Directory (0x06054b50) */
    long search_len = (fsz > 65557) ? 65557 : fsz;
    std::vector<uint8_t> tail((size_t)search_len);
    std::fseek(fp, fsz - search_len, SEEK_SET);
    if ((long)std::fread(tail.data(), 1, (size_t)search_len, fp) != search_len) {
        std::fclose(fp);
        return nullptr;
    }

    long eocd_pos = -1;
    for (long i = search_len - 22; i >= 0; i--) {
        if (tail[(size_t)i] == 0x50 && tail[(size_t)i + 1] == 0x4b &&
            tail[(size_t)i + 2] == 0x05 && tail[(size_t)i + 3] == 0x06) {
            eocd_pos = i;
            break;
        }
    }
    if (eocd_pos < 0) {
        std::fclose(fp);
        if (errorp) *errorp = 3;
        return nullptr;
    }

    const uint8_t *eocd = tail.data() + eocd_pos;
    uint16_t n_entries = zcompat_u16(eocd + 10);
    uint32_t cd_size   = zcompat_u32(eocd + 12);
    uint32_t cd_off    = zcompat_u32(eocd + 16);
    if ((long)cd_off + (long)cd_size > fsz) {
        std::fclose(fp);
        if (errorp) *errorp = 4;
        return nullptr;
    }

    std::vector<uint8_t> cd(cd_size);
    std::fseek(fp, (long)cd_off, SEEK_SET);
    if (std::fread(cd.data(), 1, cd_size, fp) != cd_size) {
        std::fclose(fp);
        return nullptr;
    }

    zip_t *za = new zip_t();
    za->fp = fp;
    za->entries.reserve(n_entries);

    size_t p = 0;
    while (p + 46 <= cd_size) {
        if (zcompat_u32(cd.data() + p) != 0x02014b50U) break;
        uint16_t method  = zcompat_u16(cd.data() + p + 10);
        uint32_t csz     = zcompat_u32(cd.data() + p + 20);
        uint32_t usz     = zcompat_u32(cd.data() + p + 24);
        uint16_t nlen    = zcompat_u16(cd.data() + p + 28);
        uint16_t xlen    = zcompat_u16(cd.data() + p + 30);
        uint16_t clen    = zcompat_u16(cd.data() + p + 32);
        uint32_t lhoff   = zcompat_u32(cd.data() + p + 42);
        if (p + 46 + nlen > cd_size) break;
        zip_entry_meta m;
        m.name.assign((const char *)(cd.data() + p + 46), nlen);
        m.method        = method;
        m.comp_size     = csz;
        m.uncomp_size   = usz;
        m.local_hdr_off = lhoff;
        za->entries.push_back(std::move(m));
        p += 46 + nlen + xlen + clen;
    }
    return za;
}

static inline int zip_close(zip_t *za) {
    if (!za) return 0;
    if (za->fp) std::fclose(za->fp);
    delete za;
    return 0;
}

static inline zip_int64_t zip_get_num_entries(zip_t *za, zip_flags_t /*flags*/) {
    return za ? (zip_int64_t)za->entries.size() : 0;
}

static inline const char *zip_get_name(zip_t *za, zip_uint64_t index, zip_flags_t /*flags*/) {
    if (!za || index >= za->entries.size()) return nullptr;
    return za->entries[(size_t)index].name.c_str();
}

static inline zip_int64_t zip_name_locate(zip_t *za, const char *fname, zip_flags_t flags) {
    if (!za || !fname) return -1;
    bool nocase = (flags & ZIP_FL_NOCASE) != 0;
    size_t flen = std::strlen(fname);
    for (size_t i = 0; i < za->entries.size(); i++) {
        const std::string &en = za->entries[i].name;
        if (en.size() != flen) continue;
        if (!nocase) {
            if (en == fname) return (zip_int64_t)i;
        } else {
            bool eq = true;
            for (size_t k = 0; k < flen; k++) {
                if (std::tolower((unsigned char)en[k]) != std::tolower((unsigned char)fname[k])) {
                    eq = false;
                    break;
                }
            }
            if (eq) return (zip_int64_t)i;
        }
    }
    return -1;
}

static inline int zip_stat_index(zip_t *za, zip_uint64_t index, zip_flags_t /*flags*/, zip_stat_t *sb) {
    if (!za || !sb || index >= za->entries.size()) return -1;
    const auto &e = za->entries[(size_t)index];
    sb->valid       = 1;
    sb->name        = e.name.c_str();
    sb->index       = index;
    sb->size        = e.uncomp_size;
    sb->comp_size   = e.comp_size;
    sb->comp_method = e.method;
    return 0;
}

static inline zip_file_t *zip_fopen_index(zip_t *za, zip_uint64_t index, zip_flags_t /*flags*/) {
    if (!za || !za->fp || index >= za->entries.size()) return nullptr;
    const auto &e = za->entries[(size_t)index];
    uint8_t lh[30];
    std::fseek(za->fp, (long)e.local_hdr_off, SEEK_SET);
    if (std::fread(lh, 1, 30, za->fp) != 30) return nullptr;
    if (zcompat_u32(lh) != 0x04034b50U) return nullptr;
    uint16_t nlen = zcompat_u16(lh + 26);
    uint16_t xlen = zcompat_u16(lh + 28);
    std::fseek(za->fp, (long)e.local_hdr_off + 30 + nlen + xlen, SEEK_SET);

    std::vector<uint8_t> comp(e.comp_size);
    if (e.comp_size > 0 && std::fread(comp.data(), 1, e.comp_size, za->fp) != e.comp_size) {
        return nullptr;
    }

    zip_file_t *zf = new zip_file_t();
    if (e.method == 0) {
        zf->data = std::move(comp);
        return zf;
    } else if (e.method == 8) {
        zf->data.resize(e.uncomp_size);
        z_stream zs{};
        if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) {
            delete zf;
            return nullptr;
        }
        zs.next_in   = comp.data();
        zs.avail_in  = (uInt)comp.size();
        zs.next_out  = zf->data.data();
        zs.avail_out = (uInt)zf->data.size();
        int ret = inflate(&zs, Z_FINISH);
        size_t got = zs.total_out;
        inflateEnd(&zs);
        if (ret != Z_STREAM_END && ret != Z_OK && got < e.uncomp_size) {
            delete zf;
            return nullptr;
        }
        zf->data.resize(got);
        return zf;
    }
    delete zf;
    return nullptr;
}

static inline zip_int64_t zip_fread(zip_file_t *zf, void *buf, zip_uint64_t nbytes) {
    if (!zf || !buf) return -1;
    if (zf->pos >= zf->data.size()) return 0;
    size_t avail = zf->data.size() - zf->pos;
    size_t take  = (nbytes < avail) ? (size_t)nbytes : avail;
    std::memcpy(buf, zf->data.data() + zf->pos, take);
    zf->pos += take;
    return (zip_int64_t)take;
}

static inline int zip_fclose(zip_file_t *zf) {
    delete zf;
    return 0;
}
