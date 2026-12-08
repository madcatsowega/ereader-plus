/*
 * E-Reader+ PC Companion Baker CLI (Kokoro Nano Multi-Core Engine)
 *
 * Compiles the EXACT same C++ BookParser, ProsodyParser, NanoG2P, NanoTtsEngine,
 * and 4:1 IMA-ADPCM TTC2 cache format as E-Reader+ on the RS-97 Plus so baked
 * audiobooks achieve a 100% cache hit rate with exact word-by-word karaoke sync.
 */

#include "book_parser.h"
#include "nano_g2p.h"
#include "prosody.h"
#include "tts_nano.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#endif
#include <thread>
#include <unordered_map>
#include <vector>

using namespace ereader;

namespace {

static const int kNanoVoiceMap[8] = { 0, 6, 1, 2, 3, 4, 5, 7 };

static const char *kVoiceNames[8] = {
    "Kokoro Heart (US)",
    "Kokoro George (UK)",
    "Kokoro Bella (US)",
    "Kokoro Michael (US)",
    "Kokoro Fenrir (US)",
    "Kokoro Emma (UK)",
    "Kokoro Isabella (UK)",
    "Kokoro Lewis (UK)"
};

static const int kImaIndexTable[16] = {
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8,
};

static const int kImaStepTable[89] = {
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31,
    34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143,
    157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658,
    724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024,
    3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
};

static void encode_ima_adpcm(const int16_t *pcm, size_t n, std::vector<uint8_t> &out) {
    out.assign((n + 1) / 2, 0);
    int pred = 0;
    int idx = 0;
    for (size_t i = 0; i < n; i++) {
        int diff = (int)pcm[i] - pred;
        int sign = 0;
        if (diff < 0) { sign = 8; diff = -diff; }
        int step = kImaStepTable[idx];
        int delta = 0;
        int vpdiff = step >> 3;
        if (diff >= step) { delta |= 4; diff -= step; vpdiff += step; }
        step >>= 1;
        if (diff >= step) { delta |= 2; diff -= step; vpdiff += step; }
        step >>= 1;
        if (diff >= step) { delta |= 1; vpdiff += step; }
        if (sign) pred -= vpdiff;
        else      pred += vpdiff;
        if (pred > 32767) pred = 32767;
        else if (pred < -32768) pred = -32768;
        idx += kImaIndexTable[delta];
        if (idx < 0) idx = 0;
        else if (idx > 88) idx = 88;
        uint8_t nib = (uint8_t)(delta | sign);
        if ((i & 1U) == 0) out[i >> 1] = nib;
        else               out[i >> 1] |= (uint8_t)(nib << 4);
    }
}

static void decode_ima_adpcm(const uint8_t *in, size_t n, int16_t *pcm) {
    int pred = 0;
    int idx = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t nib = ((i & 1U) == 0) ? (in[i >> 1] & 0x0FU) : ((in[i >> 1] >> 4) & 0x0FU);
        int step = kImaStepTable[idx];
        int vpdiff = step >> 3;
        if (nib & 4) vpdiff += step;
        if (nib & 2) vpdiff += (step >> 1);
        if (nib & 1) vpdiff += (step >> 2);
        if (nib & 8) pred -= vpdiff;
        else         pred += vpdiff;
        if (pred > 32767) pred = 32767;
        else if (pred < -32768) pred = -32768;
        idx += kImaIndexTable[nib];
        if (idx < 0) idx = 0;
        else if (idx > 88) idx = 88;
        pcm[i] = (int16_t)pred;
    }
}

static bool load_ttc_file(const std::string &path,
                          std::vector<int16_t> &out_pcm,
                          uint32_t &out_sr,
                          std::vector<std::pair<uint32_t, uint32_t>> &out_words) {
    if (path.empty()) return false;
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t hdr[16];
    if (std::fread(hdr, 1, 16, f) != 16) { std::fclose(f); return false; }
    bool is_v1 = (std::memcmp(hdr, "TTC1", 4) == 0);
    bool is_v2 = (std::memcmp(hdr, "TTC2", 4) == 0);
    if (!is_v1 && !is_v2) { std::fclose(f); return false; }
    uint32_t sr = 0, nw = 0, ns = 0;
    std::memcpy(&sr, hdr + 4, 4);
    std::memcpy(&nw, hdr + 8, 4);
    std::memcpy(&ns, hdr + 12, 4);
    if (sr == 0 || ns == 0 || ns > 2000000 || nw > 4096) { std::fclose(f); return false; }
    out_words.resize(nw);
    for (uint32_t i = 0; i < nw; i++) {
        uint32_t se[2];
        if (std::fread(se, 4, 2, f) != 2) { std::fclose(f); return false; }
        out_words[i] = {se[0], se[1]};
    }
    out_pcm.resize(ns);
    if (is_v1) {
        if (std::fread(out_pcm.data(), 2, ns, f) != ns) { std::fclose(f); return false; }
    } else {
        size_t nb = (ns + 1U) / 2U;
        std::vector<uint8_t> enc(nb);
        if (std::fread(enc.data(), 1, nb, f) != nb) { std::fclose(f); return false; }
        decode_ima_adpcm(enc.data(), ns, out_pcm.data());
    }
    std::fclose(f);
    out_sr = sr;
    return true;
}

static uint64_t fnv1a_64(const std::string &s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

static std::string cache_filename_for(const std::string &text,
                                      int voice_idx,
                                      int speed_pct,
                                      uint64_t pron_hash) {
    std::string key = text + "|" + std::to_string(voice_idx) + "|" + std::to_string(speed_pct) + "|v4";
    if (pron_hash != 0) {
        key += "|p" + std::to_string((unsigned long long)pron_hash);
    }
    uint64_t h = fnv1a_64(key);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx.ttc", (unsigned long long)h);
    return std::string(buf);
}

static void apply_fast_start_split(std::vector<SpeechChunk> &chunks, size_t idx) {
    if (idx >= chunks.size()) return;
    const SpeechChunk &orig = chunks[idx];
    if (orig.text.size() < 75 || orig.words.size() < 10) return;

    int split_wi = -1;
    int max_w = std::min<int>((int)orig.words.size() - 4, 10);
    for (int wi = 3; wi <= max_w; wi++) {
        const std::string &w = orig.words[(size_t)wi].word;
        if (!w.empty()) {
            char last = w.back();
            if (last == ',' || last == ';' || last == ':') {
                split_wi = wi;
                break;
            }
        }
    }
    if (split_wi < 0) return;

    size_t text_split = std::string::npos;
    size_t search_from = 20;
    size_t search_to = std::min(orig.text.size() - 12, (size_t)95);
    for (size_t p = search_from; p < search_to; p++) {
        if (orig.text[p] == ',' || orig.text[p] == ';' || orig.text[p] == ':') {
            text_split = p + 1;
            break;
        }
    }
    if (text_split == std::string::npos || text_split >= orig.text.size() - 8) return;

    SpeechChunk first = orig;
    SpeechChunk rest  = orig;

    first.text = orig.text.substr(0, text_split);
    size_t rs = text_split;
    while (rs < orig.text.size() && orig.text[rs] == ' ') rs++;
    rest.text = orig.text.substr(rs);
    if (first.text.size() < 12 || rest.text.size() < 12) return;

    first.words.assign(orig.words.begin(), orig.words.begin() + split_wi + 1);
    rest.words.assign(orig.words.begin() + split_wi + 1, orig.words.end());
    if (first.words.empty() || rest.words.empty()) return;

    first.pause_after_ms = 120;
    first.boundary = BoundaryType::CLAUSE_COMMA;
    uint32_t split_off = rest.words.front().chapter_byte_offset;
    if (split_off > orig.text_offset && split_off < orig.text_offset + orig.text_length) {
        first.text_length = (uint16_t)(split_off - orig.text_offset);
        rest.text_offset  = split_off;
        rest.text_length  = (uint16_t)((orig.text_offset + orig.text_length) - split_off);
    }

    chunks[idx] = std::move(first);
    chunks.insert(chunks.begin() + (ptrdiff_t)idx + 1, std::move(rest));
}

static bool save_ttc2(const std::string &path,
                      const SpeechChunk &chunk,
                      const std::vector<int16_t> &pcm,
                      uint32_t sample_rate,
                      uint64_t *bytes_written = nullptr) {
    if (path.empty() || pcm.empty()) return false;
    std::string tmp = path + ".tmp";
    FILE *f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;

    uint32_t sr = sample_rate;
    uint32_t nw = (uint32_t)chunk.words.size();
    uint32_t ns = (uint32_t)pcm.size();
    std::fwrite("TTC2", 1, 4, f);
    std::fwrite(&sr, 4, 1, f);
    std::fwrite(&nw, 4, 1, f);
    std::fwrite(&ns, 4, 1, f);
    for (uint32_t i = 0; i < nw; i++) {
        uint32_t se[2] = { chunk.words[i].start_ms, chunk.words[i].end_ms };
        std::fwrite(se, 4, 2, f);
    }
    std::vector<uint8_t> enc;
    encode_ima_adpcm(pcm.data(), ns, enc);
    std::fwrite(enc.data(), 1, enc.size(), f);
    std::fclose(f);
#ifdef _WIN32
    std::remove(path.c_str());
#endif
    std::rename(tmp.c_str(), path.c_str());
    if (bytes_written) *bytes_written = 16ULL + (uint64_t)nw * 8ULL + (uint64_t)enc.size();
    return true;
}

static bool write_wav(const std::string &path, const std::vector<int16_t> &pcm, uint32_t sr) {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    uint32_t data_bytes = (uint32_t)(pcm.size() * 2);
    uint32_t riff_size  = 36 + data_bytes;
    uint16_t audio_fmt  = 1;
    uint16_t channels   = 1;
    uint32_t byte_rate  = sr * 2;
    uint16_t block_aln  = 2;
    uint16_t bits_ps    = 16;
    uint32_t fmt_size   = 16;
    std::fwrite("RIFF", 1, 4, f);
    std::fwrite(&riff_size, 4, 1, f);
    std::fwrite("WAVE", 1, 4, f);
    std::fwrite("fmt ", 1, 4, f);
    std::fwrite(&fmt_size, 4, 1, f);
    std::fwrite(&audio_fmt, 2, 1, f);
    std::fwrite(&channels, 2, 1, f);
    std::fwrite(&sr, 4, 1, f);
    std::fwrite(&byte_rate, 4, 1, f);
    std::fwrite(&block_aln, 2, 1, f);
    std::fwrite(&bits_ps, 2, 1, f);
    std::fwrite("data", 1, 4, f);
    std::fwrite(&data_bytes, 4, 1, f);
    if (!pcm.empty()) std::fwrite(pcm.data(), 2, pcm.size(), f);
    std::fclose(f);
    return true;
}

static std::string kokoro_ids_to_ipa(const std::vector<uint8_t> &ids) {
    std::string out;
    for (uint8_t id : ids) {
        switch (id) {
            case 0: break;
            case 16: out += ' '; break;
            case 24: out += "A"; break;
            case 25: out += "I"; break;
            case 31: out += "O"; break;
            case 33: out += "Q"; break;
            case 39: out += "W"; break;
            case 41: out += "Y"; break;
            case 42: out += "ᵊ"; break;
            case 43: out += "a"; break;
            case 44: out += "b"; break;
            case 46: out += "d"; break;
            case 48: out += "f"; break;
            case 50: out += "h"; break;
            case 51: out += "i"; break;
            case 52: out += "j"; break;
            case 53: out += "k"; break;
            case 54: out += "l"; break;
            case 55: out += "m"; break;
            case 56: out += "n"; break;
            case 58: out += "p"; break;
            case 61: out += "s"; break;
            case 62: out += "t"; break;
            case 63: out += "u"; break;
            case 64: out += "v"; break;
            case 65: out += "w"; break;
            case 68: out += "z"; break;
            case 69: out += "ɑ"; break;
            case 71: out += "ɒ"; break;
            case 72: out += "æ"; break;
            case 76: out += "ɔ"; break;
            case 81: out += "ð"; break;
            case 82: out += "ʤ"; break;
            case 83: out += "ə"; break;
            case 86: out += "ɛ"; break;
            case 87: out += "ɜ"; break;
            case 92: out += "ɡ"; break;
            case 102: out += "ɪ"; break;
            case 112: out += "ŋ"; break;
            case 119: out += "θ"; break;
            case 123: out += "ɹ"; break;
            case 131: out += "ʃ"; break;
            case 133: out += "ʧ"; break;
            case 135: out += "ʊ"; break;
            case 138: out += "ʌ"; break;
            case 147: out += "ʒ"; break;
            case 156: out += "ˈ"; break;
            case 157: out += "ˌ"; break;
            case 158: out += "ː"; break;
            case 177: out += "ᵻ"; break;
            default: break;
        }
    }
    return out;
}

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", c);
            out += b;
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

static std::string basename_of(const std::string &p) {
    size_t sl = p.find_last_of("/\\");
    return (sl == std::string::npos) ? p : p.substr(sl + 1);
}

static void mkdir_one(const std::string &d) {
#ifdef _WIN32
    _mkdir(d.c_str());
#else
    mkdir(d.c_str(), 0755);
#endif
}

static void mkdir_p(const std::string &dir) {
    if (dir.empty()) return;
    std::string cur;
    for (size_t i = 0; i < dir.size(); i++) {
        cur.push_back(dir[i]);
        if ((dir[i] == '/' || dir[i] == '\\') && cur.size() > 1) {
            mkdir_one(cur);
        }
    }
    mkdir_one(cur);
}

static bool synthesize_chunk_exact(nano::NanoTtsEngine &engine,
                                   SpeechChunk &chunk,
                                   int voice_idx,
                                   float speed_mult,
                                   std::vector<int16_t> &out_pcm) {
    out_pcm.clear();
    if (chunk.text.empty()) return false;
    int nv = (voice_idx >= 0 && voice_idx < 8) ? kNanoVoiceMap[voice_idx] : 0;
    float eff_speed = std::clamp(speed_mult / std::max(0.88f, chunk.length_scale / 1.05f), 0.65f, 1.85f);

    nano::NanoSynthResult res;
    if (!engine.synthesize(chunk.text, nv, eff_speed, res, 0) || res.pcm.empty()) {
        return false;
    }
    out_pcm = std::move(res.pcm);
    int sr = res.sample_rate;

    uint32_t speech_ms = (uint32_t)(((uint64_t)out_pcm.size() * 1000ULL) / (uint64_t)std::max(1, sr));
    if (!chunk.words.empty()) {
        if (res.word_end_ms.size() == chunk.words.size()) {
            uint32_t prev_end = 0;
            for (size_t i = 0; i < chunk.words.size(); i++) {
                chunk.words[i].start_ms = prev_end;
                chunk.words[i].end_ms   = res.word_end_ms[i];
                prev_end = res.word_end_ms[i];
            }
        } else {
            ProsodyParser::populate_estimated_word_timings(chunk, speech_ms);
        }
    }

    uint32_t lead_keep = (chunk.boundary == BoundaryType::MID_PHRASE_WRAP) ? 10 : 22;
    uint32_t trimmed_ms = ProsodyParser::trim_leading_silence(out_pcm, sr, 60, (int)lead_keep);
    if (trimmed_ms > 0) {
        for (auto &w : chunk.words) {
            w.start_ms = (w.start_ms > trimmed_ms) ? (w.start_ms - trimmed_ms) : 0;
            w.end_ms   = (w.end_ms   > trimmed_ms) ? (w.end_ms   - trimmed_ms) : 0;
        }
    }
    int tail_keep = (chunk.boundary == BoundaryType::MID_PHRASE_WRAP) ? 10
                  : (chunk.boundary == BoundaryType::CLAUSE_COMMA) ? 18 : 28;
    ProsodyParser::trim_vocoder_tail(out_pcm, sr, 60, tail_keep);
    ProsodyParser::apply_cosine_edges(out_pcm, sr, 6);
    ProsodyParser::append_silence(out_pcm, sr, chunk.pause_after_ms);
    return true;
}

static std::vector<int> parse_chapter_list(const std::string &spec, int n_chapters) {
    std::vector<int> out;
    if (spec.empty() || spec == "all") {
        for (int i = 0; i < n_chapters; i++) out.push_back(i);
        return out;
    }
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t dash = tok.find('-');
        if (dash != std::string::npos) {
            int a = std::atoi(tok.substr(0, dash).c_str());
            int b = std::atoi(tok.substr(dash + 1).c_str());
            for (int k = std::max(0, a); k <= std::min(n_chapters - 1, b); k++) out.push_back(k);
        } else {
            int v = std::atoi(tok.c_str());
            if (v >= 0 && v < n_chapters) out.push_back(v);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

static bool is_roman_numeral(const std::string &w) {
    if (w.empty() || w.size() > 8) return false;
    for (char c : w) {
        if (c != 'I' && c != 'V' && c != 'X' && c != 'L' && c != 'C' && c != 'D' && c != 'M') return false;
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s <info|scan-oov|audition|bake> [options]\n"
            "  --book <path>         Input EPUB/TXT/MD/FB2/HTML/MOBI\n"
            "  --remote-path <path>  Device path for exact RS-97 book_id (default: /media/RETROFW/ebooks/<basename>)\n"
            "  --assets <dir>        Directory with nano_edge.ne8, nano_voices.bin, nano_lex_{us,gb}.bin\n"
            "  --pron <path>         Optional pronunciations.txt file\n"
            "  --voice <0..7>        Kokoro voice index (default 0)\n"
            "  --speed <75..200>     Speed percent (default 100)\n"
            "  --chapters <all|0,2-4> Chapter indices to bake\n"
            "  --threads <N>         Worker threads (default auto)\n"
            "  --quality <studio|fast> studio=D16_ALL (default), fast=Q8_BLOCKS_D16_IO\n"
            "  --out-dir <dir>       Output audiobooks root dir (creates <out-dir>/<book_id>/)\n"
            "  --out <wav>           Output WAV file for audition\n"
            "  --text <string>       Text to synthesize for audition\n"
            "  --export-wav <wav>    Optional concatenated WAV export during bake\n"
            "  --limit <N>           Max OOV words to return (default 200)\n",
            argv[0]);
        return 1;
    }

    std::string cmd = argv[1];
    std::string book_path, remote_path, assets_dir = "assets/tts", pron_path, out_dir, out_wav, text, export_wav;
    std::string chapters_spec = "all";
    std::string quality = "studio";
    int voice_idx = 0;
    int speed_pct = 100;
    int threads = (int)std::max(1u, std::thread::hardware_concurrency());
    int limit = 200;
    int chapter_idx = 0;

    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if      (a == "--book")        book_path = next_val();
        else if (a == "--remote-path") remote_path = next_val();
        else if (a == "--assets")      assets_dir = next_val();
        else if (a == "--pron")        pron_path = next_val();
        else if (a == "--voice")       voice_idx = std::clamp(std::atoi(next_val().c_str()), 0, 7);
        else if (a == "--speed")       speed_pct = std::clamp(std::atoi(next_val().c_str()), 75, 200);
        else if (a == "--chapters")    chapters_spec = next_val();
        else if (a == "--chapter")     chapter_idx = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--threads")     threads = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--quality")     quality = next_val();
        else if (a == "--out-dir")     out_dir = next_val();
        else if (a == "--out")         out_wav = next_val();
        else if (a == "--text")        text = next_val();
        else if (a == "--export-wav")  export_wav = next_val();
        else if (a == "--limit")       limit = std::max(10, std::atoi(next_val().c_str()));
    }

    std::string nm = assets_dir + "/nano_edge.ne8";
    std::string nv = assets_dir + "/nano_voices.bin";
    std::string nu = assets_dir + "/nano_lex_us.bin";
    std::string ng = assets_dir + "/nano_lex_gb.bin";

    auto compute_rs97_book_id = [&]() -> std::string {
        std::string rp = remote_path.empty()
            ? ("/media/RETROFW/ebooks/" + basename_of(book_path))
            : remote_path;
        return make_book_id(rp);
    };

    if (cmd == "info") {
        if (book_path.empty()) { std::fprintf(stderr, "Missing --book\n"); return 2; }
        Book book;
        if (!load_book(book_path, book)) {
            std::fprintf(stderr, "Failed to load book: %s\n", book_path.c_str());
            return 3;
        }
        ProsodyParser parser;
        uint64_t pron_hash = 0;
        int pron_count = 0;
        if (!pron_path.empty()) {
            nano::NanoG2P g2p;
            pron_count = g2p.load_pronunciation_overrides(pron_path);
            pron_hash  = g2p.pronunciation_hash();
        }
        std::string bid = compute_rs97_book_id();
        std::string rp = remote_path.empty() ? ("/media/RETROFW/ebooks/" + basename_of(book_path)) : remote_path;
        int total_chunks = 0;
        std::cout << "{\"ok\":true"
                  << ",\"title\":\"" << json_escape(book.title) << "\""
                  << ",\"author\":\"" << json_escape(book.author) << "\""
                  << ",\"book_id\":\"" << bid << "\""
                  << ",\"remote_path\":\"" << json_escape(rp) << "\""
                  << ",\"pron_count\":" << pron_count
                  << ",\"pron_hash\":\"" << pron_hash << "\""
                  << ",\"chapters\":[";
        for (size_t i = 0; i < book.chapters.size(); i++) {
            ensure_chapter_loaded(book, (int)i);
            auto chunks = parser.parse_chapter(book.chapters[i], (int)i);
            apply_fast_start_split(chunks, 0);
            total_chunks += (int)chunks.size();
            if (i > 0) std::cout << ",";
            std::cout << "{\"index\":" << i
                      << ",\"title\":\"" << json_escape(book.chapters[i].title) << "\""
                      << ",\"chars\":" << book.chapters[i].total_chars
                      << ",\"chunks\":" << chunks.size() << "}";
        }
        std::cout << "],\"total_chunks\":" << total_chunks << "}\n";
        return 0;
    }

    if (cmd == "chapter") {
        if (book_path.empty()) { std::fprintf(stderr, "Missing --book\n"); return 2; }
        Book book;
        if (!load_book(book_path, book)) {
            std::fprintf(stderr, "Failed to load book: %s\n", book_path.c_str());
            return 3;
        }
        if (book.chapters.empty()) { std::fprintf(stderr, "Book has no chapters\n"); return 3; }
        int ci = std::clamp(chapter_idx, 0, (int)book.chapters.size() - 1);
        ensure_chapter_loaded(book, ci);
        const Chapter &ch = book.chapters[(size_t)ci];

        uint64_t pron_hash = 0;
        if (!pron_path.empty()) {
            nano::NanoG2P g2p;
            g2p.load_pronunciation_overrides(pron_path);
            pron_hash = g2p.pronunciation_hash();
        }
        ProsodyParser parser;
        auto chunks = parser.parse_chapter(ch, ci);
        apply_fast_start_split(chunks, 0);

        std::string bid = compute_rs97_book_id();
        std::cout << "{\"ok\":true"
                  << ",\"book_id\":\"" << bid << "\""
                  << ",\"chapter_idx\":" << ci
                  << ",\"chapter_title\":\"" << json_escape(ch.title) << "\""
                  << ",\"total_chars\":" << ch.total_chars
                  << ",\"pron_hash\":\"" << pron_hash << "\""
                  << ",\"paragraphs\":[";
        for (size_t i = 0; i < ch.paragraphs.size(); i++) {
            const auto &p = ch.paragraphs[i];
            if (i > 0) std::cout << ",";
            std::cout << "{\"kind\":" << (int)p.kind
                      << ",\"offset\":" << p.chapter_byte_offset
                      << ",\"text\":\"" << json_escape(p.text) << "\"}";
        }
        std::cout << "],\"chunks\":[";
        for (size_t i = 0; i < chunks.size(); i++) {
            const auto &c = chunks[i];
            std::string cf = cache_filename_for(c.text, voice_idx, speed_pct, pron_hash);
            if (i > 0) std::cout << ",";
            std::cout << "{\"index\":" << i
                      << ",\"text\":\"" << json_escape(c.text) << "\""
                      << ",\"offset\":" << c.text_offset
                      << ",\"len\":" << c.text_length
                      << ",\"pause_ms\":" << c.pause_after_ms
                      << ",\"boundary\":" << (int)c.boundary
                      << ",\"length_scale\":" << c.length_scale
                      << ",\"cache_file\":\"" << cf << "\""
                      << ",\"words\":[";
            for (size_t wi = 0; wi < c.words.size(); wi++) {
                const auto &w = c.words[wi];
                if (wi > 0) std::cout << ",";
                std::cout << "{\"w\":\"" << json_escape(w.word) << "\""
                          << ",\"o\":" << w.chapter_byte_offset
                          << ",\"l\":" << w.byte_len << "}";
            }
            std::cout << "]}";
        }
        std::cout << "]}\n";
        return 0;
    }

    if (cmd == "serve") {
        nano::NanoTtsEngine engine;
        if (!engine.load(nm, nv, nu, ng)) {
            std::fprintf(stderr, "Failed to load Kokoro Nano from %s\n", assets_dir.c_str());
            return 4;
        }
        int pcnt = 0;
        if (!pron_path.empty()) pcnt = engine.load_pronunciation_overrides(pron_path);
        std::cout << "{\"ok\":true,\"ready\":true,\"pron_count\":" << pcnt
                  << ",\"pron_hash\":\"" << engine.pronunciation_hash() << "\"}\n" << std::flush;

        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;

            std::vector<std::string> f;
            size_t pos = 0;
            while (true) {
                size_t tab = line.find('\t', pos);
                if (tab == std::string::npos) { f.push_back(line.substr(pos)); break; }
                f.push_back(line.substr(pos, tab - pos));
                pos = tab + 1;
            }
            if (f.empty()) continue;

            if (f[0] == "RELOAD" && f.size() >= 2) {
                int c = engine.load_pronunciation_overrides(f[1]);
                std::cout << "{\"ok\":true,\"pron_count\":" << c
                          << ",\"pron_hash\":\"" << engine.pronunciation_hash() << "\"}\n" << std::flush;
                continue;
            }

            if (f[0] == "RENDER" && f.size() >= 11) {
                /* RENDER \t voice \t speed \t quality \t boundary \t pause_ms \t len_scale \t n_words \t ttc_path \t wav_path \t text */
                int v  = std::clamp(std::atoi(f[1].c_str()), 0, 7);
                int sp = std::clamp(std::atoi(f[2].c_str()), 75, 200);
                std::string q = f[3];
                int bnd = std::atoi(f[4].c_str());
                int pms = std::atoi(f[5].c_str());
                float lsc = (float)std::atof(f[6].c_str());
                if (lsc < 0.5f || lsc > 2.0f) lsc = 1.05f;
                int nw = std::max(0, std::atoi(f[7].c_str()));
                std::string ttc_p = f[8];
                std::string wav_p = f[9];
                std::string txt   = f[10];
                for (size_t k = 11; k < f.size(); k++) { txt += " "; txt += f[k]; }

                auto t0 = std::chrono::steady_clock::now();
                std::vector<int16_t> pcm;
                uint32_t sr = 24000;
                std::vector<std::pair<uint32_t, uint32_t>> timings;
                bool from_cache = false;

                if (!ttc_p.empty() && load_ttc_file(ttc_p, pcm, sr, timings)) {
                    if (nw == 0 || (int)timings.size() == nw) {
                        from_cache = true;
                    } else {
                        pcm.clear();
                        timings.clear();
                    }
                }

                if (!from_cache) {
                    engine.set_compute_mode(q == "fast" ? nano::NanoComputeMode::Q8_BLOCKS_D16_IO
                                                        : nano::NanoComputeMode::D16_ALL);
                    SpeechChunk chunk;
                    chunk.text           = txt;
                    chunk.boundary       = (BoundaryType)bnd;
                    chunk.pause_after_ms = (uint32_t)std::max(0, pms);
                    chunk.length_scale   = lsc;
                    /* Populate dummy word entries so Kokoro word_end_ms maps 1:1 */
                    std::istringstream iss(txt);
                    std::string tok;
                    while (iss >> tok) {
                        WordSpanTiming wt;
                        wt.word = tok;
                        chunk.words.push_back(std::move(wt));
                    }
                    if (nw > 0 && (int)chunk.words.size() != nw) {
                        chunk.words.resize((size_t)nw);
                    }
                    if (!synthesize_chunk_exact(engine, chunk, v, (float)sp / 100.0f, pcm) || pcm.empty()) {
                        std::cout << "{\"ok\":false,\"error\":\"synthesis failed\"}\n" << std::flush;
                        continue;
                    }
                    sr = 24000;
                    timings.reserve(chunk.words.size());
                    for (const auto &w : chunk.words) timings.push_back({w.start_ms, w.end_ms});
                }

                if (!write_wav(wav_p, pcm, sr)) {
                    std::cout << "{\"ok\":false,\"error\":\"wav write failed\"}\n" << std::flush;
                    continue;
                }
                auto t1 = std::chrono::steady_clock::now();
                int synth_ms = (int)std::chrono::duration<double, std::milli>(t1 - t0).count();
                int dur_ms   = (int)((double)pcm.size() * 1000.0 / (double)std::max<uint32_t>(1, sr));

                std::cout << "{\"ok\":true,\"from_cache\":" << (from_cache ? "true" : "false")
                          << ",\"duration_ms\":" << dur_ms
                          << ",\"synth_ms\":" << synth_ms
                          << ",\"timings\":[";
                for (size_t i = 0; i < timings.size(); i++) {
                    if (i > 0) std::cout << ",";
                    std::cout << "[" << timings[i].first << "," << timings[i].second << "]";
                }
                std::cout << "]}\n" << std::flush;
                continue;
            }
            std::cout << "{\"ok\":false,\"error\":\"unknown command\"}\n" << std::flush;
        }
        return 0;
    }

    if (cmd == "scan-oov") {
        if (book_path.empty()) { std::fprintf(stderr, "Missing --book\n"); return 2; }
        Book book;
        if (!load_book(book_path, book)) {
            std::fprintf(stderr, "Failed to load book: %s\n", book_path.c_str());
            return 3;
        }
        nano::NanoG2P g2p;
        if (!g2p.load(nu, ng)) {
            std::fprintf(stderr, "Failed to load lexicons from %s\n", assets_dir.c_str());
            return 4;
        }
        if (!pron_path.empty()) g2p.load_pronunciation_overrides(pron_path);
        char accent = (voice_idx == 1 || voice_idx == 5 || voice_idx == 6 || voice_idx == 7) ? 'b' : 'a';

        struct Stat { std::string display; int count = 0; int cap_count = 0; };
        std::unordered_map<std::string, Stat> counts;
        counts.reserve(8192);

        for (size_t ci = 0; ci < book.chapters.size(); ci++) {
            ensure_chapter_loaded(book, (int)ci);
            const auto &ch = book.chapters[ci];
            for (const auto &p : ch.paragraphs) {
                const std::string &s = p.text;
                size_t i = 0, n = s.size();
                while (i < n) {
                    while (i < n && !std::isalpha((unsigned char)s[i])) i++;
                    size_t st = i;
                    while (i < n) {
                        unsigned char c = (unsigned char)s[i];
                        if (std::isalpha(c)) { i++; continue; }
                        if ((c == '\'' || c == '-') && i + 1 < n && std::isalpha((unsigned char)s[i + 1])) {
                            i++; continue;
                        }
                        if (c == 0xE2 && i + 3 < n && (unsigned char)s[i + 1] == 0x80 &&
                            (unsigned char)s[i + 2] == 0x99 && std::isalpha((unsigned char)s[i + 3])) {
                            i += 3; continue;
                        }
                        break;
                    }
                    if (i > st + 1) {
                        std::string raw = s.substr(st, i - st);
                        std::string clean;
                        clean.reserve(raw.size());
                        for (size_t k = 0; k < raw.size(); k++) {
                            if ((unsigned char)raw[k] == 0xE2 && k + 2 < raw.size() &&
                                (unsigned char)raw[k + 1] == 0x80 && (unsigned char)raw[k + 2] == 0x99) {
                                clean.push_back('\''); k += 2;
                            } else {
                                clean.push_back(raw[k]);
                            }
                        }
                        if (clean.size() > 3 && clean.substr(clean.size() - 2) == "'s") {
                            clean.resize(clean.size() - 2);
                        }
                        if (clean.size() < 2 || is_roman_numeral(clean)) continue;
                        std::string low;
                        low.reserve(clean.size());
                        for (unsigned char c : clean) low.push_back((char)std::tolower(c));
                        auto &e = counts[low];
                        if (e.display.empty()) e.display = clean;
                        if (std::isupper((unsigned char)clean[0])) {
                            e.cap_count++;
                            if (std::islower((unsigned char)e.display[0])) e.display = clean;
                        }
                        e.count++;
                    }
                }
            }
        }

        struct Row {
            std::string word;
            int count;
            bool is_proper;
            std::string custom_override;
            std::string ipa;
        };
        std::vector<Row> rows;
        for (const auto &kv : counts) {
            const std::string &w = kv.second.display;
            std::string ov = g2p.get_custom_override(w);
            bool known = g2p.is_in_lexicon(w, accent);
            if (!known || !ov.empty()) {
                std::vector<uint8_t> ids, tags;
                g2p.phonemize(w, accent, ids, tags, nullptr);
                rows.push_back({w, kv.second.count, kv.second.cap_count * 2 >= kv.second.count, ov, kokoro_ids_to_ipa(ids)});
            }
        }
        std::sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) {
            int sa = a.count * (a.is_proper ? 3 : 1) + (a.custom_override.empty() ? 0 : 10000);
            int sb = b.count * (b.is_proper ? 3 : 1) + (b.custom_override.empty() ? 0 : 10000);
            if (sa != sb) return sa > sb;
            return a.word < b.word;
        });
        if ((int)rows.size() > limit) rows.resize((size_t)limit);

        std::cout << "{\"ok\":true,\"title\":\"" << json_escape(book.title) << "\",\"words\":[";
        for (size_t i = 0; i < rows.size(); i++) {
            if (i > 0) std::cout << ",";
            std::cout << "{\"word\":\"" << json_escape(rows[i].word) << "\""
                      << ",\"count\":" << rows[i].count
                      << ",\"proper\":" << (rows[i].is_proper ? "true" : "false")
                      << ",\"override\":\"" << json_escape(rows[i].custom_override) << "\""
                      << ",\"ipa\":\"" << json_escape(rows[i].ipa) << "\"}";
        }
        std::cout << "]}\n";
        return 0;
    }

    if (cmd == "audition") {
        if (text.empty() || out_wav.empty()) {
            std::fprintf(stderr, "audition requires --text and --out\n");
            return 2;
        }
        nano::NanoTtsEngine engine;
        if (!engine.load(nm, nv, nu, ng)) {
            std::fprintf(stderr, "Failed to load Kokoro Nano from %s\n", assets_dir.c_str());
            return 4;
        }
        if (!pron_path.empty()) engine.load_pronunciation_overrides(pron_path);
        engine.set_compute_mode(quality == "fast" ? nano::NanoComputeMode::Q8_BLOCKS_D16_IO
                                                  : nano::NanoComputeMode::D16_ALL);

        SpeechChunk chunk;
        chunk.text = text;
        if (!text.empty() && text.back() != '.' && text.back() != '!' && text.back() != '?') {
            chunk.text += ".";
        }
        chunk.boundary = BoundaryType::SENTENCE_END;
        chunk.pause_after_ms = 120;
        WordSpanTiming wt;
        wt.word = text;
        chunk.words.push_back(wt);

        auto t0 = std::chrono::steady_clock::now();
        std::vector<int16_t> pcm;
        bool ok = synthesize_chunk_exact(engine, chunk, voice_idx, (float)speed_pct / 100.0f, pcm);
        auto t1 = std::chrono::steady_clock::now();
        if (!ok || !write_wav(out_wav, pcm, 24000)) {
            std::fprintf(stderr, "Audition synthesis failed\n");
            return 5;
        }
        double synth_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double dur_ms   = (double)pcm.size() * 1000.0 / 24000.0;

        /* Also report exact IPA preview */
        nano::NanoG2P g2p;
        std::string ipa;
        if (g2p.load(nu, ng)) {
            if (!pron_path.empty()) g2p.load_pronunciation_overrides(pron_path);
            char accent = (voice_idx == 1 || voice_idx == 5 || voice_idx == 6 || voice_idx == 7) ? 'b' : 'a';
            std::vector<uint8_t> ids, tags;
            g2p.phonemize(text, accent, ids, tags, nullptr);
            ipa = kokoro_ids_to_ipa(ids);
        }

        std::cout << "{\"ok\":true,\"wav\":\"" << json_escape(out_wav) << "\""
                  << ",\"duration_ms\":" << (int)dur_ms
                  << ",\"synth_ms\":" << (int)synth_ms
                  << ",\"ipa\":\"" << json_escape(ipa) << "\"}\n";
        return 0;
    }

    if (cmd == "bake") {
        if (book_path.empty() || out_dir.empty()) {
            std::fprintf(stderr, "bake requires --book and --out-dir\n");
            return 2;
        }
        Book book;
        if (!load_book(book_path, book)) {
            std::fprintf(stderr, "Failed to load book: %s\n", book_path.c_str());
            return 3;
        }
        std::vector<int> ch_list = parse_chapter_list(chapters_spec, (int)book.chapters.size());
        if (ch_list.empty()) {
            std::fprintf(stderr, "No valid chapters selected\n");
            return 3;
        }

        ProsodyParser parser;
        struct BakeJob {
            SpeechChunk chunk;
            int chapter_idx;
            std::string filename;
        };
        std::vector<BakeJob> jobs;
        for (int ci : ch_list) {
            ensure_chapter_loaded(book, ci);
            auto chunks = parser.parse_chapter(book.chapters[(size_t)ci], ci);
            apply_fast_start_split(chunks, 0);
            for (auto &c : chunks) {
                if (c.text.empty()) continue;
                jobs.push_back({std::move(c), ci, ""});
            }
        }
        if (jobs.empty()) {
            std::fprintf(stderr, "No speech chunks found in selected chapters\n");
            return 3;
        }

        /* Load first engine on main thread so global read-only math LUTs initialize once safely */
        int n_workers = std::min<int>(threads, std::max<int>(1, (int)jobs.size()));
        std::vector<std::unique_ptr<nano::NanoTtsEngine>> engines((size_t)n_workers);
        for (int t = 0; t < n_workers; t++) {
            engines[(size_t)t] = std::make_unique<nano::NanoTtsEngine>();
            if (!engines[(size_t)t]->load(nm, nv, nu, ng)) {
                std::fprintf(stderr, "Failed to load Kokoro Nano assets from %s\n", assets_dir.c_str());
                return 4;
            }
            if (!pron_path.empty()) engines[(size_t)t]->load_pronunciation_overrides(pron_path);
            engines[(size_t)t]->set_compute_mode(quality == "fast"
                ? nano::NanoComputeMode::Q8_BLOCKS_D16_IO
                : nano::NanoComputeMode::D16_ALL);
        }

        uint64_t pron_hash = engines[0]->pronunciation_hash();
        std::string book_id = compute_rs97_book_id();
        std::string target_dir = out_dir + "/" + book_id;
        mkdir_p(target_dir);

        for (auto &j : jobs) {
            j.filename = target_dir + "/" + cache_filename_for(j.chunk.text, voice_idx, speed_pct, pron_hash);
        }

        std::cout << "{\"type\":\"start\""
                  << ",\"title\":\"" << json_escape(book.title) << "\""
                  << ",\"book_id\":\"" << book_id << "\""
                  << ",\"target_dir\":\"" << json_escape(target_dir) << "\""
                  << ",\"voice\":\"" << kVoiceNames[voice_idx] << "\""
                  << ",\"speed_pct\":" << speed_pct
                  << ",\"threads\":" << n_workers
                  << ",\"quality\":\"" << quality << "\""
                  << ",\"pron_hash\":\"" << pron_hash << "\""
                  << ",\"total\":" << jobs.size() << "}\n" << std::flush;

        bool want_wav = !export_wav.empty();
        std::vector<std::vector<int16_t>> wav_parts(want_wav ? jobs.size() : 0);

        std::atomic<size_t> next_idx{0};
        std::atomic<size_t> done_cnt{0};
        std::atomic<size_t> skip_cnt{0};
        std::atomic<uint64_t> total_audio_samples{0};
        std::atomic<uint64_t> total_bytes{0};
        std::atomic<int> cur_chap{jobs[0].chapter_idx};
        std::mutex io_mtx;
        auto t_start = std::chrono::steady_clock::now();
        auto last_emit = t_start;

        auto worker_fn = [&](int tid) {
            auto &eng = *engines[(size_t)tid];
            float speed = (float)speed_pct / 100.0f;
            while (true) {
                size_t i = next_idx.fetch_add(1);
                if (i >= jobs.size()) break;

                auto &job = jobs[i];
                cur_chap.store(job.chapter_idx);

                struct stat st{};
                bool exists = (!want_wav && stat(job.filename.c_str(), &st) == 0 && st.st_size > 20);
                if (exists) {
                    skip_cnt.fetch_add(1);
                    total_bytes.fetch_add((uint64_t)st.st_size);
                } else {
                    std::vector<int16_t> pcm;
                    if (synthesize_chunk_exact(eng, job.chunk, voice_idx, speed, pcm) && !pcm.empty()) {
                        uint64_t bw = 0;
                        save_ttc2(job.filename, job.chunk, pcm, 24000, &bw);
                        total_audio_samples.fetch_add((uint64_t)pcm.size());
                        total_bytes.fetch_add(bw);
                        if (want_wav) wav_parts[i] = std::move(pcm);
                    }
                }

                size_t d = done_cnt.fetch_add(1) + 1;
                auto now = std::chrono::steady_clock::now();
                bool emit = (d == jobs.size());
                if (!emit) {
                    std::lock_guard<std::mutex> lk(io_mtx);
                    double dt = std::chrono::duration<double>(now - last_emit).count();
                    if (dt >= 0.25 || d % 10 == 0) {
                        last_emit = now;
                        double el = std::max(0.001, std::chrono::duration<double>(now - t_start).count());
                        double asec = (double)total_audio_samples.load() / 24000.0;
                        double rts = asec / el;
                        std::cout << "{\"type\":\"progress\""
                                  << ",\"done\":" << d
                                  << ",\"total\":" << jobs.size()
                                  << ",\"skipped\":" << skip_cnt.load()
                                  << ",\"cur_chapter\":" << cur_chap.load()
                                  << ",\"audio_sec\":" << asec
                                  << ",\"elapsed_sec\":" << el
                                  << ",\"rt_speed\":" << rts
                                  << ",\"bytes\":" << total_bytes.load() << "}\n" << std::flush;
                    }
                }
            }
        };

        std::vector<std::thread> pool;
        for (int t = 0; t < n_workers; t++) pool.emplace_back(worker_fn, t);
        for (auto &th : pool) th.join();

        if (want_wav) {
            std::vector<int16_t> all_pcm;
            size_t tot_s = 0;
            for (const auto &v : wav_parts) tot_s += v.size();
            all_pcm.reserve(tot_s);
            for (const auto &v : wav_parts) all_pcm.insert(all_pcm.end(), v.begin(), v.end());
            write_wav(export_wav, all_pcm, 24000);
        }

        double el = std::max(0.001, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        double asec = (double)total_audio_samples.load() / 24000.0;
        std::cout << "{\"type\":\"done\""
                  << ",\"book_id\":\"" << book_id << "\""
                  << ",\"target_dir\":\"" << json_escape(target_dir) << "\""
                  << ",\"done\":" << done_cnt.load()
                  << ",\"total\":" << jobs.size()
                  << ",\"skipped\":" << skip_cnt.load()
                  << ",\"audio_sec\":" << asec
                  << ",\"elapsed_sec\":" << el
                  << ",\"rt_speed\":" << (asec / el)
                  << ",\"bytes\":" << total_bytes.load() << "}\n" << std::flush;
        return 0;
    }

    std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    return 1;
}
