#pragma once

#include "types.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ereader {

enum class BoundaryType : uint8_t {
    MID_PHRASE_WRAP = 0, /* 0 ms (safety split inside long unpunctuated clause) */
    CLAUSE_COMMA,        /* ~80 ms (natural comma pause — vocoder already adds breath) */
    SEMICOLON_COLON,     /* ~200 ms */
    SENTENCE_END,        /* ~340 ms (.) */
    QUESTION_EXCLAIM,    /* ~420 ms (?, !) */
    DIALOGUE_TURN,       /* ~480 ms (speaker switch between quoted paragraphs) */
    PARAGRAPH_BREAK,     /* ~700 ms (\n\n) */
    CHAPTER_HEADER       /* ~1100 ms (section / chapter title) */
};

struct WordSpanTiming {
    uint32_t chapter_byte_offset = 0;  /* Exact byte offset in Chapter for WordBox match */
    uint16_t byte_len            = 0;
    uint32_t start_ms            = 0;  /* Relative to start of SpeechChunk PCM */
    uint32_t end_ms              = 0;
    std::string word;
};

struct SpeechChunk {
    int          chapter_idx    = 0;
    int          para_idx       = 0;
    uint32_t     text_offset    = 0;   /* Start byte offset in Chapter */
    uint16_t     text_length    = 0;
    std::string  text;                 /* Normalized UTF-8 text WITH trailing punctuation */
    BoundaryType boundary       = BoundaryType::SENTENCE_END;
    uint16_t     pause_after_ms = 480;
    float        length_scale   = 1.08f;
    float        noise_scale    = 0.65f;
    float        noise_scale_w  = 0.80f;
    bool         is_dialogue    = false;
    bool         is_header      = false;
    std::vector<WordSpanTiming> words; /* Populated at parse time, timed at synth time */
};

class ProsodyParser {
public:
    ProsodyParser();

    /* Load optional user pronunciation overrides ("word = phonetic_respelling") */
    bool load_pronunciation_dict(const std::string &path);
    void add_pronunciation(const std::string &word, const std::string &replacement);

    /* Parse an entire Chapter into rhythmically annotated SpeechChunks */
    std::vector<SpeechChunk> parse_chapter(const Chapter &chapter, int chapter_idx) const;

    /* Parse a single paragraph (useful for testing or incremental queuing) */
    std::vector<SpeechChunk> parse_paragraph(const Paragraph &para,
                                             int chapter_idx,
                                             int para_idx,
                                             bool next_starts_with_quote) const;

    /* Audio post-processing helpers (used by TTS worker) */
    static uint32_t trim_leading_silence(std::vector<int16_t> &pcm,
                                         int sample_rate,
                                         int16_t amp_threshold = 60,
                                         int keep_lead_ms = 22);
    static void trim_vocoder_tail(std::vector<int16_t> &pcm,
                                  int sample_rate,
                                  int16_t amp_threshold = 80,
                                  int keep_decay_ms = 15);
    static void apply_cosine_edges(std::vector<int16_t> &pcm,
                                   int sample_rate,
                                   int fade_ms = 7);
    static void append_silence(std::vector<int16_t> &pcm,
                               int sample_rate,
                               int pause_ms);

    /* Estimate word timings proportionally when model durations aren't provided yet */
    static void populate_estimated_word_timings(SpeechChunk &chunk, uint32_t speech_ms);

private:
    std::unordered_map<std::string, std::string> pron_dict_;

    std::string normalize_tts_text(const std::string &raw) const;
    static bool is_protected_abbrev(const std::string &text, size_t period_pos);
    static bool starts_with_quote(const std::string &s);
    static bool ends_with_quote(const std::string &s);
    static bool contains_dialogue_quote(const std::string &s);
};

} /* namespace ereader */
