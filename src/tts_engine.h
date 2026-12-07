#pragma once

#include "prosody.h"
#include "types.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ereader {

enum class TtsBackendKind : int {
    HYBRID_DUALCORE    = 0, /* Dual-Engine: Tiny-Voca (F2/M2 Fast) + TinyTTS 1.22M (HQ) on MXU+AUX */
    KITTEN_PICO_NEURAL = 1, /* Optional SD override Kitten-TTS-2 Pico */
    PACED_PREVIEW      = 2  /* Gentle cadence preview while neural voice pack not installed */
};

struct ActiveSpeechHighlight {
    bool     active         = false;
    int      chapter_idx    = 0;
    uint32_t sent_offset    = 0;
    uint16_t sent_len       = 0;
    uint32_t word_offset    = 0;
    uint16_t word_len       = 0;
    uint32_t chunk_index    = 0;
    uint32_t total_chunks   = 0;
};

/*
 * Pluggable Neural TTS Synthesizer Interface.
 * Kitten-TTS-2 Pico (pure-C INT8 + Base MXU 1.0 + AUX DMAGP1) implements this
 * directly, emitting exact per-word millisecond timings from its 80 Hz duration
 * predictor for razor-accurate word-by-word karaoke highlighting.
 */
class ITtsBackend {
public:
    virtual ~ITtsBackend() = default;
    virtual TtsBackendKind kind() const = 0;
    virtual const char *name() const = 0;
    virtual int sample_rate() const = 0;
    virtual int last_sample_rate() const { return sample_rate(); }
    virtual bool is_neural_ready() const = 0;
    virtual bool synthesize(SpeechChunk &chunk,
                            int voice_idx,
                            float speed_mult,
                            std::vector<int16_t> &out_pcm) = 0;
};

struct BakeStatus {
    bool     active         = false;
    bool     finished       = false;
    int      done_chunks    = 0;
    int      total_chunks   = 0;
    int      skipped_cached = 0;
    int      cur_chapter    = 0;
    int      total_chapters = 0;
    uint32_t elapsed_ms     = 0;
    uint32_t avg_ms_synth   = 0;
};

struct UnknownWordEntry {
    std::string word;            /* Representative casing (e.g. "Barsoom") */
    int         count = 0;
    bool        is_proper = false;
    std::string custom_override; /* Non-empty if user already set a pronunciation */
};

class TtsEngine {
public:
    TtsEngine();
    ~TtsEngine();

    bool init(const std::string &voice_dir,
              const std::string &bundled_tts_dir,
              const std::string &pron_dict_path,
              const std::string &cache_dir = "",
              const std::string &audiobooks_dir = "");
    void shutdown();

    void set_active_book_id(const std::string &book_id);

    /* Quietly pre-synthesize next 2 sentences at current page into rolling disk cache while idle */
    void hint_reading_position(const Chapter &chapter,
                               int chapter_idx,
                               uint32_t start_byte_offset,
                               int voice_idx,
                               int speed_pct);
    void set_idle_prebuffer(bool enabled);
    bool is_aux_active() const;

    /* Start speaking from a specific chapter & byte offset */
    bool start_chapter(const Chapter &chapter,
                       int chapter_idx,
                       uint32_t start_byte_offset,
                       int voice_idx,
                       int speed_pct,
                       int sleep_minutes);

    /* Audition a single word/phrase live (bypasses disk cache so pronunciation edits are heard immediately!) */
    bool audition_word(const std::string &word, int voice_idx, int speed_pct);

    /* Resumable Chapter / Whole-Book Pre-Baker into permanent audiobooks/<book_id>/ (4:1 IMA-ADPCM!) */
    bool start_bake(const std::string &book_id,
                    const std::vector<SpeechChunk> &chunks,
                    const std::vector<int> &chunk_chapters,
                    int total_chapters,
                    int voice_idx,
                    int speed_pct);
    void stop_bake();
    bool is_baking() const { return state_baking_.load(); }
    BakeStatus get_bake_status() const;
    int count_baked_files(const std::string &book_id, uint64_t *bytes_out = nullptr) const;
    int delete_baked_book(const std::string &book_id);

    /* Scan chapters for words absent from Kokoro's US/UK lexicons (ranked for sci-fi/fantasy names!) */
    void scan_unknown_words(const Book &book,
                            int voice_idx,
                            std::vector<UnknownWordEntry> &out) const;

    /* Helper: split a chapter into speech chunks using the exact active ProsodyParser rules */
    void build_chapter_chunks(const Chapter &chapter,
                              int chapter_idx,
                              std::vector<SpeechChunk> &out_chunks) const;

    void pause();
    void resume();
    void toggle_pause();
    void stop();

    /* Sentence scrubbing (L/R while audio active) */
    void skip_sentences(int delta);

    void set_speed(int speed_pct);
    void set_voice(int voice_idx);
    void set_sleep_timer(int minutes); /* 0=off, >0=minutes, -1=end of chapter */
    int  reload_pronunciations();

    bool is_playing()   const { return state_playing_.load(); }
    bool is_paused()    const { return state_paused_.load(); }
    bool is_buffering() const { return state_buffering_.load(); }
    bool is_neural_loaded() const;
    const char *backend_name() const;
    static const char *voice_name(int voice_idx);
    static const char *voice_desc(int voice_idx);
    static int voice_count() { return 10; }

    /* Poll current active word/sentence highlight for UI sync + auto-page-turn */
    ActiveSpeechHighlight get_active_highlight() const;

    /* Returns true once when a chapter finishes naturally (for auto-next-chapter) */
    bool consume_chapter_finished();

    /* Remaining estimated seconds in current chapter at current speed */
    int estimated_remaining_sec() const;

    /* Called internally by SDL audio callback */
    void audio_callback(uint8_t *stream, int len);

private:
    struct ReadyAudioChunk {
        SpeechChunk chunk;
        uint32_t chunk_index = 0;
        std::vector<int16_t> pcm;
        size_t play_pos = 0;
    };

    void worker_loop();
    std::string cache_filename_for(const std::string &text, int voice_idx, int speed_pct) const;
    std::string cache_path_for(const std::string &text, int voice_idx, int speed_pct) const;
    std::string baked_path_for(const std::string &book_id, const std::string &text, int voice_idx, int speed_pct) const;
    bool load_from_cache(const std::string &path, SpeechChunk &chunk, std::vector<int16_t> &out_pcm) const;
    void save_to_cache(const std::string &path, const SpeechChunk &chunk, const std::vector<int16_t> &pcm, bool prune_lru = true);
    void prune_cache_lru();

    ProsodyParser parser_;
    ITtsBackend *backend_ = nullptr;
    uint32_t audio_dev_   = 0;
    int sample_rate_      = 22050;
    std::string cache_dir_;
    std::string audiobooks_dir_;
    std::string active_book_id_;
    std::string pron_path_;
    uint64_t pron_hash_ = 0;
    uint32_t cache_writes_ = 0;

    /* Idle pre-buffer queue (synthesizes top 2 sentences of current page into disk cache) */
    std::atomic<bool> idle_prebuf_enabled_{true};
    std::deque<SpeechChunk> prebuf_q_;
    int prebuf_voice_idx_ = 0;
    int prebuf_speed_pct_ = 100;

    /* Permanent Chapter / Whole-Book Pre-Baker state */
    std::atomic<bool> state_baking_{false};
    std::string bake_book_id_;
    std::vector<SpeechChunk> bake_chunks_;
    std::vector<int> bake_chunk_chapters_;
    size_t bake_next_idx_ = 0;
    int bake_voice_idx_ = 0;
    int bake_speed_pct_ = 100;
    BakeStatus bake_status_;
    uint32_t bake_start_ms_ = 0;
    uint64_t bake_synth_ms_sum_ = 0;
    int bake_synth_count_ = 0;
    bool bypass_cache_once_ = false;

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::thread worker_;
    bool quit_worker_ = false;

    std::vector<SpeechChunk> chapter_chunks_;
    size_t next_synth_idx_ = 0;
    std::deque<ReadyAudioChunk> ready_q_;
    ReadyAudioChunk last_completed_chunk_;
    bool has_last_completed_ = false;

    std::atomic<bool> state_playing_{false};
    std::atomic<bool> state_paused_{false};
    std::atomic<bool> state_buffering_{false};
    std::atomic<bool> chapter_finished_{false};

    int voice_idx_ = 0;
    int speed_pct_ = 100;
    int sleep_mode_min_ = 0;
    uint64_t sleep_deadline_ms_ = 0;
    float fade_out_gain_ = 1.0f;

    ActiveSpeechHighlight cur_hl_;
};

} /* namespace ereader */
