#include "dictionary.h"
#include "hyphen.h"
#include "prosody.h"
#include "types.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>

using namespace ereader;

static void test_hyphenation() {
    auto p1 = hyphenate_english("reading");
    assert(!p1.empty());
    auto p2 = hyphenate_english("cat");
    assert(p2.empty()); /* Too short */
    auto p3 = hyphenate_english("international");
    assert(p3.size() >= 2);
    auto p4 = hyphenate_english("running");
    assert(!p4.empty());
    std::printf("[PASS] test_hyphenation\n");
}

static void test_prosody_parser() {
    ProsodyParser parser;
    parser.add_pronunciation("Aethelgard", "AY-thel-gard");

    Chapter ch;
    ch.title = "Chapter I";
    ch.paragraphs.push_back({ParaKind::CHAPTER_TITLE, "Chapter I — Aethelgard", {}, "", 0});
    ch.paragraphs.push_back({ParaKind::NORMAL,
        "Dr. Elena Vance met Mr. J. R. R. Brooks. Although the night was cold, she kept walking—never stopping.",
        {}, "", 30});
    ch.paragraphs.push_back({ParaKind::NORMAL,
        "\"Are you sure?\" she whispered.", {}, "", 160});
    ch.paragraphs.push_back({ParaKind::NORMAL,
        "\"Completely certain!\" he replied.", {}, "", 200});

    auto chunks = parser.parse_chapter(ch, 0);
    assert(chunks.size() == 5);

    /* 0: Chapter header -> Roman numeral expanded + slow deliberate pace & 1400ms pause + custom pron */
    assert(chunks[0].is_header);
    assert(chunks[0].pause_after_ms == 1400);
    assert(chunks[0].length_scale > 1.10f);
    assert(chunks[0].text.find("Chapter one") != std::string::npos);
    assert(chunks[0].text.find("AY-thel-gard") != std::string::npos);

    /* 1: Protected abbreviations (Dr., Mr., J., R.) must NOT split mid-name and expand cleanly! */
    assert(chunks[1].text.find("Doctor Elena Vance met Mister J. R. R. Brooks.") != std::string::npos);
    assert(chunks[1].pause_after_ms == 480);

    /* Literary text cleaning: footnote markers, currency, years, ordinals, King Roman numerals */
    Paragraph lit{ParaKind::NORMAL,
        "In 1685, King James II paid \xC2\xA3" "500 on the 21st of July[1]*.", {}, "", 300};
    auto lchunks = parser.parse_paragraph(lit, 0, 4, false);
    assert(lchunks.size() == 1);
    assert(lchunks[0].text.find("sixteen eighty five") != std::string::npos);
    assert(lchunks[0].text.find("King James the second") != std::string::npos);
    assert(lchunks[0].text.find("five hundred pounds") != std::string::npos);
    assert(lchunks[0].text.find("twenty first") != std::string::npos);
    assert(lchunks[0].text.find("[1]") == std::string::npos);
    assert(lchunks[0].text.find('*') == std::string::npos);

    /* 2: Comma kept intact inside clause, em-dash normalized to ", ", paragraph break 950ms */
    assert(chunks[2].text.find("cold, she kept walking, never stopping.") != std::string::npos);
    assert(chunks[2].pause_after_ms == 950);

    /* 3: Dialogue speaker turn detected! (ends with quote, next starts with quote -> 680ms) */
    assert(chunks[3].is_dialogue);
    assert(chunks[3].boundary == BoundaryType::DIALOGUE_TURN);
    assert(chunks[3].pause_after_ms == 680);
    assert(chunks[3].noise_scale > 0.70f);
    assert(!chunks[3].words.empty());

    /* Word timing estimation */
    ProsodyParser::populate_estimated_word_timings(chunks[3], 1500);
    assert(chunks[3].words.front().start_ms == 0);
    assert(chunks[3].words.back().end_ms == 1500);

    /* Vocoder tail-trimmer + cosine fade + silence append */
    std::vector<int16_t> pcm(24000, 0);
    for (size_t i = 0; i < 12000; i++) pcm[i] = 4000;
    ProsodyParser::trim_vocoder_tail(pcm, 24000, 80, 15);
    assert(pcm.size() == 12000 + (24000 * 15) / 1000);
    ProsodyParser::apply_cosine_edges(pcm, 24000, 6);
    assert(pcm.front() == 0);
    assert(std::abs(pcm.back()) < 200);
    size_t before = pcm.size();
    ProsodyParser::append_silence(pcm, 24000, 480);
    assert(pcm.size() == before + (24000 * 480) / 1000);

    std::printf("[PASS] test_prosody_parser (%zu chunks verified)\n", chunks.size());
}

static void test_dictionary() {
    OfflineDictionary d;
    std::string hw, def;
    assert(d.lookup("Astrolabe!", hw, def));
    assert(hw == "astrolabe");
    assert(d.lookup("lanterns", hw, def)); /* Plural inflection lookup */
    assert(hw == "lantern");
    std::printf("[PASS] test_dictionary\n");
}

int main() {
    test_hyphenation();
    test_prosody_parser();
    test_dictionary();
    std::printf("ALL CORE UNIT TESTS PASSED!\n");
    return 0;
}
