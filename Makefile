# E-Reader+ — Modern E-Reader & Dual-Core Neural TTS for RS-97 Plus (RetroFW 2.3+ / 2.4+)
#
#   make          # RS-97 Plus device binary (SDK 2.3 GCC 11.2.0 + MXU 1.0 + 330 MHz AUX)
#   make opk      # Gzip SquashFS OPK (build/ereader-plus.opk)
#   make test     # Run host C++ unit tests (prosody, hyphenation, dictionary, parsers)
#

APP       := ereader-plus
VERSION   := 0.7.1

SDK_DIR   ?= /home/sean/retrofw-dev/sdk-2.3
SYSROOT   ?= $(SDK_DIR)/mipsel-RetroFW-linux-uclibc/sysroot
CROSS     ?= $(SDK_DIR)/bin/mipsel-RetroFW-linux-uclibc-
CC        := $(CROSS)gcc
CXX       := $(CROSS)g++
STRIP     := $(CROSS)strip
AUX_DIR   ?= /home/sean/retrofw-aux

SRC_DIR   := src
SRCS      := $(SRC_DIR)/main.cpp \
             $(SRC_DIR)/gfx.cpp \
             $(SRC_DIR)/font_mgr.cpp \
             $(SRC_DIR)/hyphen.cpp \
             $(SRC_DIR)/layout.cpp \
             $(SRC_DIR)/book_parser.cpp \
             $(SRC_DIR)/library.cpp \
             $(SRC_DIR)/dictionary.cpp \
             $(SRC_DIR)/prosody.cpp \
             $(SRC_DIR)/nano_g2p.cpp \
             $(SRC_DIR)/tts_nano.cpp \
             $(SRC_DIR)/tiny_aux_host.cpp \
             $(SRC_DIR)/tts_engine.cpp

OBJS      := $(patsubst $(SRC_DIR)/%.cpp,build/mips/%.o,$(SRCS)) \
             build/mips/mxu_d16_mips.o \
             build/aux/libjzaux.o

CXXFLAGS_TARGET := -std=c++17 -Wall -Wextra -Wno-unused-parameter \
                   -O3 -mips32 -mhard-float -mno-mips16 \
                   -fomit-frame-pointer -fno-stack-protector -ffast-math \
                   -MMD -MP \
                   -DRETROFW=1 -DEREADER_NANO_ONLY=1 -DVERSION=\"$(VERSION)\" \
                   -I$(SRC_DIR) \
                   -I$(AUX_DIR)/include \
                   -I$(AUX_DIR)/lib \
                   -I$(SYSROOT)/usr/include/SDL2 \
                   -I$(SYSROOT)/usr/include/freetype2 \
                   -I$(SYSROOT)/usr/include

LDFLAGS_TARGET  := -L$(SYSROOT)/usr/lib \
                   -Wl,-rpath-link,$(SYSROOT)/usr/lib \
                   -lSDL2 -lSDL2_image -lgc200 -lfreetype -lzip -lexpat -lpng -ljpeg -lz \
                   -lpthread -lm -latomic

.PHONY: all opk test test-tinytts test-nano companion clean dirs

all: dirs build/mips/$(APP)

dirs:
	@mkdir -p build/mips build/aux build/test

build/mips/%.o: $(SRC_DIR)/%.cpp
	$(CXX) $(CXXFLAGS_TARGET) -c $< -o $@

-include $(wildcard build/mips/*.d)

build/mips/mxu_d16_mips.o: $(SRC_DIR)/mxu_d16_mips.S
	$(CC) -mips32 -mhard-float -mno-mips16 -O3 -c $< -o $@

build/aux/libjzaux.o: $(AUX_DIR)/lib/libjzaux.c
	$(CC) -O3 -mips32 -mhard-float -mno-mips16 -I$(AUX_DIR)/include -I$(AUX_DIR)/lib -c $< -o $@

build/mips/$(APP): dirs $(OBJS)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS_TARGET)
	$(STRIP) $@
	@echo "Built RS-97 Plus binary: $@"
	@ls -lh $@

opk: build/mips/$(APP)
	@rm -rf build/opk-root
	@mkdir -p build/opk-root/assets/fonts build/opk-root/assets/tts
	cp build/mips/$(APP) build/opk-root/
	cp opk/default.retrofw.desktop build/opk-root/
	cp opk/icon.png build/opk-root/
	cp assets/fonts/* build/opk-root/assets/fonts/
	cp assets/tts/nano_edge.ne8 assets/tts/nano_voices.bin \
	   assets/tts/nano_lex_us.bin assets/tts/nano_lex_gb.bin build/opk-root/assets/tts/
	mksquashfs build/opk-root build/$(APP).opk -all-root -noappend -no-exports -no-xattrs -comp gzip
	@echo "OPK ready: build/$(APP).opk"
	@ls -lh build/$(APP).opk
	@md5sum build/$(APP).opk

test: dirs
	g++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined \
	    -I$(SRC_DIR) \
	    tests/test_core.cpp $(SRC_DIR)/prosody.cpp $(SRC_DIR)/hyphen.cpp $(SRC_DIR)/dictionary.cpp \
	    -lm -o build/test/test_core
	./build/test/test_core

test-tinytts: dirs
	g++ -std=c++17 -O3 -Wall -Wextra -Wno-unused-parameter \
	    -I$(SRC_DIR) \
	    tests/test_tinytts.cpp $(SRC_DIR)/tiny_g2p.cpp $(SRC_DIR)/tts_tiny.cpp $(SRC_DIR)/tiny_aux_host.cpp \
	    -lm -o build/test/test_tinytts_o3
	./build/test/test_tinytts_o3

test-nano: dirs
	g++ -std=c++17 -O3 -Wall -Wextra -Wno-unused-parameter \
	    -I$(SRC_DIR) \
	    tests/test_nano.cpp $(SRC_DIR)/nano_g2p.cpp $(SRC_DIR)/tts_nano.cpp \
	    -lm -o build/test/test_nano_o3
	./build/test/test_nano_o3

companion:
	g++ -std=c++17 -O3 -march=native -ffast-math -funroll-loops \
	    -Wall -Wextra -Wno-unused-parameter \
	    -I$(SRC_DIR) -Icompanion/compat \
	    companion/ereader_baker_cli.cpp $(SRC_DIR)/book_parser.cpp \
	    $(SRC_DIR)/prosody.cpp $(SRC_DIR)/nano_g2p.cpp $(SRC_DIR)/tts_nano.cpp \
	    -lexpat -lz -lpthread -o companion/ereader-baker-cli
	@echo "Companion engine ready: companion/ereader-baker-cli"

clean:
	rm -rf build companion/ereader-baker-cli
