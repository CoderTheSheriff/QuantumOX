TARGET_WIN := no
ifeq ($(OS),Windows_NT)
	HOST_OS := Windows
	TARGET_WIN := yes
else
	HOST_OS := $(shell uname -s)
	ifneq (,$(findstring MINGW,$(HOST_OS)))
		TARGET_WIN := yes
	endif
	ifneq (,$(findstring MSYS,$(HOST_OS)))
		TARGET_WIN := yes
	endif
	ifneq (,$(findstring CYGWIN,$(HOST_OS)))
		TARGET_WIN := yes
	endif
endif

ifeq ($(COMP),mingw)
	TARGET_WIN := yes
endif

ifeq ($(TARGET_WIN),yes)
	EXE := quantumox.exe
else
	EXE := quantumox
endif

PGOBENCH ?= ./$(EXE) bench

EVALHASH := 4311a617a415f2e1
EVALFILE := $(EVALHASH).nn3u
EVALURL := https://raw.githubusercontent.com/official-quantumox/networks/main/$(EVALFILE)
EMBED_NET ?= yes
VERSION ?=

SRCS := benchmark.cpp bitboard.cpp evaluate.cpp main.cpp movegen.cpp movepicker.cpp nn3u/features/features.cpp nn3u/network.cpp search.cpp thread.cpp timeman.cpp tt.cpp u3p.cpp utttn.cpp
HEADERS := benchmark.h bitboard.h evaluate.h move.h movegen.h movepicker.h nn3u.h nn3u/nn3u.h nn3u/nn3u_common.h nn3u/simd.h nn3u/activations.h nn3u/accumulator.h nn3u/layers.h nn3u/features/features.h search.h thread.h timeman.h tt.h types.h u3p.h utttn.h
OBJS := $(SRCS:.cpp=.o)

COMP ?= gcc
ARCH ?= native
optimize ?= yes
debug ?= no
sanitize ?= none
STRIP := strip

ifeq ($(ARCH),native)
	NATIVE_OUT := $(shell sh ../scripts/native.sh 2>/dev/null | cut -d ' ' -f 1)
	ifneq ($(NATIVE_OUT),)
		override ARCH := $(NATIVE_OUT)
	else
		override ARCH := x86-64-avx2
	endif
endif

ifeq ($(ARCH),x86-64-modern)
	override ARCH := x86-64-sse41-popcnt
endif

BITS := 64
SIMD_FLAGS :=
SIMD_DEFS :=

ifeq ($(ARCH),x86-64-avx512icl)
	SIMD_FLAGS := -m64 -mpopcnt -msse3 -mssse3 -msse4.1 -mavx2 -mbmi -mbmi2 -mavx512f -mavx512bw -mavx512cd -mavx512dq -mavx512vl -mavx512vnni -mavx512vbmi -mavx512vbmi2 -mavx512vpopcntdq -mavx512bitalg
	SIMD_DEFS := -DUSE_POPCNT -DUSE_AVX2 -DUSE_PEXT -DUSE_AVX512 -DUSE_VNNI512 -DUSE_AVX512ICL
else ifeq ($(ARCH),x86-64-vnni512)
	SIMD_FLAGS := -m64 -mpopcnt -msse3 -mssse3 -msse4.1 -mavx2 -mbmi -mbmi2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni
	SIMD_DEFS := -DUSE_POPCNT -DUSE_AVX2 -DUSE_PEXT -DUSE_AVX512 -DUSE_VNNI512
else ifeq ($(ARCH),x86-64-avx512)
	SIMD_FLAGS := -m64 -mpopcnt -msse3 -mssse3 -msse4.1 -mavx2 -mbmi -mbmi2 -mavx512f -mavx512bw
	SIMD_DEFS := -DUSE_POPCNT -DUSE_AVX2 -DUSE_PEXT -DUSE_AVX512
else ifeq ($(ARCH),x86-64-avxvnni)
	SIMD_FLAGS := -m64 -mpopcnt -msse3 -mssse3 -msse4.1 -mavx2 -mbmi -mbmi2 -mavxvnni
	SIMD_DEFS := -DUSE_POPCNT -DUSE_AVX2 -DUSE_PEXT -DUSE_AVXVNNI
else ifeq ($(ARCH),x86-64-bmi2)
	SIMD_FLAGS := -m64 -mpopcnt -msse3 -mssse3 -msse4.1 -mavx2 -mbmi -mbmi2
	SIMD_DEFS := -DUSE_POPCNT -DUSE_AVX2 -DUSE_PEXT
else ifeq ($(ARCH),x86-64-avx2)
	SIMD_FLAGS := -m64 -mpopcnt -msse3 -mssse3 -msse4.1 -mavx2 -mbmi
	SIMD_DEFS := -DUSE_POPCNT -DUSE_AVX2
else ifeq ($(ARCH),x86-64-sse41-popcnt)
	SIMD_FLAGS := -m64 -mpopcnt -msse3 -mssse3 -msse4.1
	SIMD_DEFS := -DUSE_POPCNT -DUSE_SSE41
else ifeq ($(ARCH),x86-64-ssse3)
	SIMD_FLAGS := -m64 -msse3 -mssse3
	SIMD_DEFS := -DUSE_SSSE3
else ifeq ($(ARCH),x86-64-sse3-popcnt)
	SIMD_FLAGS := -m64 -mpopcnt -msse3
	SIMD_DEFS := -DUSE_POPCNT
else ifeq ($(ARCH),x86-64)
	SIMD_FLAGS := -m64 -msse -msse2
	SIMD_DEFS := -DUSE_SSE2
else ifeq ($(ARCH),x86-32)
	BITS := 32
	SIMD_FLAGS := -m32
else ifeq ($(ARCH),apple-silicon)
	SIMD_FLAGS := -mcpu=apple-m1
	SIMD_DEFS := -DUSE_NEON -DUSE_NEON_DOTPROD
else ifeq ($(ARCH),armv8-dotprod)
	SIMD_FLAGS := -march=armv8.2-a+dotprod
	SIMD_DEFS := -DUSE_NEON -DUSE_NEON_DOTPROD
else ifeq ($(ARCH),armv8)
	SIMD_FLAGS := -march=armv8-a
	SIMD_DEFS := -DUSE_NEON
else ifeq ($(ARCH),armv7-neon)
	BITS := 32
	SIMD_FLAGS := -march=armv7-a -mfpu=neon
	SIMD_DEFS := -DUSE_NEON
else ifeq ($(ARCH),armv7)
	BITS := 32
	SIMD_FLAGS := -march=armv7-a
else ifeq ($(ARCH),ppc-64-vsx)
	SIMD_FLAGS := -m64 -maltivec -mvsx
	SIMD_DEFS := -DUSE_VSX
else ifeq ($(ARCH),ppc-64-altivec)
	SIMD_FLAGS := -m64 -maltivec
	SIMD_DEFS := -DUSE_ALTIVEC
else ifeq ($(ARCH),ppc-64)
	SIMD_FLAGS := -m64
else ifeq ($(ARCH),loongarch64-lasx)
	SIMD_FLAGS := -mlasx
	SIMD_DEFS := -DUSE_LASX
else ifeq ($(ARCH),loongarch64-lsx)
	SIMD_FLAGS := -mlsx
	SIMD_DEFS := -DUSE_LSX
else ifeq ($(ARCH),loongarch64)
	SIMD_FLAGS :=
else ifeq ($(ARCH),general-32)
	BITS := 32
	SIMD_FLAGS :=
else
	SIMD_FLAGS :=
endif

ifeq ($(COMP),gcc)
	CXX := g++
else ifeq ($(COMP),clang)
	CXX := clang++
else ifeq ($(COMP),mingw)
	CXX := x86_64-w64-mingw32-g++
else ifeq ($(COMP),icx)
	CXX := icpx
else
	CXX := g++
endif

CXXFLAGS := -std=c++20 -Wall -Wextra -Wcast-qual -fno-rtti $(SIMD_FLAGS) $(SIMD_DEFS)
DEPENDFLAGS := -std=c++20 $(SIMD_DEFS)
LDFLAGS := -pthread

ifneq ($(VERSION),)
	CXXFLAGS += -DQUANTUMOX_VERSION=\"$(VERSION)\"
endif

ifeq ($(optimize),yes)
	CXXFLAGS += -O3 -funroll-loops -fomit-frame-pointer -fno-math-errno -fstrict-aliasing -ftree-vectorize -fvisibility=hidden -DNDEBUG
	ifeq ($(COMP),gcc)
		CXXFLAGS += -flto=auto -falign-functions=32 -falign-loops=32
		ifeq ($(HOST_OS),Linux)
			CXXFLAGS += -fno-semantic-interposition
		endif
		LDFLAGS += -flto=auto
	else ifeq ($(COMP),clang)
		CXXFLAGS += -flto=thin
		LDFLAGS += -flto=thin
	else ifeq ($(COMP),icx)
		CXXFLAGS += -flto
		LDFLAGS += -flto
	endif
endif

ifeq ($(debug),yes)
	CXXFLAGS += -g -O0
else
	CXXFLAGS += -DNDEBUG
endif

ifneq ($(sanitize),none)
	CXXFLAGS += -fsanitize=$(sanitize) -g
	LDFLAGS += -fsanitize=$(sanitize)
endif

ifeq ($(TARGET_WIN),yes)
	LDFLAGS += -static -static-libgcc -static-libstdc++
endif

CXXFLAGS += $(EXTRACXXFLAGS)
LDFLAGS += $(EXTRALDFLAGS)

.PHONY: default help build profile-build all strip objclean profileclean clean config-sanity pgo-generate pgo-use net

default: help

help:
	@echo ""
	@echo "QuantumOX 1.0.0 Build System"
	@echo ""
	@echo "Usage:"
	@echo "  make -j build [ARCH=arch] [COMP=gcc|clang|mingw|icx] [VERSION=ver]"
	@echo "  make -j profile-build [ARCH=arch] [COMP=gcc|clang] [VERSION=ver]"
	@echo ""
	@echo "Targets:"
	@echo "  help           Show build instructions and supported architectures"
	@echo "  build          Compile optimized QuantumOX binary"
	@echo "  profile-build  Compile PGO-optimized QuantumOX binary via bench"
	@echo "  strip          Strip debug symbols from executable"
	@echo "  objclean       Remove object and dependency files"
	@echo "  profileclean   Remove PGO profile artifacts"
	@echo "  clean          Remove objects and profile artifacts"
	@echo ""
	@echo "Architectures (auto-detected via ../scripts/native.sh when ARCH=native):"
	@echo "  native, x86-64-avx512icl, x86-64-vnni512, x86-64-avx512, x86-64-avxvnni,"
	@echo "  x86-64-bmi2, x86-64-avx2, x86-64-sse41-popcnt, x86-64-ssse3, x86-64-sse3-popcnt,"
	@echo "  x86-64, x86-32, apple-silicon, armv8-dotprod, armv8, armv7-neon, armv7,"
	@echo "  ppc-64-vsx, ppc-64-altivec, ppc-64, loongarch64-lasx, loongarch64-lsx,"
	@echo "  loongarch64, general-64, general-32"
	@echo ""

config-sanity:
	@echo "Config:"
	@echo "  ARCH:       $(ARCH)"
	@echo "  COMP:       $(COMP)"
	@echo "  CXX:        $(CXX)"
	@echo "  BITS:       $(BITS)"
	@echo "  HOST_OS:    $(HOST_OS)"
	@echo "  TARGET_WIN: $(TARGET_WIN)"
	@echo "  VERSION:    $(if $(VERSION),$(VERSION),default)"
	@echo "  CXXFLAGS:   $(CXXFLAGS)"
	@echo "  LDFLAGS:    $(LDFLAGS)"
	@echo ""

build: config-sanity
ifeq ($(EMBED_NET),yes)
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) VERSION=$(VERSION) net
endif
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) VERSION=$(VERSION) optimize=$(optimize) debug=$(debug) sanitize=$(sanitize) all

profile-build: config-sanity
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) objclean profileclean
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) net
	@echo "Step 1/4: Building PGO instrumented binary..."
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) VERSION=$(VERSION) EMBED_NET=$(EMBED_NET) pgo-generate
	@echo "Step 2/4: Running PGO benchmark..."
	$(PGOBENCH) > PGOBENCH.out 2>&1
	tail -n 4 PGOBENCH.out
ifeq ($(COMP),clang)
	@if command -v llvm-profdata >/dev/null 2>&1; then \
		llvm-profdata merge -output=quantumox.profdata default.profraw; \
	elif command -v xcrun >/dev/null 2>&1; then \
		xcrun llvm-profdata merge -output=quantumox.profdata default.profraw; \
	else \
		echo "Error: llvm-profdata is required for Clang PGO builds."; \
		exit 1; \
	fi
endif
	@echo "Step 3/4: Building final PGO optimized binary..."
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) objclean
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) VERSION=$(VERSION) EMBED_NET=$(EMBED_NET) pgo-use
	@echo "Step 4/4: Cleaning profile data..."
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) profileclean

ifeq ($(COMP),clang)
pgo-generate:
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) VERSION=$(VERSION) EMBED_NET=$(EMBED_NET) EXTRACXXFLAGS='-fprofile-instr-generate' EXTRALDFLAGS='-fprofile-instr-generate' all

pgo-use:
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) VERSION=$(VERSION) EMBED_NET=$(EMBED_NET) EXTRACXXFLAGS='-fprofile-instr-use=quantumox.profdata' EXTRALDFLAGS='' all
else
pgo-generate:
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) VERSION=$(VERSION) EMBED_NET=$(EMBED_NET) EXTRACXXFLAGS='-fprofile-generate=profdir' EXTRALDFLAGS='-lgcov' all

pgo-use:
	$(MAKE) ARCH=$(ARCH) COMP=$(COMP) VERSION=$(VERSION) EMBED_NET=$(EMBED_NET) EXTRACXXFLAGS='-fprofile-use=profdir -fno-peel-loops -fno-tracer' EXTRALDFLAGS='-lgcov' all
endif

net:
	@validate_nn3u() { \
		[ -f "$$1" ] || return 1; \
		magic=$$(head -c 4 "$$1" 2>/dev/null || true); \
		[ "$$magic" = "NN3U" ] || return 1; \
		if command -v sha256sum >/dev/null 2>&1; then \
			h=$$(tail -c +129 "$$1" | sha256sum | cut -c 1-16); \
		elif command -v shasum >/dev/null 2>&1; then \
			h=$$(tail -c +129 "$$1" | shasum -a 256 | cut -c 1-16); \
		elif command -v openssl >/dev/null 2>&1; then \
			h=$$(tail -c +129 "$$1" | openssl dgst -sha256 | awk '{print $$NF}' | cut -c 1-16); \
		else \
			return 1; \
		fi; \
		[ "$$h" = "$(EVALHASH)" ]; \
	}; \
	if validate_nn3u "$(EVALFILE)"; then \
		echo "NN3U network $(EVALFILE) verified."; \
	else \
		echo "Downloading $(EVALFILE)..."; \
		rm -f "$(EVALFILE)"; \
		if command -v curl >/dev/null 2>&1; then \
			curl --fail --location --retry 5 --retry-all-errors --retry-delay 2 "$(EVALURL)" --output "$(EVALFILE)"; \
		elif command -v wget >/dev/null 2>&1; then \
			wget --tries=5 --timeout=30 --output-document="$(EVALFILE)" "$(EVALURL)"; \
		else \
			echo "Error: curl or wget is required to download $(EVALFILE)."; \
			exit 1; \
		fi; \
		if validate_nn3u "$(EVALFILE)"; then \
			echo "NN3U network $(EVALFILE) downloaded and verified."; \
		else \
			echo "Error: Downloaded $(EVALFILE) failed validation."; \
			rm -f "$(EVALFILE)"; \
			exit 1; \
		fi; \
	fi

ifeq ($(EMBED_NET),yes)
all: $(EXE) .depend
nn3u/network.o: nn3u/network.cpp $(HEADERS) $(EVALFILE)
	$(CXX) $(CXXFLAGS) -DNN3U_EMBED_FILE=\"$(EVALFILE)\" -c -o $@ $<
else
all: $(EXE) .depend
endif

$(EXE): $(OBJS)
	$(CXX) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

strip:
	$(STRIP) $(EXE)

objclean:
	$(RM) $(OBJS) .depend

profileclean:
	$(RM) -rf profdir *.gcda *.gcno default.profraw quantumox.profdata *.profraw *.profdata PGOBENCH.out

clean: objclean profileclean

.depend: $(SRCS)
	-@$(CXX) $(DEPENDFLAGS) -MM $(SRCS) > $@ 2> /dev/null

-include .depend
