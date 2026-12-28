# native/Makefile — freestanding C inference core (plan §1.8)
#
# Targets: all, lib, test, bench, clean
#   lib   -> build/libslm_kernels.dylib (macOS) or build/libslm_kernels.so (Linux)
#   test  -> build/test_kernels under ASan/UBSan, then runs it
#   bench -> build/bench_kernels with -O3 $(ARCH_FLAGS) -pthread
# Override ARCH_FLAGS on the target machine, e.g. `make bench ARCH_FLAGS="-mavx2 -mfma"`.

CC ?= cc
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  LIB_NAME := libslm_kernels.dylib
  SHARED_FLAG := -dynamiclib
else
  LIB_NAME := libslm_kernels.so
  SHARED_FLAG := -shared
endif

WARN_FLAGS := -Wall -Wextra -Werror
ARCH_FLAGS ?=
CORE_INC := -Icore

BUILD_DIR := build
LIB_TARGET := $(BUILD_DIR)/$(LIB_NAME)
TEST_BIN := $(BUILD_DIR)/test_kernels
BENCH_BIN := $(BUILD_DIR)/bench_kernels

.PHONY: all lib test bench clean

all: lib test bench

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

lib: $(LIB_TARGET)

$(LIB_TARGET): core/slm_kernels.c core/slm_kernels.h | $(BUILD_DIR)
	$(CC) -std=c11 -O3 -fPIC $(WARN_FLAGS) $(ARCH_FLAGS) $(SHARED_FLAG) $(CORE_INC) core/slm_kernels.c -o $@ -lm

test: $(TEST_BIN)
	./$(TEST_BIN)

$(TEST_BIN): tests/test_kernels.c core/slm_kernels.c core/slm_kernels.h | $(BUILD_DIR)
	$(CC) -std=c11 -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined $(WARN_FLAGS) $(CORE_INC) tests/test_kernels.c core/slm_kernels.c -o $@ -lm

bench: $(BENCH_BIN)

$(BENCH_BIN): platforms/cli/bench_kernels.c core/slm_kernels.c core/slm_kernels.h | $(BUILD_DIR)
	$(CC) -std=c11 -O3 $(ARCH_FLAGS) -pthread $(WARN_FLAGS) $(CORE_INC) core/slm_kernels.c platforms/cli/bench_kernels.c -o $@ -lm

clean:
	rm -rf $(BUILD_DIR)
