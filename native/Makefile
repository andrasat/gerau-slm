# native/Makefile — freestanding C inference core (plan §1.8)
#
# Targets: all, lib, test, bench, cli, clean
#   lib   -> build/libslm_kernels.dylib (macOS) or build/libslm_kernels.so (Linux)
#   test  -> build/test_kernels and build/test_model under ASan/UBSan, then runs both
#   bench -> build/bench_kernels with -O3 $(ARCH_FLAGS) -pthread
#   cli   -> build/slm_cli (dense model + tokenizer CLI) with -O3 $(ARCH_FLAGS)
# Override ARCH_FLAGS on the target machine, e.g. `make cli ARCH_FLAGS="-mavx2 -mfma"`.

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

CORE_SRCS := core/slm_kernels.c core/slm_model.c core/slm_bpe.c
CORE_HDRS := core/slm_kernels.h core/slm_model.h core/slm_bpe.h

SAN_FLAGS := -std=c11 -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined

BUILD_DIR := build
LIB_TARGET := $(BUILD_DIR)/$(LIB_NAME)
TEST_BIN := $(BUILD_DIR)/test_kernels
TEST_MODEL_BIN := $(BUILD_DIR)/test_model
BENCH_BIN := $(BUILD_DIR)/bench_kernels
CLI_BIN := $(BUILD_DIR)/slm_cli

.PHONY: all lib test bench cli clean

all: lib test bench cli

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

lib: $(LIB_TARGET)

$(LIB_TARGET): $(CORE_SRCS) $(CORE_HDRS) | $(BUILD_DIR)
	$(CC) -std=c11 -O3 -fPIC $(WARN_FLAGS) $(ARCH_FLAGS) $(SHARED_FLAG) $(CORE_INC) $(CORE_SRCS) -o $@ -lm

test: $(TEST_BIN) $(TEST_MODEL_BIN)
	./$(TEST_BIN)
	./$(TEST_MODEL_BIN)

$(TEST_BIN): tests/test_kernels.c $(CORE_SRCS) $(CORE_HDRS) | $(BUILD_DIR)
	$(CC) $(SAN_FLAGS) $(WARN_FLAGS) $(CORE_INC) tests/test_kernels.c $(CORE_SRCS) -o $@ -lm

$(TEST_MODEL_BIN): tests/test_model.c $(CORE_SRCS) $(CORE_HDRS) | $(BUILD_DIR)
	$(CC) $(SAN_FLAGS) $(WARN_FLAGS) $(CORE_INC) tests/test_model.c $(CORE_SRCS) -o $@ -lm

bench: $(BENCH_BIN)

$(BENCH_BIN): platforms/cli/bench_kernels.c $(CORE_SRCS) $(CORE_HDRS) | $(BUILD_DIR)
	$(CC) -std=c11 -O3 $(ARCH_FLAGS) -pthread $(WARN_FLAGS) $(CORE_INC) $(CORE_SRCS) platforms/cli/bench_kernels.c -o $@ -lm

cli: $(CLI_BIN)

$(CLI_BIN): platforms/cli/slm_cli.c $(CORE_SRCS) $(CORE_HDRS) | $(BUILD_DIR)
	$(CC) -std=c11 -O3 $(ARCH_FLAGS) $(WARN_FLAGS) $(CORE_INC) platforms/cli/slm_cli.c $(CORE_SRCS) -o $@ -lm

clean:
	rm -rf $(BUILD_DIR)
