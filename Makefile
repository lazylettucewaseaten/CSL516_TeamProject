# Makefile for LCC4GC Unified CUDA Library
# ==========================================

NVCC      := nvcc
GENCODE   := -gencode arch=compute_86,code=sm_86 \
             -gencode arch=compute_86,code=compute_86
CFLAGS    := $(GENCODE) --shared -Xcompiler -fPIC -O2 -use_fast_math --cudart static
TARGET    := liblcc_kernels.so
SRC       := unified_kernels.cu

.PHONY: all clean

all: $(TARGET)
	@echo ""
	@echo "=== Build complete ==="
	@echo "  Optimized: $(TARGET) (from $(SRC))"
	@echo "  Baseline:  baseline_kgc.py (PyTorch, no compilation needed)"
	@echo ""

$(TARGET): $(SRC)
	$(NVCC) $(CFLAGS) -o $@ $<
	@echo "Built $(TARGET) successfully from $(SRC)."

clean:
	rm -f $(TARGET)
	@echo "Cleaned."
