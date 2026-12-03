# set ARCH to your GPU, e.g. sm_86 (RTX 30xx), sm_80 (A100)
ARCH ?= sm_86
NVCC = nvcc -O2 -arch=$(ARCH)

train: examples/train.c src/gpu.cu src/tokenizer.c
	$(NVCC) examples/train.c src/gpu.cu src/tokenizer.c -o train -lcublas

clean:
	rm -f train train.exe
