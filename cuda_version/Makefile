# Linux / WSL:  make            (-arch=native needs CUDA 11.5+ and a GPU in this machine)
# Older nvcc:   make NVARCH=-arch=sm_86      (your GPU's compute capability, from nvidia-smi)
# Windows:      nvcc -O3 -arch=native -o nbody.exe nbody.cu
# Parameters:   make clean && make DEFS="-DTHETA=0.7 -DDT=0.1"
NVARCH ?= -arch=native
DEFS   ?=

nbody: nbody.cu nbody.h
	nvcc -O3 $(NVARCH) -std=c++14 -Xcompiler -Wall,-Wextra $(DEFS) $(NVFLAGS) -o $@ nbody.cu

clean:
	rm -f nbody

.PHONY: clean
