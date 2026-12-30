# Host-only: the +gpumap rules and the +gpushm segment name (hapi_mapping.h)
# have no CUDA or Charm++ dependence, so this builds with the host compiler,
# not charmc, and runs as a plain program in every build. The header is found
# through the source file's real path, which also holds in a build tree whose
# tests are symlinks. CXX is make's default (g++) unless the environment sets it.
MAPDIR := $(dir $(realpath gpumap_test.C))../../../src/arch/cuda/hybridAPI
# Under Cygwin the g++ on the PATH can be a native Windows compiler (MinGW on
# GitHub's Windows runners), which cannot open /cygdrive paths.
MAPINC := $(if $(shell command -v cygpath 2>/dev/null),$(shell cygpath -m '$(MAPDIR)'),$(MAPDIR))

all: gpumap_test

gpumap_test: gpumap_test.C $(MAPDIR)/hapi_mapping.h
	$(CXX) -std=c++14 -O2 -Wall -I$(MAPINC) -o $@ gpumap_test.C

test: gpumap_test
	./gpumap_test

testp: test

clean:
	rm -f gpumap_test
