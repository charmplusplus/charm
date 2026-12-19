# lbsim: load-balancing simulator, a plain program (no Charm++ runtime linked).
# It compiles DiffusionLB's decision code from src/ck-ldb (LDBDIR) against a
# charm build's headers and METIS library: CHARMDIR is the build directory (the
# default works from a build's own tests/ tree).
CHARMDIR ?= ../../../..
CXX      ?= c++
CXXFLAGS ?= -std=c++17 -O2
LDBDIR    = ../../../../src/ck-ldb
INC       = -I. -I$(LDBDIR) -I$(CHARMDIR)/include -I../../../../src/libs/ck-libs/metis/libmetis
METISLIB  = $(CHARMDIR)/lib/libckmetis.a
PYTHON   ?= python3

SRC = lbsim.C lbsim_dump.C lbsim_graph.C lbsim_diffusion.C lbsim_multipass.C lbsim_sfc.C lbsim_nbr.C lbsim_hybrid.C \
      lbsim_stub.C \
      $(LDBDIR)/DiffusionMetric.C $(LDBDIR)/DiffusionCostModel.C
HDR = lbsim_dump.h lbsim_model.h lbsim_nbr.h $(LDBDIR)/DiffusionFlow.h $(LDBDIR)/DiffusionGraph.h \
      $(LDBDIR)/DiffusionSelect.h $(LDBDIR)/DiffusionMetric.h $(LDBDIR)/DiffusionCostModel.h

all: lbsim

lbsim: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $(SRC) $(METISLIB)

CHECKDIR = check.out

# The chain, 2-D block, 3-D stencil, SFC and hash node-graph cases (generated in the program; a hash case
# exits 2 when a truly adjacent node pair gets no weight; the mpcut case exits 2 when diffusion-mp's
# tracked cut differs from a recount), and the dump reader on
# dumps gen_dump.py writes (formats 3 and 4, a user-data centroid, a series).
check: lbsim
	@mkdir -p $(CHECKDIR)
	./lbsim --grid 16 64 --nodes 16 --map chain --load step --factor 2 --start input \
	  --k 6 --min-imbalance 0.01 --steps 8 --check-final-below 1.11 > $(CHECKDIR)/chain16.log
	./lbsim --grid 16 256 --nodes 64 --map chain --load ramp --factor 2 --start input \
	  --k 6 --min-imbalance 0.01 --steps 12 --check-final-below 1.02 > $(CHECKDIR)/chain64.log
	./lbsim --grid 64 64 --nodes 64 --map block --load step --factor 2 --start input \
	  --k 6 --min-imbalance 0.01 --steps 12 --check-final-below 1.06 > $(CHECKDIR)/block64.log
	./lbsim --grid3 16 16 16 --nodes 64 --pattern sphere:0.3,0.3,0.3:0.25:3 --start metis --steps 3 \
	  --strategy diffusion:metric=comm,floor=0.01 --strategy diffusion-mp:passes=20 --strategy remap \
	  --check-final-below 1.15 > $(CHECKDIR)/sphere3d.log
	./lbsim --grid3 16 16 16 --nodes 64 --map block --start input --pattern half:x:2 --steps 3 \
	  --strategy diffusion-mp:passes=20 --check-final-below 1.05 > $(CHECKDIR)/half3d.log
	./lbsim --grid3 16 16 16 --nodes 64 --pattern move:0.25,0.5,0.5:0.25:3:0.05,0,0 \
	  --pattern noisestep:0.1:3 --steps 4 --strategy diffusion-mp:passes=20 --check-final-below 1.10 > $(CHECKDIR)/move3d.log
	./lbsim --grid3 16 16 16 --nodes 64 --pattern half:x:2 --steps 3 --no-compare-remap --strategy sfc \
	  --strategy sfc:curve=morton,relabel=1 --strategy sfcinc:start=sfc --check-final-below 1.06 > $(CHECKDIR)/sfc3d.log
	./lbsim --grid3 16 16 16 --nodes 64 --pattern move:0.25,0.5,0.5:0.25:3:0.05,0,0 --steps 3 --no-compare-remap \
	  --strategy diffusion-mp:passes=20,scale=uniform,graph=hash,cpn=8 \
	  --strategy diffusion-mp:passes=20,scale=uniform,graph=hash,cpn=8,keep=top,top=6,lapw=1 \
	  --strategy diffusion-mp:passes=20,scale=uniform,graph=hash,cpn=1,refine=2,adj=6,keep=top,top=8,homes=uniform \
	  --strategy diffusion-mp:passes=20,scale=uniform,graph=true,solve=jacobi,iters=30 --check-final-below 1.12 > $(CHECKDIR)/hash3d.log
	./lbsim --grid3 16 16 16 --nodes 64 --pattern blobs:3:2:0.15:0.01:5 --pattern walk:0.03:9 \
	  --pattern amr:3:2:2:4:8:1:13 --steps 8 --start-loads first --no-compare-remap --ratios 0.5,4 \
	  --overlap-caps 0.9,0.5 --strategy hybrid:every=3,passes=20,scale=uniform,graph=hash,cpn=8,lapw=1,solve=jacobi \
	  --strategy hybrid:rule=cut,ratio=0.5,passes=20,scale=uniform,graph=hash,cpn=8,lapw=1,solve=jacobi \
	  --check-final-below 1.12 > $(CHECKDIR)/hybrid3d.log
	./lbsim --grid3 16 16 16 --nodes 64 --pattern blobs:3:2:0.15:0.01:5 --pattern walk:0.03:9 \
	  --pattern amr:3:2:2:4:8:1:13 --steps 8 --start-loads first --no-compare-remap \
	  --strategy diffusion-mp:passes=20,scale=uniform,graph=hash,cpn=8,lapw=1,solve=jacobi,cutcheck=1,cutstop=1 \
	  --strategy diffusion-mp:passes=20,scale=uniform,graph=hash,cpn=8,lapw=1,solve=jacobi,cutcheck=1,select=topo \
	  --strategy diffusion-mp:passes=20,scale=uniform,graph=hash,cpn=8,lapw=1,solve=jacobi,cutcheck=1,select=topo,frontier=1,order=2,cutstop=1,cutpasses=2,alpha=0.5,target=1.01 \
	  --check-final-below 1.12 > $(CHECKDIR)/mpcut3d.log
	$(PYTHON) gen_dump.py 64 64 16 $(CHECKDIR)/d3.dat --load disc --factor 3 --version 3 > /dev/null
	./lbsim --dump $(CHECKDIR)/d3.dat --expect-objects 4096 --steps 2 > $(CHECKDIR)/d3.log
	$(PYTHON) gen_dump.py 64 64 16 $(CHECKDIR)/d4.dat --load disc --factor 3 --version 4 \
	  --userdata-centroid > /dev/null
	./lbsim --dump $(CHECKDIR)/d4.dat --expect-objects 4096 --start-loads uniform \
	  --steps 2 > $(CHECKDIR)/d4.log
	for s in 1 2 3 4; do $(PYTHON) gen_dump.py 64 64 16 $(CHECKDIR)/series.$$s --load disc --factor 3 \
	  --version 4 --userdata-centroid --disc-centre 0.$$((2 + s)) 0.3 > /dev/null || exit 1; done
	./lbsim --dump $(CHECKDIR)/series.1 $(CHECKDIR)/series.2 $(CHECKDIR)/series.3 $(CHECKDIR)/series.4 \
	  --expect-objects 4096 > $(CHECKDIR)/series.log
	@echo "lbsim check: all cases passed (logs in $(CHECKDIR)/)"

clean:
	rm -f lbsim $(CHECKDIR)/*.log $(CHECKDIR)/*.dat $(CHECKDIR)/series.*

.PHONY: all check clean
