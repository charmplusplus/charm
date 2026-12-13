-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: reduction_empty_kid

reduction_empty_kid.decl.h reduction_empty_kid.def.h: reduction_empty_kid.ci
	$(CHARMC) reduction_empty_kid.ci

reduction_empty_kid: reduction_empty_kid.C reduction_empty_kid.decl.h reduction_empty_kid.def.h
	$(CHARMC) -language charm++ reduction_empty_kid.C -o reduction_empty_kid

# PE 0 with kids 1 and 2, then with kids 1, 2 and 3 (also runs in two processes).
# The randomized scheduler lets PE 0 handle PE 1's inactive informs and its
# contributions in another order than PE 1 sent them.
test: reduction_empty_kid
	$(call run, ./reduction_empty_kid +p3)
	$(call run, ./reduction_empty_kid +p4)
	for s in 1 2 3 4 5 6 7 8 9 10; do \
	  $(call run, ./reduction_empty_kid +p4 +randomized_msgq +randomized_seed $$s ) || exit 1; \
	done

smptest: reduction_empty_kid
	$(call run, ./reduction_empty_kid +p4 ++ppn 4)

clean:
	rm -f *.decl.h *.def.h *.o reduction_empty_kid charmrun
