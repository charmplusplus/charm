-include ../../../../common.mk
-include ../../../../../include/conv-mach-opt.mak
CHARMC = ../../../../../bin/charmc $(OPTS)

all: ref_post

ref_post.decl.h ref_post.def.h: ref_post.ci
	$(CHARMC) ref_post.ci

ref_post: ref_post.C ref_post.decl.h ref_post.def.h
	$(CHARMC) -language charm++ ref_post.C -o ref_post

test: all
	$(call run, +p1 ./ref_post)
	$(call run, +p2 ./ref_post)
	$(call run, +p4 ./ref_post)

testp: all
	$(call run, +p$(P) ./ref_post)

smptest: all
	$(call run, +p4 ./ref_post ++ppn 2)

clean:
	rm -f *.decl.h *.def.h *.o ref_post charmrun
