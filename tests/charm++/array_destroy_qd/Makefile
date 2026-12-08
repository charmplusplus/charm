-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

OBJS = array_destroy_qd.o

all: array_destroy_qd

array_destroy_qd: $(OBJS)
	$(CHARMC) -language charm++ -o array_destroy_qd $(OBJS)

array_destroy_qd.decl.h: array_destroy_qd.ci
	$(CHARMC) array_destroy_qd.ci

clean:
	rm -f *.decl.h *.def.h conv-host *.o array_destroy_qd charmrun *.log *.sum *.sts

array_destroy_qd.o: array_destroy_qd.C array_destroy_qd.decl.h
	$(CHARMC) -c array_destroy_qd.C

test: all
	$(call run, ./array_destroy_qd 20 +p4 )

testp: all
	$(call run, ./array_destroy_qd 20 +p$(P) )

smptest: all
	$(call run, ./array_destroy_qd 20 +p2 ++ppn 2)
	$(call run, ./array_destroy_qd 20 +p4 ++ppn 2)
