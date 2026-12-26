-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: heldmsg

heldmsg: heldmsg.decl.h heldmsg.C
	$(CHARMC) heldmsg.C -o heldmsg

heldmsg.decl.h: heldmsg.ci
	$(CHARMC) heldmsg.ci

# Needs 3 PEs, two of them in process 0.
test: heldmsg
	$(call run, ./heldmsg +p4)

smptest: heldmsg
	$(call run, ./heldmsg +p4)

clean:
	rm -rf *.decl.h *.def.h heldmsg charmrun
