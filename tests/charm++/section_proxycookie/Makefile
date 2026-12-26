-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: section_proxycookie

section_proxycookie.decl.h section_proxycookie.def.h: section_proxycookie.ci
	$(CHARMC) section_proxycookie.ci

section_proxycookie: section_proxycookie.C section_proxycookie.decl.h section_proxycookie.def.h
	$(CHARMC) -language charm++ section_proxycookie.C -o section_proxycookie -module CkMulticast

# The home PE prints this once per section that gets a contribution made with
# a copy of the section proxy's cookie.
WARNING = ^CkMulticast: section .* a copy of the section proxy

# $(1): the arguments; $(2): how many times the warning must be printed (once
# per section in modes 0 and 1, never in mode 2); $(3): a process count
# setting, or nothing.
define check
	@$(3) $(call run, ./section_proxycookie $(1) ) > section_proxycookie.out 2>&1; rc=$$?; \
	cat section_proxycookie.out; n=`grep -c "$(WARNING)" section_proxycookie.out`; \
	if [ $$rc -ne 0 ]; then echo "section_proxycookie $(1): exit $$rc"; exit 1; fi; \
	if [ $$n -ne $(2) ]; then echo "section_proxycookie $(1): warning printed $$n times, expected $(2)"; exit 1; fi
	@rm -f section_proxycookie.out
endef

# $(1): the arguments of a run that must abort with message $(2). One process:
# an abort in one process of an lcrun job may leave the other running.
# LATE: a copy of the proxy cookie taken after a reduction completed.
# FRAG: a contribution in fragments made with a copy.
LATE = a copy of the section proxy's cookie counts 0 reductions, but the section has completed 1 [combo P64]
FRAG = a section contribution split into fragments (fragSize) cannot use a copy of the section proxy's cookie [combo P65]
define expect_abort
	@TESTRUN_PROCS=1 $(call run, ./section_proxycookie $(1) ) > section_proxycookie.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then cat section_proxycookie.out; echo "section_proxycookie $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -F "$(2)" section_proxycookie.out > /dev/null; then cat section_proxycookie.out; echo "section_proxycookie $(1): abort message missing"; exit 1; \
	else echo "section_proxycookie $(1) aborted as expected (exit $$rc)"; fi
	@rm -f section_proxycookie.out
endef

# Windows CI sets RUN_PROCS= (no multi-process runs there), which makes the
# multi-process lines single-process ones. CI runs make test twice, plain and
# with TESTRUN_PROCS=2. The RUN_PROCS and RUN_PROCS3 lines, which make a plain
# make test cover two and three processes too, and the abort lines run in the
# plain pass only. -skip leaves one PE with no element at the start: PE 3 (the
# second process's last PE in 2 processes), PE 0 (the sections' home PE), and
# PE 2 at +p3, which in 3 processes is a process with no element.
RUN_PROCS = TESTRUN_PROCS=2
RUN_PROCS3 = $(if $(RUN_PROCS),TESTRUN_PROCS=3)

test: section_proxycookie
	$(call check,+p4 -mode 2,0)
	$(call check,+p4 -mode 2 -migrate,0)
	$(call check,+p4 -mode 0,2)
	$(call check,+p4 -mode 0 -migrate,2)
	$(call check,+p4 -mode 1,2)
	$(call check,+p4 -mode 1 -migrate,2)
	$(call check,+p4 -mode 1 -mcastevery,2)
	$(call check,+p4 -mode 1 -mcastevery -migrate -burst 2,2)
	$(call check,+p4 -mode 0 -burst 4 -rounds 3,2)
	$(call check,+p4 -mode 1 -burst 4 -rounds 3 -migrate,2)
	$(call check,+p4 -mode 0 -burst 4 -migrate +randomized_msgq +randomized_seed 1,2)
	$(call check,+p4 -mode 0 -skip 3 -migrate,2)
	$(call check,+p4 -mode 1 -skip 0 -mcastevery,2)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call check,+p4 -mode 2,0,$(RUN_PROCS))
	$(call check,+p4 -mode 2 -migrate,0,$(RUN_PROCS))
	$(call check,+p4 -mode 0,2,$(RUN_PROCS))
	$(call check,+p4 -mode 0 -migrate,2,$(RUN_PROCS))
	$(call check,+p4 -mode 1,2,$(RUN_PROCS))
	$(call check,+p4 -mode 1 -migrate,2,$(RUN_PROCS))
	$(call check,+p4 -mode 1 -mcastevery,2,$(RUN_PROCS))
	$(call check,+p4 -mode 1 -mcastevery -migrate -burst 2,2,$(RUN_PROCS))
	$(call check,+p4 -mode 0 -burst 4 -rounds 3 -migrate,2,$(RUN_PROCS))
	$(call check,+p4 -mode 0 -skip 3 -migrate,2,$(RUN_PROCS))
	$(call check,+p4 -mode 1 -skip 0 -mcastevery,2,$(RUN_PROCS))
	$(call check,+p6 -mode 0 -burst 2 -migrate,2,$(RUN_PROCS3))
	$(call check,+p3 -mode 0 -skip 2 -migrate,2,$(RUN_PROCS3))
	$(call expect_abort,+p4 -mode 1 -late,$(LATE))
	$(call expect_abort,+p4 -mode 0 -frag,$(FRAG))
endif

smptest: section_proxycookie

clean:
	rm -f *.decl.h *.def.h *.o section_proxycookie charmrun section_proxycookie.out
