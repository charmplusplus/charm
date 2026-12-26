-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: xarray_section_reduction

xarray_section_reduction.decl.h xarray_section_reduction.def.h: xarray_section_reduction.ci
	$(CHARMC) xarray_section_reduction.ci

xarray_section_reduction: xarray_section_reduction.C xarray_section_reduction.decl.h xarray_section_reduction.def.h
	$(CHARMC) -language charm++ xarray_section_reduction.C -o xarray_section_reduction -module CkMulticast

# $(1): the arguments of a run that must abort with message $(2), in one
# process (an abort in one process of an lcrun job may leave the other
# running), in the plain make test pass only. XARRAY: members contribute with
# a copy of a cross-array section proxy's cookie.
XARRAY = copies of a cross-array or multi-group section proxy's cookie are not supported, because ckGetSectionInfo() names only the first sub-section [combo P66]
define expect_abort
	@TESTRUN_PROCS=1 $(call run, ./xarray_section_reduction $(1) ) > xarray_section_reduction.out 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then cat xarray_section_reduction.out; echo "xarray_section_reduction $(1): expected a nonzero exit"; exit 1; \
	elif ! grep -F "$(2)" xarray_section_reduction.out > /dev/null; then cat xarray_section_reduction.out; echo "xarray_section_reduction $(1): abort message missing"; exit 1; \
	else echo "xarray_section_reduction $(1) aborted as expected (exit $$rc)"; fi
	@rm -f xarray_section_reduction.out
endef

# The program aborts on its own after 20 s without progress.
test: xarray_section_reduction
	$(call run, ./xarray_section_reduction +p1)
	$(call run, ./xarray_section_reduction +p2)
	$(call run, ./xarray_section_reduction +p4)
	$(call run, ./xarray_section_reduction +p4 -migrateroot)
	$(call run, ./xarray_section_reduction +p4 -migrateroot +randomized_msgq +randomized_seed 1)
ifeq ($(filter-out 0 1,$(TESTRUN_PROCS)),)
	$(call expect_abort,+p4 -proxycookie,$(XARRAY))
endif

smptest: xarray_section_reduction

clean:
	rm -f *.decl.h *.def.h *.o xarray_section_reduction charmrun xarray_section_reduction.out
