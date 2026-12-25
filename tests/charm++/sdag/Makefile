-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: sdag_tests

sdag_tests: sdag_tests.C sdag_tests.decl.h basic.decl.h refnum.decl.h migration.decl.h redn_memory.decl.h
	$(CHARMC) sdag_tests.C -o sdag_tests

%.decl.h: %.ci
	$(CHARMC) $<

clean:
	rm -f *.decl.h *.def.h *.o sdag_tests charmrun

# A misuse that charmxi rejects: the first line of each file in xi_errors
# gives part of the error charmxi must print.
xi-errors:
	@for f in xi_errors/*.ci; do \
	  [ -f $$f ] || { echo "no files in xi_errors"; exit 1; }; \
	  want=`sed -n '1s|^// error: ||p' $$f`; \
	  if out=`$(CHARMC) $$f 2>&1`; then echo "$$f: charmxi accepted it"; exit 1; fi; \
	  case "$$out" in \
	    *"$$want"*) echo "$$f: rejected as expected" ;; \
	    *) echo "$$f: expected \"$$want\"; charmxi printed:"; echo "$$out"; exit 1 ;; \
	  esac; \
	done

test: all xi-errors
	$(call run, ./sdag_tests +p1)
	$(call run, ./sdag_tests +p4)

smptest: all
	$(call run, ./sdag_tests +p2 ++ppn 2)
	$(call run, ./sdag_tests +p4 ++ppn 2)
