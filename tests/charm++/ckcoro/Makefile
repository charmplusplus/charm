-include ../../common.mk
-include ../../../include/conv-mach-opt.mak
CHARMC=../../../bin/charmc $(OPTS)

all: ckcoro_tests names.o

ckcoro_tests: ckcoro_tests.C ckcoro_tests.decl.h basic.decl.h refnum.decl.h migration.decl.h owners.decl.h ../../../include/ckcoro.h
	$(CHARMC) -std=c++20 ckcoro_tests.C -o ckcoro_tests

# The two attribute words used as names (names.ci): compiled, not run.
names.o: names.C names.decl.h
	$(CHARMC) -c names.C -o names.o

%.decl.h: %.ci
	$(CHARMC) $<

# Projections events of resumed segments, on a build with tracing only
# (--enable-tracing provides libtrace-projections.a).
TRACELIB = $(wildcard ../../../lib/libtrace-projections.a)
ifneq ($(TRACELIB),)
all: tracetest
endif

tracetest: tracetest.C tracetest.decl.h ../../../include/ckcoro.h
	$(CHARMC) -std=c++20 tracetest.C -o tracetest -tracemode projections

# Begin events (type 2), at least: 4 elements x (1 invocation + 10 resumes)
# for run(), 4 if resumed segments are not traced; 4 x 10 for the label
# "work" and 4 for "setup". More when an entry runs inside a segment (a
# reduction's broadcast sent from contribute): Projections ends the
# segment's event and logs a second begin for it after the inner one.
# Exactly 4 for fan(), whose 100 tasks never wait and call nothing in the
# runtime (a task's first run is not a resume: 804 if it were traced).
# One note (type 28) and one bracketed note (type 29) per element, and the
# names of the registered user event and user stat in the .sts file (whose
# lines end in CR LF on Windows).
# The files are named after the binary: tracetest.exe.sts on Windows.
trace-test: tracetest
	rm -rf trc
	mkdir trc
	$(call run, ./tracetest +p2 +traceroot trc)
	@for c in "run() 44" "work 40" "setup 4" "fan() 4 4"; do \
	  set -- $$c; \
	  ep=$$(awk -v n="\"$$1\"" '$$1 == "ENTRY" && $$4 == n {print $$3}' trc/*.sts); \
	  n=$$(gzip -dcf trc/*.log* | awk -v ep="$$ep" '$$1 == 2 && $$3 == ep {n++} END {print n+0}'); \
	  echo "tracetest: $$n begin events for $$1 (entry $$ep), expected at least $$2$${3:+, at most $$3}"; \
	  test -n "$$ep" && test "$$n" -ge "$$2" && { test -z "$$3" || test "$$n" -le "$$3"; } || exit 1; \
	done
	@for c in "EVENT 911 tracetest-event" "STAT 912 tracetest-stat"; do \
	  cat trc/*.sts | tr -d '\r' | grep -qx "$$c" || { echo "tracetest: no line '$$c' in the .sts file"; grep -E "^(EVENT|STAT) " trc/*.sts; exit 1; }; \
	done; echo "tracetest: the user event and user stat names are in the .sts file"
	@for c in "28 3 tracetest-note" "29 5 tracetest-bracket"; do \
	  set -- $$c; \
	  n=$$(gzip -dcf trc/*.log* | tr -d '\r' | awk -v t="$$1" -v f="$$2" -v s="$$3" '$$1 == t && $$f == length(s) && $$(f+1) == s && NF == f+1 {n++} END {print n+0}'); \
	  echo "tracetest: $$n records of type $$1 with fields $$2 and up \"$${#3} $$3\" (length, space, text), expected 4"; \
	  test "$$n" -eq 4 || exit 1; \
	done

# Misuses of [inbox] and [coroutine] that charmxi rejects: the first line of
# each file in xi_errors gives part of the error charmxi must print.
xi-errors:
	@for f in xi_errors/*.ci; do \
	  want=$$(sed -n '1s|^// error: ||p' $$f); \
	  out=$$($(CHARMC) $$f 2>&1); \
	  if [ $$? -eq 0 ]; then echo "$$f: charmxi accepted it"; exit 1; fi; \
	  case "$$out" in \
	    *"$$want"*) echo "$$f: rejected as expected" ;; \
	    *) echo "$$f: expected \"$$want\"; charmxi printed:"; echo "$$out"; exit 1 ;; \
	  esac; \
	done

clean:
	rm -f *.decl.h *.def.h *.o ckcoro_tests tracetest charmrun
	rm -rf log trc

test: all xi-errors
	$(call run, ./ckcoro_tests +p1)
	$(call run, ./ckcoro_tests +p4)
	$(call run, ./ckcoro_tests +p4 +ck_fakemigrate)
	$(call run, ./ckcoro_tests +p2 +ck_fakemigrate_pup)
	$(call run, ./ckcoro_tests +p4 +ck_fakemigrate_pup)
	rm -rf log
	$(call run, ./ckcoro_tests -chkpt log +p4)
	-sync
	$(call run, ./ckcoro_tests +p4 +restart log)
ifneq ($(TRACELIB),)
	$(MAKE) trace-test
endif

.PHONY: all clean test trace-test xi-errors
