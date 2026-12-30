-include ../../common.mk
CHARMDIR = ../../..
CHARMC = $(CHARMDIR)/bin/charmc $(OPTS)

# Needs a build with tracing (--enable-tracing): the server links
# -tracemode utilization. Without it the test is skipped.
TRACELIB = $(wildcard $(CHARMDIR)/lib/libtrace-utilization.a)

ifeq ($(TRACELIB),)
all:
	@echo "objloads: skipped, this build has no tracing (libtrace-utilization.a)"
test: all
else
all: objloads client

objloads: objloads.o
	$(CHARMC) -language charm++ -tracemode utilization -o objloads objloads.o

objloads.decl.h: objloads.ci
	$(CHARMC) objloads.ci

objloads.o: objloads.C objloads.decl.h
	$(CHARMC) -c objloads.C

client: client.C
	$(CHARMC) -seq -o client client.C -lccs-client

# 4 arrays x 8 elements, running 12 s. The client starts once the server has
# printed its address and that its elements run (awaited for at most 60 s),
# plus 3 s of element time to compare. The client runs here. Under a launcher
# (a site run inside a batch allocation) the server may be on another node,
# so the client then uses the address the server prints.
test: all
	$(call run, ./objloads ++server ++server-port 12345 +p2 8 12) > server.out 2>&1 & pid=$$!; \
	h=; i=0; while [ $$i -lt 60 ]; do \
	  h=$$(sed -n 's/.*Server IP = \([0-9.][0-9.]*\),.*/\1/p' server.out | head -1); \
	  [ -n "$$h" ] && grep -q '^objloads: .* running' server.out && break; \
	  h=; kill -0 $$pid 2>/dev/null || break; sleep 1; i=$$((i+1)); \
	done; \
	if [ -z "$$h" ]; then \
	  cat server.out; echo "FAIL: the server did not print its address and start line"; \
	  kill $$pid 2>/dev/null; exit 1; \
	fi; \
	[ -n "$$TESTRUN_LAUNCHER" ] || h=localhost; \
	sleep 3; ./client $$h 12345 32; status=$$?; wait $$pid; cat server.out; exit $$status
endif

# SMP builds run `make smptest` after `test`; nothing extra to run here.
smptest: all

clean:
	rm -f *.decl.h *.def.h *.o objloads client charmrun *.log *.sts *.util.sts server.out
