-include ../../common.mk
CHARMC=../../../bin/charmc $(OPTS)

all: mpi_worker_threads

mpi_worker_threads: mpi_worker_threads.decl.h mpi_worker_threads.C
	$(CHARMC) -language charm++ mpi_worker_threads.C -o mpi_worker_threads

mpi_worker_threads.decl.h: mpi_worker_threads.ci
	$(CHARMC) mpi_worker_threads.ci

# The test calls MPI from worker threads, so it needs an MPI build in SMP mode.
test testp:
	@echo "mpi_worker_threads: runs only in smptest"

smptest: mpi_worker_threads
	$(call run, ./mpi_worker_threads +p4 ++ppn 2 +mpi_thread_multiple)
	$(call run, ./mpi_worker_threads +p6 ++ppn 2 +mpi_thread_multiple)

clean:
	rm -rf *.decl.h *.def.h *.o mpi_worker_threads charmrun
