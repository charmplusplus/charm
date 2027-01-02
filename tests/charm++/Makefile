-include ../../include/conv-mach-opt.mak

DIRS = \
  megatest \
  alignment \
  simplearrayhello \
  cxx_standard \
  ckdyn \
  ckloop \
  migratable_threads \
  memory_mallopt \
  provisioning \
  load_balancing \
  ckpt_restart \
  ckpt_inflight \
  restart_manual_lb \
  delegation \
  sdag \
  ckAllocSysMsgTest \
  method_templates \
  demand_creation \
  bound_destroy \
  createhere_race \
  array_destroy_qd \
  startupTest \
  topology \
  io \
  io_read \
  io_sessions \
  io_post_tag \
  io_serveread \
  groupdep_creator \
  singleton_ids \
  create_in_init \
  sparse \
  sparse-coro \
  reductionTesting \
  partitions \
  charmxi_parsing \
  jacobi3d \
  jacobi3d-sdag \
  jacobi3d-coro \
  ckcoro \
  zerocopy \
  within_node_bcast \
  nodegroup_lookup \
  nodegroup_section_multi \
  longIdle \
  periodic \
  bombard \
  varTRAM \
  dynamic_insertion \
  dynamic_insertion_deletion \
  member_insert \
  amr_1d_random \
  amr_1d_simple \
  anytime_migration \
  unbounded_migration \
  anytime_bcastred \
  atsync_reduction \
  migrate_hooks \
  threaded_redn \
  objid_home \
  objid_insert \
  objid_sections \
  objid_bound \
  objid_tranche \
  objid_wide \
  objid_migrate6 \
  objid_loctable \
  objid_recreate \
  objid_boundrecreate \
  objid_detour \
  objid_heldmsg \
  objid_bindasync \
  objid_boundmany \
  objid_homebuffer \
  collide \
  objloads \
  qd \
  reduction_migrate_ahead \
  reduction_empty_kid \
  reduction_while_inserting \
  immigrate_before_array \
  bcast_epoch_wrap \
  section_migrate \
  section_offhome \
  section_proxycookie \
  section_restart \
  xarray_section_reduction \
  bcast_zcpup \
  arraymap_insert_abort \
  proxy_delctor \
  bcast_priority \
  persistent \
  expedited_self \
  rescale \

FTDIRS = \
  jacobi3d \
  jacobi3d-sdag \

# Needs a build with the syncft (memft) option.
ifeq ($(CMK_MEM_CHECKPOINT),1)
DIRS += memckpt_rollback
endif

# Not applicable on reconverse: longIdle needs CcdCallOnConditionOnPE, which
# reconverse does not provide.
ifeq ($(CMK_GDIR),reconverse)
RECONVERSE_NA = \
  longIdle \

endif

TESTDIRS = $(filter-out $(FTDIRS) $(RECONVERSE_NA),$(DIRS))

NONSCALEDIRS = \
  alignment \
  migratable_threads \
  sdag \
  sparse \
  sparse-coro \
  charmxi_parsing \
  anytime_migration \
  arraymap_insert_abort \
  rescale \

TESTPDIRS = $(filter-out $(NONSCALEDIRS),$(TESTDIRS))

all: $(foreach i,$(DIRS),build-$i)

test: $(foreach i,$(TESTDIRS),test-$i)
ifeq ($(CMK_SMP),1)
	make smptest
endif

testp: $(foreach i,$(TESTPDIRS),testp-$i)

smptest: $(foreach i,$(TESTDIRS),smptest-$i)

syncfttest mpisyncfttest: $(foreach i,$(filter $(FTDIRS),$(DIRS)),test-$i)

clean: $(foreach i,$(DIRS),clean-$i)
	rm -f TAGS #*#
	rm -f core *~

$(foreach i,$(DIRS),build-$i):
	$(MAKE) -C $(subst build-,,$@) all OPTS='$(OPTS)'

$(foreach i,$(DIRS),test-$i):
	$(MAKE) -C $(subst test-,,$@) test OPTS='$(OPTS)' TESTOPTS='$(TESTOPTS)'

$(foreach i,$(TESTPDIRS),testp-$i):
	$(MAKE) -C $(subst testp-,,$@) testp OPTS='$(OPTS)' TESTOPTS='$(TESTOPTS)'

$(foreach i,$(DIRS),smptest-$i):
	$(MAKE) -C $(subst smptest-,,$@) smptest OPTS='$(OPTS)' TESTOPTS='$(TESTOPTS)'

$(foreach i,$(DIRS),clean-$i):
	$(MAKE) -C $(subst clean-,,$@) clean OPTS='$(OPTS)'
