DIRS = \
  large_bcast \
  zerocopy_with_qd \
  direct_api \
  dereg_and_nodereg \
  bcast_nonzero_root \
  pup_buffer \
  pup_buffer_empty \
  pup_buffer_destroy \
  pup_buffer_step \
  nocopy_empty \
  zc_post_async \
  chare_post \
  zc_send_noleak \
  zc_post_noleak \
  zc_post_exclusive \
  zc_post_demand \
  readonly_zc \
  zc_post_rules \
  zc_bcast_abort \
#  large_p2p \ # not running as a part of make test since test requires over 4 GB of memory which causes failures during CI

NONSCALEDIRS = \
  large_p2p \

TESTDIRS = $(DIRS)

TESTPDIRS = $(filter-out $(NONSCALEDIRS),$(TESTDIRS))

all: $(foreach i,$(DIRS),build-$i)

test: $(foreach i,$(TESTDIRS),test-$i)

testp: $(foreach i,$(TESTPDIRS),testp-$i)

smptest: $(foreach i,$(TESTDIRS),smptest-$i)

clean: $(foreach i,$(DIRS),clean-$i)
	rm -f TAGS #*#
	rm -f core *~

$(foreach i,$(DIRS),build-$i):
	$(MAKE) -C $(subst build-,,$@) all OPTS='$(OPTS)'

$(foreach i,$(DIRS),test-$i):
	$(MAKE) -C $(subst test-,,$@) test OPTS='$(OPTS)' TESTOPTS='$(TESTOPTS)'

$(foreach i,$(DIRS),testp-$i):
	$(MAKE) -C $(subst testp-,,$@) testp OPTS='$(OPTS)' TESTOPTS='$(TESTOPTS)' P='$(P)'

$(foreach i,$(DIRS),smptest-$i):
	$(MAKE) -C $(subst smptest-,,$@) smptest OPTS='$(OPTS)' TESTOPTS='$(TESTOPTS)'

$(foreach i,$(DIRS),clean-$i):
	$(MAKE) -C $(subst clean-,,$@) clean OPTS='$(OPTS)'
