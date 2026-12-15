# The persistent family: application surveys (2026-11-16)

Appendix B of the persistent-family design (doc/persistent-family-design.md), kept in its own file: the
communication calls of ChaNGa, SpECTRE, Quinoa and Enzo-E, with file:line references, behind section 17
of the design. Section numbers B.1-B.4 are those the design cites.

Each survey inventories one application's Charm++ and Converse communication calls, read from a clone of its
default branch; nothing was built or run. Section 17 is the synthesis. Within a survey, "B.k.n" refers to
its own numbered categories.

### B.1 ChaNGa

- **App:** ChaNGa. **Repo:** https://github.com/N-BodyShop/changa, master, commit `8fd8207654667b086c368b73a4002ba1fc437fd4` (2026-11-13 10:20 -0800, "Makefile: handle charm builds without charmrun (reconverse) (#242)"). Shallow clone: a shallow clone.
- **Utility:** https://github.com/N-BodyShop/utility, master, `a97fe5d2e32bab23de89069fa66830ef799eb5e8` (2025-09-17), shallow clone. Its only Charm++ use is `PUP::er` operator| overloads, `charm++.h` includes, and CmiFopen/CmiFclose (structures/TipsyReader.h:275-308). It does no messaging.
- **Scanned:** 256 files (173 ChaNGa, 83 utility): .ci/.cpp/.h/.c/.cu/.hu, configure.ac, cuda.ac, Makefile.in, cuda.mk.in, CI yml, READMEs. Read and grep only, 2026-11-16.
- **Excluded:** `.git/`, `utility/xdr/` (vendored XDR library), `data/` (tables). `changa/OLD/` (5 files, not built) was scanned, but its hits are left out of the counts. `cuda/intrinsics/*.hu` (CUDA shuffle wrappers) has no Charm++ use. The generated `configure` was not scanned.

#### Summary
- **Main loop:** Main is a threaded mainchare. It broadcasts to the TreePiece 1D array, `treeProxy.X(..., CkCallbackResumeThread())` (about 183 broadcast sites, 327 ResumeThread uses). Results come back through `contribute` (134 calls) and 12 custom reducers.
- **Gravity and SPH remote data:** all of it goes through CkCache. A high-priority CkCacheRequestMsg goes to the owning TreePiece. A CkCacheFillMsg comes back to the requester's CkCacheManager group, which calls [local] entries on the requesting TreePiece. A received fill message stays in the cache, as its storage, until the end of the iteration. The default node cache is charm's process-shared CkTreeCacheManager.
- **Walk chunking:** the walks are split by prioritized self-messages (ComputeChunkMsg, dummyMsg). The same message object is re-sent each time.
- **Domain decomposition:** a Sorter chare runs histogram reductions. Particles then move in varsize ParticleShuffleMsg sends. The ORB variant uses marshalled arrays.
- **Tree build:** fixed-size marshalled `requestRemoteMoments` / `receiveRemoteMoments` messages to SFC-neighbor pieces.
- **Node level:** the DataManager nodegroup and PE-level merges work through shared memory (ckLocalBranch, CmiLock). The CUDA path uses HAPI.
- **LB and checkpoint:** AtSync with ChaNGa's own CentralLB subclasses, which use LB user data. Checkpoints go to disk.
- **Master has no zerocopy, no Converse sends, no handlers and no CmiAlloc.**

#### B.1.1 Interface files
- **11 .ci files:** ParallelGravity.ci (642 lines), Reductions.ci, 7 LB modules (HierarchOrbLB, MultistepLB, MultistepLB_SFC, MultistepLB_notopo, MultistepNodeLB_notopo, Orb3dLB, Orb3dLB_notopo), and testonestar/testimf.ci and testsnia.ci (PUPables only).
- **Chare kinds:**
  - mainchare 1 (Main); chare 1 (Sorter).
  - groups: 7 app groups (ProjectionsControl, ReductionHelper, Writer, PETreeMerger, DumpFrameData, IntraNodeLBManager, PEList [CUDA]) and 7 LB groups.
  - charm templated groups the app instantiates: `group CkTreeCacheManager<KeyType, GravityNodeTraits>` (ParallelGravity.ci:8) and 3 `CkCacheManager<KeyType>` instances.
  - nodegroup 1 (DataManager).
  - arrays: 2, both `[1D]`: TreePiece, and LvArray (3 instances bound to TreePiece, used only for reductions). No custom index.
- **Messages (6):** dummyMsg, ComputeChunkMsg, fillGPUMsg [CUDA], `ORBSplittersMsg{pos[],dim[]}`, `ParticleShuffleMsg{loads[],parts_per_phase[],particles[],pGas[],pStar[]}`, `BucketMsg{buckets[],particles[]}` [PUSH_GRAVITY, off by default]. No `[packed]` or `[varsize]`.
- **Entry attributes:**
  - threaded 7 (Main 6, Sorter::startSorting); notrace 6.
  - local 5: receiveNodeCallback, receiveParticlesCallback, receiveParticlesFullCallback (ParallelGravity.ci:519, 527, 528), registerTP, finishedTPWork.
  - expedited 3: fillRequestNode, fillRequestParticles, fillRequestSmoothParticles (:518, 524, 525).
  - nokeep 3: evaluateBoundaries on ReductionHelper :242 and on TreePiece :342, newOrder :416.
  - inline 1: requestRemoteMoments :499. It applies only without MERGE_REMOTE_REQUESTS, so the default build has none.
  - immediate, sync, exclusive, reductiontarget, createhere, createhome, aggregate, whenidle, python, accel: **none**.
- **nocopy, nocopypost, nocopydevice: none. SDAG: none.**
- **Templates:** no templated entry methods; the only templated chares are the charm CkCache groups above. 74 `PUPable` declarations.

#### B.1.2 Messages in C++
- **CMessage_ subclasses: 6** (ParallelGravity.h:225-347). The app also uses charm's `CkCacheRequestMsg<KeyType>` and `CkCacheFillMsg<KeyType>`.
- **CkFreeMsg 4:**
  - CacheInterface.cpp:46 frees a kept particle fill when the cache evicts it.
  - CacheInterface.cpp:140 frees a smooth fill after copying it.
  - CacheInterface.cpp:444 frees a node fill once per node.
  - ParallelGravity.cpp:1693 `CkFreeMsg(cb.thread_delay())`.
- **CkCopyMsg 1:** CacheInterface.cpp:239 copies an outgoing fill once per buffered requester. **CkAllocMsg and CkReferenceMsg: none.**
- **Received messages stored instead of deleted:**
  - Fill messages become cache storage until the end of the iteration (CacheInterface.cpp:37-41).
  - Node fills (CacheInterface.cpp:357-445): the nodes live inside the message buffer. The message pointer is stored in the 8 bytes before each node, the vtable pointer is overwritten, and offsets are turned into pointers.
  - `std::vector<ParticleShuffleMsg*> incomingParticlesMsg` holds shuffle messages until all particles arrive (TreePiece.cpp:1210, freed at 1266).
  - `savedLiveVizMsg` (TreePiece.cpp:6485).
- **Received messages re-sent:**
  - To self: ComputeChunkMsg (TreePiece.cpp:4522); dummyMsg in nextBucket :4132, calculateEwald :4219, and smooth.cpp:440, 957, 1189.
  - To another TreePiece: a received CkCacheRequestMsg is forwarded when the node is not local (TreePiece.cpp:3331, 3355, 3362).
- **Static pack(), unpack() or alloc(): none.** CkSetRefNum and CkGetRefNum: **none.** Envelope: UsrToEnv 1 (CacheInterface.cpp:399).
- **Priority:**
  - CkPriorityPtr 17 lines (15 sets, 2 debug prints) and CkSetQueueing(CK_QUEUEING_IFIFO) 15, in CacheInterface.cpp, TreePiece.cpp, smooth.cpp, DataManager.cpp.
  - Values: node requests -110000000, particle requests -100000000, fills -10000000, positive per-piece values for self-messages.
  - CkEntryOptions::setPriority 7 sites (TreePiece.cpp:2857-3528, Compute.cpp:2119) for the moments exchange.

#### B.1.3 Zerocopy and RDMA
- **None on master.** None of CkNcpyBuffer, CkSendBuffer, CkDeviceBuffer, CkDevicePersistent, CkNcpyMode, CK_BUFFER_, CkPostBuffer, CkMatchBuffer, CkRdma*, CkDirect or CmiDirect, and none of the words ncpy, zerocopy or zero-copy. The only matches are `strncpy`. The alltoall branch adds zerocopy (see the end).

#### B.1.4 Converse-level calls
- **Messaging:** no Cmi*Send, CmiSync*Broadcast, CmiPushPE or CmiPushNode: **none.**
- **Handlers and memory:** CmiRegisterHandler, CmiSetHandler, CmiAlloc, CmiFree: **none.** CmiReference **1**: CacheInterface.cpp:399 `if (!isRoot) CmiReference(UsrToEnv(msg))` adds one reference to a received fill per non-root node. This happens only when CHANGA_SMPCACHE=0.
- **Scheduler** (CsdEnqueue, CqsEnqueue, CmiDeliverMsgs, CsdScheduler, CsdSchedulePoll): **none.** **Persistent API: none.**
- **Locks:**
  - CmiCreateLock 7, CmiLock 31, CmiUnlock 37, CmiDestroyLock 3.
  - The nodegroup `__nodelock`: 12 live uses (DataManager.cpp:171-1409).
  - They protect the star and memory logs, the pinned-host pool (MemoryPool.cpp) and the DataManager tree merge.
- **Barriers and fences: none.**
- **Topology:**
  - CkMyNode 29, CkNumNodes 12, CkNodeFirst 5, CkNodeSize 5, CkMyRank 4, CmiMyNode 3.
  - TopoManager in 6 LB files.
  - IntraNodeLBManager.cpp:55 reads another PE's Cpv with `CpvAccessOther(tpGravDone, i)`.

#### B.1.5 Aggregation, multicast and delegation
- **TRAM and comlib: none.**
- **Multicast, PUSH_GRAVITY only (off by default):**
  - TreePiece.cpp:4796-4798: `CProxySection_TreePiece::ckNew` and `ckSectionDelegate(CkMulticastMgr)`.
  - TreePiece.cpp:4886, 4898: CkGetSectionInfo and section `mgr->contribute`. BucketMsg derives from CkMcastBaseMsg.
- **Other delegation: none.** CkMulticast is still linked as a module.

#### B.1.6 Collectives
- **contribute(: 134.** TreePiece.cpp 66, InOutput 14, Sph 13, collision 11, DataManager 9, others.
- **Custom reducers:**
  - `addReducer` 14: 12 in Reductions.cpp:182-194 and 2 under COSMO_STATS at ParallelGravity.cpp:4501-4502.
  - `CkReductionMsg::buildNew` 8. No tupleElement or setElement.
  - Built-in reducers: sum_double, sum_int, sum_long, max_int, max_long, concat, random, nop, logical_or.
- **CkCallback forms:**
  - CkCallbackResumeThread 327; entry-method `CkCallback(CkIndex_X::m(), proxy)` 38; `CkCallback::resumeThread` 3 plus `thread_delay` 1.
  - Function pointer 1 (DataManager.cpp:1309, HAPI completion); `CkCallback::ignore` 1; liveViz function index 1.
  - No reductiontarget. CkExit 18.
- **Broadcasts:**
  - About 183 `treeProxy.<entry>(` sites, 83 of them in ParallelGravity.cpp.
  - About 19 `dMProxy.<entry>(` nodegroup broadcasts.
  - Also writeProxy, prjgrp and the cache groups (collectStatistics).
  - Sorter broadcasts ORBSplittersMsg and the evaluateBoundaries key arrays to the ReductionHelper group (always built, Makefile.in:130).

#### B.1.7 Local access and node-level parallelism
- **ckLocal( 23.** Main reads `treeProxy[0].ckLocal()` at ParallelGravity.cpp:1499, 1567, 2575-2578, which assumes element 0 is on PE 0. The bound LvArrays are reached through ckLocal to contribute.
- **ckLocalBranch( 56, CkLocalBranch( 1, CkLocalNodeBranch( 19.**
- **CkLoop (SMP only):** CkLoop_Init 1 (ParallelGravity.cpp:1455), CkLoop_Parallelize 2 (TreePiece.cpp:4281, 4687).
- **`#pragma omp`, std::thread, Kokkos: none.**

#### B.1.8 Migration, LB, checkpoint, QD, futures
- **Load balancing:**
  - AtSync: 2 calls (TreePiece.cpp:5517, 6613; 6 grep matches with comments).
  - ResumeFromSync is an entry (ParallelGravity.ci:532). usesAtSync=true (ParallelGravity.h:1377, 1451). No migrateMe.
  - LB internals: about 40 lines use `CkpvAccess(_lb_obj_index)` with getObjUserData and LBRegisterObjUserData. Also setObjTime and LBTurnInstrumentOn/Off.
- **PUP:** `pup(` 228; PUPable: 74 in .ci, 77 PUPable_decl/abstract.
- **Checkpoint:** `CkStartCheckpoint(file, Main::restart, true)` after CkWaitQD (ParallelGravity.cpp:3283-3285). No memory checkpoint or CkRestart.
- **Quiescence detection:**
  - CkStartQD 2 live (TreePiece.cpp:732, 741: `shuffleAfterQD` when the splitters are reused).
  - CkWaitQD 4 live (InOutput.cpp:1457; ParallelGravity.cpp:1689, 2085, 3283).
- **Futures and threads:** CkFuture, CthSuspend, CthAwaken: **none.**
- **Load balancers:**
  - Default: `MultistepLB_notopo` (configure.ac:351, testcosmo/runscript `+balancer MultistepLB_notopo`).
  - Also built: MultistepLB, MultistepLB_SFC, MultistepNodeLB_notopo, Orb3dLB, Orb3dLB_notopo, HierarchOrbLB.
  - Linked from charm: RefineLB, GreedyLB, RotateLB.

#### B.1.9 GPU (`--with-cuda`; -DCUDA -DSPCUDA -DPINNED_HOST_MEMORY)
- **HAPI:** `hapiAddCallback(stream, CkCallback*)` 11 live sites (HostCUDA.cu:132-1372). HAPI_TRACE_BEGIN/END 13 each, HAPI_MEMPOOL ifdef. hapiWorkRequest and hapiEnqueue appear only in commented-out code (HostCUDA.cu:555-564).
- **CUDA calls:** cudaMemcpyAsync 11 (host to device except HostCUDA.cu:548), cudaMallocHost 7 (the MemoryPool.cpp pinned pool), cudaStreamCreate 4. Device choice: `cudaSetDevice(CmiMyNode() % numGpus)` (DataManager.h:427, 445).
- **Device memory and messaging:** no CUDA-aware messaging, cudaIpc, cudaMemcpyPeer, hip, Kokkos/RAJA, CK_DEVICE, CMK_CUDA or nocopydevice. The device path is node-local: the DataManager gathers TreePiece data into pinned buffers, and HAPI callbacks re-enter DataManager or PEList.
- **Raw pointers through entry methods:** `updateParticles(intptr_t)` (DataManager.cpp:1345) and `flushInteractionsToGpu(intptr_t, intptr_t)` (Compute.cpp:386, 955; TreePiece.cpp:4149, 4537, 4569).

#### B.1.10 Internals
- **Charm++ headers:** charm++.h, charm.h, converse.h (keytype.h:1), pup.h, pup_stl.h, cklists.h, ckio.h, liveViz.h, ckmulticast.h, CkLoopAPI.h, CkCache.h, CkTreeCache.h, TopoManager.h, BaseLB.h, CentralLB.h, HybridBaseLB.h, Refiner.h, ckBIconfig.h, ck128bitHash.h, hapi.h.
- **Build-tree paths:**
  - Makefile.in:107-109: `-I$CHARM/tmp`, `-I$CHARM/tmp/libs/ck-libs/cache` and `.../threadsafe_hashtable`.
  - cuda.mk.in: `-I$CHARM/tmp/hybridAPI`.
  - configure.ac:44 sources `$CHARM/tmp/conv-config.sh`.
- **CMK_ tests:**
  - CMK_LB_USER_DATA: `#error` if missing (TreePiece.cpp:39).
  - CMK_SMP: ParallelGravity.cpp:1030, DataManager.cpp:477, TreePiece.cpp:4280, Makefile.in:79.
  - CMK_LBDB_ON in 5 LB files; CMK_BALANCED_INJECTION_API (DataManager.h:23, 399); CMK_HAS_INT16 (keytype.h:4); CMK_VERSION_BLUEGENE (gravity.h); CMK_TRACE_ENABLED (configure.ac:355).
  - CMK_ERROR_CHECKING, CMK_WITH_STATS, CMK_CHARMDEBUG are only printed (ParallelGravity.cpp:2704-2714).
  - CMK_SSE, CMK_USE_SSE2 and CMK_USE_AVX are ChaNGa's own flags.
- **Runtime internals used:**
  - `CkpvAccess(_lb_obj_index)`; CpvDeclare, CpvAccess and CpvAccessOther (IntraNodeLBManager.cpp); `__nodelock`.
  - CkLocMgr::iterate with CkLocIterator subclasses (IntraNodeLBManager.cpp:32, PETreeMerger.cpp:13, PEList.cpp:16, TreePiece.cpp:6712).
  - None of `_entryTable`, `_chareTable`, CksvAccess or `_register*`.
- **Maps:** CkArrayOptions with DefaultArrayMap (RRMap under ROUND_ROBIN_WITH_OCT_DECOMP) and `bindTo` (ParallelGravity.cpp:1386-1408). No custom CkArrayMap and no CkArrayIndex subclass.
- **CkCache internals read directly:** DataManager.cpp:915-921 iterates the cache's internal maps (`getCache()`, CkTreeCacheView) for the GPU.

#### B.1.11 Build and version
- **Charm build:** the charm target `ChaNGa` (README; it supplies `--enable-lbuserdata`). CI (.github/workflows/changa.yml, changa-smp.yml) runs `./build ChaNGa netlrts-linux-x86_64 [smp] --with-production --enable-error-checking` on v7.0.1.
- **Version checks:** MINIMUM_CHARM_VERSION=60800 (configure.ac:38). `CHARM_VERSION > 61002` in 5 LB files, `> 60401` in DataManager.h, `LB_MANAGER_VERSION`.
- **Modules:** `-module CkCache CkIO CkMulticast RefineLB GreedyLB RotateLB liveViz CkLoop`, the 7 ChaNGa LB modules, and `-balancer MultistepLB_notopo`. **Patches to Charm++: none.**
- **CkTreeCache:** `--enable-smpcache` defaults to yes when `$CHARM/include/CkTreeCache.h` exists (configure.ac:170-191). The header is present in charm's `src/libs/ck-libs/cache`.
- **Reconverse:** Makefile.in:251 handles charm builds without charmrun ("e.g. reconverse"). No other reconverse or LCI mention.

#### B.1.12 Ordering assumptions
- **No code says it relies on message order between two objects. No sequence numbers.**
- **How the code copes with arrival order instead:**
  - Requests that arrive early are buffered: `smPartRequests` when `sSmooth==NULL` (CacheInterface.cpp:253-263), and `momentRequests` (TreePiece.cpp:3425-3432).
  - Shuffle completion is counted against `dm->particleCounts` (TreePiece.cpp:1224) or found by QD.
  - The keys broadcast is separated from the shuffle by a DataManager reduction (DataManager.cpp:147-149).
- **Priority:** the code depends on IFIFO priorities and expedited dispatch for performance, not for correctness.

#### Compatibility points
1. **CacheInterface.cpp:357-445 (:388, :399, :444): node fills kept as storage when `--enable-smpcache=no`.**
   - What the code does: it keeps each received CkCacheFillMsg for the iteration. It writes into the buffer (offsets to pointers, vtable restore), takes one CmiReference(UsrToEnv) per node, and calls CkFreeMsg once per node.
   - Requirement: the receive buffer must be a CmiAlloc block with a reference count that the app may keep and write.
   - What breaks it: ring-buffer slots or reused rendezvous buffers. The envelope layout also matters.
   - In SMP-cache mode the per-node reference goes away, but CkTreeCacheManager still keeps the message and frees it once per line.
2. **CacheInterface.cpp:37-46: particle fills kept until cache eviction.** Same exposure as item 1, without reference counting. These are mid-size messages, the range the new ring buffer targets.
3. **TreePiece.cpp:1210-1266: received ParticleShuffleMsg (varsize, can be large) held until all of a piece's particles arrive.**
4. **Received messages re-sent:** TreePiece.cpp:4132, 4219, 4522; smooth.cpp:440, 957, 1189 (to self); TreePiece.cpp:3331, 3355, 3362 (CkCacheRequestMsg forwarded to another PE). Each one needs the runtime to accept a re-send of a message from its receive memory.
5. **[nokeep] entries** (ParallelGravity.ci:242, 342, 416): marshalled broadcasts shared among the local elements.
6. **Priority and expedited dispatch:** CkPriorityPtr/CkSetQueueing on 15 messages, CkEntryOptions on 7, [expedited] fillRequest* entries. A new eager or rendezvous path must keep both.
7. **Build-tree includes** (`$CHARM/tmp`, `tmp/libs/ck-libs/cache`, `threadsafe_hashtable`, `tmp/hybridAPI`, `tmp/conv-config.sh`) and the internal LB headers (Refiner.h, BaseLB.h, CentralLB.h, HybridBaseLB.h).
8. **CMK_ macros and runtime internals:** CMK_LB_USER_DATA is required; CMK_BALANCED_INJECTION_API and ckBIconfig.h (GNI); `CkpvAccess(_lb_obj_index)`, `CpvAccessOther`, `__nodelock`.
9. **Migration:** AtSync and ResumeFromSync at load balancing, plus a particle re-shuffle at every domain decomposition. A persistent region on a TreePiece's particle or tree arrays must be rebuilt after each tree build, not only at load balancing.
10. **Same-process pointers through entry methods:** `updateParticles(intptr_t)`, `flushInteractionsToGpu(intptr_t, intptr_t)`, and the [local] callbacks with `void *source`. They depend on intra-process delivery of entry methods.
11. **CkCache contract (a library we control):** ChaNGa's EntryType `unpack`/`free` take ownership of the fill message, and DataManager reads the cache's internal maps. A CkCache rewrite on the persistent family must keep these or change them together with ChaNGa.

#### Candidates for the persistent family
1. **Node and particle cache fills (gravity), every step.**
   - Pattern: request then reply to the TreePieces the walk opens: a mostly stable spatial neighborhood plus the top of the tree.
   - Node fill size: up to 2^(d+1)-1 = 31 nodes at nCacheDepth d=4, each `ALIGN_DEFAULT(sizeof(BinaryTreeNode)+8)`. Estimated from the fields, not measured: about 0.4-0.5 KB each with hexadecapole moments, so about 15 KB or less.
   - Particle fill size: one bucket of up to nBucket=12 ExternalGravityParticle (40 B each), plus 16 B, about 0.5 KB.
   - Fit: a one-sided get from an owner-exposed region. The owner's arrays are rebuilt every step, so the region needs re-registration each step.
2. **SPH cache with writeback.** The fills are as in item 1. `flushSmoothParticles` sends bucket data back to the owner, which combines it there: a put-with-combine. One bucket of particles per message.
3. **Remote moments at every tree build.** Fixed-size records (MultipoleMoments, 2 OrientedBox<double>, ints) to the few SFC neighbors that share boundary nodes. The partners stay the same across substeps until the next domain decomposition.
4. **Boundary keys:** `recvBoundary(Key, dir)` to exactly the ±1 SFC neighbors (TreePiece.cpp:2696-2749). Tiny, fixed size.
5. **Domain decomposition shuffle (ParticleShuffleMsg).** Many-to-few, mostly to SFC neighbors. Sizes are bounded by the particles that leave a piece. The alltoall branch already makes it one nocopypost transfer per node pair. Moving it to per-node-pair regions with put plus a counter would need each region sized for the largest shuffle and set up again after each decomposition, so section 17.4 leaves it on messages.
6. **Output gathers** (Writer `receive`, `oneNode*` to rank 0). Infrequent; low priority.

#### Unmerged branches
Read-only git was used. Local origin/master is `39fc62a7` (2026-09-29). Neither local clone has the cloned master `8fd8207`, so merge bases are against the local origin/master. "Not in master" means the branch adds the line (absent from its merge base) and the cloned master does not have it.

##### Branch alltoall-aggregation (the research group's clone)
- **HEAD:** `4e9d0811` (2026-10-08). Merge base `39fc62a7`.
- **Branch commits (log -30, top 7):** 4e9d0811 "zero-copy only; require Charm++ 7.0.1"; 9abeed18 "probe for the zero-copy post API at configure time"; 0e93dc3c "report the bin count"; 44f0185c "hand intra-process particles over by pointer"; c1bab8e8 "zero-copy post API transfer (bShuffleZeroCopy)"; 843f21cf "Aggregate the domain decomposition particle exchange per node"; 39fc62a7 (base). The other 23 entries are master history.
- **35 hits not in master:**
  - ParallelGravity.ci:259-264: DataManager entries `startNodeShuffle(CkReductionMsg*)`, `acceptNodeShuffle(..., ShuffleBin bins[nBins], double loads[], unsigned parts[], ..., nocopypost char data[nBytes])` and `nodeShuffleSent(CkDataMsg*)`. TreePiece entries `fillNodeShuffle()` and `acceptNodeShuffleBin(intptr_t bufAddr, int iBin)` (:330).
  - DataManager.cpp:281-284: `dMProxy[n].acceptNodeShuffle(..., CkSendBuffer(b->data, cb))`, one message per node pair.
  - DataManager.cpp:294-295: the completion entry reads a `CkNcpyBuffer*` from `CkDataMsg::data`.
  - DataManager.cpp:343-344: `CkMatchBuffer(ncpyPost, 0, srcNode); CkPostBuffer(b->data, nBytes, srcNode)` into the app's own NodeShuffleBuf.
  - DataManager.cpp:371: passes a node-local pointer as `intptr_t`.
  - `lockShuffle` CmiCreateLock/CmiLock (:51 and others); CkMyNode and CkNumNodes bins.
  - configure.ac: `MINIMUM_CHARM_VERSION=70001` for the zero-copy post API.
  - New parameter `bNodeShuffle` (default 1) and NodeShuffle.h (`PUPbytes(ShuffleBin)`).
- **Exposure:** nocopypost with CkPostBuffer and CkMatchBuffer (the Post API, kept unchanged, section 13), and a CkSendBuffer completion callback that reads the `CkNcpyBuffer` from `CkDataMsg::data` (the Send API's sender side; section 13 does not yet say whether that callback keeps its form when `nocopy` becomes `send(..., hold)`). The branch needs no change under the redesign.

##### Branch treecache-nodecache (the research group's clone)
- **HEAD:** `b59fb571` (2026-09-26). Merge base `2b45e2f0`.
- **Branch commits (top 4):** b59fb571 "registerStatistics: register the reducers once per process"; 1d54138c "Walkers hand the node cache the slot they missed at"; 87517857 "Node cache: use charm's process-shared CkTreeCacheManager"; c0560a2b "Restore the vtable pointer of received cache nodes". The other 26 entries are master history.
- **Hits not in master: none.** 4 lines differ from master, but they are in the merge base and master removed them later (EwaldMsg and three Ewald/DataManager priority lines).
- **Status:** the branch's change (CkTreeCacheManager node cache, `requestDataAt`, no per-node CmiReference) is on master behind `CHANGA_SMPCACHE` / `--enable-smpcache`. On the branch it is unconditional.

### B.2 SpECTRE

| | |
|---|---|
| App | SpECTRE (numerical relativity, DG + finite-difference subcell) |
| Repo / branch | https://github.com/sxs-collaboration/spectre, `develop` (shallow clone) |
| Commit | `e734530bcd051e257eb9c9a579e877e954ba3aea`, 2026-11-13 11:47:41 -0500 (merge of PR #7242) |
| Files scanned | 7,484 files outside `.git` and `external/`: 5,614 C++ (`.hpp/.cpp/.tpp`), 11 `.ci`, 0 `.ci.in`, 878 CMake files, plus docs, CI workflows, containers, support scripts. `src/Parallel` (113 files, 14,453 lines) and `cmake/` (104 files) grepped in full; their core files read. |
| Excluded | `external/` (148 vendored files: brigand, libsharp, SPHEREPACK, slatec, EffectiveSource, GravitationalEffectiveSource, Licenses); `.git` |

#### Summary
- All Charm++ use sits in SpECTRE's own layer in `src/Parallel`. There are four templated chare kinds: `AlgorithmArray`, `AlgorithmGroup`, `AlgorithmNodegroup`, and `AlgorithmSingleton` (a one-element array). They share generic templated entry methods: `simple_action`, `threaded_action` (nodegroup only), `receive_data`, `reduction_action`, `perform_algorithm` and `start_phase`. Code outside `src/Parallel` calls the `Parallel::` wrappers. It almost never calls Charm++ directly.
- Data is sent as marshalled, PUP-serialized C++ objects (`std::tuple`, `DataVector`, `BoundaryData`). `receive_data` unpacks into new heap objects. It moves them into a per-object "inbox" keyed by a temporal id (`TimeStepId`, iteration id). The runtime frees the message when the entry method returns, and no message pointer is kept.
- `receive_data` is `[inline]`. For a local receiver, the generated proxy code calls the C++ method directly with the sender's forwarded objects, so no message is built. SpECTRE patches the generated `.def.h`/`.decl.h` files, per Charm++ version, to stop after 64 nested inline calls.
- The dominant traffic is a nearest-neighbour exchange every time step. DG elements send mortar and ghost data to each face neighbour. The elements are either array elements or are packed into a nodegroup ("DgElementCollection"). The nodegroup path uses lock-free SPSC inboxes and sends one runtime message per receiver per step.
- Collectives: custom-reducer reductions (PUP bytes in a `CkReductionMsg`); section reductions (sections are used only for reductions); Main to all-element broadcasts; phase changes driven by `CkStartQD`; load balancing triggered through a one-element `AtSync` indicator array; disk checkpoints via `CkStartCheckpoint`.
- Absent: zerocopy, Converse-level calls, `CMK_` tests in source, TRAM, delegation and GPU messaging. One custom message type (`BoundaryMessage`, with its own `pack`/`unpack`) exists, but only tests send it.

#### B.2.1 Interface files
- **11 `.ci` files**: 9 in `src`, 2 in `tests`. No `.ci.in`, and no CMake generation of `.ci` files.
  - `add_charm_module` (`cmake/SetupCharmModuleFunctions.cmake:19-21`) copies the `.ci`, runs `charmc`, then runs `tools/patch_charm_modules.sh` on the output.
  - 77 executables write `CkRegisterMainModule()` by hand, calling `Parallel::charmxx::register_main_module` (`src/Elliptic/Executables/Poisson/SolvePoisson.cpp:18`).
- **Chare kinds**: mainchare 4 (`Main` [migratable, templated] `Main.ci:14`, `ParallelInfo`, `TestMainCharm`, `Test_GlobalCache`); chare 0; group 2 (`AlgorithmGroup` [migratable] `AlgorithmGroup.ci:11`, `PeGroupReporter`); nodegroup 3 (`GlobalCache` [migratable] `GlobalCache.ci:16`, `AlgorithmNodegroup` [migratable], `NodeGroupReporter`); array [1D] 3 (`AtSyncIndicator`, `PrinterChare`, `TestArrayChare`); readonly 2 (`Printf.ci:17-18`).
  - Array with custom index 2: `AlgorithmArray` and `AlgorithmSingleton`, indexed by `[SpectreIndex_detail::ArrayIndex<SpectreArrayIndex>]` (`AlgorithmArray.ci:25`). This is a deliberate charmxi workaround, documented at `AlgorithmArray.ci:14-23`.
- **Messages**: 1, `template <size_t Dim> message BoundaryMessage;` (`BoundaryMessage.ci:9`). It has no varsize arrays and no `[packed]`/`[varsize]` attribute, but defines its own static `pack`/`unpack` (see B.2.2).
- **Entry attributes** (85 entry lines):
  - nonzero: inline 4 (all `receive_data(temporal_id&, ReceiveData_t&, bool)`, e.g. `AlgorithmArray.ci:78`); reductiontarget 6 (`reduction_action` x4, `Main.ci:19,25`); local 1 (`AlgorithmArray.ci:85` `invoke_iterable_action`, called only when `SPECTRE_CHARM_PROJECTIONS` is defined).
  - zero: expedited, immediate, nokeep, threaded, sync, exclusive, createhere, createhome, aggregate, whenidle, notrace, python, accel.
  - SpECTRE's "threaded_action" is an ordinary nodegroup entry method, not Charm++ `[threaded]`.
- **Parameter keywords**: nocopy 0, nocopypost 0, nocopydevice 0.
- **SDAG** (when, serial, overlap, forall, case): 0.
- **Templates**: 22 templated entry methods, 9 templated chares and 1 templated message. One message-typed entry exists: `template <ReceiveTag, MessageType> entry void receive_data(MessageType*)` (`AlgorithmArray.ci:75`).

#### B.2.2 Messages in C++
- **Classes deriving from `CMessage_`**: 1, `evolution::dg::BoundaryMessage<Dim>` (`src/Evolution/DiscontinuousGalerkin/Messages/BoundaryMessage.hpp:31`). Production code never sends it. Only `tests/Unit/Parallel/Test_AlgorithmMessages.cpp:249` and `Test_AlgorithmCore.cpp:483` send it, and its inbox tag `BoundaryMessageInbox` (`InboxTags.hpp:160`) has no users in `src`.
- **CkAllocMsg / CkFreeMsg / CkCopyMsg / CkReferenceMsg**: 0 / 0 / 0 / 0. Related: `CkAllocBuffer` 1 (`BoundaryMessage.cpp:73`, inside `pack()`); `delete in_msg` 1 (`BoundaryMessage.cpp:108`, frees the original sender-side message after `pack()` copies it into the new buffer).
- **Stored received messages**: `BoundaryMessageInbox::insert_into_inbox` takes ownership in a `std::unique_ptr<BoundaryMessage>` (`InboxTags.hpp:181`), keeps it until the time step consumes it, then frees it with `delete` (tests only). `CkArgMsg` in `Main::Main` (`Main.hpp:280`) is never deleted. Re-sent received messages: none.
- **Static pack()/unpack()/alloc()**: `BoundaryMessage::pack` (`.cpp:53`) and `unpack` (`.cpp:113`); no `alloc()`.
  - When `owning == false`, the message holds raw pointers into the sender's `DataVector`. `pack()` then copies that data into a new `CkAllocBuffer` and sets `owning = true`.
  - `unpack()` points the pointers back into the received buffer.
  - The design depends on the runtime calling `pack()` only when a message leaves the process. `Test_AlgorithmMessages.cpp:306-358` asserts that a same-node message has `owning == false` and the identical data address.
  - The message is registered by hand: `MessageType::base::__register(name, sizeof, pack, unpack)` (`src/Parallel/CharmRegistration.hpp:137-140`).
- **Envelope access** (UsrToEnv, EnvToUsr, `envelope`): 0 in app source. Of the 37 `envelope` hits, the source hits are physics terms and one is a doc sentence (`Concepts.md:260`). `envelope env; env.setMsgtype(ForArrayEltMsg); env.setTotalsize(0)` appears only as context lines in the generated-code patches (B.2.10).
- **CkSetRefNum / CkGetRefNum**: 0.
- **Priority and queueing**: 0 calls to CkSetQueueing, CkPriorityPtr, setPriority, setQueueing, CK_QUEUEING_ or CkSetMsgPriority. `CkEntryOptions` 2, used only for `setGroupDepID` so that groups are created after the GlobalCache nodegroup (`Main.hpp:533-534`; test `Test_GlobalCache.cpp:602`).

#### B.2.3 Zerocopy and RDMA
- **Calls**: 0 for CkNcpyBuffer, CkSendBuffer, CkDeviceBuffer, CkDevicePersistent, CkNcpyMode, CK_BUFFER_, CkPostBuffer, CkMatchBuffer, CkRdmaWrapper, CkRdma, CkDirect and CmiDirect.
- **Words** ncpy / zerocopy / zero-copy: 0 relevant. The 11 hits are `NoCopy<>` test structs and a `strncpy`.
- **Intent to avoid copies** shows up in three places instead: the BoundaryMessage "same node, no copy" design (`InboxTags.hpp:150-152`); `[inline]` receive_data; the shared-memory inbox insertion in DgElementCollection (B.2.7).

#### B.2.4 Converse-level calls
- **Messaging, scheduler, handlers**: 0 for CmiSyncSend, CmiAsyncSend, CmiSyncSendAndFree, CmiFreeSend, CmiSyncBroadcast, CmiSyncNode*, CmiPushPE, CmiPushNode, CmiRegisterHandler, CmiSetHandler, CmiAlloc, CmiFree, CmiReference, CsdEnqueue, CqsEnqueue, CmiDeliverMsgs, CsdScheduler and CsdSchedulePoll.
- **Persistent API** (CmiPersistent, CmiCreatePersistent, CmiUsePersistentHandle, CmiDestroyPersistent, CmiDestoryPersistent, CmiCreateCompressPersistent): 0.
- **Locks and barriers** (CmiLock, CmiCreateLock, CmiNodeBarrier, CmiNodeAllBarrier): 0. `Parallel::NodeLock` wraps SpECTRE's own `std::atomic` Spinlock (`src/Parallel/NodeLock.hpp`). `.claude/rules/Cxx.md:10` bans `lrtslock.h`.
- **Fences** (CmiMemory*): 0. The app uses `std::atomic` memory orders (`AtomicInboxBoundaryData.cpp`, `StaticSpscQueue.hpp`, `MultiReaderSpinlock.hpp`).
- **Topology**: Charm++-level only, in one wrapper file, `src/Utilities/System/ParallelInfo.cpp:11-37`. It calls CkNumPes, CkMyPe, CkNumNodes, CkMyNode, CkNodeSize, CkMyRank, CkNodeFirst, CkNodeOf, CkRankOf and CkWallTimer. Everything else uses `sys::`/`Parallel::my_node()`.
- `converse.h` is included in 4 places (`DistributedObject.hpp:7`, `IO/Observer/Tags.hpp:7`, 2 test helpers), but no Cmi calls follow. The only Cmi text is a doc comment (`DistributedObject.hpp:137`).
- **Converse in the generated-code patches**: `CpvAccess(curPeEvent)` and `CpvInitialized(curPeEvent)`.

#### B.2.5 Aggregation, multicast, delegation
- **TRAM** (MeshStreamer and variants): 0. **Delegation** (ckDelegate, CkDelegateMgr): 0. **Comlib**: 0.
- **Sections**:
  - `CProxySection_` appears 3 times, only as type aliases (`Algorithm{Array,Group,Nodegroup}Declarations.hpp:56`). `CkSectionInfo` is stored as a cookie in `Parallel::Section` (`Section.hpp:94`). CkGetSectionInfo, ckSectionDelegate and CkSectionID: 0 calls (CkGetSectionInfo appears in comments only).
  - Section proxies are created with `cproxy_section::ckNew(arrayID, indices)` in 3 places: `ParallelAlgorithms/Amr/Actions/ElementsRegistration.hpp:219,227` (multigrid grid-index sections) and `Evolution/DiscontinuousGalerkin/Initialization/SetupEqualRateRegions.hpp:165` (local-time-stepping regions).
  - Sections are used only for reductions, through `SectionProxy::contribute(..., cookie, cb)` (`Reduction.hpp:315`). In Charm++ that call goes through `CkMulticastMgr`.
  - `SetupEqualRateRegions.hpp:167-177` explains why: "Charm sections are buggy ... we avoid doing anything other than reductions". The code uses an array broadcast instead of a section broadcast.
  - `Reduction.hpp:304-314`: the section cookie is never refreshed, so section reductions may break after migration.

#### B.2.6 Collectives
- **`contribute(`**: 11 hits, all in `src/Parallel` plus `ParallelInfo.cpp`: `Reduction.hpp:286,291,315` (generic); `ContributeToPhaseChangeReduction.hpp:51,79,89`; `DistributedObject.hpp:1233` (`logical_and_bool` termination check); `GlobalCache.hpp:479` (an empty contribute used as a barrier).
- **Wrapper call sites**: `Parallel::contribute_to_reduction` is called 21 times in 15 files outside `src/Parallel` (per-iteration solver reductions, observers, control system, memory monitor).
- **Custom reducers**: `CkReduction::addReducer` on every node at init (`CharmMain.tpp:102`, registered through `_registerInitCall`), kept in a `CkReduction::reducerType` map (`CharmMain.tpp:35`). `ReductionData::combine(int, CkReductionMsg**)` reads `msg->getData()` with `PUP::fromMem` and builds the result with `CkReductionMsg::buildNew` (`Reduction.hpp:35,166-178`). The reductiontarget wrapper (`redn_wrapper_reduction_action`) unmarshals the PUP bytes of one `ReductionData` argument. tupleElement / setElement: 0.
- **CkCallback forms**:
  - entry method plus proxy: `CkIndex_Main::execute_next_phase()` and others (`Main.hpp:588,709,835,840,854,878,947,1030`);
  - reductiontarget: `CkReductionTarget(Main, did_all_elements_terminate)` (`DistributedObject.hpp:1231`) and `redn_wrapper_*` (`Reduction.hpp:275`, `ContributeToPhaseChangeReduction.hpp:44,70`);
  - ckExit 0 (`CkExit` is called directly in `Utilities/System/{Exit,Abort}.cpp`); resumeThread 0; function pointer 0.
  - `Parallel::Callback` is SpECTRE's own `PUP::able` class, not CkCallback (`Callback.hpp:51`).
- **Broadcasts**: about 30 of 87 `simple_action`/`threaded_action`/`receive_data` sites target a whole-component proxy. Some of those targets are singletons, so the count is an upper bound for broadcasts. Recurring broadcasts:
  - linear/nonlinear-solver residual monitors to all elements every iteration (9 sites, e.g. `LinearSolver/Gmres/ResidualMonitorActions.hpp:91,149,243`);
  - `Parallel::mutate` to the GlobalCache nodegroup (11 sites; control-system function-of-time updates, e.g. `ControlSystem/UpdateFunctionOfTime.hpp:238`);
  - `start_phase`/`set_terminate` from Main at each phase.

#### B.2.7 Local access and node-level parallelism
- **`ckLocal(` / `ckLocalBranch(`**: only in `src/Parallel/Local.hpp:36,38,52` (plus mocks). `.ckLocal()` is banned elsewhere by a rule. The wrappers are used 13 times (`Parallel::local`) and 60 times (`Parallel::local_branch`) outside `src/Parallel`.
- **`local_synchronous_action`**: a direct C++ call on the local group/nodegroup branch, with no message (`Invoke.hpp:104`). 14 sites.
- **CkLocalBranch, CkLocalNodeBranch, CkLoop, std::thread in src**: 0. `std::thread` appears only in 3 test files.
- **`#pragma omp`**: 6, all in `IO/Exporter/PointwiseInterpolator.cpp` (a standalone exporter).
- **Kokkos**: 251 hits, optional (`SPECTRE_KOKKOS`). It is used for on-node math (`DataStructures`, `Hydro`) and `Kokkos::initialize` in `Main.hpp:282`. No Kokkos data goes through messages.
- **Node-level DG**: `src/Parallel/ArrayCollection/*` keeps many elements in one nodegroup. In `SendDataToElement.hpp:51-101`, a same-node sender inserts into the receiver's inbox in shared memory. The inbox is lock-free: an SPSC queue (capacity 20) per direction plus an atomic `missing_messages` counter (`AtomicInboxBoundaryData.hpp`). A runtime message (`threaded_action<ReceiveDataForElement>` to the node's branch) is sent only when that counter reaches zero. Cross-node data goes as a `threaded_action` with the data marshalled.

#### B.2.8 Migration, load balancing, checkpoint, QD, futures
- **AtSync and migration**:
  - `AtSync(` 1 call (`Main.hpp:268`), from the one-element `AtSyncIndicator` array (`usesAtSync = true`, not migratable; `Main.hpp:262-263`). `ResumeFromSync` returns control to Main (`Main.hpp:272`). migrateMe / CkMigrate: 0.
  - Every SpECTRE array element sets `usesAtSync = false; setMigratable(true)` (`DistributedObject.hpp:528-529,559-560`). The design relies on Charm++ migrating those elements when the single indicator calls AtSync. Main runs `CkStartQD` before load balancing (`Main.hpp:835`) and before checkpoints (`Main.hpp:840`).
  - Element pup deregisters and re-registers with observers when the phase is LoadBalancing (`DistributedObject.hpp:715-723`). The nodegroup DgElementCollection refuses load balancing (`:698-703`).
- **PUP**: 1,409 `pup(` hits in `src` (971 files), 1,076 `pup(PUP::er` definitions. `PUP::able` appears 679 times in 554 files; `WRAPPED_PUPable_decl` 359 times.
- **Checkpoint**: `CkStartCheckpoint` 1 call (`Main.hpp:877`). Restart uses `+restart <dir>` (`docs/Tutorials/CheckpointRestart.md:36`). CkStartMemCheckpoint and CkRestart: 0.
- **Quiescence detection**: `CkStartQD` 6 calls (`Main.hpp:709,835,840,854,947,1030`); every phase transition is QD-driven. CkWaitQD: 0.
- **Futures and threads** (CkFuture, CthSuspend, CthAwaken, CkCallbackResumeThread): 0.
- **Dynamic insertion and deletion**: `insert` in AMR (`Amr/Actions/CreateChild.hpp:58,66`, `CreateParent.hpp:54`), `ckDestroy` in 4 places, `doneInserting`. Charm++ versions below 8.0.0 disable h-refinement (`cmake/SetupCharm.cmake:41`).
- **Load balancers named**: RecBipartLB (recommended), ScotchLB (optional `-DUSE_SCOTCH_LB`), MetisLB, RefineLB, GreedyLB, NullLB (`docs/DevGuide/LoadBalancingNotes.md`). The notes say comm-unaware balancers drop efficiency to 20-30%.

#### B.2.9 GPU
- 0 hits for: hapi/HAPI (the 80 hits are the string "BaumgarteShapiro"), hapiAddCallback, hapiMalloc, cudaMemcpy, cudaIpc, hipMemcpy, CK_DEVICE, CMK_CUDA, nocopydevice, RAJA and CUDA-aware messaging.
- Kokkos is used for compute only (B.2.7).

#### B.2.10 Internals
- **Charm++ headers included**: `pup.h` (757), `pup_stl.h` (109), `charm++.h` (31), `converse.h` (4), `ckarrayindex.h` (2: `Parallel/ArrayComponentId.hpp:7`, 1 test), `charm.h` (`Informer/Informer.cpp:7`), `ckcallback.h` (`ParallelInfo.cpp:7`), plus the generated `*.decl.h`/`*.def.h` (the def.h files are included with `CK_TEMPLATES_ONLY`, e.g. `AlgorithmArray.hpp`). `envelope.h` and other internal headers: 0.
- **`CMK_` macros tested in source**: 0. Patch context lines contain `CMK_LBDB_ON` and `CMK_CHARMDEBUG`. The macOS build line passes `-DCMK_NO_ISO_MALLOC=1` (`.github/workflows/Tests.yaml:1058`; `docs/Installation/Installation.md:530`).
- **Runtime internals used**: generated registration functions called by hand (`CkIndex_X::__register` at `CharmRegistration.hpp:174,220`; `ckindex::idx_*` and `redn_wrapper_*`; `CMessage_X::__register` at `:137`); `_registerInitCall` (`CharmMain.tpp:127-140`); a hand-written `CkRegisterMainModule`. `_entryTable`, `_chareTable`, CkpvAccess, CpvAccess, CksvAccess: 0 in source (`CpvAccess` appears only in the patches).
- **Custom index and options**: CkArrayIndex subclass `Parallel::ArrayIndex<Index>` (`src/Parallel/ArrayIndex.hpp`) placement-news a 12-byte POD (ElementId) into `CkArrayIndex::index`, sets `nInts`, and `static_assert`s `CK_ARRAYINDEX_MAXLEN == 3`. CkArrayMap and CkLocMgr: 0. `CkArrayOptions` 1, `opts.bindTo(...)` for bound arrays (`Main.hpp:567-568`).
- **App-maintained patches of charmxi output**: `tools/CharmModulePatches/src/...`, 12 unified diffs keyed `_v7.0.0`, `_v7.0.1` and `_v8.0.0`, applied by `tools/patch_charm_modules.sh`.
  - `AlgorithmArray`/`AlgorithmSingleton` `.def.h`: the local branch of the `[inline]` receive_data becomes `if (obj != nullptr and not Parallel::detail::max_inline_entry_methods_reached())`. The depth limit is 64, kept in a thread_local counter (`MaxInlineMethodsReached.hpp`).
  - Template parameters are reordered; `_TRACE_*` arguments are wrapped in parentheses; `CpvAccess(curPeEvent)` is guarded with `CpvInitialized`; `CMessage_MessageType::__idx` becomes `MessageType::base::__idx`; `BoundaryMessage.decl.h` gets a fix to the constructor name.

#### B.2.11 Build and version
- **Build lines**: `./build charm++ <arch> --with-production --build-shared --disable-tls`, Charm++ v8.0.0 (`docs/Installation/Installation.md:113-118`). CI and containers use:
  - `multicore-linux-<arch> gcc -g -O2 --build-shared --with-production --disable-tls` (`containers/Dockerfile.buildenv:486-492`);
  - `mpi-linux-x86_64-smp clang ... --build-shared --with-production --disable-tls` (`Tests.yaml:636`);
  - `multicore-darwin-arm8 ... -DCMK_NO_ISO_MALLOC=1` (`Tests.yaml:1056`).
- **Cluster setups** use `./build LIBS mpi-linux-x86_64-smp --with-production` with Charm++ 7.0.0 (`support/Environments/setup/{anvil,expanse,frontera}_gcc.sh`, `mbot_install.sh:2399`; Ocean2 uses Charm++ 8.0.0). Runs use `++ppn` with `+setcpuaffinity` or `+pemap/+commap`; `+no_isomalloc_sync` appears on CaltechHpc. Profiling builds add `--enable-tracing`. Spack: `charmpp@7.0.0: backend=multicore`. CUDA options: none.
- **Version checks**: `SPECTRE_REQUIRED_CHARM_VERSION 7.0.0` (`cmake/SetupCharm.cmake:4`); below 8.0.0, h-refinement is disabled (`:41`); the docs say "7.0.0, or later (8 preferred)"; the version is parsed from `charm-version.h` (`cmake/FindCharm.cmake`).
- **Patches to Charm++ itself** (`support/Charm/v6.7.patch`, `v6.8.patch`, `v7.0.0.patch`, `v7.0.1.patch`; none for 8.x): 7.0.x removes `-ftls-model=initial-exec` (checked by `SetupCharm.cmake:97-110` for Python bindings), fixes `ckhashtable.h` for C++20, and improves a PUP::able error in `pup_util.C`; 6.x changes pup.h/pup_stl.h. The charmxi-output patches are listed in B.2.10.
- **Modules**: `-modules EveryLB`, plus `ScotchLB` when `USE_SCOTCH_LB` (`SetupCharm.cmake:36-40`, `FindCharm.cmake:96-98`). Options `-nomain -nomain-module`, optional `-tracemode projections|summary`. The moduleinit file is generated from `charmc -save`.
- **Reconverse / LCI**: no mention. UCX/OFI appear only in a FindCharm comment (`:270`).

#### B.2.12 Ordering assumptions
- **Stated policy** (no ordering assumed): `docs/DevGuide/ParallelExecutable/Concepts.md:124-133` (actions run nondeterministically, and B must check that A completed); `docs/DevGuide/Amr.md:89-95` (AMR actions handle out-of-order execution).
- **Coping mechanisms**:
  - all inboxes are keyed by temporal id (`InboxInserters.hpp`, `AtomicInboxBoundaryData` `messages` map);
  - `LinkedMessageId {id, previous}` lets sequences be rebuilt "even when elements are received out-of-order" (`DataStructures/LinkedMessageId.hpp:16-19`). It is used by the control system, the apparent-horizon finder, Cce and the time tags (about 40 files).
  - `PiecewisePolynomial` keeps an `update_backlog_` for function-of-time updates that "come out of order" (`Domain/FunctionsOfTime/PiecewisePolynomial.cpp:155-163`);
  - the interpolation target tolerates late duplicate requests (`InterpolationTargetDetail.hpp:415-425`).
- **Tolerated race**: `ApparentHorizonFinder/CurrentTime.cpp:52`, "technically prone to async issues where times arrive out of order", for observation-only horizon finds.
- **Possible implicit order** (no guard in code): Main sends two broadcasts to the GlobalCache nodegroup from its constructor, `set_resource_info` (`Main.hpp:491`) and then `set_parallel_components` (`:592`). Nothing checks that the first has arrived before the cache's resource info is read through `Tags::ResourceInfoReference`; no users of that tag were found outside `src/Parallel`. Group creation uses `setGroupDepID`, not message order.
- **Phase transitions** use `CkStartQD`, not message order.

#### Compatibility points

| # | Site | What it does | Change that could affect it |
|---|---|---|---|
| C1 | `tools/CharmModulePatches/**` (12 files), `tools/patch_charm_modules.sh`, `cmake/SetupCharmModuleFunctions.cmake:21` | Line-based diffs of charmxi output. Context lines include `envelope env; env.setMsgtype(...)`, `_TRACE_*`, `CpvAccess`, `CMK_LBDB_ON`, `CkRegisterEp`. | Any change to charmxi output for `[inline]` marshalled entries or message-typed entries makes the patches fail (build error). recharm reports **9.0.0** (recharm's `charm-version.h`, a recharm build), and no `_v9.0.0` patch exists, so a recharm build silently applies none of them: the inline-depth guard is lost, and `receive_data(MessageType*)` fails to compile (`CMessage_MessageType::__idx` is still emitted by `xi-Entry.C:2503`; only tests instantiate it). In recharm `_TRACE_CREATION_DETAILED` is an inline function (`ck-perf/trace.h:409`), so the parentheses fix is not needed there. |
| C2 | `AlgorithmArray.ci:78` and 3 siblings; `Invoke.hpp:24-46` | `[inline]` receive_data: a direct call with forwarded C++ objects when `ckLocal()` is non-null; otherwise a marshalled PUP message. | Transport changes do not reach the inline path. A change to `[inline]` code generation or `ckLocal` semantics interacts with C1. |
| C3 | `BoundaryMessage.cpp:53-145`, `CharmRegistration.hpp:137`, `InboxTags.hpp:170-187`, `Test_AlgorithmMessages.cpp` | Custom `pack`/`unpack`. A same-node message carries raw pointers to the sender's data (`owning == false`). The receiver keeps the message in a `unique_ptr` until the step is consumed, then `delete`s it. `CkAllocBuffer` is called in `pack`. | It requires that `pack()` runs before any copy of message bytes and that same-process delivery passes the pointer unchanged (the test asserts this). An intra-process ring buffer or copy would break the test and the no-copy design. Rendezvous/ring receive buffers must survive long retention and `delete` (CkFreeMsg). Only tests use this path today. |
| C4 | `Reduction.hpp:35,101-104,166-178`; `CharmMain.tpp:102` | Custom reducer reads `CkReductionMsg::getData()` and builds the result with `buildNew`. The reductiontarget wrapper unmarshals one PUP argument from the reduction payload. | The marshalling format of a single-argument reductiontarget must stay "plain PUP bytes". A change to the reduction message layout would affect it. |
| C5 | `Reduction.hpp:301-316`; `SetupEqualRateRegions.hpp:165-178`; `Amr/.../ElementsRegistration.hpp:219,227` | Section reductions through `CkMulticastMgr`, with a cookie that is never refreshed. | Migration and load balancing, if section internals change. |
| C6 | `Main.hpp:228-273,835-878`; `DistributedObject.hpp:528,559,656-740` | Load balancing through a one-element AtSync indicator while all elements have `usesAtSync=false`. A QD precedes LB and checkpoints. Element pup re-registers with observers. | Persistent regions torn down and rebuilt at LB. Because QD runs first, no messages are in flight at LB or checkpoint time. |
| C7 | `ArrayIndex.hpp` (custom `CkArrayIndex`, `CK_ARRAYINDEX_MAXLEN == 3` assert); `ArrayComponentId.hpp` (`CkArrayIndex::hash()`) | Index layout dependence. | Not a comm-layer item, but any change to the CkArrayIndex layout (e.g. the objid work) affects it. |
| C8 | `Main.hpp:533-534` | `CkEntryOptions::setGroupDepID` orders group creation after the GlobalCache nodegroup. | Must keep its semantics. |
| C9 | `Main.hpp:491,592` | Possible implicit FIFO between two startup broadcasts to the same nodegroup (B.2.12). | The redesign must not reorder them, or SpECTRE needs a guard. Low impact: no readers found outside `src/Parallel`. |
| C10 | `support/Charm/v7.0.*.patch` | Patches Charm++'s configure, `ckhashtable.h` and `pup_util.C`. | Only relevant if those files change; none touch messaging. |

Not present, recorded as absent: zerocopy and RDMA APIs, `nocopy*`, `CkDevice*`, Converse sends/handlers/CmiAlloc/CmiFree, the reconverse persistent API, CkDirect, `[nokeep]`, envelope access in source, CkCopyMsg/CkReferenceMsg, message re-send, `CMK_` tests in source, and reliance on message order between two objects.

#### Candidates for the persistent family

Sizes are given as formulas because the code computes them from meshes. Numbers marked "e.g." are illustrations, not values from the code.

1. **DG boundary/mortar plus ghost exchange (evolution, every step or substep).**
   - Code: `Evolution/DiscontinuousGalerkin/Actions/ComputeTimeDerivative.hpp:954` (array) or `:945` (nodegroup collection); subcell ghosts at `DgSubcell/Actions/ReconstructionCommunication.hpp:302,629`.
   - Partners: 2·Dim face neighbours (6 in 3D), up to `maximum_number_of_neighbors(3) = 24` with h-nonconforming faces (`Domain/Structure/MaxNumberOfNeighbors.hpp:15-26`). They are fixed between AMR and LB phases.
   - Payload: `BoundaryData<Dim>` (`BoundaryData.hpp:43-51`) = meshes + `TimeStepId` + mortar `DataVector` (mortar points × boundary-correction components × 8 B) + optional ghost `DataVector` (ghost-zone width × face points × variables, plus 2×variables of RDMP data).
   - Sizes are bounded and change only on p-refinement or a DG/FD switch. E.g. N=10 per dimension and about 50 components gives about 40 KB per face.
   - The nodegroup path already does put + atomic decrement + notify on zero inside a node (`SendDataToElement.hpp`, `AtomicInboxBoundaryData`). This is the put-decrement pattern the persistent API targets.
2. **Elliptic DG operator mortar exchange, every linear-solver iteration.** `Elliptic/DiscontinuousGalerkin/Actions/ApplyOperator.hpp:278`. Partners: face neighbours. Size: mortar points × fields × 8 B. Partners and sizes are fixed for a given grid.
3. **Schwarz subdomain overlap exchange, every Schwarz iteration.** `LinearSolver/Schwarz/Actions/CommunicateOverlapFields.hpp:150` and `Schwarz/ElementActions.hpp:506`. Partners: face neighbours. Size: overlap extent × face points × fields.
4. **Multigrid restriction and prolongation, every cycle.** `LinearSolver/Multigrid/Actions/RestrictFields.hpp:154` (children to parent) and `Multigrid/ElementActions.hpp:430` (parent to children). Up to 2^Dim children per parent, with volume field sizes.
5. **Limiter neighbour data, every step.** `ParallelAlgorithms/Actions/LimiterActions.hpp:186`. Partners: face neighbours. Size: limiter `PackagedData`, which is small (means and extents).
6. **Worldtube coupling, every step.** `CurvedScalarWave/Worldtube/ElementActions/SendToWorldtube.hpp:164` sends spherical-harmonic coefficients from elements to the worldtube singleton (many-to-one). `SingletonActions/SendToElements.hpp:82` sends 1 or 4 coefficients × 2 fields back (one-to-few). The partner set is the fixed set of elements next to the worldtube.
7. **Cce worldtube boundary data, every step or interpolation time.** `Cce/Actions/BoundaryComputeAndSendToEvolution.hpp:123,224,231,291,391`. The singleton receives a fixed size determined by l_max.
8. **Scalar reductions and broadcasts every solver iteration.**
   - Elements send inner products to a ResidualMonitor singleton through `contribute_to_reduction` (`Gmres/ElementActions.hpp:116,375,456`; `ConjugateGradient/ElementActions.hpp:84,159,217`; `NewtonRaphson/ElementActions.hpp:208,470`).
   - The monitor broadcasts a few doubles back to all elements through `receive_data` (`ResidualMonitorActions.hpp` sites).
   - Partners are fixed and sizes are a few bytes. This is a counter/notify candidate rather than a bulk one.
9. **Many-to-one gathers at observation or horizon-find intervals.**
   - observers: element → group → node writer → writer on node 0 (`IO/Observer/VolumeActions.hpp:149,675`; `ReductionActions.hpp:219,475`);
   - apparent-horizon finder: element volume data → singleton (`ApparentHorizonFinder/Events/FindApparentHorizon.hpp:195`);
   - interpolation: elements → interpolation target (`Interpolation/Events/InterpolateWithoutInterpComponent.hpp:441`).
   - Partners are fixed between AMR/LB phases. Sizes vary with the observed fields.

### B.3 Quinoa

- **App:** Quinoa (executables `inciter`, `meshconv`, `unittest`). **Repo:** https://github.com/quinoacomputing/quinoa, branch `develop`.
- **Commit:** `3b14062ba321ae3ee1689337ac6f871f60579c6f`, 2026-11-12 16:43:03 -0700 ("testing the overset restart"). Clone: a shallow clone.
- **TPL repo:** quinoa-tpl `master` `5a34b5a47f38c42823faae53e02ef584a361e00d`, 2026-11-12 ("update charm to fix overset/collide restart capability"). Clone: a shallow clone, no submodules.
- **Scanned:** 601 source files (.ci, .cpp, .hpp, .h, .in): 568 under `src/` and 33 under `tests/unit/`. Also scanned: the 22 CMakeLists.txt in src/ and tests/unit, `cmake/*.cmake`, `tests/regression/**/CMakeLists.txt`, `doc/pages/*.dox`, `tools/docker`, and quinoa-tpl `CMakeLists.txt`.
- **Excluded:** no third-party code is vendored in the Quinoa repo; TPLs are git submodules of quinoa-tpl and were not cloned. Regression data (meshes, baselines), `doc/images` and `.git` were not scanned.
- **Method:** grep only. Nothing was built or run.

#### Summary
- **Charm++ features used.** All communication uses marshalled entry methods (parameters are STL containers serialized with PUP), SDAG `when` joins, and reductions. None of the following appear: CMessage_ classes, zerocopy, Converse calls, TRAM, sections, delegation, CkLoop, GPU messaging, CMK_ macros in C++.
- **Array layout.** There are 14 1D chare arrays. Per mesh, the solver array (ALECG, DG, FV or OversetFE) and the ALE, ConjugateGradients, BiCG, Ghosts, Refiner, Sorter and TransferDetails arrays are bound to Discretization (`bindTo`). Elements call each other through `ckLocal()`. Arrays are filled by dynamic `insert`/`doneInserting`.
- **Main time-step traffic** is halo exchange with the neighboring chares:
  - Node-based schemes (ALECG, OversetFE) send shared-node partial sums to node-sharing neighbors (`NodeCommMap`), twice per Runge-Kutta stage, 3 stages per step.
  - Cell-based schemes (DG, FV) send ghost-element data to face neighbors (`Ghosts::m_sendGhost`), 2-5 exchanges per stage.
  - Each payload is a `std::vector<size_t>` of node or element ids plus a `std::vector<std::vector<real>>`. The id list is re-sent on every exchange.
- **Collectives.** Each step does a min-dt allreduce whose result is broadcast to the whole array. Every diagnostics interval there is a custom PUP-serialized reduction to a singleton chare (Transporter), followed by a broadcast. The CG and BiCG linear solvers use per-iteration allreduces.
- **Overset meshes** (OversetFE) transfer the solution every step through the Charm++ `collidecharm` library. Collisions are funnelled to PE 0 by `CollideSerialClient`.
- **Field output** goes many-to-one inside each node, to the MeshWriter group branch on `CkNodeFirst(CkMyNode())`.
- **Runtime services:**
  - AtSync load balancing every `lbfreq` steps, with an optional non-blocking mode;
  - disk checkpoint/restart (`CkStartCheckpoint`);
  - AMR, which rebuilds the communication maps.
- **Build:** Charm++ must use the **MPI machine layer**, because Zoltan2/Trilinos, Omega_h and `MPI_Allreduce` in exception handling call MPI directly from inside entry methods. Charm++ is pinned to a charm-7.0.1-based branch plus a patch to the collide library.

#### B.3.1 Interface files
- **.ci files:** 37, all under `src/`. 13 are unit-test only (`src/UnitTest`) and 2 are unit-test mainmodules (`src/Main`).
- **Chare kinds:**
  - mainchare: 5 (Main ×4, `m2mtransfer.ci:12` LibMain).
  - chare: 13. Transporter (`transporter.ci:21`), execute ×4, and the rest are unit tests.
  - group: 6. MeshWriter, M2MTransfer, LBSwitch, ChareStateCollector, and the two `CkArrayMap`s (LinearMap, UnsMeshMap).
  - nodegroup: 4. Partitioner (`partitioner.ci:28`), QuietCerr, and `MPIRunner<Proxy>` ×2.
  - array [1D]: 14. Discretization, ALECG, DG, FV, OversetFE, ALE, Ghosts, Refiner, Sorter, ConjugateGradients, BiCG, TransferDetails, plus CGReceiver and TestArray in unit tests.
  - No 2D/3D arrays and no custom index. 9 declarations are `[migratable]`.
- **Messages:** no `message` declarations; `[packed]`/`[varsize]`: none.
- **Message-pointer entries:** CkReductionMsg* in 7 entries; CkDataMsg* in 5 (`ale.ci:39-41`, `cgreceiver.ci:25-26`); CkArgMsg* in 5.
- **Marshalled array parameters (3):**
  - `transporter.ci:68` `boxvol(tk::real meshdata[n], int n)`;
  - `transferdetails.ci:35` `Collision colls[nColls]`;
  - `transferdetails.ci:39` `PotentialCollision colls[nColls]`.
- **Entry attributes:** reductiontarget 50, exclusive 5 (`partitioner.ci` partition/addMesh/recvMesh, `mpirunner*.ci` rungroup), expedited 2 (`tutsuite.ci:57`, `tutsuiteinciter.ci:59`; unit-test output). inline, immediate, nokeep, threaded, sync, local, createhere, createhome, aggregate, whenidle, notrace, python, accel: **0**.
- **Other declarations:** initnode 7 (six `registerReducers`, one `quiet`); initproc 1 (`lbswitch.ci:19`); readonly 27.
- **Parameter keywords:** nocopy, nocopypost, nocopydevice: **none**.
- **SDAG:**
  - 40 SDAG entries (`wait4*`), 40 `when`, 40 `serial`, 1 `forall` (`transporter.ci:94`, which matches on reference number `[meshid]`); overlap and case: 0.
  - 94 `*_complete` trigger entries; each exchange is joined by `when own*_complete(), com*_complete()`.
- **Templates:** templated chares `TUTTest<Proxy>` (chare) and `MPIRunner<Proxy>` (nodegroup), unit-test harness only. Templated entry methods: none.

#### B.3.2 Messages in C++
- **CMessage_ subclasses, CkAllocMsg, CkReferenceMsg:** none.
- **CkCopyMsg 2, CkFreeMsg 2.** `LoadBalance/LinearMap.cpp:85,88` and `UnsMeshMap.cpp:190,193`. `populateInitial` copies the array-creation message for each local element, then frees it. Both maps are used only in unit tests (`tests/unit/LoadBalance`).
- **`delete msg`: 7 sites.** CkArgMsg in the 4 Main constructors and LibMain (`M2MTransfer.cpp:53`). CkReductionMsg in `Transporter.cpp:1334` (pdfstat), `:1547` (diagnostics) and `Main/Init.hpp:151` (dumpstate). Each is deleted after `PUP::fromMem(msg->getData())`.
- **Received messages never freed** (none are stored in containers; none are re-sent):
  - `Transporter.cpp:1442` `collectDtAndForces(CkReductionMsg*)`: a tuple reduction, once per OversetFE step;
  - `ALE.cpp:604,638,716` `applied/helmholtz/solved(CkDataMsg*)`: once per ALE linear solve;
  - `tests/unit/LinearSolver/TestConjugateGradients.cpp:64,72`.
- **Messages built by the app:**
  - `CkDataMsg::buildNew(sizeof(real), &x)` ×5: `ConjugateGradients.cpp:241,575`, `BiCG.cpp:267,615,793`, sent through a stored CkCallback;
  - `CkReductionMsg::buildNew` ×4 in custom reducers;
  - `CkReductionMsg::buildFromTuple` ×1 (`OversetFE.cpp:1119`, then `contribute(advMsg)`).
- **`reinterpret_cast<CkArgMsg*>(CkMigrateMessage*)` ×4** at `Main/Inciter.cpp:248-254`. The Main restart constructor reads argc/argv from the migrate message.
- **Static pack/unpack/alloc, envelope access (UsrToEnv/EnvToUsr/envelope), CkSetRefNum/CkGetRefNum, priorities and queueing (CkEntryOptions, setPriority, CK_QUEUEING_):** none.

#### B.3.3 Zerocopy and RDMA
- **Calls:** CkNcpyBuffer, CkSendBuffer, CkDeviceBuffer, CkDevicePersistent, CkNcpyMode, CK_BUFFER_, CkPostBuffer, CkMatchBuffer, CkRdmaWrapper, CkRdma, CkDirect, CmiDirect: **none**.
- **Words:** ncpy, zerocopy, zero-copy: **none**, including comments. "persistent", "RDMA" and "one-sided": none.

#### B.3.4 Converse-level calls
- **Messaging:** sends (CmiSyncSend etc., CmiPushPE/Node), handlers and message memory (CmiRegisterHandler, CmiSetHandler, CmiAlloc, CmiFree, CmiReference): **none**.
- **Scheduler:** CsdEnqueue, CqsEnqueue, CmiDeliverMsgs, CsdScheduler, CsdSchedulePoll: **none**.
- **Persistent API:** CmiPersistent, CmiCreatePersistent, CmiUsePersistentHandle, CmiDestroyPersistent, CmiDestoryPersistent, CmiCreateCompressPersistent: **none**.
- **Locks, barriers, fences:** CmiLock, CmiCreateLock, CmiNodeBarrier, CmiNodeAllBarrier, CmiMemory*: **none**.
- **Topology:** no Cmi-level calls. The Ck-level node calls CkMyNode, CkNumNodes and CkNodeFirst have 15 hits in 5 files. Examples:
  - `Discretization.cpp:990` and `Refiner.cpp:1058` send field output to `m_meshwriter[CkNodeFirst(CkMyNode())]`;
  - `Partitioner.cpp:318,655` map chares to nodes and send mesh chunks to the target node.

#### B.3.5 Aggregation, multicast and delegation
- **TRAM, sections (CProxySection_, CkMulticast, CkSectionInfo), delegation (ckDelegate, CkDelegateMgr), comlib:** **none**.
- **Charm++ collide library** (`-module collidecharm`). 6 calls:
  - `M2MTransfer.cpp:58` `CollideCreate` + `CollideSerialClient`;
  - `TransferDetails.cpp:47` `CollideRegister`;
  - `TransferDetails.cpp:131,160` `CollideBoxesPrio`;
  - `Discretization.cpp:218` `CollideSerialClientRestart`.
- **How collide is used:**
  - Internally the library aggregates voxel messages and reduces the collision list with `concat` to PE 0.
  - `collisionHandler` then runs on PE 0 and sends `processCollisions` to every destination chare (`M2MTransfer.cpp:137`).
  - Each destination chare sends `determineActualCollisions` to the source chares (`TransferDetails.cpp:221`), and the source chares reply with `transferSolution` (`:279`).

#### B.3.6 Collectives
- **`contribute(`:** 56 calls in 16 files.
- **Reduction operators:** nop 27, sum_double 13, sum_ulong 7, min_double 5, max_double 2, max_ulong 2, tuple 1 site (7 elements). Several sites contribute a `std::vector` directly, e.g. `Refiner.cpp:661`, `Discretization.cpp:268`.
- **Custom reducers:** 4 `addReducer` calls.
  - `Discretization.cpp:594` (PDF merge), `ElemDiagnostics.cpp:50` and `NodeDiagnostics.cpp:45` (diagnostics), `ChareStateCollector.cpp:39` (hash map).
  - Each reducer deserializes with `PUP::fromMem` and reserializes with `PUP::sizer`/`PUP::toMem` into `CkReductionMsg::buildNew`, e.g. `DiagReducer.cpp:63-142`.
  - Tuple reduction: `OversetFE.cpp:1110-1123`; read back with `toTuple` at `Transporter.cpp:1453`.
- **CkCallback forms:**
  - reductiontarget `CkCallback(CkReductionTarget(X,m), proxy)`: 56;
  - entry method `CkCallback(CkIndex_X::m(), proxy[i])`: 46;
  - ckExit, resumeThread, function pointer: 0;
  - callbacks stored in members and later invoked with `.send(...)`: 20 sites.
- **Broadcasts:**
  - Transporter calls `m_scheme[meshid].bcast<...>()` at 13 sites and makes whole-proxy calls on Refiner, Sorter, Partitioner and MeshWriter at about 12 sites (mostly setup).
  - Per step: the min-dt result is broadcast to the whole array (`ALECG.cpp:1001`, `FV.cpp:594`), and `bcast<refine>` follows each diagnostics reduction (`Transporter.cpp:1647`).
  - CG and BiCG broadcast reduction results every iteration (`ConjugateGradients.cpp:227,464`).
  - In setup, `Sorter.cpp:357` `thisProxy.offset(...)` is a broadcast from every element, nchare² deliveries.

#### B.3.7 Local access and node-level parallelism
- **ckLocal(): 45 hits in 12 files.** Calls go between bound arrays: Discretization to ALE (`Discretization.cpp:291-336`), ALE to ConjugateGradients (`ALE.cpp:297-731`), solver to Discretization (`OversetFE.hpp:428`), and in TransferDetails (`M2MTransfer.cpp:98,105`).
- **ckLocalBranch(): 13 hits in 5 files.** stateProxy (Ghosts), m2mtransferProxy (M2MTransfer, TransferDetails).
- **Not used:** CkLocalBranch, CkLocalNodeBranch, CkLoop, std::thread.
- **`#pragma omp`:** only `declare simd`, 4 sites in `Base/Vector.hpp` and `Mesh/DerivedData.hpp`.
- **Kokkos:** `Kokkos::initialize()`/`finalize()` in the Partitioner nodegroup (`Partitioner.cpp:99,688`), for Trilinos. A build-level Kokkos CUDA option exists (`src/CMakeLists.txt:115`), but the source contains no Kokkos kernels.

#### B.3.8 Migration, load balancing, checkpoint, quiescence detection and futures
- **Load balancing:**
  - `usesAtSync=true` ×4 and `AtSync()` ×4 (`ALECG.cpp:1675`, `DG.cpp:2185`, `FV.cpp:1052`, `OversetFE.cpp:1718`). AtSync is called when `It % lbfreq == 0` or `It == 2`.
  - With the `nonblocking` flag, `next()` is called right after `AtSync()`.
  - ResumeFromSync is defined 4 times and calls `next()` unless nonblocking (`ALECG.cpp:507-516`).
  - migrateMe and CkMigrate (other than CkMigrateMessage constructors): 0.
  - LB is turned off at startup: `TurnManualLBOn` in initproc `LBSwitch.cpp:39`. It is turned back on after setup by creating the LBSwitch group (`Transporter.cpp:1230`).
- **CkMigrateMessage constructors:** 23 hits in 20 files.
- **PUP:** `pup(` 192 times in 71 files. PUP::able: none (comment only, `Scheme.hpp:31`). Proxies are kept in a `std::variant` inside Scheme, which is pupped.
- **Checkpoint:** `CkStartCheckpoint` at `Transporter.cpp:1683`, every `rsfreq` steps, to disk. CkStartMemCheckpoint: 0. Restart goes through `Main(CkMigrateMessage*)`.
- **Quiescence detection:** `CkStartQD` at `Main/Init.hpp:125`, only under the `-q` debug option; quiescence is reported as a logic error. CkWaitQD: 0.
- **Futures and threads (CkFuture, CthSuspend, CthAwaken, CkCallbackResumeThread):** none.
- **Load balancers:** CMake links `-module CommonLBs`. Regression tests use `+balancer RandCentLB` (10) and `GreedyRefineLB` (1), with `+LBDebug 1 +cs`.

#### B.3.9 GPU
- hapi, cudaMemcpy, cudaIpc, hipMemcpy, CK_DEVICE, CMK_CUDA, nocopydevice, RAJA: **none**.
- Kokkos CUDA appears only as a compile and link wrapper (`src/CMakeLists.txt:115-140`, `Main/Inciter.cmake:50`). There is no device-memory messaging.

#### B.3.10 Internals
- **Headers:**
  - `charm++.h`, `charm.h`, `pup.h` and `pup_stl.h`, each included through a wrapper in `src/NoWarning/`;
  - `collidecharm.h` (`M2MTransfer.hpp:7`, `TransferDetails.cpp:18`);
  - generated `*.decl.h`/`*.def.h` files, through NoWarning wrappers;
  - `mpi.h` (`NoWarning/mpi.hpp`).
- **CMK_ macros:** none in C++. CMake tests two:
  - `CMK_SMP` (`cmake/FindCharm.cmake:150`, from conv-mach-opt.h), which sets `EXCEPTIONS_WRITE_TO_CERR`;
  - `CMK_RANDOMIZED_MSGQ` (`FindCharm.cmake:41-49`, from conv-autoconfig.h), which is detected and reported only.
- **_entryTable, _chareTable, Cpv/Ckpv/Cksv, _register\*:** none.
- **Runtime internals the app touches:**
  - `chareIdx = -1` in 20 files (22 hits). It writes Chare's internal member in every array element's constructor and migrate constructor. Per the comment at `Refiner.cpp:163-170`, this works around the charm 8.0.1 `chare_objs` table.
  - `CkGroupID(p).idx` is used as a map key at `M2MTransfer.cpp:76,93,97,104`.
  - The CkArgMsg cast described in B.3.2.
- **Custom array maps:** `tk::LinearMap` and `tk::UnsMeshMap` (CkArrayMap with procNum and populateInitial). They are used only in unit tests.
- **CkArrayIndex subclasses, CkLocMgr:** none.
- **CkArrayOptions:** `Scheme.hpp:132` `bindTo(discproxy)`; `M2MTransfer.cpp:78-80` `bindTo` + `setNumInitial`.

#### B.3.11 Build and version
- **Build line** (`quinoa-tpl/CMakeLists.txt:604-631`):
  - `buildold LIBS mpi-linux-x86_64 [CHARM_EXTRA_ARGS] [compiler] --build-shared --with-production -jN`. `--with-production` is used for Release builds; `--disable-charmdebug` is added on Alpine.
  - The machine layer is `mpi` (`:219,241`), or `multicore` when AMPI is enabled.
- **Options from the docs:**
  - SMP: `CHARM_EXTRA_ARGS="smp"` (`doc/pages/build.dox:193`), run with `+ppn`.
  - Randomized-queue debug build: `--enable-error-checking;--with-prio-type=int;--enable-randomized-msgq` (`build.dox:185`).
  - Projections: `--enable-tracing;--enable-commthread-tracing`.
- **Version:** submodule `src/charm` points to UIUC-PPL/charm `374907eb8` ("Migratable collidev701 (#3922)", 2026-06-03), on branch `charm-7.0.1` (v7.0.0 + 3 commits). There is no minimum-version check in CMake.
- **MPI requirement:** an MPI machine layer is required (`doc/pages/build_system.dox:61`).
- **Patch:** `cmake/charm-suppress-debugout.patch`, applied with `patch -p1` (quinoa-tpl `:617`). It comments out 17 `std::cout` lines in `src/libs/ck-libs/collide/collidecharm.C`; communication is unchanged. It does not apply to the recharm tip, whose collidecharm.C has no `std::cout`.
- **Modules:** `-module CommonLBs -module collidecharm` (`src/Main/CMakeLists.txt:13`; `src/CMakeLists.txt:301`).
- **reconverse, LCI:** no mention.

#### B.3.12 Ordering assumptions
- No comment or code relies on message order between two objects, and no exchange uses sequence numbers.
- **Synchronization method.** Exchanges use per-exchange counters (`if (++m_nrhs == NodeCommMap().size())`, `ALECG.cpp:1150`) and SDAG `when` joins. Stage separation comes from the dependency chain: a neighbor cannot send stage s+1 data until it has our stage s data. FIFO delivery is not used.
- **`fromstage` in DG.** `DG::comsol` carries `fromstage` (`DG.cpp:537`), but only to decide whether p-adaptive ndof/interface data is present at stage 0.
- **Randomized-queue testing.** The project tests explicitly under randomized message queues (`build.dox:177-185`, `contributing.dox:187`, `tests/regression/.../asynclogic/CMakeLists.txt:9`), plus RandCentLB migration tests.
- **Restart ordering.** `Discretization.cpp:211-221` adds a reduction barrier because collision messages could reach a PE before its collideMgr branch was restored.

#### Compatibility points
1. **CkCopyMsg/CkFreeMsg on the array-creation message** (`LinearMap.cpp:85-88`, `UnsMeshMap.cpp:190-193`). Change that could affect it: received-message allocation. The message comes out of the locally held CkMarshalledMessage, and the maps are used in unit tests only.
2. **Received messages never freed:**
   - `Transporter.cpp:1442` (CkReductionMsg, per OversetFE step);
   - `ALE.cpp:604,638,716` (CkDataMsg, per ALE CG solve);
   - `TestConjugateGradients.cpp:64,72`.
   - If received buffers come from a per-pair ring and are released on free, these hold ring slots indefinitely. The messages are small and usually same-PE (ALE is bound to CG, so its CkDataMsg is a local send), so whether they use the ring depends on the design.
3. **`reinterpret_cast<CkArgMsg*>` of the CkMigrateMessage** in the Main restart constructor (`Main/Inciter.cpp:248-254`). It depends on how restart builds the mainchare's migrate message.
4. **Runtime internals:** `chareIdx = -1` (20 files) and `CkGroupID(p).idx` (`M2MTransfer.cpp:76-104`). Neither is messaging, but both break if Chare or CkGroupID internals change.
5. **Collide library** (`-module collidecharm`; `TransferDetails.cpp`, `M2MTransfer.cpp`, `Discretization.cpp:218`).
   - It is Charm++-internal messaging: aggregator, voxel array, `concat` reduction to PE 0.
   - It must keep working, including across migration and restart. The app pins a custom collide-fix branch and patches it.
6. **MPI interop.** Zoltan2 is called inside the `[exclusive]` `Partitioner::partition` on all nodes (`Partitioner.cpp:225`, `ZoltanInterOp.cpp:150`). Omega_h uses `MPI_COMM_WORLD` (`Omega_h_MeshReader.cpp:66`), and `MPI_Allreduce` runs in ExceptionMPI. The new transport must coexist with direct MPI calls from entry methods on the mpi layer. Quinoa cannot run on reconverse or another non-MPI layer as built today.
7. **Migration.**
   - AtSync/ResumeFromSync on the 4 solver arrays, with 8 bound arrays migrating together.
   - Nonblocking mode keeps the halo exchanges running during LB: `AtSync(); if (nonblocking) next();` at the 4 sites listed in B.3.8.
   - Any adoption of persistent regions must handle teardown and rebuild while sends are in flight. AMR (`resizePostAMR`, `Discretization.cpp:506-529`) also replaces `NodeCommMap`, so it is a second rebuild point.
8. **`[exclusive]` nodegroup entries** (5) and **`[expedited]`** (2, unit-test only). Their semantics must survive the transport change, since an SMP build is supported.
9. **Ordering:** no assumptions (B.3.12). The app is a good randomized-order test case.
10. **Not touched by Quinoa:** zerocopy, nocopy*, CkDevice*, the reconverse persistent API, CkDirect, Converse sends, handlers, CmiAlloc and envelope access. None of the APIs that will be reimplemented or removed are used.

#### Candidates for the persistent family
All of these send to the same partners every iteration, with sizes fixed between AMR and LB events. Payloads today are `vector<size_t> gid` (re-sent every time) plus `vector<vector<real>>`, so they would need flattening into a contiguous region; the gid list could be exchanged once per rebuild.

| Pattern | Code | Partners | Per-message payload | Frequency |
|---|---|---|---|---|
| ALECG/OversetFE node partial sums: gradients `comChBndGrad`, rhs `comrhs` | `ALECG.cpp:1042-1046, 1119-1123`; OversetFE same | node-sharing chares, `NodeCommMap().size()` | shared nodes × (8 B gid + 3·ncomp reals) and × (8 B + ncomp reals); ncomp=5 for CompFlow | 2 exchanges × 3 RK stages per step |
| DG/FV ghost-cell exchange `comsol`, `comreco`, `comlim` (DG also `comale`, `comrefine`, `comsmooth`) | `DG.cpp:518-537, 869-882, 970-984`; FV same | face-neighbor chares, `m_sendGhost.size()` | ghost elements × (8 B tetid + ncomp·rdof reals for u + nprim·rdof for prim [+2 size_t]); rdof 4 (P1) or 10 (P2) | 2-3 per RK stage, 2-3 stages per step |
| CG solver q=A·p halo `comq` (+ `comres`/`comx` at start/end) + 2 allreduces/iter | `ConjugateGradients.cpp:409-418, 464, 227` | `NodeCommMap` neighbors | shared nodes × (8 B + ncomp reals) | every CG iteration (ALE mesh smoothing) |
| BiCG halo `comq`, `comt` (+ `comres`, `comx`, `comx2`) + 4-5 allreduces/iter | `BiCG.cpp:449, 643, 759` | `NodeCommMap` neighbors | as CG | every iteration (implicit/IMEX DG) |
| ALE node exchanges `comvort`/`comdiv`/`compot`/`comfor` | `ALE.cpp:413, 428, 666, 828` | `NodeCommMap` neighbors | shared nodes × (8 B + 1-3 reals) | per ALE mesh-velocity update |
| Min-dt allreduce + broadcast; diagnostics many-to-one (custom reducer → Transporter) | `ALECG.cpp:1000`, `NodeDiagnostics.cpp:167` | all elements | 8 B; NUMDIAG × ncomp reals | every step; every diag interval |
| Field output many-to-one per node (chares → MeshWriter on node's first PE); DG/FV `comnodeout` halo first | `Discretization.cpp:990`, `DG.cpp:668` | chares on node → 1 PE | whole chare mesh + all fields (large, variable) | output interval; poor fit (sizes change with AMR) |
| Overset transfer through collide | `TransferDetails.cpp:221, 279` | geometry-dependent, changes as the mesh moves | `vector<SolutionData>` (index + ncomp reals each) | every OversetFE step; poor fit (partners vary) |

### B.4 Enzo-E

| | |
|---|---|
| App | Enzo-E (framework Cello in `src/Cello`, application Enzo in `src/Enzo`) |
| Repo, branch | https://github.com/enzo-project/enzo-e, `main` (shallow clone) |
| Commit | `4798687a1c0e46489af679a555e22ad3f992fede`, 2025-08-13 16:54:54 -0400 ("Merge pull request #428 from gregbryan/double-fix") |
| Files scanned | 645 source files in `src/` (7 `.ci`, 271 `.cpp`, 312 `.hpp`, 5 `.h`, 46 `.F`, 2 `.c`, 1 `.y`, 1 `.l`) plus CMake, `config/`, `.circleci/`, `test/`, `tools/` (704 files in all); 96 `doc/**/*.rst` for build instructions and keywords |
| Excluded | `src/External/` (vendored pngwriter: `pngwriter.cpp/.h`, `pngconf.h`) |
| Other branches | only `main` and `pre-commit-ci-update-config`; none suggest communication work |

#### Summary

- All data movement is ordinary entry-method invocation on chare-array elements (`Block`/`EnzoBlock`, one element per AMR octree block, custom index `Index`). There is no Converse-level messaging, no zerocopy API, no TRAM, no sections and no GPU code.
- Bulk data (ghost zones, particles, fluxes, refine/coarsen payloads, output, checkpoint) travels in 8 custom-packed message classes (`MsgRefresh`, `MsgRefine`, `MsgCoarsen`, `MsgAdapt`, `MsgOutput`, `MsgInitial`, `MsgState`, `EnzoMsgCheck`). Each holds a `DataMsg` that points at the sender's live `FieldData`. The static `pack()` serializes that live data into a buffer from `CkAllocBuffer`. The static `unpack()` allocates a new message with `CkAllocBuffer` and keeps the raw received buffer (`buffer_`) so that ghost arrays can be read directly from it. The app frees that buffer later with `CkFreeMsg`.
- The app tells same-PE delivery from remote delivery by whether `unpack()` ran (`is_local_`). For a same-PE send it reads the sender's field arrays through raw pointers at receive time.
- Synchronization uses counters (class `Sync`, plus `sync_count_`/`sync_max_` in `Block`), early-arrival lists, reductions (`contribute`, 33 sites), and `CkStartQD` for the adapt phases. One varsize message, `FieldMsg`, serves the multigrid solvers.
- Ghost refresh works like this. Each block sends one `MsgRefresh` per neighbor face, edge and corner (26 neighbors in 3D at uniform resolution, up to 56 next to finer blocks). It sets its expected count to the number of messages it sent. It processes arrivals and then does a zero-payload neighbor handshake (`p_control_sync_count`) before it continues.
- Load balancing: Charm++ `AtSync` (TreeLB by default) and an app-driven `migrateMe` space-filling-curve balancer. AMR inserts blocks with `insert()` and destroys them with `ckDestroy()`.

#### B.4.1 Interface files

- **.ci files: 7.** `Cello/{main,main_enzo,main_mesh,main_simulation,mesh,simulation}.ci`, `Enzo/enzo.ci`. The mainchare declaration is in `Cello/main_include.h`, which four `.ci` files `#include`.
- **Chare kinds.**
  - mainchare: 1 (`Main [migratable]`, main_include.h:9).
  - chare: none.
  - group: 5. `Simulation`, `EnzoSimulation : Simulation`, and `MappingArray`/`MappingTree`/`MappingIo : CkArrayMap`. All are `[migratable]`.
  - nodegroup: none.
  - array: 7.
    - `Block` and `EnzoBlock : Block` use `array[Index]`.
    - `EnzoLevelArray` uses `array[Index3]`.
    - `IoReader`, `IoWriter`, `IoEnzoReader` and `IoEnzoWriter` use `array[1D]`.
- About 184 entry methods: 48 take `CkReductionMsg*`, 1 takes `CkArgMsg*`, and 16 take app messages. The rest are marshalled. The marshalled ones include arrays: `char a[n]` in `p_refresh_child`, `p_output_write`, `p_method_infer_*`; `long double dot[n]` plus `std::vector<int>` in `p_dot_recv_*`; `enzo_float field_data[nf]` in `p_transfer_data`.
- **Messages: 9 declared** (mesh.ci:85-94, enzo.ci:123).
  - `FieldMsg { char a[]; }` is the only varsize message.
  - The other 8 are plain `message X;` declarations whose C++ classes define static `pack`/`unpack`. The charmxi registration `X::pack` picks those up, so they act as packed messages.
  - The keywords `[packed]` and `[varsize]` occur 0 times.
- **Entry attributes** (`entry *[`): 0 hits. inline, expedited, immediate, nokeep, threaded, sync, local, exclusive, reductiontarget, createhere, createhome, aggregate, whenidle, notrace, python and accel are each 0.
- **Parameter keywords:** nocopy 0, nocopypost 0, nocopydevice 0.
- **SDAG:** when, serial, overlap, forall and case are each 0.
- **Templates:** no templated entry methods or chares.
- **Other declarations:** 13 `initnode` functions (6 register custom reducers, 6 create node locks, 1 registers the turbulence reducer) and 22 `readonly` declarations.

#### B.4.2 Messages in C++

- **`CMessage_` subclasses: 9.** `Cello/charm_FieldMsg.hpp:11`, `charm_Msg{Adapt,Coarsen,Initial,Output,Refine,Refresh,State}.hpp`, `Enzo/enzo-core/EnzoMsgCheck.hpp:19`.
- **Allocation and free calls.**
  - CkAllocMsg 0, CkCopyMsg 0, CkReferenceMsg 0.
  - **CkFreeMsg 13**: 7 in destructors and 6 in `update()` methods, all on `buffer_`, the raw received buffer.
  - **CkAllocBuffer 16**: one in every `pack` and one in every `unpack`.
  - Representative call sites:
    - `charm_MsgRefresh.cpp:66`: `CkAllocBuffer(msg,size)` allocates the packed buffer. The buffer carries a copy of `msg`'s envelope. `delete msg` follows at :77.
    - `charm_MsgRefresh.cpp:97-113`: `unpack` calls `CkAllocBuffer(buffer,sizeof(MsgRefresh))`, does a placement `new`, and saves `buffer_ = buffer`. `data_DataMsg.cpp:279` sets `field_array_u_` to a pointer *into the received buffer*.
    - `charm_MsgRefresh.cpp:127`: `CkFreeMsg(buffer_)` after the ghost data has been copied into the field (in `update`).
- **Static pack and unpack:** 8 classes, 16 functions. No static `alloc`. `FieldMsg` uses the generated `new (narray) FieldMsg` (EnzoSolverMg0.cpp:949, :1029; EnzoSolverDd.cpp:468).
- **Unusual details.**
  - Every `pack` except `MsgState::pack` begins with `if (msg->buffer_ != nullptr) return msg->buffer_;` (for example charm_MsgRefine.cpp:126). If a received message were re-sent, this would return the old received buffer with its old envelope.
  - The app avoids re-sending received messages. `problem_MethodOutput.cpp:366` says "copy incoming message and delete old (cannot reuse!)": the copy constructor resets `buffer_`.
  - `MsgState::unpack` (charm_MsgState.cpp:87-107) never frees the received buffer. That buffer leaks once per PE per restart.
- **Received messages stored instead of deleted.**
  - `Block::refresh_msg_list_` (mesh_Block.hpp:1045). `MsgRefresh` messages that arrive before the block enters that refresh wait here (control_refresh.cpp:221) until `refresh_wait` (:133-148).
  - `Block::adapt_msg_list_` (control_adapt.cpp:607-608) holds `MsgAdapt` until `adapt_ready_`.
  - `EnzoSimulation::msg_refine_map_` (EnzoSimulation.cpp:113) holds `MsgRefine` until the inserted block's constructor fetches it (EnzoBlock.cpp:44 → `get_msg_refine`).
  - Mg0 and Dd solvers store `FieldMsg*` in block scalar data (EnzoSolverMg0.cpp:648, :756; EnzoSolverDd.cpp:204, :318) until the `Sync` count completes.
  - Each of the 7 classes that keep `buffer_` holds the raw received buffer from `unpack` until `update()` or the destructor.
  - Neither list is PUPed. `Block::pup` (mesh_Block.cpp:339-345) clears `refresh_msg_list_` on unpacking, so the code assumes the lists are empty at migration.
- **Re-sent messages:** none. Output forwarding copies the message first (problem_MethodOutput.cpp:367, :409).
- **Envelope access** (UsrToEnv, EnvToUsr, `envelope`): 0 direct uses. `CkAllocBuffer` reads and copies the envelope internally.
- **CkSetRefNum and CkGetRefNum:** 0.
- **Priority and queueing** (CkSetQueueing, CkPriorityPtr, CkEntryOptions, setPriority, CK_QUEUEING_, CkSetMsgPriority): 0.

#### B.4.3 Zerocopy and RDMA

- **Calls:** CkNcpyBuffer, CkSendBuffer, CkDeviceBuffer, CkDevicePersistent, CkNcpyMode, CK_BUFFER_, CkPostBuffer, CkMatchBuffer, CkRdmaWrapper, CkRdma, CkDirect and CmiDirect each have 0 hits, in source, docs and comments.
- **Words** `ncpy`, `zerocopy`, `zero-copy`, `rdma`, `persistent`: 0 hits (the only `ncpy` matches are `strncpy`).
- **Related intent:** comments "WARNING: double copy" at EnzoSolverMg0.cpp:951 and :1031 (field data → temporary array → `FieldMsg`).

#### B.4.4 Converse-level calls

- **Messaging and handlers.** CmiSyncSend and its variants, CmiPushPE/CmiPushNode, CmiRegisterHandler, CmiSetHandler, CmiAlloc, CmiFree and CmiReference: all 0.
- **Scheduler.** CsdEnqueue, CqsEnqueue, CmiDeliverMsgs, CsdScheduler, CsdSchedulePoll: 0.
- **Persistent API.** CmiPersistent, CmiCreatePersistent, CmiUsePersistentHandle, CmiDestroyPersistent, CmiDestoryPersistent, CmiCreateCompressPersistent: 0.
- **Locks and barriers.** CmiCreateLock 6, CmiLock 8, CmiUnlock 8 (`CmiNodeLock`), in 6 files: problem_MethodCloseFiles.cpp, mesh_Hierarchy.cpp, problem_InitialValue.cpp, data_FieldFace.cpp, EnzoSolverBiCgStab.cpp, EnzoInitialMusic.cpp.
  - data_FieldFace.cpp:23 forces `#define CONFIG_SMP_MODE`, and :446 takes a node-wide lock around `face_to_face`, the same-PE ghost copy.
  - mesh_Hierarchy.cpp:221 locks around node-wide block counters.
  - CmiNodeBarrier and CmiNodeAllBarrier: 0.
- **Fences.** CmiMemory*Fence: 0.
- **Topology.** Cmi* topology calls: 0. Ck-level calls: CkNumNodes 6, CkMyRank 1 (monitor_Monitor.hpp:114), and `CkNumPes()/CkNumNodes()` as node size (problem_MethodCloseFiles.cpp:75, EnzoInitialMusic.cpp:560).
  - The I/O throttle assumes PEs are numbered contiguously per node (`CkMyPe()/node_size`).
  - `cello::index_static()` = `CkMyPe() % CONFIG_NODE_SIZE` (cello.hpp:743) indexes per-PE static arrays.
- **Blocking inside entry methods.** `std::this_thread::sleep_for` throttles I/O inside entry methods (problem_MethodCloseFiles.cpp:85, EnzoInitialMusic.cpp:570), with a node lock held around file closes.

#### B.4.5 Aggregation, multicast and delegation

- TRAM (MeshStreamer and variants, tram): none.
- Sections (CProxySection_, CkSectionInfo, CkMulticast, CkSectionID, ...): none.
- Delegation (ckDelegate, CkDelegateMgr): none.
- Comlib: none.
- Enzo-E builds its own tree collectives over the block array with point-to-point sends. Examples: the BiCgStab dot product (EnzoSolverBiCgStab.cpp:1700, :1757) and the Morton/Hilbert weight and index passes (problem_MethodOrderMorton.cpp:107, :172).

#### B.4.6 Collectives

- **`contribute(`: 33 sites in 19 files.** Most are in EnzoSolverCg (5), MethodOrderMorton and MethodOrderHilbert (3 each), and control_initialize (3). `control_sync_barrier` (control_charm.cpp:201) is the generic phase barrier.
- **Custom reducers: 7 `CkReduction::addReducer`** (charm_reductions.cpp:8, 58, 108, 131, 159, 187; EnzoMethodTurbulence.cpp:187). There are 7 `CkReductionMsg::buildNew`, 14 `reducerType`, 0 `tupleElement`/`setElement`. Built-ins used: concat, sum_int, sum_double, min_double, max_int.
- **CkCallback forms.**
  - Entry method plus whole array (`thisProxy`). This is the common case, so most reduction results are broadcast to all blocks.
  - Entry method plus array element: `CkCallback(int ep, CkArrayIndexIndex(index_), thisProxy).send(NULL)` (control_charm.cpp:217, :319; compute_Solver.cpp:164). Blocks send these to themselves to continue after a sync.
  - Entry method plus group element on PE 0 (control_restart.cpp:187, EnzoMethodCheck.cpp:100, EnzoMethodBalance.cpp:75).
  - Entry method plus mainchare, as the `CkStartQD` target.
  - Entry-point ints from `CkIndex_X::y()` are stored in `Refresh` objects and PUPed.
  - No reductiontarget, ckExit, resumeThread or function-pointer callbacks.
- **Broadcasts: about 35 explicit sites.**
  - `Main` broadcasts phase transitions to `block_array()` (main.cpp:127-306, 14 sites).
  - Others: `p_method_balance_migrate`/`_done`, `p_check_done`, `p_restart_done`, `p_method_infer_exit`.
  - Group broadcasts: `proxy_enzo_simulation.p_initialize_state(MsgState*)` (control_restart.cpp:619) is a broadcast of a custom-packed message.
  - In addition, about 40 reduction callbacks broadcast their result to the whole array.

#### B.4.7 Local access and node-level parallelism

- `ckLocalBranch(`: 2 hits (cello.cpp:199, enzo.cpp:9). They return the local `Simulation` group branch, which the app uses everywhere, including to pass stored `MsgRefine`/`EnzoMsgCheck` pointers to new blocks.
- `ckLocal(`, CkLocalBranch, CkLocalNodeBranch, CkLoop: 0.
- `#pragma omp`: 2, both `simd` (EnzoRiemannUtils.hpp:300, EnzoRiemannImpl.hpp:332).
- std::thread: none created (only `this_thread::sleep_for`).
- Kokkos: 1 comment (view_ViewCollec.hpp:252).

#### B.4.8 Migration, load balancing, checkpoint, QD and futures

- **Load balancing and migration.**
  - `usesAtSync = true` (mesh_Block.cpp:80), `setMigratable(!is_root)` (:257).
  - `AtSync()` (control_stopping.cpp:231) and `ResumeFromSync()` (:237).
  - App balancer: `migrateMe(ip_next)` (EnzoMethodBalance.cpp:118). Each migrated block's migration constructor sends `p_method_balance_check` to `EnzoSimulation[0]` (EnzoBlock.cpp:26). That group element counts to `count_total+1` (EnzoMethodBalance.cpp:91, :131), then calls `doneInserting` and broadcasts `p_method_balance_done`.
  - Dynamic insertion: `block_array()[index].insert(ip, MsgType::msg_refine, ip)` (EnzoSimulation.cpp:116). Deletion: `ckDestroy()` (control_adapt.cpp:1004). `doneInserting` is called 5 times.
- **PUP:** 558 `pup(` hits. 132 `PUPable` declarations in `.ci` (48 mesh, 84 enzo) and 439 `PUPable_decl`/`PUP::able` lines in C++.
- **Checkpoint:** `CkStartCheckpoint(dir, cb, false, 1)` (main.cpp:112, the 4-argument form). CkStartMemCheckpoint 0, CkRestart 0. There is also an app-level HDF5 checkpoint (`EnzoMethodCheck`, `IoEnzoWriter`, `EnzoMsgCheck`).
- **Quiescence detection:** `CkStartQD` 1 site (control_charm.cpp:194). It is reached from 6 adapt-phase transitions per adapt cycle (control_adapt.cpp:166, :243, :245; mesh_Block.cpp:252; control_charm.cpp:83). CkWaitQD 0.
- **Futures and threads:** CkFuture, CthSuspend, CthAwaken, CkCallbackResumeThread: 0.
- **Load balancers named:** build defaults `-module CommonLBs -balancer TreeLB` (CMakeLists.txt:150-161). Docs mention `+balancer GreedyLB` (getting_started_frontera.rst:50). Inputs use the app's own "balance" method.

#### B.4.9 GPU

hapi, HAPI, cudaMemcpy, cudaIpc, hipMemcpy, CK_DEVICE, CMK_CUDA, nocopydevice, Kokkos and RAJA: no code. Docs mention GPUs only as a future direction. config/msu_hpcc_gcc.cmake loads a CUDA module but does not use it.

#### B.4.10 Internals

- **Charm++ headers included:** `charm++.h` and `pup_stl.h` only, plus the generated `*.decl.h`/`*.def.h`. No internal headers (`envelope.h`, `ck.h`, `register.h` and so on). `charm.hpp` is the app's own header.
- **`CMK_` macros tested in C++:** none. CMake reads two macros at configure time:
  - `CMK_RANDOMIZED_MSGQ`, read from `<include>/../tmp/conv-autoconfig.h` (FindCharm.cmake:130-150, called at :306). A missing file is a fatal error.
  - `CMK_SMP`, by compiling a probe against `conv-mach-opt.h`/`conv-autoconfig.h` (FindCharm.cmake:330-370).
  - A reconverse build satisfies both: `tmp` links to `include`, and `CMK_SMP` is 1.
- **Runtime internals** (`_entryTable`, `_chareTable`, CkpvAccess, CpvAccess, CksvAccess, `_register*`): 0.
- **Custom array index:** `CkArrayIndexIndex : CkArrayIndex` (mesh_Index.hpp:249-256) does a placement `new` of a 3-int `Index` into `CkArrayIndex::index` and sets `nInts=3`. `Index` is `PUPbytes`. `CkArrayIndexIndex3` is the same for `Index3`.
- **Custom array maps:** 3 `CkArrayMap` groups with `procNum` (charm_MappingArray.cpp:22, charm_MappingTree.cpp:22, charm_MappingIo.cpp:20). `CkArrayOptions.setMap` at mesh_Factory.cpp:71, control_restart.cpp:143, EnzoMethodCheck.cpp:60. CkLocMgr: 0.

#### B.4.11 Build and version

- **How Charm++ is built:**
  - CI (`.circleci/config.yml:10, 46`): Charm++ 7.0.0 with `./build charm++ netlrts-linux-x86_64 -j4 --with-production`.
  - Docs (getting_started.rst:39-75) recommend v7.0.0 built with CMake, `-DNETWORK=mpi` (clusters) or `netlrts` (laptops), `-DSMP=OFF`. Frontera, Pleiades and Expanse use mpi with `SMP=OFF`.
  - The app's `-Dsmp=ON` (default OFF) adds `CONFIG_SMP_MODE`. CUDA is not used.
- **Minimum version:** none checked in code. main.cpp:113-114 says the 2-argument `CkStartCheckpoint` was for "version < 7.0.0", so 7.0.0 is the de facto minimum.
- **Patches to Charm++:** none. CMakeLists.txt:83-92 has a workaround flag `bypass_charm_mem_leak` (ON, defines `BYPASS_CHARM_MEM_LEAK`) for a Charm++ memory leak when a message is passed to an array-element constructor through `insert(msg)`. The code now always uses the bypass (EnzoBlock.cpp:308-313 keeps the old form as a comment), so the macro is unused.
- **Modules:** `-module CommonLBs` and `-balancer TreeLB` (if `balance=ON`), `-tracemode projections` (if `use_projections`).
- **Reconverse and LCI:** not mentioned.
- **Build hazard:** `FindCharm.cmake` requires `charmrun` (`FIND_PACKAGE_HANDLE_STANDARD_ARGS(... CHARM_RUN ...)`), and tests launch through charmrun. A reconverse build has no `charmrun` in `bin/`, so configuring against it needs `-DCHARM_RUN=...`. That is a cache override, not a source change.

#### B.4.12 Ordering assumptions

- No comment or code claims to rely on FIFO order between two objects, and no message carries a per-sender sequence number.
- Mechanisms that guard against early arrival:
  - **Refresh:** `MsgRefresh` carries `id_refresh`. Arrivals before the block reaches READY are buffered (control_refresh.cpp:206-222). A neighbor cannot send round k+1 of the same refresh id before this block finishes round k, because every Method refresh ends in a `sync_neighbor` handshake (problem_Method.cpp:52-54; control_charm.cpp:206-262).
  - **Adapt:** `MsgAdapt` carries `adapt_step_`, and the receiver asserts it equals its own step (control_adapt.cpp:678-682). The commented-out early `return` at :677 shows that arrivals from other steps were once dropped. Phases are separated by QD.
  - **Morton order:** uses a reduction "to ensure counters initialized before first entry method can arrive" (problem_MethodOrderMorton.cpp:51-52).
- problem_MethodFluxCorrect.cpp:82 says "neighbor_flux causes synchronization errors; using neighbor_leaf". That is a count mismatch, not an ordering problem.

#### Compatibility points

Each item gives the site, what it does, and the planned change that could affect it.

1. **Raw received buffers kept after `unpack()` and freed later with `CkFreeMsg`.** All custom packed messages except `MsgState` do this: charm_MsgRefresh.cpp:113/:127/:35, charm_MsgRefine.cpp:309/:369/:93, and the same in MsgCoarsen, MsgAdapt, MsgOutput, MsgInitial and EnzoMsgCheck.
   - Ghost arrays are read in place from the received buffer (data_DataMsg.cpp:279, :372).
   - If the buffer is waiting in `refresh_msg_list_`, it is held for a whole compute phase.
   - **Affected change:** message family. A mid-size ring-buffer slot would stay occupied for that time. `CkFreeMsg` must accept a buffer whose message the runtime already replaced through `unpack`, and it must accept `nullptr`.
2. **`CkAllocBuffer(msg,size)` in `pack` and `CkAllocBuffer(buffer,sizeof(X))` in `unpack`** (16 sites). These rely on `CkAllocBuffer` copying the envelope of an existing message, and on `pack`/`unpack` being allowed to return a different pointer.
   - **Affected change:** message family internals and the envelope layout.
3. **The local versus remote decision depends on whether pack/unpack ran** (`is_local_`, charm_MsgRefresh.cpp:101; data_DataMsg.cpp:360-373; charm_MsgRefine.cpp:352-366).
   - For a same-PE send, the receiver reads the sender's `FieldData*`, `FieldFace*` and `Adapt*` directly (control_refresh.cpp:351; control_adapt.cpp:377, :934). The local child-creation path is `proxy_enzo_simulation[CkMyPe()].p_refine_create_block` (EnzoFactory.cpp:242).
   - `MsgOutput` carries raw `MethodOutput*` and `FileHdf5*` pointers across processes and back (charm_MsgOutput.cpp:138-139).
   - **Required by the message family:** a delivery to a different PE, including one in the same process, must call `pack`/`unpack`. A same-PE delivery must not.
4. **`pack()` reads the sender's live block data through pointers held in the message.** For example `DataMsg::save_data` → `face_to_array` (data_DataMsg.cpp:197).
   - **Affected change:** rendezvous. If the send path delayed calling `pack()` until after the send call returned, the message would carry data from a later state.
5. **Received messages stored for later.** `refresh_msg_list_`, `adapt_msg_list_`, `msg_refine_map_`, and the Mg0 and Dd `FieldMsg` slots (B.4.2).
   - **Affected change:** message family, for messages held a long time.
6. **`if (buffer_) return buffer_;` in pack** (charm_MsgRefine.cpp:126 and 6 others). This path is unused today because forwarding copies the message. If it ran, it would send a stale envelope.
   - **Affected change:** message family, for re-sent received messages.
7. **`MsgState::unpack` leaks the received buffer** (charm_MsgState.cpp:87-107). A leaked buffer in a ring-buffer slot would never be released.
   - **Affected change:** message family.
8. **`CkStartQD` drives the adapt phases** (control_charm.cpp:194). Any rendezvous or put traffic must be counted by QD.
   - **Affected change:** message family and persistent family.
9. **Migration and dynamic membership.**
   - `AtSync`/`ResumeFromSync` (control_stopping.cpp:231/:237) and `migrateMe` (EnzoMethodBalance.cpp:118).
   - `insert`/`ckDestroy` every adapt phase (EnzoSimulation.cpp:116, control_adapt.cpp:1004).
   - `Block::pup` drops buffered message lists (mesh_Block.cpp:339-345).
   - **Affected change:** migration. Regions must be rebuilt at all three kinds of event.
10. **Converse locks.** `CmiCreateLock`/`CmiLock`/`CmiUnlock` (6 files). These are not messaging, but they are Converse API. data_FieldFace.cpp:446 takes the lock on the same-PE ghost copy.
    - **Affected change:** Converse-level calls.
11. **Build-time probes and launcher.** `CMK_RANDOMIZED_MSGQ`, `CMK_SMP`, `../tmp/conv-autoconfig.h` and the `charmrun` requirement (FindCharm.cmake). LB modules (`CommonLBs`, `TreeLB`).
    - **Affected change:** none in the comm layer. This is a build compatibility point for reconverse.
12. **Entry methods that sleep.** Entry methods sleep with `sleep_for` (problem_MethodCloseFiles.cpp:85, EnzoInitialMusic.cpp:570). On reconverse, which has no comm thread, a sleeping PE makes no network progress.
    - **Affected change:** progress assumptions only.
- **Not present:** zerocopy APIs, nocopy keywords, [nokeep], CkReferenceMsg/CkCopyMsg, envelope access, internal headers, `CMK_` macros in C++, Charm++ patches, and pairwise-order dependence.

#### Candidates for the persistent family

Sizes assume double precision, a block of n³ cells, ghost depth g (inputs use 4 in 55 files and 3 in 14), and nf fields in the refresh's field list. The partner set is fixed between adapt phases. Adapt (and the `p_refresh_child`/`MsgCoarsen` traffic) rebuilds it. Migration changes where partners run, not which partners a block has.

1. **Ghost refresh** (`refresh_load_field_face_`, control_refresh.cpp:337-357 → `p_refresh_recv`).
   - **Pattern:** every Method refreshes at least once per cycle (`ir_post_`, control_compute.cpp:57). The CG, BiCgStab and Jacobi solvers refresh every iteration (EnzoSolverCg.cpp:306, :340; EnzoSolverJacobi.cpp:276).
   - **Partners:** with `min_face_rank=0` there are 26 at uniform level in 3D. With finer neighbors there are up to 56 (4 per face, 2 per edge, 1 per corner). Several messages can go to the same coarser block. When `coarse_padding>0`, extra "coarse array" messages go to third blocks (control_refresh.cpp:363-622).
   - **Sizes:** about g·n²·nf·8 B per face (n=16, g=4, nf=10: 80 KB; n=32: 320 KB). About g²·n·nf·8 B per edge (20 to 40 KB). About g³·nf·8 B per corner (5 KB). Data to a coarser neighbor is restricted before sending (data_FieldFace.cpp:283). Data from a coarser neighbor is prolonged by the receiver (:376).
   - **Counting today:** `Sync::set_stop(count)`, where count is the number of messages this block *sent* (control_refresh.cpp:80-89). Asymmetric padded cases count receives explicitly ("only count receives", :442).
     - `p_refresh_recv` increments with `advance()` if the state is READY, or else buffers the message.
     - Completion means `stop==0 || (is_done && READY)` (:169-170). It runs `refresh_coarse_apply_` and then the callback through `control_sync`.
   - **Fit with the counter API:** this maps to a counter with N set at refresh start. Arrivals before the block started must not fire the action. The app already solves this elsewhere by adding 1 to N for its own call.
   - **Landing buffers:** the ghost zones are strided across several fields, so a put would land in a per-(neighbor, face) buffer, and the receiver would still run `array_to_face`.
2. **Neighbor handshake after each refresh** (`p_control_sync_count`, control_charm.cpp:252/:285).
   - **Pattern:** zero-payload messages to the same 26 to 56 neighbors, counted against `num_neighbors+1` (:260, :294-321). The action is a self-send through `CkCallback(ep, idx, proxy)`.
   - **Fit:** this is a pure remote counter increment. It is also exactly the app-level "receiver buffer is free" guarantee that a put-with-notify into a persistent landing buffer needs before the next round.
3. **Flux correction** (`MethodFluxCorrect`, problem_MethodFluxCorrect.cpp:120; `refresh_load_flux_face_`, control_refresh.cpp:1414-1505).
   - **Pattern:** once per cycle. Each block sends to its face neighbors only (6 in 3D at uniform level).
   - **Payload:** only toward a coarser neighbor, as coarsened `FaceFluxes`: nf·(n/2)²·8 B (n=32, nf=5: 10 KB). Same-level and finer neighbors get empty messages that only count. The refresh also carries the conserved fields.
4. **Multigrid restrict and prolong** (EnzoSolverMg0.cpp:584-588, :714-719, :909-1060; EnzoSolverDd.cpp:186, :294).
   - **Restrict:** children send to their parent, a many-to-one gather. There are 2^rank = 8 contributions plus 1 for the parent itself (`set_stop(1+num_children)`, :228). Each is about (n/2)³·8 B (n=32: 32 KB).
   - **Prolong:** the parent sends to its 8 children, about (n/2+2g)³·8 B each.
   - **Frequency:** every V-cycle.
   - **Copies:** each `FieldMsg` is a double copy (:951), so this is a direct put candidate.
5. **BiCgStab tree dot product** (EnzoSolverBiCgStab.cpp:1700, :1757).
   - **Pattern:** a gather from 8 children up the octree (count `num_children`, :388), then a scatter back down. Several times per iteration.
   - **Size:** n `long double` (tens of bytes) plus a `vector<int>`.
   - **Fit:** a counter-with-small-payload candidate.
6. **Lower-frequency exchanges** (per load-balance or adapt step):
   - The Morton/Hilbert weight gather and index scatter (8 children).
   - The migration count on `EnzoSimulation[0]` (N = number of migrating blocks).
   - The `MsgAdapt` level exchange with neighbors, which is repeated over adapt steps and buffered when the block is not ready.
   - These are counters, not data regions.
7. **Not good region candidates:**
   - Particle refresh (`particle_send_`, control_refresh.cpp:942-984) sends to every neighbor slot, but the size depends on how many particles leave the block. Empty messages are still sent for counting, so it needs a counter plus variable-size messages.
   - Output, checkpoint and restart traffic is not repeated with the same partners.
