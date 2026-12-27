set(ck-cxx-sources
    ../ck-cp/API-generator/cp_effects.C ../ck-cp/arrayRedistributor.C
    ../ck-cp/controlPoints.C ../ck-cp/pathHistory.C
    ../ck-ldb/BaseLB.C ../ck-ldb/CentralLB.C
    ../ck-ldb/CentralPredictor.C ../ck-ldb/ckgraph.C
    ../ck-ldb/ckheap.C ../ck-ldb/ckset.C
    ../ck-ldb/DiffusionCostModel.C
    ../ck-ldb/DistBaseLB.C ../ck-ldb/forestTest.C
    ../ck-ldb/HybridBaseLB.C
    ../ck-ldb/LBComm.C ../ck-ldb/LBDatabase.C
    ../ck-ldb/LBManager.C
    ../ck-ldb/lbdbf.C
    ../ck-ldb/LBMachineUtil.C
    ../ck-ldb/LBObj.C
    ../ck-ldb/LBSimulation.C ../ck-ldb/LButil.C
    ../ck-ldb/MetaBalancer.C
    ../ck-ldb/readmodel.C
    ../ck-ldb/Refiner.C ../ck-ldb/RefinerTemp.C
    ../ck-ldb/TreeLB.C
    ../ck-ldb/treeTest.C ../ck-ldb/weakTest.C
    ../ck-perf/trace-common.C ../ck-perf/trace-controlPoints.C
    ../ck-perf/tracec.C ../ck-perf/tracef.C ../conv-perf/charmProjections.C
    ../util/ckbitvector.C ../util/ckregex.C
    ck.C ckarray.C ckarrayoptions.C ckcallback.C ckdevicechannel.C ckdyn.C
    ckcheckpoint.C ckfutures.C ckIgetControl.C ckrescale.C
    cklocation.C cklocnode.C ckmemcheckpoint.C ckmulticast.C
    ckpersistent.C ckrdma.C ckrdmadevice.C ckreduction.C cksyncbarrier.C debug-charm.C
    debug-message.C init.C mpi-interoperate.C msgalloc.C
    qd.C register.C sdag.C waitqd.C
)

set(ck-h-sources XArraySectionReducer.h charm++.h charm++_type_traits.h
    charm-api.h charm.h ck.h ckIgetControl.h ckarray.h ckarrayindex.h
    ckarrayoptions.h ckcallback-ccs.h ckcallback.h ckcheckpoint.h ckrescale.h ckdevicechannel.h ckdyn.h ckdyn-impl.h
    ckmarshall.h ckfutures.h cklocation.h cklocnode.h cklocrec.h
    ckmemcheckpoint.h ckmessage.h ckmigratable.h ckmulticast.h
    ckobjQ.h ckpersistent.h ckpersistent-impl.h ckrdma.h ckrdmadevice.h ckreduction.h cksection.h
    ckstream.h cksyncbarrier.h debug-charm.h envelope-path.h envelope.h init.h
    middle-conv.h middle.h mpi-interoperate.h objid.h qd.h
    readonly.h register.h sdag.h ckcoro.h ckcoro_core.h stats.h waitqd.h ../ck-ldb/CentralLB.h
    ../ck-cp/arrayRedistributor.h ../ck-cp/controlPoints.h ../ck-cp/pathHistory.h ../ck-cp/API-generator/cp_effects.h)

if(CMK_CAN_LINK_FORTRAN)
    set(ck-h-sources ${ck-h-sources} charmf.h ../ck-cp/controlPointsf.h)
endif()

set(ldb-cxx-sources
    ../ck-ldb/CommonLBs.C  ../ck-ldb/DistributedLB.C
    ../ck-ldb/EveryLB.C
    ../ck-ldb/LButil.C
    ../ck-ldb/RecBipartLB.C
    ../ck-ldb/Refiner.C ../ck-ldb/RefinerTemp.C
    ../ck-ldb/TempAwareRefineLB.C
    ../ck-ldb/ckgraph.C ../ck-ldb/ckheap.C
    ../ck-ldb/ckset.C)


set(ldb-h-sources ../ck-ldb/BaseLB.h ../ck-ldb/CentralLBMsg.h
    ../ck-ldb/DiffusionCostModel.h ../ck-ldb/DiffusionFlow.h ../ck-ldb/DiffusionGraph.h ../ck-ldb/DiffusionLB.h ../ck-ldb/DiffusionLBMsg.h
    ../ck-ldb/DiffusionMetric.h ../ck-ldb/DiffusionSelect.h ../ck-ldb/DiffusionWithin.h
    ../ck-ldb/DistBaseLB.h ../ck-ldb/DistributedLB.h
    ../ck-ldb/HybridBaseLB.h ../ck-ldb/HybridLBMsg.h
    ../ck-ldb/GreedyCentralLB.h ../ck-ldb/GreedyRefineCentralGPULB.h ../ck-ldb/GreedyRefineCentralLB.h
    ../ck-ldb/LBComm.h
    ../ck-ldb/LBDatabase.h ../ck-ldb/LBLoadDim.h ../ck-ldb/LBManager.h ../ck-ldb/LBMachineUtil.h
    ../ck-ldb/LBMemoryContract.h ../ck-ldb/LBOM.h
    ../ck-ldb/LBObj.h ../ck-ldb/LBSimulation.h
    ../ck-ldb/MetaBalancer.h ../ck-ldb/MetisLB.h
    ../ck-ldb/RandomForestModel.h
    ../ck-ldb/RecBipartLB.h
    ../ck-ldb/Refiner.h
    ../ck-ldb/RefinerTemp.h
    ../ck-ldb/SFCKey.h ../ck-ldb/SFCLB.h ../ck-ldb/SFCLBTypes.h
    ../ck-ldb/ScotchLB.h ../ck-ldb/ScotchRefineLB.h
    ../ck-ldb/ScotchTopoLB.h ../ck-ldb/TempAwareRefineLB.h
    ../ck-ldb/TreeLB.h
    ../ck-ldb/ZoltanLB.h ../ck-ldb/ckgraph.h
    ../ck-ldb/ckheap.h ../ck-ldb/ckset.h
    ../ck-ldb/elements.h
    ../ck-ldb/lbdb.h
    ../ck-ldb/idm.h ../util/json.hpp ../util/json_fwd.hpp)

include(${CMAKE_SOURCE_DIR}/cmake/ci-files.cmake)

add_library(ck ${ck-cxx-sources} ${ck-h-sources} ${all-ci-outputs})
add_library(ckmain main.C)
add_dependencies(ckmain ck)

# CommonLBs used to be a subset of EveryLB, but they were unified as
# part of the LB refactor. However, maintain both targets for
# backwards compatibility and for possible future divergence.
set(diffusionlb-sources ../ck-ldb/DiffusionLB.C ../ck-ldb/DiffusionMetric.C)
add_library(moduleCommonLBs ${ldb-cxx-sources} ${ldb-h-sources} ../ck-ldb/MetisLB.C ../ck-ldb/MetisLB.h ../ck-ldb/GreedyCentralLB.C ../ck-ldb/GreedyCentralLB.h ../ck-ldb/GreedyRefineCentralLB.C ../ck-ldb/GreedyRefineCentralLB.h ../ck-ldb/GreedyRefineCentralGPULB.C ../ck-ldb/GreedyRefineCentralGPULB.h ${diffusionlb-sources} ../ck-ldb/SFCLB.C)
add_library(moduleEveryLB ${ldb-cxx-sources} ${ldb-h-sources} ../ck-ldb/MetisLB.C ../ck-ldb/MetisLB.h ../ck-ldb/GreedyCentralLB.C ../ck-ldb/GreedyCentralLB.h ../ck-ldb/GreedyRefineCentralLB.C ../ck-ldb/GreedyRefineCentralLB.h ../ck-ldb/GreedyRefineCentralGPULB.C ../ck-ldb/GreedyRefineCentralGPULB.h ${diffusionlb-sources} ../ck-ldb/SFCLB.C)
configure_file(../ck-ldb/libmoduleCommonLBs.dep ${CMAKE_BINARY_DIR}/lib/ COPYONLY)
configure_file(../ck-ldb/libmoduleEveryLB.dep ${CMAKE_BINARY_DIR}/lib/ COPYONLY)
add_dependencies(moduleCommonLBs ck ckmetis)
add_dependencies(moduleEveryLB ck ckmetis)

add_library(moduleMetisLB ../ck-ldb/MetisLB.C ../ck-ldb/MetisLB.h)

add_subdirectory(${CMAKE_SOURCE_DIR}/src/libs/ck-libs/metis/libmetis ${CMAKE_BINARY_DIR}/src/libs/ck-libs/metis/libmetis) # defines "ckmetis" target

target_include_directories(ckmetis PRIVATE ${CMAKE_SOURCE_DIR}/src/libs/ck-libs/metis/GKlib )
target_include_directories(moduleMetisLB PRIVATE ${CMAKE_SOURCE_DIR}/src/libs/ck-libs/metis/libmetis)
target_include_directories(moduleCommonLBs PRIVATE ${CMAKE_SOURCE_DIR}/src/libs/ck-libs/metis/libmetis)
target_include_directories(moduleEveryLB PRIVATE ${CMAKE_SOURCE_DIR}/src/libs/ck-libs/metis/libmetis)

add_dependencies(moduleMetisLB ck ckmetis)

# Single LBs
add_library(moduleDistributedLB ../ck-ldb/DistributedLB.C)
add_dependencies(moduleDistributedLB ck)
add_library(moduleTreeLB ../ck-ldb/TreeLB.C)
add_dependencies(moduleTreeLB ck)
add_library(moduleRecBipartLB ../ck-ldb/RecBipartLB.C ../ck-ldb/RecBipartLB.h)
add_dependencies(moduleRecBipartLB ck)
add_library(moduleGreedyRefineCentralGPULB ../ck-ldb/GreedyRefineCentralGPULB.C ../ck-ldb/GreedyRefineCentralGPULB.h)
add_dependencies(moduleGreedyRefineCentralGPULB ck)
add_library(moduleGreedyCentralLB ../ck-ldb/GreedyCentralLB.C ../ck-ldb/GreedyCentralLB.h)
add_dependencies(moduleGreedyCentralLB ck)
add_library(moduleGreedyRefineCentralLB ../ck-ldb/GreedyRefineCentralLB.C ../ck-ldb/GreedyRefineCentralLB.h)
add_dependencies(moduleGreedyRefineCentralLB ck)
add_library(moduleDiffusionLB ${diffusionlb-sources})
add_dependencies(moduleDiffusionLB ck)
add_library(moduleSFCLB ../ck-ldb/SFCLB.C ../ck-ldb/SFCLB.h)
add_dependencies(moduleSFCLB ck)
add_library(moduleScotchLB EXCLUDE_FROM_ALL ../ck-ldb/ScotchLB.C ../ck-ldb/ScotchLB.h)
configure_file(../ck-ldb/libmoduleScotchLB.dep ${CMAKE_BINARY_DIR}/lib/ COPYONLY)
add_dependencies(moduleScotchLB ck)
add_custom_target(ScotchLB DEPENDS moduleScotchLB)

# Only for backwards compatibility
add_library(moduleCkMulticast ../libs/ck-libs/dummy/ckdummy.C)
configure_file(../libs/ck-libs/dummy/ckdummy.h ${CMAKE_BINARY_DIR}/include/ COPYONLY)

# CkIO
add_library(moduleCkIO ../libs/ck-libs/io/ckio.C ../libs/ck-libs/io/fs_parameters.C ../libs/ck-libs/io/ckio.h)
add_dependencies(moduleCkIO ck)
configure_file(../libs/ck-libs/io/ckio.h ${CMAKE_BINARY_DIR}/include/ COPYONLY)

if(CMK_LUSTREAPI)
    file(WRITE ${CMAKE_BINARY_DIR}/lib/libmoduleCkIO.dep "${CMK_LUSTREAPI}\n")
else()
    file(WRITE ${CMAKE_BINARY_DIR}/lib/libmoduleCkIO.dep "\n")
endif()

foreach(filename ${ck-h-sources} ${ldb-h-sources})
    configure_file(${filename} ${CMAKE_BINARY_DIR}/include/ COPYONLY)
endforeach()
# main() for charmc -mpi-main; charmc compiles it at link time.
configure_file(mpi-main.C ${CMAKE_BINARY_DIR}/include/ COPYONLY)

target_include_directories(ck PRIVATE . ../ck-ldb ../ck-perf ../ck-cp ../util/topomanager ../conv-perf)
# mpi-interoperate.C reads LCT_PMI_HAS_MASTER_FD from the lct.h of the LCI
# that reconverse uses.
if(TARGET LCI::lct)
  target_include_directories(ck PRIVATE
      $<TARGET_PROPERTY:LCI::lct,INTERFACE_INCLUDE_DIRECTORIES>)
  # Report whether that lct.h defines the macro (build-tree paths only).
  get_target_property(_ck_lct_inc LCI::lct INTERFACE_INCLUDE_DIRECTORIES)
  string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]*)>" "\\1" _ck_lct_inc "${_ck_lct_inc}")
  string(REGEX REPLACE "\\$<INSTALL_INTERFACE:[^>]*>" "" _ck_lct_inc "${_ck_lct_inc}")
  list(REMOVE_ITEM _ck_lct_inc "")
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_INCLUDES ${_ck_lct_inc})
  set(CMAKE_REQUIRED_QUIET ON)
  unset(CK_LCT_HAS_MASTER_FD CACHE)
  check_cxx_source_compiles("#include \"lct.h\"
#ifndef LCT_PMI_HAS_MASTER_FD
#error no LCT_PMI_HAS_MASTER_FD
#endif
int main() { return 0; }" CK_LCT_HAS_MASTER_FD)
  unset(CMAKE_REQUIRED_INCLUDES)
  unset(CMAKE_REQUIRED_QUIET)
  if(CK_LCT_HAS_MASTER_FD)
    set(_ck_lct_fd "yes (MPI interop hands the rendezvous socket to LCT)")
  else()
    set(_ck_lct_fd "no (MPI interop closes the rendezvous socket before LCI starts)")
  endif()
  message(STATUS "ck: lct include dirs ${_ck_lct_inc}; LCT_MASTER_FD: ${_ck_lct_fd}")
else()
  message(STATUS "ck: no LCI::lct target, no lct include dirs; LCT_MASTER_FD: no")
endif()
if(HAPI_CUPTI_LB AND BUILD_CUDA AND CUPTI_LIBRARY)
  target_include_directories(ck PRIVATE "${CUDA_DIR}/extras/CUPTI/include")
  target_link_libraries(ck ${CUPTI_LIBRARY})
endif()
target_include_directories(ckmain PRIVATE . ../ck-ldb ../ck-perf ../ck-cp ../util/topomanager)

# Fortran interface


add_library(mpi-mainmodule mpi-mainmodule.C)
add_dependencies(mpi-mainmodule ck)

if(CMK_CAN_LINK_FORTRAN)
    # The Fortran program entry: mainf.f90 calls charm_main_fortran_wrapper
    # (init.C, in libck), so it builds on reconverse too. charmc links it
    # (-lckmainf) for every Fortran main, including AMPI's ampif90.
    add_library(ckmainf mainf.f90)
endif()
