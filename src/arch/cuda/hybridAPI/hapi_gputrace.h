#ifndef HAPI_GPUTRACE_H_
#define HAPI_GPUTRACE_H_

#include <cstddef>
#include <cstdint>

// GPU recording for Projections (+gputrace): every kernel this process runs,
// with its launch, and every completion HAPI reports (hapiAddCallback), written
// at exit to <traceroot>.<process>.gputrace. src/scripts/projections_gpu_rows.py
// adds the kernels to the Projections trace of the same run as extra rows and
// reports how long finished work waited for its callback.
//
// The records come from the CUPTI buffers that hapi_impl.cpp owns. The load
// balancer reads the same buffers, so this only reads them and never frees one.
//
// It records kernels while any PE of the process is tracing (traceBegin,
// traceEnd, +traceoff, +traceprocessors); such a stretch is a window. A PE's
// completions are recorded only while that PE is tracing, as its log is.

// Every PE: reads +gputrace, notes this PE's thread and, after a barrier in it,
// follows the PE's tracing from now on. flagKernels: HAPI writes its completion
// flags with kernels, whose launches need room beside the program's.
void hapiGpuTraceInitPe(char** argv, bool flagKernels);

// Whether this process has +gputrace and has not written its file yet.
bool hapiGpuTraceEnabled();

// hapi_impl.cpp: this PE starts or stops tracing. The first to start switches
// the CUPTI activities on and opens a window, the last to stop closes it.
void hapiGpuTraceSwitch(bool on);

// Under hapi_impl.cpp's tracing lock.
bool hapiGpuTraceWindowOpen();
void hapiGpuTraceOpenWindow();
void hapiGpuTraceCloseWindow();

// The three stages of a completion on its PE: queued behind the stream's work,
// found complete by the poll, callback sent. Added returns the completion's
// number for the other two, or 0 if this PE is not tracing. flagSeq is the value
// its pinned flag will take, 0 for an event; flagKernel says that a kernel,
// launched just before this call, writes it.
size_t hapiGpuTraceCompletionAdded(void* stream, int device, uint32_t flagSeq,
                                   bool flagKernel, int callbackType);
void hapiGpuTraceCompletionSeen(size_t completion);
void hapiGpuTraceCompletionSent(size_t completion);

// Any thread: takes what fell into a window out of one CUPTI buffer.
void hapiGpuTraceRead(void* cuContext, uint32_t streamId, uint8_t* buffer,
                      size_t validSize);

// Rank 0, after the last flush: writes the file and stops recording.
void hapiGpuTraceWrite();

#endif  // HAPI_GPUTRACE_H_
