package opencl

// #include "cl.h"
import "C"

import (
	"fmt"
	"unsafe"
)

// Event is the state of the commands that were enqueued before a marker.
type Event struct {
	event C.cl_event
}

// EnqueueMarker enqueues a marker and submits all enqueued commands to the
// device without waiting for them. The returned event is done when all commands
// enqueued before the marker are done. It must be released with Release.
//
// Polling the event instead of a blocking ReadBuffer lets the caller decide how
// to wait: many drivers keep a CPU core busy during blocking calls.
func (runner *OpenCLRunner) EnqueueMarker() (*Event, error) {
	var event Event
	err := C.clEnqueueMarkerWithWaitList(runner.CommandQueue, 0, nil, &event.event)
	if err != C.CL_SUCCESS {
		return nil, fmt.Errorf("clEnqueueMarkerWithWaitList Err: %v", err)
	}
	err = C.clFlush(runner.CommandQueue)
	if err != C.CL_SUCCESS {
		event.Release()
		return nil, fmt.Errorf("clFlush Err: %v", err)
	}
	return &event, nil
}

// Done reports whether the event is complete, without waiting. The error is set
// if the status can not be read or if the commands failed.
func (event *Event) Done() (bool, error) {
	var status C.cl_int
	err := C.clGetEventInfo(event.event, C.CL_EVENT_COMMAND_EXECUTION_STATUS,
		C.size_t(unsafe.Sizeof(status)), unsafe.Pointer(&status), nil)
	if err != C.CL_SUCCESS {
		return false, fmt.Errorf("clGetEventInfo Err: %v", err)
	}
	if status < 0 {
		return true, fmt.Errorf("command execution Err: %v", status)
	}
	return status == C.CL_COMPLETE, nil
}

// Release releases the event.
func (event *Event) Release() error {
	err := C.clReleaseEvent(event.event)
	if err != C.CL_SUCCESS {
		return fmt.Errorf("clReleaseEvent Err: %v", err)
	}
	return nil
}
