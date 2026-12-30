# Uploads and queue handoff

CopyEngine chooses a transfer-capable queue through Context. Its future proves
completion and retains the workload's resources until safe cleanup. It does not
carry a graphics dependency or a queue-family ownership transfer. Transparent
asynchronous copy-to-graphics streaming is not currently supported.

For a conservative supported buffer upload, submit the upload on the consuming
GraphicsEngine itself. Stop recording, flush its frames, retain the workload in
oneTimeSubmit, record a transfer-write to later-read memory barrier, and consume
the completion before resuming graphics work. All device accesses to those buffers
then use the graphics queue and its family. The compilable
[uploadOnGraphicsQueue example](../nix/tests/consumer/usage.cpp) implements this
sequence. Use engine-owned or otherwise retained buffers; their device and
allocator outlive completion.

Image uploads additionally require explicit image layout transitions matching the
later consumer, and must respect the graph's image state. Use an upload node
inside the graph when the graph owns the image; the GPU runtime test's UploadImage
and DownloadImage nodes demonstrate declared transfer scopes and all-mip regions.
A global memory barrier alone does not change an image layout.

A future from a separate CopyEngine is not an implicit graphics handoff, even
when Context happens to place both engines on the same queue. Resource sharing
modes, layouts, memory dependencies and ownership must be planned together. There
is no built-in cross-queue semaphore/release/acquire protocol to rely on. Keep
background CopyEngine work on independently owned resources until such a protocol
is explicitly supplied by a future API.

The validation-enabled test
`GraphicsQueueUploadHandoffIsSafeWithSeparateTransferFamily` requests transfer
families, verifies that the two engines use different families, performs an
independent background copy, and checks graphics-queue upload/readback contents.
It skips this additional topology check on devices exposing only one usable
family. The main copy and compute content tests remain mandatory in the GPU lane.
See [lifetime and threading requirements](lifetimes.md) for shutdown and owner-thread rules.

## Multiple batches in one frame

Use `frame.submit(info)` for immediate offscreen work on the frame engine's queue.
End its command recorder before submission. Record independent work into another
buffer while the GPU executes the first batch. For readback, record a dependency
from the producing device writes to HOST/HOST_READ, wait for that batch's token,
invalidate noncoherent mapped memory, and inspect the results. Flush noncoherent
host writes before submitting a CPU-dependent continuation. The returned callback
submission remains the final batch; only it may access swapchain images.

A submission fence's completion scope does not make dependent GPU accesses safe
without the required memory dependencies. For host readback, fence completion
must be combined with a device-to-host visibility dependency and, for noncoherent
memory, invalidation; see the
[Khronos readback example](https://docs.vulkan.org/guide/latest/synchronization_examples.html#cpu-read-back-of-data-written-by-a-compute-shader).
The distinction between submission order and fence completion is described in the
[frame lifetime contract](lifetimes.md#frames-and-replacement).
Batch waits do not close the frame or restart frame-object preparation. A readback
wait also does not prevent later device writes to that memory; host access must
avoid racing with them. For automatic graph submission, use `Runtime::execute(frame)` as described below.

## Automatic graph readback and continuations

`GraphBuilder::readbackImage(image)` creates an `!imvk.readback` snapshot of that
logical image version. Pass it to a host workload declaring
`HostValueKind::readback` in its ordered inputs. Its materialization factory
receives a `MatReadback` handle; retain that handle by value. During `onHost`,
`handle->read(frame)` exposes read-only bytes, format, layer count and per-mip
offsets/sizes/extents. Views are valid only during that consuming callback.
Read the described mip regions; alignment padding is not pixel data. Factories
must not read snapshots, and handles cannot be returned as host results or exports.

The runtime supports whole, single-sample, uncompressed single-plane color-image
snapshots. Depth/stencil, compressed/multiplane images, subregions and public buffer
readbacks are unsupported. The source must have defined contents. Internal staging
buffers use frame nodes and remain retained through frame retirement, including
when callbacks fail after an accepted batch.

```cpp
engine.submitFrame([&](const Frame &frame) {
  return runtime->execute(frame);
});
```

The compiled execution plan submits readback producers, waits when their host
consumers are reached, and performs mapped-memory invalidation before the callback.
It can submit already recorded independent work before that wait without waiting
for the later batch. Several consumers share readiness for one snapshot. Ordinary
metadata host calls do not force submissions or waits. Commands are still ordered
by declared resource barriers, rather than an assumption of FIFO completion.

Validated host results can drive later image extents/formats and GPU parameters.
For render/compute contexts, declare ordered `parameters`; factories receive their
handles through `RuntimeInfo::parameters`. For command workloads, append scalar
`WorkloadContract::hostInputs` after image bindings and register with
`setParameterizedCommand`. Factories retain handles, then recording resolves their
values with `use(frame)` for dispatch, push constants or other declared work.
Image binding/result indices are unaffected by the appended scalar parameters.
The [installed SDK example](../nix/tests/consumer/usage.cpp) demonstrates readback,
host-selected extents and a subsequent render.

`CompileOptions::maxGpuWorkloadsPerBatch` opts into additional offscreen cuts after
that number of workload/transfer operations. Without an explicit budget, extra
performance cuts are disabled; required readback cuts remain automatic. A logical
source can also carry `imvk.batch_budget = N : i64` on its entry. A nonzero compile
option overrides that source budget; zero preserves it. Application swapchain access
and transitions remain in the returned final tail. Planning isolates early work
in offscreen storage and adds a final presentation copy when needed; the surface
must support its required usage. The tail must be returned to GraphicsEngine.

There is one owning execution per frame callback. General composition of submitting
runtimes, repeated execution in the same frame and host-selected control flow are
unsupported. Workload callbacks must not submit or flush independently, nor hide
GPU/host-memory dependencies in mutable captures. Existing manually coordinated
workloads can retain `run(recorder, frame)`; it rejects readback graphs before
recording or invoking callbacks and ignores optional cuts for other graphs.

Failure after submission is partially committed. Earlier batches remain owned;
only unsubmitted work is discarded. No callback or producer is automatically
replayed. The editor retains the previous graph for a later frame and allows
ordinary swapchain acquisition recovery for the failed frame. Runtime statistics
report accepted early submissions and a recorded tail separately; they do not
prove final submission acceptance, GPU completion or presentation completion.
