# Lifetime and threading contract

Create a `vkw::Device` and `vkw::DeviceAllocator` before `imvk::Context` and keep
them alive until every engine, submission future and retained GPU resource is
gone. Context borrows the allocator and guards a reference to the device; it does
not extend their C++ object lifetimes.

| Object | Required lifetime |
| --- | --- |
| Context | Outlives its engines and outstanding submission resources. |
| FramedEngine / GraphicsEngine | Outlives every frame-object handle, runtime and callback object using it. |
| mlir::MLIRContext | Outlives its modules, drafts, compiled plans and live runtimes. |
| RuntimeEnvironment | Outlives runtimes and recorded callbacks borrowing it; its engine also remains alive. |
| Scene / ComputeContext / HostContext | Factories are invoked once per call during materialization; returned objects own their required handles. Captured borrowed state retains its caller lifetime. |
| Callback captures and external buffers | Captures belong to the runtime; external resources outlive every recorded GPU use, including after callbacks are destroyed. |

`CompiledModule` owns a validated, lowered clone. The source module remains
editable and may be destroyed after compilation; its MLIR context is still
borrowed. A new compile observes edits, while existing plans keep their own
operations and attributes. Do not mutate frozen compiled operations.
`Runtime` is the executable interface returned with unique ownership by
`materializeGraph`. Its Vulkan implementation owns the compiled module and
runtime handles. Registry replacement cannot alter an existing runtime.
Named outputs are stable lookup keys; source-module values are invalid lookup
keys for the compiled plan.

Recorded jobs own materialized callbacks and runtime handles rather
than borrowed IR references. Registry resolution returns a value; replacing or
destroying the registry does not change those copies. The runtime owns
its jobs and materialized command/render/compute/host objects uniquely.
Destroying a runtime releases those callback objects immediately on
the engine thread. Callbacks that own GPU resources must put them in frame nodes
and mark their use while recording. External resources, including buffers
borrowed by callbacks, stay alive until their last submitted use completes.
Flush before releasing borrowed GPU resources, and release handles before engines.
Every runtime artifact (`MatNode`, `MatImage`, views, descriptors and
other values) is initialized exactly once per compilation. Workload factories
run during materialization and their argument spans/descriptions are temporary.
Callbacks store the handles they need by value; they must not borrow factory
captures or temporary argument storage. Image resource reconstruction and
lifetime dependencies are handled by frame object nodes. A changed allocation
does not rematerialize a workload or invalidate its `MatImage` handles.

Host workloads accept and produce ordered lists of integers, formats, extents
and image kinds through `HostContext` and `MatHostContext`. Factories receive
borrowed input-handle and result-type spans. Returned objects retain required
handles by value and resolve them with `use(frame)` during execution. Each host
call owns a separate materialized object, even when several calls reference the
same symbol. Evaluation runs in graph order on every `Runtime::run`, including
calls with zero or unused results. The runtime supplies borrowed result slots,
resets them before every invocation, and validates all writes before publication.
It updates frame-value nodes only when values change, invalidating dependent
resources through the existing frame-object graph. Callback exceptions leave
result slots unpublished and propagate unchanged. `setHostInteger` and
`setHostFormat` copy callbacks into each returned object and evaluate them only
during recording.

Framebuffer extent metadata also resolves lazily, after its reference image has
resolved for the frame. `FramebufferInfo::isPresentationSource()` identifies an
attachment feeding a presented output through copies, blits and identity aliases;
use it to select window input for GUI rendered into intermediate storage.
`isSwapchain()` identifies physical swapchain storage. Both queries are available
during materialization without capturing an unresolved extent. Logical
presentation does not change the image's layout or synchronization requirements.

Rendering-format metadata is a frame node that depends on attachment format
values, so image size/layer changes do not force pipeline reconstruction.
Pass its handle to pipeline stages and register it in `pipelineInputs` so
pipeline payloads are constructed after metadata resolves and invalidated when
it changes. Stage/layout descriptions remain initialized once; backing pipeline
objects reconstruct through the same frame-node graph, without workload retries.
Stage descriptions only borrow these inputs. The engine-thread stage node owns
and releases their handles; collector-thread stage payloads must not own handles.

Prefer values, `unique_ptr` and explicit borrowing. Use `shared_ptr` only when
independent owners truly share a lifetime; do not use it to delay destruction
until a frame completes. Reuse `FONode`, `Ref`, `FOUses` and the existing garbage
collector for all frame-bounded resources. Express dependencies as `FOUses`
parent/child edges instead of adding retention lists or new lifetime machinery.
The engine queues retired payloads in dependency order after their last use.
Image allocation telemetry is a mutable frame-node payload, with each image
depending on it. Allocation destructors borrow its stable address; their
payloads retire before the telemetry. Only the live allocation/byte counters
are atomic because retirement updates them on the collector thread. Public
statistics are ordinary copyable snapshots, inspected on the engine thread.
Snapshot references are valid only until the next `run()`; copy values to retain
them. Recording the same runtime recursively is rejected before touching
its scratch state. Callbacks must not destroy their active runtime.

## Threads

Each engine and its frame-object handles are confined to one owner thread.
Recording, replacement, frame waiting, flushing, graph invalidation, handle
copying and handle destruction on that engine must be serialized. `Ref<T>` uses
a non-atomic intrusive reference count. Do not copy or release these handles
concurrently, including from custom callbacks or custom deferred destructors.

Create and destroy engines while other operations on their Context are stopped.
These operations change queue reservations and may introduce or remove the
shared-queue mutex. Once engines exist, separate engines may record on separate
threads. Queue access is synchronized when engines share a queue; command pools
and frame state still belong to their individual engines.

Context's link-context registry is synchronized. Each live thread receives its
own linker context; exited-thread entries are reclaimed on the next access or
registry destruction. Join all users before destroying Context. Editable modules, drafts, analyses and compiled plans are thread confined at the
public API. MLIR owns its context uniquing and internal pass threading; editing
and runtime operations still require the caller's serialization. Recompute
analyses after structural edits.

The frame garbage collector destroys retired Vulkan/resource payloads on its
worker thread. Custom payload destructors must support that thread and must not
call the engine or manipulate frame-object handles. Express dependencies through
FOUses, whose handles remain owned by the node on the engine thread.

## Frames and replacement

Frame `id()` selects a reusable in-flight slot; `ordinal()` identifies an issued
frame. A recording scope can submit multiple batches immediately with
`frame.submit(info)`. Each returned `SubmissionID` is a borrowed completion token
valid only inside that frame callback. `frame.wait(token, timeoutNs)` and
`frame.isComplete(token)` observe its fence; `frame.waitSubmitted()` waits for
all work accepted so far. A timeout returns false without establishing completion.
Dropping tokens does not cancel or wait for work.

Submission order alone imposes no execution or memory dependency; batches can
overlap and complete out of order. See
[`vkQueueSubmit`](https://docs.vulkan.org/refpages/latest/refpages/source/vkQueueSubmit.html).
The completion-prefix optimization relies specifically on the
[fence signal scope](https://docs.vulkan.org/spec/latest/chapters/synchronization.html):
a fence supplied to `vkQueueSubmit` or `vkQueueSubmit2` covers the call's batches
and all earlier commands on that queue, as well as earlier semaphore/fence signals.
Successfully waiting for or observing that fence therefore establishes completion
of those earlier commands. This does not impose serial batch execution or supply
resource memory dependencies. It does not cover unrelated queues or presentation.

Waiting leaves the frame active and permits further submissions. Recording closes
when the callback returns or throws. Closed frames are pending until completion of
their accepted submissions is observed, or retire immediately if all were already
awaited. Resource use and destruction remain tagged by frame ordinal, so an active frame never
retires merely because its current batches completed. A missing optional final
submission means no tail; earlier submissions remain owned. Exceptions abandon
only unsubmitted work and propagate unchanged.

The returned submission remains the final application batch. On presented engines,
only that application batch may access swapchain images; early application batches
use offscreen resources. This is an imvk contract: submit descriptions cannot be
inspected to enforce their image usage. Internal first-use initialization also
accesses the acquired image. It consumes acquisition readiness and signals readiness
for the final batch; otherwise the final batch waits directly on acquisition.
The engine queues one presentation waiting on the final render-complete semaphore.
After acquisition, a user callback exception triggers a recovery submission and
presentation before rethrowing, retaining earlier offscreen submissions, provided
recovery submission/presentation succeeds.

Frame retirement proves GPU submission completion, not presentation completion.
Present-wait semaphores are allocated per swapchain image; safe reuse relies on
reacquiring that image and consuming acquisition readiness, rather than its frame
fence. See the [Khronos presentation synchronization guidance](https://docs.vulkan.org/guide/latest/swapchain_semaphore_reuse.html).

Use distinct command buffers for overlapping batches and keep external resources
alive through completion. Do not reset a pending buffer or a pool containing any
pending buffer; see
[`vkResetCommandBuffer`](https://docs.vulkan.org/refpages/latest/refpages/source/vkResetCommandBuffer.html)
and [`vkResetCommandPool`](https://docs.vulkan.org/refpages/latest/refpages/source/vkResetCommandPool.html).
Submission fences are reused only after their previous queue use completes, as
required by [`vkResetFences`](https://docs.vulkan.org/refpages/latest/refpages/source/vkResetFences.html).
Frame-object preparation still runs once per ordinal, not per submission. Explicit
host mutation must not overwrite data referenced by other pending batches.

`waitTill()` waits for closed frame ordinals and rejects active/future ordinals.
`flush()` and recursive frame recording are rejected inside a frame callback;
use `waitSubmitted()` there. Swapchain recreation runs outside the exposed
recording scope. `exchange()` still requires complete frame retirement before
its future is consumed, even if individual batches have completed.

A swapchain factory outlives its engine. Its recreation callback receives a
borrowed `void *` context; the engine registers itself after successful
initialization and clears the callback before destruction. Invoke it on the
engine owner thread when the framebuffer changes. The callback only requests
recreation at the next acquisition; it does not allocate or query Vulkan on
every frame. Window swapchains use the surface's current extent, or a clamped
framebuffer extent when the surface leaves the size unspecified.

`replace()` invalidates dependent resources and retires old storage after its
last frame use. It does not synchronously wait. `exchange()` replaces immediately
and captures the old storage in a deferred future instead of queuing it for
engine retirement. Consume that future after recording has closed for the old
object's last frame, serialize its wait with other engine operations, and keep the
engine alive through that wait. The value obtained from the future is no longer
associated with engine state.

The policies are: `cow` for replaceable immutable storage, `swap` for
reconstructible per-slot storage, `swap_mut` for mutable per-slot objects, `ext`
for externally indexed objects, and `mut` for a single mutable object. The policy
does not make handle operations thread safe.

## Automatic graph execution

Compiled image SSA values have a state validity interval delimited by barriers on
their physical storage. A barrier consumes the incoming epoch and returns a new
state for the same allocation and contents, even if its layout is unchanged.
All actual image operands, including metadata and exports, use the current epoch;
same-epoch values may fan out to readers. This is separate from allocation/frame
lifetime, content versions and submission completion. Scalar metadata and readback
snapshots retain their existing lifetimes across later image barriers. Analysis
references to canonical allocation roots stay stable. These rules are verified
during compilation and add no frame-time traversal or retention mechanism.

`Runtime::execute(frame)` owns command-buffer boundaries inside the existing frame
scope and returns its final submit description to the caller. Only one owning
execution may claim a frame, including across distinct runtimes. Accepted early
batches and readback staging are protected by ordinary frame nodes and FOUses;
destroying a failed runtime releases engine-thread handles, while their pending
Vulkan payloads remain with the engine collector. There is no independent future
or second retirement queue for graph batches.

Readback handles own snapshot resources, but returned views borrow their storage
and metadata only for the consuming host callback. Retaining a handle does not
make a view valid outside that invocation. Staging storage is distinct for live
snapshots and frame slots. Source metadata resolves after `use(frame)`; later
reconstruction cannot change a recorded snapshot's copied layout description.
Factories run once at materialization, even when execution has several batches.

GPU parameters resolve host-value handles after their producer callback publishes
validated results. They do not restart frame preparation or authorize changing
memory still used by another batch. An execution that throws after a successful
submit cannot be rolled back or replayed in that frame. The final tail is only
recorded when `execute` returns; the engine's frame callback must return it for
submission. See [automatic graph transfers](transfers.md#automatic-graph-readback-and-continuations).

## Completion and shutdown

One-time and copy submissions own their command pool, buffer, fence and retained
workload independently of the caller consuming the future. Dropping or overwriting
a pending future waits before releasing them. A future can outlive CopyEngine;
all other resource owners, including Context/device/allocator and any engine
referenced by workload handles, still outlive it. Keep completion operations on
the submission thread unless the retained payload explicitly supports another
thread. A wait failure that cannot establish safe cleanup is fatal when the
completion owner is destroyed; it never frees possibly pending resources.

A practical shutdown order is: stop recording, consume or drop submission
futures, flush frames, release runtimes and frame-object handles, then
destroy engines, Context, allocator and device. An engine's final flush collects
resources enqueued by released handles. Do not destroy an engine while a surviving
handle can enqueue retirement work into it.

Presentation teardown has an additional limitation: the current GraphicsEngine
uses queue-idle recreation/shutdown without explicit presentation fences.
[`vkQueueWaitIdle`](https://docs.vulkan.org/refpages/latest/refpages/source/vkQueueWaitIdle.html)
does not provide a general completion proof for unextended presentation. Portable
presentation-resource teardown needs a presentation completion mechanism such as
`VK_EXT_swapchain_maintenance1` present fences; the current backend does not
implement that mechanism. Frame retirement and `flush()` must not be interpreted
as providing it. See the [Khronos shutdown discussion](https://docs.vulkan.org/guide/latest/swapchain_semaphore_reuse.html#vk_ext_swapchain_maintenance1-extension).

The [installed SDK usage consumer](../nix/tests/consumer/usage.cpp) is a compilable
example of these scopes, immutable compilation and copy completion. Its CTest
entry checks linkage without requiring a GPU. The Vulkan runtime tests execute
the same offscreen submission and future-lifetime paths with validation enabled:

```sh
cmake -S . -B .plan/gpu -DBUILD_TESTING=ON -DIMVK_BUILD_GPU_TESTS=ON \
  -DIMVK_BUILD_TOOLS=OFF -DIMVK_BUILD_SHADERS=OFF
cmake --build .plan/gpu --parallel
ctest --test-dir .plan/gpu -L gpu --output-on-failure --timeout 60
```

The GPU lane requires a Vulkan 1.3 device/loader and the Khronos validation layer;
CPU tests remain independent of GPU availability.
