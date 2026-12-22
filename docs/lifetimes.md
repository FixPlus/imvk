# Lifetime and threading contract

Create a `vkw::Device` and `vkw::DeviceAllocator` before `imvk::Context` and keep
them alive until every engine, submission future and retained GPU resource is
gone. Context borrows the allocator and guards a reference to the device; it does
not extend their C++ object lifetimes.

| Object | Required lifetime |
| --- | --- |
| Context | Outlives its engines and outstanding submission resources. |
| FramedEngine / GraphicsEngine | Outlives every frame-object handle, materialization and callback object using it. |
| graph::Context | Outlives workflows, compiled plans and executions that use its interned types/attributes. |
| MaterializationEnvironment | Outlives its MaterializationContext; its engine also remains alive. |
| Scene / ComputeContext | Borrowed by IR nodes and clones; keep them alive and their layouts stable through compilation and execution. |
| Callback captures and external buffers | Follow the callback's capture ownership; borrowed state outlives every invocation and retained workload. |

`CompiledWorkflow` owns a validated, lowered copy of the source and its image
plan. The source remains editable and may be destroyed after compilation. A new
compile observes subsequent edits; an existing plan keeps its own nodes and
constant values. Referenced Scene/ComputeContext objects and reference captures
remain borrowed. `MaterializationContext` owns the compiled plan and its runtime
objects. Use values from its read-only `workflow()` for materialization lookups.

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
registry destruction. Join all users before destroying Context. Graph contexts,
workflows, analyses and compiled plans are thread confined: verification and
analysis can intern attributes even when the workflow is passed as const.

The frame garbage collector destroys retired Vulkan/resource payloads on its
worker thread. Custom payload destructors must support that thread and must not
call the engine or manipulate frame-object handles. Express dependencies through
FOUses, whose handles remain owned by the node on the engine thread.

## Frames and replacement

Frame `id()` selects a reusable in-flight slot; `ordinal()` identifies an issued
frame. Latest submitted ordinals can be waited on. Completed frames need no new
wait. A callback exception or empty submission cancels the recording; cancellation
is terminal and does not wait on its unsignaled fence. Waiting on an actively
recording or future ordinal is an error.

`replace()` invalidates dependent resources and retires old storage after its
last frame use. It does not synchronously wait. `exchange()` also replaces
immediately; its deferred future waits for the old storage's frame uses only
when consumed. Submit or cancel the last use before waiting on that future,
and serialize the wait with other engine operations. Discarding the future
queues the old storage for ordinary engine retirement, including when discarded
while its last frame is still being recorded. Keep the engine alive until the
future is completed or discarded. The value obtained from the future is no
longer associated with engine state.

The policies are: `cow` for replaceable immutable storage, `swap` for
reconstructible per-slot storage, `swap_mut` for mutable per-slot objects, `ext`
for externally indexed objects, and `mut` for a single mutable object. The policy
does not make handle operations thread safe.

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
futures, flush frames, release materializations and frame-object handles, then
destroy engines, Context, allocator and device. An engine's final flush collects
resources enqueued by released handles. Do not destroy an engine while a surviving
handle can enqueue retirement work into it.

The [installed SDK usage consumer](../nix/tests/consumer/usage.cpp) is a compilable
example of these scopes, immutable compilation and copy completion. Its CTest
entry checks linkage without requiring a GPU. The Vulkan runtime tests execute
the same offscreen submission and future-lifetime paths with validation enabled:

```sh
cmake -S . -B .plan/gpu -DBUILD_TESTING=ON -DIMVK_BUILD_GPU_TESTS=ON \
  -DIMVK_BUILD_EXAMPLES=OFF -DIMVK_BUILD_SHADERS=OFF
cmake --build .plan/gpu --parallel
ctest --test-dir .plan/gpu -L gpu --output-on-failure --timeout 60
```

The GPU lane requires a Vulkan 1.3 device/loader and the Khronos validation layer;
CPU tests remain independent of GPU availability.
