# Measuring before optimizing

Enable the manual targets in a Release SDK build:

```sh
cmake --preset sdk-release -DBUILD_TESTING=OFF -DIMVK_BUILD_BENCHMARKS=ON
cmake --build --preset sdk-release --target imvk_graph_cost imvk_streaming_cost
./.plan/build/sdk-release/benchmarks/imvk_graph_cost > .plan/graph-cost.csv
./.plan/build/sdk-release/benchmarks/imvk_streaming_cost > .plan/streaming-cost.csv
```

On Windows append `.exe` to the programs. The graph executable needs no Vulkan
device or display. The streaming executable needs a Vulkan 1.3 device with a
usable graphics/compute/transfer queue and performs real GPU submissions; bound
it with an external timeout. Neither target is installed or run by default.
No GoogleTest or example shader compiler is needed for these targets.

Graph rows use 8/32/128/512 independent branching image pipelines, each with a
source, destination, copy, format/size conversion and a second resize consumer.
They report source operation count, average graph construction time and average owned MLIR
compilation time (five samples). Compilation includes source validation/copy,
analysis/rewrite passes and storage and barrier planning, but no Vulkan allocation.
The storage count makes changes in lowering visible. This synthetic graph exercises
ordering, conversion fusion and analysis on image placeholders; it does not execute those images or represent
every application.

Streaming rows use 4 KiB, 256 KiB and 4 MiB payloads with 1/4/16 outstanding copies,
a warm-up and 16 batches. Destination buffers are allocated outside timing. Each
submission creates its real command pool/buffer/fence and retained workload.
Report mean host submission time, completion-wait time and total time per copy.
The test verifies every returned word after completion. Device name, vendor ID
and raw driver version are printed on stderr, keeping stdout valid CSV. Times include scheduling,
allocation and GPU transfer; the completion column is not isolated GPU execution
time. This workload does not cross queue-family ownership or benchmark graphics
uploads, descriptor-pool contention, device-local memory or staging rings.

Record compiler, dependency revision, Release configuration, OS, CPU/GPU/driver,
validation-layer state, power/load conditions and raw CSV alongside comparisons.
Repeat on the same host and inspect variance before attributing changes to code.
Use a profiler to distinguish repeated IR traversal/analysis from allocation
and driver cost. A worklist or analysis-cache change, allocator sharding or submission
batching should be proposed only after a representative workload demonstrates a
bottleneck. These tools impose no CI timing threshold and make no regression or
speedup claim.

The `imvk_frame_submission_cost` target measures frame batches on one transfer
queue, with 1/4/16 submissions for the same 4 KiB/256 KiB/4 MiB copy. It reports
aggregate submit-call time, explicit wait/drain time and total time per frame,
including recording and flush overhead, after two warm-ups and sixteen samples.
Its host-continuation rows wait and read back after each batch, then feed the
read value into the next region's upload. Buffers and command buffers are reused;
fence storage is warmed before timing. Every output word is checked. Build it
with `IMVK_BUILD_BENCHMARKS=ON`; run it with an external timeout and retain CSV
and device metadata using the same methodology as the streaming benchmark.

The `imvk_graph_execution_cost` benchmark compares the same graph with extra batch
budgets 0/4/16, using 4/16/64 render workloads and either delayed final readback or
a host-dependent extent continuation. It verifies every returned R32_UINT texel.
Compilation and materialization are measured separately. CPU execution, submit,
wait, host callback and total frame/drain time are averaged over twelve samples
after two warm-ups. Staging bytes include live allocator storage across slots;
GPU timestamps are not measured. Run with an external timeout and retain device
metadata/CSV. Extra splits are opt-in and may increase end-to-end time.
