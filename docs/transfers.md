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
