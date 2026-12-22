#include "../Test.hpp"

#include "imvk/graph/Nodes.hpp"
#include <atomic>
#include <cstdlib>
#include <new>

namespace {
thread_local bool failNextAllocation = false;
}
void *operator new(std::size_t size) {
  if (std::exchange(failNextAllocation, false))
    throw std::bad_alloc{};
  if (auto *memory = std::malloc(size ? size : 1))
    return memory;
  throw std::bad_alloc{};
}
void operator delete(void *memory) noexcept { std::free(memory); }
void operator delete(void *memory, std::size_t) noexcept { std::free(memory); }

// Match the complete ordinary/nothrow allocation family. Shared GoogleTest may
// allocate with nothrow new and destroy with our interposed ordinary delete.
void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void *memory, const std::nothrow_t &) noexcept {
  ::operator delete(memory);
}
void *operator new[](std::size_t size) { return ::operator new(size); }
void *operator new[](std::size_t size, const std::nothrow_t &tag) noexcept {
  return ::operator new(size, tag);
}
void operator delete[](void *memory) noexcept { ::operator delete(memory); }
void operator delete[](void *memory, std::size_t) noexcept {
  ::operator delete(memory);
}
void operator delete[](void *memory, const std::nothrow_t &) noexcept {
  ::operator delete(memory);
}

namespace imvk::graph {
namespace {
struct Interned {
  inline static int alive = 0;
  bool arm, fail = false;
  explicit Interned(bool arm) : arm(arm) { ++alive; }
  Interned(Interned &&other) : arm(other.arm), fail(other.arm) { ++alive; }
  ~Interned() { --alive; }
  size_t hash() const {
    if (fail)
      throw std::runtime_error("insertion hash");
    return 0;
  }
  bool operator==(const Interned &) const { return true; }
};
TEST(Ownership, InterningInsertionFailureReclaimsAllocatedCandidate) {
  {
    Table<Interned> table;
    EXPECT_THROW(table.get<Interned>(true), std::runtime_error);
    EXPECT_EQ(Interned::alive, 0);
    table.get<Interned>(false);
    EXPECT_EQ(Interned::alive, 1);
    table.get<Interned>(false);
    EXPECT_EQ(Interned::alive, 1);
  }
  EXPECT_EQ(Interned::alive, 0);
}
class InsertionProbe : public Node {
public:
  inline static int alive = 0;
  InsertionProbe(Context &ctx, Value &input, bool failInsertion,
                 bool failConstructor)
      : Node(ctx, std::array{Node::Use{&input, new BasicUseInfo}},
             Node::EmptyResults) {
    if (failConstructor)
      throw std::runtime_error("derived constructor");
    ++alive;
    failNextAllocation = failInsertion;
  }
  ~InsertionProbe() override { --alive; }
  std::optional<VerifyError> verify(Context &,
                                    const AttributesAnalysis &) const override {
    return std::nullopt;
  }
  std::string_view name() const override { return "probe"; }
  void dumpAttributes(std::ostream &) const override {}
  bool hasVisibleSideEffects() const override { return false; }
  const AttributesBase *
  getAttributes(Context &, const Value &,
                std::span<const AttributesBase *>) const override {
    return nullptr;
  }
  bool materialize(MaterializationContext &) override { return true; }

private:
  std::unique_ptr<Node> doClone() const override {
    throw std::runtime_error("unused");
  }
};
TEST(Ownership, WorkflowInsertionAndPartialConstructionUnlinkOperands) {
  Context ctx;
  Constant<IntegerScalarTy> source{ctx, 1};
  Workflow workflow{ctx};
  WorkflowBuilder builder{workflow, workflow.end()};
  bool failed = false;
  try {
    builder.create<InsertionProbe>(source.results().front(), true, false);
  } catch (const std::bad_alloc &) {
    failed = true;
  }
  failNextAllocation = false;
  EXPECT_TRUE(failed);
  EXPECT_EQ(InsertionProbe::alive, 0);
  EXPECT_TRUE(std::ranges::empty(workflow));
  EXPECT_TRUE(std::ranges::empty(source.results().front().users()));
  EXPECT_THROW(
      builder.create<InsertionProbe>(source.results().front(), false, true),
      std::runtime_error);
  EXPECT_TRUE(std::ranges::empty(source.results().front().users()));
}
} // namespace
} // namespace imvk::graph
