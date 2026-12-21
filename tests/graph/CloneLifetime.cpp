#include "GraphTestUtils.hpp"
#include <gtest/gtest.h>
#include <stdexcept>

namespace imvk::graph {
namespace {
struct ThrowingDef : DefInfo {
  ThrowingDef *clone() const override {
    throw std::runtime_error("clone failure");
  }
};
class BareNode : public Node {
public:
  BareNode(Context &ctx, Value *input = nullptr, bool throws = false)
      : Node(
            ctx,
            [&] {
              std::vector<Node::Use> uses;
              if (input)
                uses.emplace_back(input, std::make_unique<BasicUseInfo>());
              return uses;
            }(),
            std::array{Node::Def{&ctx.types().get<IntegerScalarTy>(),
                                 throws ? new ThrowingDef : nullptr}}) {}
  std::optional<VerifyError> verify(Context &,
                                    const AttributesAnalysis &) const override {
    return std::nullopt;
  }
  std::string_view name() const override { return "bare"; }
  void dumpAttributes(std::ostream &) const override {}
  bool hasVisibleSideEffects() const override { return false; }
  const AttributesBase *
  getAttributes(Context &ctx, const Value &,
                std::span<const AttributesBase *>) const override {
    return ctx.types().get<IntegerScalarTy>().getUndefined(ctx);
  }
  bool materialize(MaterializationContext &) override { return false; }

protected:
  BareNode() = default;
  std::unique_ptr<Node> doClone() const override {
    return std::unique_ptr<Node>{new BareNode};
  }
};
TEST(CloneLifetime, StandaloneCloneUnlinksAndAllowsSourceRewrite) {
  Context ctx;
  BareNode source{ctx};
  BareNode user{ctx, &source.results().front()};
  auto &value = source.results().front();
  {
    auto clone = user.clone(ctx);
    EXPECT_EQ(std::ranges::distance(value.users()), 2);
    EXPECT_EQ(clone->results().front().infoOrNull(), nullptr);
  }
  ASSERT_EQ(std::ranges::distance(value.users()), 1);
  value.replaceAllUsesWith(nullptr);
  EXPECT_FALSE(user.uses().front().hasValue());
}
TEST(CloneLifetime, PartialCloneFailureUnlinksAlreadyLinkedOperands) {
  Context ctx;
  BareNode source{ctx};
  BareNode user{ctx, &source.results().front(), true};
  EXPECT_THROW(user.clone(ctx), std::runtime_error);
  EXPECT_EQ(std::ranges::distance(source.results().front().users()), 1);
}
TEST(CloneLifetime, SourceCanBeDestroyedBeforeStandaloneClone) {
  Context ctx;
  auto source = std::make_unique<BareNode>(ctx);
  BareNode user{ctx, &source->results().front()};
  auto clone = user.clone(ctx);
  source.reset();
  EXPECT_FALSE(user.uses().front().hasValue());
  EXPECT_FALSE(clone->uses().front().hasValue());
}
TEST(CloneLifetime, OperandAndValueMovesRepairIntrusiveLinks) {
  Context ctx;
  const auto *type = &ctx.types().get<IntegerScalarTy>();
  std::vector<Value> values;
  values.emplace_back(ctx, nullptr, type);
  std::vector<Use> uses;
  uses.emplace_back(nullptr, nullptr, type);
  values[0].addUse(uses[0]);
  for (int i = 0; i < 128; ++i) {
    uses.emplace_back(nullptr, nullptr, type);
    values.emplace_back(ctx, nullptr, type);
  }
  EXPECT_EQ(&uses[0].value(), &values[0]);
  ASSERT_EQ(std::ranges::distance(values[0].users()), 1);
  EXPECT_EQ(&*values[0].users().begin(), &uses[0]);
}
TEST(CloneLifetime, WorkflowCopiesSurviveEitherDestructionOrder) {
  Context ctx;
  for (bool originalFirst : {true, false}) {
    auto original = std::make_unique<Workflow>(ctx);
    WorkflowBuilder builder{*original, original->end()};
    auto &source =
        builder.create<Constant<IntegerScalarTy>>(1)->results().front();
    builder.create<BareNode>(&source);
    auto copy = std::make_unique<Workflow>(*original);
    if (originalFirst) {
      original.reset();
      EXPECT_FALSE(verifyWorkflow(*copy));
    } else {
      copy.reset();
      EXPECT_FALSE(verifyWorkflow(*original));
    }
  }
}
} // namespace
} // namespace imvk::graph
