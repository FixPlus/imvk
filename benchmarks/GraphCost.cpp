#include <chrono>
#include <imvk/graph/Nodes.hpp>
#include <iostream>
#include <ranges>

using Clock = std::chrono::steady_clock;
namespace g = imvk::graph;
int main() {
  std::cout << "branches,nodes,build_us,compile_us,chains\n";
  for (unsigned branches : {8u, 32u, 128u, 512u}) {
    double build = 0, compile = 0;
    size_t nodes = 0, chains = 0;
    for (unsigned sample = 0; sample != 5; ++sample) {
      auto start = Clock::now();
      g::Context context;
      g::Workflow source{context};
      g::WorkflowBuilder builder{source, source.end()};
      auto &extent =
          builder.create<g::Constant<g::ExtentsTy>>(VkExtent3D{128, 128, 1})
              ->results()
              .front();
      auto &halfExtent =
          builder.create<g::Constant<g::ExtentsTy>>(VkExtent3D{64, 64, 1})
              ->results()
              .front();
      auto &format =
          builder.create<g::Constant<g::FormatTy>>(VK_FORMAT_R8_UNORM)
              ->results()
              .front();
      auto &converted =
          builder.create<g::Constant<g::FormatTy>>(VK_FORMAT_R16_UNORM)
              ->results()
              .front();
      auto &one =
          builder.create<g::Constant<g::IntegerScalarTy>>(1)->results().front();
      for (unsigned i = 0; i != branches; ++i) {
        auto &image = builder.create<g::MakeImage>(extent, format, one, one)
                          ->results()
                          .front();
        auto &destination =
            builder.create<g::MakeImage>(extent, format, one, one)
                ->results()
                .front();
        auto &copy = builder.create<g::Copy<g::ImageTy>>(image, destination)
                         ->results()
                         .front();
        builder.create<g::ConvertResizeImage>(copy, halfExtent, converted);
        builder.create<g::ResizeImage>(image, halfExtent);
      }
      auto built = Clock::now();
      g::CompiledWorkflow plan{source};
      auto compiled = Clock::now();
      nodes = std::ranges::distance(source);
      chains = plan.imageChains().size();
      build += std::chrono::duration<double, std::micro>(built - start).count();
      compile +=
          std::chrono::duration<double, std::micro>(compiled - built).count();
    }
    std::cout << branches << ',' << nodes << ',' << build / 5 << ','
              << compile / 5 << ',' << chains << '\n';
  }
}
