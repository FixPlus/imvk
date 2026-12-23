#pragma once

#include "../Test.hpp"

#include "imvk/base/Context.hpp"
#include <algorithm>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vkw/Validation.hpp>

namespace imvk::test {
// Opt-in tests require a Vulkan loader, device and validation layer. Missing
// prerequisites fail this lane rather than silently claiming GPU validation.
class VulkanTest : public ::testing::Test {
protected:
  struct DeviceState {
    explicit DeviceState(bool requestTransferFamilies = false,
                         bool requestDynamicRendering = false)
        : requestTransferFamilies(requestTransferFamilies),
          requestDynamicRendering(requestDynamicRendering) {}
    const bool requestTransferFamilies;
    const bool requestDynamicRendering;
    // Some ICDs also emit the deliberately injected allocation error through
    // debug utils. Accept only that exact error during the fault scope.
    std::atomic<bool> expectHostAllocationFailure{false};
    vkw::Library library{nullptr};
    vkw::Instance instance{library, [] {
                             vkw::InstanceCreateInfo ci;
                             ci.apiVersion = {1, 3, 0};
                             ci.requestLayer(vkw::layer::KHRONOS_validation);
                             ci.requestExtension(vkw::ext::EXT_debug_utils);
                             return ci;
                           }()};
    vkw::debug::Validation validation{
        instance, [this](auto severity, auto, const auto &message) {
          if (expectHostAllocationFailure.load() &&
              std::string_view{message.what}.find(
                  "VK_ERROR_OUT_OF_HOST_MEMORY") != std::string_view::npos)
            return;
          if (severity >= vkw::debug::MsgSeverity::Warning)
            ADD_FAILURE() << message.name << ": " << message.what;
        }};
    vkw::Device device{
        instance, [&] {
          auto devices = vkw::PhysicalDevice::enumerate(instance);
          for (auto &physical : devices) {
            if (physical.supportedApiVersion() < vkw::ApiVersion{1, 3, 0})
              continue;
            auto queues = physical.queueFamilies();
            auto found = std::ranges::find_if(queues, [](auto &q) {
              return q.graphics() && q.transfer() && q.compute();
            });
            if (found == queues.end())
              continue;
            physical.requestApiVersion({1, 3, 0});
            if (requestDynamicRendering) {
              if (!physical.isFeatureSupported(
                      vkw::PhysicalDevice::feature_v13::dynamicRendering))
                continue;
              physical.enableFeature(
                  vkw::PhysicalDevice::feature_v13::dynamicRendering);
            }
            found->requestQueue();
            if (requestTransferFamilies)
              for (auto &queue : queues)
                if (&queue != &*found && queue.transfer())
                  queue.requestQueue();
            return std::move(physical);
          }
          throw std::runtime_error(
              "GPU tests require a Vulkan 1.3 graphics/compute/transfer queue");
        }()};
    std::unique_ptr<vkw::DeviceAllocator> allocator =
        vkw::DeviceAllocator::createDefault(device);
    imvk::Context context{device, *allocator, {}};
  };
  void SetUp() override { state = std::make_unique<DeviceState>(); }
  void TearDown() override { state.reset(); }
  std::unique_ptr<DeviceState> state;
};
} // namespace imvk::test
