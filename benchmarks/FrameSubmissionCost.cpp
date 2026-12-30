#include <algorithm>
#include <array>
#include <chrono>
#include <imvk/base/EngineBase.hpp>
#include <iostream>
#include <vector>
#include <vkw/Buffer.hpp>

class BatchEngine final : public imvk::FramedEngine {
public:
  BatchEngine(imvk::Context &context)
      : FramedEngine(context, {.transfer = true}, 2) {}

private:
  void postSubmit(const imvk::Frame &) override {}
};
int main() {
  vkw::Library library{nullptr};
  vkw::Instance instance{library, [] {
                           vkw::InstanceCreateInfo ci;
                           ci.apiVersion = {1, 3, 0};
                           return ci;
                         }()};
  vkw::Device device{
      instance, [&] {
        for (auto &physical : vkw::PhysicalDevice::enumerate(instance)) {
          if (physical.supportedApiVersion() < vkw::ApiVersion{1, 3, 0})
            continue;
          auto queues = physical.queueFamilies();
          auto queue = std::ranges::find_if(queues, [](auto &q) {
            return q.graphics() && q.compute() && q.transfer();
          });
          if (queue == queues.end())
            continue;
          physical.requestApiVersion({1, 3, 0});
          queue->requestQueue();
          return std::move(physical);
        }
        throw std::runtime_error(
            "Streaming benchmark requires a Vulkan 1.3 queue");
      }()};
  const auto &properties = device.physicalDevice().properties();
  std::cerr << "device=" << properties.deviceName
            << ", vendor=" << properties.vendorID
            << ", driverVersion=" << properties.driverVersion << '\n';
  auto allocator = vkw::DeviceAllocator::createDefault(device);
  imvk::Context context{device, *allocator, {}};
  BatchEngine engine{context};
  using Clock = std::chrono::steady_clock;
  using Buffer = vkw::Buffer<uint32_t>;
  std::cout << "bytes,batches,host_continuation,submit_us,wait_us,total_us\n";
  for (size_t bytes : {4096u, 262144u, 4194304u}) {
    auto allocate = [&] {
      return Buffer(
          *allocator, bytes / 4,
          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          vkw::AllocationCreateInfo{.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                    .usage = VMA_MEMORY_USAGE_CPU_ONLY});
    };
    auto source = allocate(), destination = allocate();
    std::ranges::fill(source.mapped(), 73u);
    source.flush();
    for (unsigned batches : {1u, 4u, 16u}) {
      std::vector<vkw::PrimaryCommandBuffer> commands;
      commands.reserve(batches);
      for (unsigned i = 0; i != batches; ++i)
        commands.emplace_back(engine.commandPool());
      boost::scope::scope_exit complete{[&]() noexcept { engine.flush(); }};
      for (bool host : {false, true}) {
        double submitUs = 0, waitUs = 0, totalUs = 0;
        for (unsigned sample = 0; sample != 18; ++sample) {
          double submitted = 0, waited = 0;
          auto start = Clock::now();
          engine.submitFrame(
              [&](const imvk::Frame &frame) -> std::optional<vkw::SubmitInfo> {
                for (unsigned batch = 0; batch != batches; ++batch) {
                  auto offset = bytes * batch / batches;
                  auto size = bytes / batches;
                  {
                    vkw::BufferRecorder recorder{
                        commands[batch],
                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
                    auto transfer = recorder.beginTransferPass();
                    transfer.copyBufferToBuffer(
                        source, destination,
                        std::array{VkBufferCopy{offset, offset, size}});
                    VkBufferMemoryBarrier barrier{};
                    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
                        VK_QUEUE_FAMILY_IGNORED;
                    barrier.buffer = destination;
                    barrier.offset = offset;
                    barrier.size = size;
                    transfer.bufferMemoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_HOST_BIT,
                                                 std::array{barrier});
                  }
                  vkw::SubmitInfo info;
                  info.addCommands(commands[batch]);
                  auto before = Clock::now();
                  auto token = frame.submit(std::move(info));
                  submitted += std::chrono::duration<double, std::micro>(
                                   Clock::now() - before)
                                   .count();
                  if (host) {
                    before = Clock::now();
                    frame.wait(token);
                    waited += std::chrono::duration<double, std::micro>(
                                  Clock::now() - before)
                                  .count();
                    destination.invalidate();
                    if (destination.mapped()[offset / 4] != 73u)
                      throw std::runtime_error("frame readback mismatch");
                    if (batch + 1 < batches) {
                      source.mapped()[(offset + size) / 4] =
                          destination.mapped()[offset / 4];
                      source.flush();
                    }
                  }
                }
                return std::nullopt;
              });
          auto before = Clock::now();
          engine.flush();
          waited +=
              std::chrono::duration<double, std::micro>(Clock::now() - before)
                  .count();
          if (sample >= 2) {
            submitUs += submitted;
            waitUs += waited;
            totalUs +=
                std::chrono::duration<double, std::micro>(Clock::now() - start)
                    .count();
          }
        }
        destination.invalidate();
        if (!std::ranges::all_of(destination.mapped(),
                                 [](auto x) { return x == 73u; }))
          throw std::runtime_error("frame batch copy mismatch");
        std::cout << bytes << ',' << batches << ',' << host << ','
                  << submitUs / 16 << ',' << waitUs / 16 << ',' << totalUs / 16
                  << '\n';
      }
    }
  }
}
