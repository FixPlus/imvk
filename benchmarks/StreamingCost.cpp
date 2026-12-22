#include <algorithm>
#include <array>
#include <chrono>
#include <imvk/copy/Engine.hpp>
#include <iostream>
#include <vector>
#include <vkw/Buffer.hpp>

using Buffer = vkw::Buffer<uint32_t>;
struct Upload final : imvk::CopyEngine::Workload {
  std::shared_ptr<Buffer> source, destination;
  Upload(std::shared_ptr<Buffer> source, std::shared_ptr<Buffer> destination)
      : source(std::move(source)), destination(std::move(destination)) {}
  void record(vkw::TransferPassRecorder &commands) const override {
    commands.copyBufferToBuffer(
        *source, *destination,
        std::array{VkBufferCopy{0, 0, source->size() * sizeof(uint32_t)}});
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = *destination;
    barrier.size = VK_WHOLE_SIZE;
    commands.bufferMemoryBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT,
                                 std::array{barrier});
  }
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
  imvk::CopyEngine engine{context, {}};
  std::cout
      << "bytes,outstanding,submissions,submit_us,completion_us,total_us\n";
  for (size_t bytes : {4096u, 262144u, 4194304u}) {
    auto allocate = [&] {
      return std::make_shared<Buffer>(
          *allocator, bytes / 4,
          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          vkw::AllocationCreateInfo{.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                    .usage = VMA_MEMORY_USAGE_CPU_ONLY});
    };
    auto source = allocate();
    std::ranges::fill(source->mapped(), 73u);
    source->flush();
    for (unsigned outstanding : {1u, 4u, 16u}) {
      std::vector<std::shared_ptr<Buffer>> destinations;
      for (unsigned i = 0; i < outstanding; ++i)
        destinations.push_back(allocate());
      // Warm up outside the measured interval.
      engine.copy(std::make_unique<Upload>(source, destinations.front())).get();
      double submitted = 0, completed = 0;
      constexpr unsigned batches = 16;
      for (unsigned batch = 0; batch < batches; ++batch) {
        std::vector<std::future<void>> futures;
        futures.reserve(outstanding);
        auto start = std::chrono::steady_clock::now();
        for (auto &destination : destinations)
          futures.emplace_back(
              engine.copy(std::make_unique<Upload>(source, destination)));
        auto endSubmit = std::chrono::steady_clock::now();
        for (auto &future : futures)
          future.get();
        auto end = std::chrono::steady_clock::now();
        submitted +=
            std::chrono::duration<double, std::micro>(endSubmit - start)
                .count();
        completed +=
            std::chrono::duration<double, std::micro>(end - endSubmit).count();
      }
      for (auto &destination : destinations) {
        destination->invalidate();
        if (!std::ranges::all_of(destination->mapped(),
                                 [](auto word) { return word == 73; }))
          throw std::runtime_error("Streaming readback mismatch");
      }
      auto count = batches * outstanding;
      std::cout << bytes << ',' << outstanding << ',' << count << ','
                << submitted / count << ',' << completed / count << ','
                << (submitted + completed) / count << '\n';
    }
  }
}
