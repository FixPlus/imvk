#include <imvk/base/Context.hpp>

int main() {
  auto volatile allocateQueue = &imvk::Context::allocateQueue;
  return allocateQueue ? 0 : 1;
}
