#include <imvk/utils/ImageSupport.hpp>

int main() {
  return imvk::utils::imageTypeForExtents({8, 4, 1}) == VK_IMAGE_TYPE_2D &&
                 imvk::utils::supportedImageFormat(VK_FORMAT_R8G8B8A8_UNORM) &&
                 !imvk::utils::supportedImageFormat(VK_FORMAT_UNDEFINED)
             ? 0
             : 1;
}
