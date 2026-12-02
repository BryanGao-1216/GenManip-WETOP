// Evaluate projected contours with ViSP moving edges in a process isolated from Isaac's OpenCV.
#include <visp3/core/vpImage.h>
#include <visp3/me/vpMe.h>
#include <visp3/me/vpMeSite.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static void read_bytes(void *dest, size_t size) {
  if (std::fread(dest, 1, size, stdin) != size) std::exit(2);
}

int main() {
  vpMe moving_edges;
  moving_edges.setMaskSize(5);
  moving_edges.setThreshold(700);
  std::array<std::uint32_t, 5> header;
  while (std::fread(header.data(), sizeof(header), 1, stdin) == 1) {
    const auto [height, width, count, range, version] = header;
    if (version != 1 || !height || !width || height > 4096 || width > 4096 ||
        count > 8192 || range > 12) return 2;
    vpImage<unsigned char> gray(height, width);
    read_bytes(gray.bitmap, static_cast<size_t>(height) * width);
    moving_edges.setRange(range);
    for (unsigned int i = 0; i < count; ++i) {
      std::array<float, 3> sample;
      read_bytes(sample.data(), sizeof(sample));
      vpMeSite edge;
      edge.init(sample[1], sample[0], sample[2]);
      edge.track(gray, &moving_edges, false);
      const std::array<float, 3> result = {
        static_cast<float>(edge.get_jfloat()), static_cast<float>(edge.get_ifloat()),
        static_cast<float>(edge.getState() == vpMeSite::NO_SUPPRESSION)
      };
      if (std::fwrite(result.data(), sizeof(result), 1, stdout) != 1) return 3;
    }
  }
  return std::ferror(stdin) ? 2 : 0;
}
