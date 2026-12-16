// Free functions of the collective patterns; PatBlock is in patterns.h.
#include <cstring>
#include <vector>

#include "commbench.h"

const char *const kPatternName[3] = {"lat", "halo3d", "transpose"};
const char *const kPatMethodName[PM_COUNT] = {"marshal", "region", "region.alloc"};

void haloGrid(int n, int g[3]) {
  int best = -1;
  g[0] = n, g[1] = 1, g[2] = 1;
  for (int z = 1; z * z * z <= n; z++) {
    if (n % z) continue;
    for (int y = z; y * y <= n / z; y++) {
      if ((n / z) % y) continue;
      int x = n / z / y;
      int surface = x * y + y * z + x * z;
      if (best < 0 || surface < best) best = surface, g[0] = x, g[1] = y, g[2] = z;
    }
  }
}

std::vector<int> patPartners(int pattern, int i, int n, const int g[3]) {
  std::vector<int> d;
  if (pattern == P_TRANSPOSE) {
    for (int j = 0; j < n; j++) d.push_back(j);
    return d;
  }
  int c[3] = {i % g[0], (i / g[0]) % g[1], i / (g[0] * g[1])};
  for (int dim = 0; dim < 3; dim++)
    for (int sgn = +1; sgn >= -1; sgn -= 2) {
      int e[3] = {c[0], c[1], c[2]};
      e[dim] = ((e[dim] + sgn) % g[dim] + g[dim]) % g[dim];
      d.push_back(e[0] + g[0] * (e[1] + g[1] * e[2]));
    }
  return d;
}

