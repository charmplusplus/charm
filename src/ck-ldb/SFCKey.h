#ifndef SFC_KEY_H
#define SFC_KEY_H

// Keys on a space-filling curve for positions in up to three dimensions.
//
// The curve runs over the axes along which the positions vary (3, 2 or 1),
// in a cube of 2^21 cells per axis with three such axes and 2^31 with one or
// two, the same scale on every axis (the largest extent), so that a key fits
// in 64 bits. The Hilbert index comes from Skilling's transform (J. Skilling,
// "Programming the Hilbert curve", AIP Conf. Proc. 707, 2004), the Morton
// index from interleaving the bits.
//
// Plain C++ without the runtime, so that the load-balancing simulator
// (tests/charm++/load_balancing/lbsim) can use the same code as SFCLB.
// doc/internals/sfc-lb.md describes how SFCLB uses it.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sfckey {

// n coordinates of b bits each to the transposed Hilbert index, in place.
inline void axesToTranspose(uint32_t* X, int b, int n)
{
  const uint32_t M = 1u << (b - 1);
  for (uint32_t Q = M; Q > 1; Q >>= 1)
  {
    const uint32_t P = Q - 1;
    for (int i = 0; i < n; i++)
    {
      if (X[i] & Q)
        X[0] ^= P;
      else
      {
        const uint32_t t = (X[0] ^ X[i]) & P;
        X[0] ^= t;
        X[i] ^= t;
      }
    }
  }
  for (int i = 1; i < n; i++) X[i] ^= X[i - 1];
  uint32_t t = 0;
  for (uint32_t Q = M; Q > 1; Q >>= 1)
    if (X[n - 1] & Q) t ^= Q - 1;
  for (int i = 0; i < n; i++) X[i] ^= t;
}

// The bits of X[0] .. X[n-1] interleaved, from the most significant.
inline uint64_t interleave(const uint32_t* X, int b, int n)
{
  uint64_t key = 0;
  for (int j = b - 1; j >= 0; j--)
    for (int i = 0; i < n; i++) key = (key << 1) | ((X[i] >> j) & 1u);
  return key;
}

// The cube the keys are taken in, from the bounding box of every position.
struct Frame
{
  int n = 0;  // axes along which the positions vary
  int axes[3] = {0, 0, 0};
  int bits = 0;  // per axis
  double lo[3] = {0.0, 0.0, 0.0};
  double span = 0.0;  // the largest extent

  Frame() = default;
  Frame(const double boxLo[3], const double boxHi[3])
  {
    span = 0.0;
    for (int a = 0; a < 3; a++)
    {
      lo[a] = boxLo[a];
      span = std::max(span, boxHi[a] - boxLo[a]);
      if (boxHi[a] > boxLo[a]) axes[n++] = a;
    }
    bits = n == 3 ? 21 : 31;
  }

  // Every position gets key 0 when none varies.
  uint64_t key(const double pos[3], bool hilbert = true) const
  {
    if (n == 0) return 0;
    const double cells = (double)(1u << bits);
    uint32_t X[3] = {0, 0, 0};
    for (int c = 0; c < n; c++)
    {
      const double q = (pos[axes[c]] - lo[axes[c]]) / span * cells;
      X[c] = (uint32_t)std::min(cells - 1, std::max(0.0, std::floor(q)));
    }
    if (hilbert && n > 1) axesToTranspose(X, bits, n);
    return interleave(X, bits, n);
  }
};

}  // namespace sfckey

#endif
