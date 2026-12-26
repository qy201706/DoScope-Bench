#include <cstdint>
#include <algorithm>

// Both paths share layout, masking, bias, pooling and output. Dense performs the
// original embedding multiplications; EWP reads the frozen preprojection table.
extern "C" int doscope_project_pool(
    int ewp, const int64_t* words, int spans, int length, int vocabulary,
    const float* embedding, const float* kernels, const float* table,
    const float* bias, int width, float* output, int stride, int out_offset) {
  for (int span = 0; span < spans; ++span) {
    float pooled[32] = {};
    for (int position = 0; position < length; ++position) {
      const int64_t center = words[span * length + position];
      if (center < 0 || center >= vocabulary) return -1;
      if (center == 0) continue;  // Same valid-position mask, not evidence pruning.
      alignas(64) float value[32];
      for (int channel = 0; channel < 32; ++channel) value[channel] = bias[channel];
      for (int offset = 0; offset < width; ++offset) {
        const int at = position + offset - width / 2;
        const int64_t token = (at < 0 || at >= length) ? 0 : words[span * length + at];
        if (token < 0 || token >= vocabulary) return -1;
        if (ewp) {
          const float* projected = table + (static_cast<int64_t>(offset) * vocabulary + token) * 32;
          for (int channel = 0; channel < 32; ++channel) value[channel] += projected[channel];
        } else {
          const float* word = embedding + token * 48;
          const float* kernel = kernels + offset * 48 * 32;
          for (int dimension = 0; dimension < 48; ++dimension) {
            const float scalar = word[dimension];
            for (int channel = 0; channel < 32; ++channel)
              value[channel] += scalar * kernel[dimension * 32 + channel];
          }
        }
      }
      for (int channel = 0; channel < 32; ++channel)
        pooled[channel] = std::max(pooled[channel], value[channel]);
    }
    for (int channel = 0; channel < 32; ++channel)
      output[span * stride + out_offset + channel] = pooled[channel];
  }
  return 0;
}
