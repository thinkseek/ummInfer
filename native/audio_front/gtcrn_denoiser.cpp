// SPDX-License-Identifier: Apache-2.0
// Pure C++20 strictly-causal streaming GTCRN DNS3 16 kHz speech enhancement.
#include "gtcrn_denoiser.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kaldi_fbank.hpp"
#include "safetensors_f32.hpp"

namespace umminfer::audio_front {
namespace {

inline float sigmoidf_fast(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

// Single-step GRU matching PyTorch nn.GRU gate order [r, z, n].
struct GruCell {
  int in_dim = 0;
  int hid_dim = 0;
  std::vector<float> w_ih;  // [3*H, I]
  std::vector<float> w_hh;  // [3*H, H]
  std::vector<float> b_ih;  // [3*H]
  std::vector<float> b_hh;  // [3*H]

  void load(const SafetensorsF32& st, const std::string& prefix,
            const std::string& suffix = "_l0") {
    const auto& wi = st.at(prefix + ".weight_ih" + suffix);
    const auto& wh = st.at(prefix + ".weight_hh" + suffix);
    const auto& bi = st.at(prefix + ".bias_ih" + suffix);
    const auto& bh = st.at(prefix + ".bias_hh" + suffix);
    hid_dim = static_cast<int>(wi.shape[0] / 3);
    in_dim = static_cast<int>(wi.shape[1]);
    w_ih = wi.data;
    w_hh = wh.data;
    b_ih = bi.data;
    b_hh = bh.data;
  }

  void step(const float* x, float* h) const {
    float gi[48];
    float gh[48];
    const int H = hid_dim;
    const int I = in_dim;
    const int H3 = 3 * H;
    for (int r = 0; r < H3; ++r) {
      float si = b_ih[r];
      const float* wir = w_ih.data() + static_cast<size_t>(r) * I;
      for (int c = 0; c < I; ++c) si += wir[c] * x[c];
      gi[r] = si;

      float sh = b_hh[r];
      const float* whr = w_hh.data() + static_cast<size_t>(r) * H;
      for (int c = 0; c < H; ++c) sh += whr[c] * h[c];
      gh[r] = sh;
    }
    for (int k = 0; k < H; ++k) {
      const float r_gate = sigmoidf_fast(gi[k] + gh[k]);
      const float z_gate = sigmoidf_fast(gi[H + k] + gh[H + k]);
      const float n_gate = std::tanh(gi[2 * H + k] + r_gate * gh[2 * H + k]);
      h[k] = (1.0f - z_gate) * n_gate + z_gate * h[k];
    }
  }
};

// Fold BatchNorm2d (eps=1e-5) into Conv2d or ConvTranspose2d weights & biases.
struct FoldedConv2d {
  int c_in = 0;
  int c_out = 0;
  int kt = 1;
  int kf = 1;
  int groups = 1;
  bool is_deconv = false;
  std::vector<float> w;
  std::vector<float> b;
  float prelu = 0.0f;
  bool has_prelu = false;
  bool use_tanh = false;

  void load(const SafetensorsF32& st, const std::string& conv_key,
            const std::string& bn_key, const std::string& act_key,
            int g, bool deconv, bool tanh_act) {
    groups = g;
    is_deconv = deconv;
    use_tanh = tanh_act;
    const auto& cw = st.at(conv_key + ".weight");
    const auto& cb = st.at(conv_key + ".bias");
    const auto& bw = st.at(bn_key + ".weight");
    const auto& bb = st.at(bn_key + ".bias");
    const auto& bm = st.at(bn_key + ".running_mean");
    const auto& bv = st.at(bn_key + ".running_var");

    kt = static_cast<int>(cw.shape[2]);
    kf = static_cast<int>(cw.shape[3]);
    if (!deconv) {
      c_out = static_cast<int>(cw.shape[0]);
      c_in = static_cast<int>(cw.shape[1]) * groups;
    } else {
      c_in = static_cast<int>(cw.shape[0]);
      c_out = static_cast<int>(cw.shape[1]) * groups;
    }

    std::vector<float> scale(static_cast<size_t>(c_out));
    b.resize(static_cast<size_t>(c_out));
    for (int co = 0; co < c_out; ++co) {
      scale[co] = bw.data[co] / std::sqrt(bv.data[co] + 1e-5f);
      b[co] = (cb.data[co] - bm.data[co]) * scale[co] + bb.data[co];
    }

    w = cw.data;
    if (!deconv) {
      const size_t stride_co =
          static_cast<size_t>(cw.shape[1]) * kt * kf;
      for (int co = 0; co < c_out; ++co) {
        const float s = scale[co];
        float* ptr = w.data() + static_cast<size_t>(co) * stride_co;
        for (size_t i = 0; i < stride_co; ++i) ptr[i] *= s;
      }
    } else {
      const int cin_per_g = c_in / groups;
      const int cout_per_g = c_out / groups;
      const size_t stride_o = static_cast<size_t>(kt) * kf;
      const size_t stride_ci = static_cast<size_t>(cout_per_g) * stride_o;
      for (int ci = 0; ci < c_in; ++ci) {
        const int gi = ci / cin_per_g;
        for (int ol = 0; ol < cout_per_g; ++ol) {
          const int co = gi * cout_per_g + ol;
          const float s = scale[co];
          float* ptr = w.data() + static_cast<size_t>(ci) * stride_ci +
                       static_cast<size_t>(ol) * stride_o;
          for (size_t i = 0; i < stride_o; ++i) ptr[i] *= s;
        }
      }
    }

    if (!act_key.empty() && st.has(act_key + ".weight")) {
      prelu = st.at(act_key + ".weight").data[0];
      has_prelu = true;
    } else {
      has_prelu = false;
    }
  }

  inline float activate(float v) const {
    if (use_tanh) return std::tanh(v);
    if (has_prelu) return v >= 0.0f ? v : prelu * v;
    return v;
  }
};

struct GtConvBlockRuntime {
  static constexpr int kF = 33;
  int dilation_t = 1;
  bool is_deconv = false;
  FoldedConv2d point1;  // 24 -> 16 (1x1)
  FoldedConv2d depth;   // 16 -> 16 (3x3, groups=16)
  FoldedConv2d point2;  // 16 -> 8 (1x1)
  GruCell tra_gru;      // 8 -> 16
  std::vector<float> tra_fc_w;  // [8, 16]
  std::vector<float> tra_fc_b;  // [8]

  // Causal temporal ring buffer for depth_conv input: ring_len = 2*dilation_t + 1.
  int ring_len = 0;
  int ring_pos = 0;
  std::vector<float> ring;  // [ring_len, 16, 33]
  std::array<float, 16> tra_h{};

  void load(const SafetensorsF32& st, const std::string& prefix, int d_t,
            bool deconv) {
    dilation_t = d_t;
    is_deconv = deconv;
    point1.load(st, prefix + ".point_conv1", prefix + ".point_bn1",
                prefix + ".point_act", 1, deconv, false);
    depth.load(st, prefix + ".depth_conv", prefix + ".depth_bn",
               prefix + ".depth_act", 16, deconv, false);
    point2.load(st, prefix + ".point_conv2", prefix + ".point_bn2", "", 1,
                deconv, false);
    tra_gru.load(st, prefix + ".tra.att_gru");
    tra_fc_w = st.at(prefix + ".tra.att_fc.weight").data;
    tra_fc_b = st.at(prefix + ".tra.att_fc.bias").data;
    ring_len = 2 * dilation_t + 1;
    ring.assign(static_cast<size_t>(ring_len) * 16 * kF, 0.0f);
    reset();
  }

  void reset() {
    std::fill(ring.begin(), ring.end(), 0.0f);
    ring_pos = 0;
    tra_h.fill(0.0f);
  }

  // Input/output: x [16, 33] in [c * 33 + f] layout.
  void step(const float* x_in, float* x_out) {
    // 1. Split x1 = ch[0..7], x2 = ch[8..15]; SFE(3) on x1 -> sfe [24, 33].
    float sfe[24 * kF];
    for (int c = 0; c < 8; ++c) {
      const float* src = x_in + c * kF;
      float* dst0 = sfe + (c * 3 + 0) * kF;
      float* dst1 = sfe + (c * 3 + 1) * kF;
      float* dst2 = sfe + (c * 3 + 2) * kF;
      for (int f = 0; f < kF; ++f) {
        dst0[f] = (f > 0) ? src[f - 1] : 0.0f;
        dst1[f] = src[f];
        dst2[f] = (f + 1 < kF) ? src[f + 1] : 0.0f;
      }
    }

    // 2. point_conv1 (24 -> 16, 1x1) + PReLU -> store into ring[ring_pos].
    float* cur_frame = ring.data() + static_cast<size_t>(ring_pos) * 16 * kF;
    for (int co = 0; co < 16; ++co) {
      float* dst = cur_frame + co * kF;
      const float bias = point1.b[co];
      for (int f = 0; f < kF; ++f) {
        float acc = bias;
        if (!is_deconv) {
          const float* wrow = point1.w.data() + co * 24;
          for (int ci = 0; ci < 24; ++ci) acc += wrow[ci] * sfe[ci * kF + f];
        } else {
          // ConvTranspose2d 1x1 weight layout is [c_in, c_out, 1, 1] = [24, 16].
          for (int ci = 0; ci < 24; ++ci) {
            acc += point1.w[ci * 16 + co] * sfe[ci * kF + f];
          }
        }
        dst[f] = point1.activate(acc);
      }
    }

    // 3. Causal depthwise conv (16, 3x3, dilation=(d_t, 1), pad_f=1) + PReLU.
    // Past frame indices in ring buffer: lag 0 -> ring_pos, lag d -> (ring_pos - d),
    // lag 2*d -> (ring_pos - 2*d).
    const int idx0 = ring_pos;
    const int idx1 = (ring_pos + ring_len - dilation_t) % ring_len;
    const int idx2 = (ring_pos + ring_len - 2 * dilation_t) % ring_len;
    // Conv2d: kt=0 -> oldest (idx2), kt=1 -> idx1, kt=2 -> newest (idx0);
    //         kf=0 -> f-1, kf=1 -> f, kf=2 -> f+1.
    // Deconv: kt=0 -> newest (idx0), kt=1 -> idx1, kt=2 -> oldest (idx2);
    //         kf=0 -> f+1, kf=1 -> f, kf=2 -> f-1.
    const int t_frames[3] = {
        is_deconv ? idx0 : idx2,
        idx1,
        is_deconv ? idx2 : idx0,
    };
    const int f_deltas[3] = {is_deconv ? 1 : -1, 0, is_deconv ? -1 : 1};

    float d_out[16 * kF];
    for (int c = 0; c < 16; ++c) {
      const float* wc = depth.w.data() + c * 9;
      const float bias = depth.b[c];
      const float* src_t[3] = {
          ring.data() + static_cast<size_t>(t_frames[0]) * 16 * kF + c * kF,
          ring.data() + static_cast<size_t>(t_frames[1]) * 16 * kF + c * kF,
          ring.data() + static_cast<size_t>(t_frames[2]) * 16 * kF + c * kF,
      };
      float* dst = d_out + c * kF;
      for (int f = 0; f < kF; ++f) {
        float acc = bias;
        for (int kt = 0; kt < 3; ++kt) {
          for (int kf = 0; kf < 3; ++kf) {
            const int fi = f + f_deltas[kf];
            if (fi >= 0 && fi < kF) {
              acc += src_t[kt][fi] * wc[kt * 3 + kf];
            }
          }
        }
        dst[f] = depth.activate(acc);
      }
    }
    ring_pos = (ring_pos + 1) % ring_len;

    // 4. point_conv2 (16 -> 8, 1x1, no act).
    float h1[8 * kF];
    for (int co = 0; co < 8; ++co) {
      float* dst = h1 + co * kF;
      const float bias = point2.b[co];
      for (int f = 0; f < kF; ++f) {
        float acc = bias;
        if (!is_deconv) {
          const float* wrow = point2.w.data() + co * 16;
          for (int ci = 0; ci < 16; ++ci) acc += wrow[ci] * d_out[ci * kF + f];
        } else {
          for (int ci = 0; ci < 16; ++ci) {
            acc += point2.w[ci * 8 + co] * d_out[ci * kF + f];
          }
        }
        dst[f] = acc;
      }
    }

    // 5. TRA: zt[c] = mean_f(h1[c, f]^2) -> GRU(8->16) -> Linear(16->8) -> sigmoid.
    float zt[8];
    constexpr float kInvF = 1.0f / static_cast<float>(kF);
    for (int c = 0; c < 8; ++c) {
      float s = 0.0f;
      const float* row = h1 + c * kF;
      for (int f = 0; f < kF; ++f) s += row[f] * row[f];
      zt[c] = s * kInvF;
    }
    tra_gru.step(zt, tra_h.data());
    for (int c = 0; c < 8; ++c) {
      float g = tra_fc_b[c];
      const float* wrow = tra_fc_w.data() + c * 16;
      for (int k = 0; k < 16; ++k) g += wrow[k] * tra_h[k];
      const float att = sigmoidf_fast(g);
      float* row = h1 + c * kF;
      for (int f = 0; f < kF; ++f) row[f] *= att;
    }

    // 6. Channel shuffle(h1[0..7], x2[8..15]) -> interleaved [h1[0], x2[0], ...].
    for (int c = 0; c < 8; ++c) {
      std::memcpy(x_out + (2 * c) * kF, h1 + c * kF, kF * sizeof(float));
      std::memcpy(x_out + (2 * c + 1) * kF, x_in + (8 + c) * kF,
                  kF * sizeof(float));
    }
  }
};

struct DpgrnnRuntime {
  static constexpr int kF = 33;
  static constexpr int kC = 16;

  // Intra-RNN: 2-group BiGRU (in=8, hid=4 per dir -> 8 out per group -> 16 total)
  GruCell intra_r1_fwd, intra_r1_bwd;
  GruCell intra_r2_fwd, intra_r2_bwd;
  std::vector<float> intra_fc_w, intra_fc_b;
  std::vector<float> intra_ln_w, intra_ln_b;  // [33 * 16]

  // Inter-RNN: 2-group UniGRU (in=8, hid=8 per group -> 16 total), stateful over T
  GruCell inter_r1, inter_r2;
  std::vector<float> inter_fc_w, inter_fc_b;
  std::vector<float> inter_ln_w, inter_ln_b;  // [33 * 16]
  std::array<float, kF * kC> inter_h{};

  void load(const SafetensorsF32& st, const std::string& prefix) {
    intra_r1_fwd.load(st, prefix + ".intra_rnn.rnn1", "_l0");
    intra_r1_bwd.load(st, prefix + ".intra_rnn.rnn1", "_l0_reverse");
    intra_r2_fwd.load(st, prefix + ".intra_rnn.rnn2", "_l0");
    intra_r2_bwd.load(st, prefix + ".intra_rnn.rnn2", "_l0_reverse");
    intra_fc_w = st.at(prefix + ".intra_fc.weight").data;
    intra_fc_b = st.at(prefix + ".intra_fc.bias").data;
    intra_ln_w = st.at(prefix + ".intra_ln.weight").data;
    intra_ln_b = st.at(prefix + ".intra_ln.bias").data;

    inter_r1.load(st, prefix + ".inter_rnn.rnn1", "_l0");
    inter_r2.load(st, prefix + ".inter_rnn.rnn2", "_l0");
    inter_fc_w = st.at(prefix + ".inter_fc.weight").data;
    inter_fc_b = st.at(prefix + ".inter_fc.bias").data;
    inter_ln_w = st.at(prefix + ".inter_ln.weight").data;
    inter_ln_b = st.at(prefix + ".inter_ln.bias").data;
    reset();
  }

  void reset() { inter_h.fill(0.0f); }

  static void layer_norm_528(float* x_fc, const std::vector<float>& w,
                             const std::vector<float>& b) {
    constexpr int N = kF * kC;
    double mean = 0.0;
    for (int i = 0; i < N; ++i) mean += x_fc[i];
    mean /= static_cast<double>(N);
    double var = 0.0;
    for (int i = 0; i < N; ++i) {
      const double d = x_fc[i] - mean;
      var += d * d;
    }
    const float inv_std =
        static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(N) + 1e-8));
    const float mu = static_cast<float>(mean);
    for (int i = 0; i < N; ++i) {
      x_fc[i] = (x_fc[i] - mu) * inv_std * w[i] + b[i];
    }
  }

  // In-place on x_cf [16, 33] ([c * 33 + f]).
  void step(float* x_cf) {
    // Transpose [C, F] -> [F, C].
    float x_fc[kF * kC];
    for (int f = 0; f < kF; ++f) {
      for (int c = 0; c < kC; ++c) x_fc[f * kC + c] = x_cf[c * kF + f];
    }

    // 1. Intra-RNN BiGRU across F=33.
    float intra_y[kF * kC];
    float h1f[4] = {}, h1b[4] = {}, h2f[4] = {}, h2b[4] = {};
    for (int f = 0; f < kF; ++f) {
      intra_r1_fwd.step(x_fc + f * kC + 0, h1f);
      intra_r2_fwd.step(x_fc + f * kC + 8, h2f);
      std::memcpy(intra_y + f * kC + 0, h1f, 4 * sizeof(float));
      std::memcpy(intra_y + f * kC + 8, h2f, 4 * sizeof(float));
    }
    for (int f = kF - 1; f >= 0; --f) {
      intra_r1_bwd.step(x_fc + f * kC + 0, h1b);
      intra_r2_bwd.step(x_fc + f * kC + 8, h2b);
      std::memcpy(intra_y + f * kC + 4, h1b, 4 * sizeof(float));
      std::memcpy(intra_y + f * kC + 12, h2b, 4 * sizeof(float));
    }
    float intra_proj[kF * kC];
    for (int f = 0; f < kF; ++f) {
      const float* in_row = intra_y + f * kC;
      float* out_row = intra_proj + f * kC;
      for (int co = 0; co < kC; ++co) {
        float acc = intra_fc_b[co];
        const float* wrow = intra_fc_w.data() + co * kC;
        for (int ci = 0; ci < kC; ++ci) acc += wrow[ci] * in_row[ci];
        out_row[co] = acc;
      }
    }
    layer_norm_528(intra_proj, intra_ln_w, intra_ln_b);
    for (int i = 0; i < kF * kC; ++i) x_fc[i] += intra_proj[i];

    // 2. Inter-RNN UniGRU over time (stateful per frequency bin f).
    float inter_proj[kF * kC];
    for (int f = 0; f < kF; ++f) {
      float* hf = inter_h.data() + f * kC;
      inter_r1.step(x_fc + f * kC + 0, hf + 0);
      inter_r2.step(x_fc + f * kC + 8, hf + 8);
      float* out_row = inter_proj + f * kC;
      for (int co = 0; co < kC; ++co) {
        float acc = inter_fc_b[co];
        const float* wrow = inter_fc_w.data() + co * kC;
        for (int ci = 0; ci < kC; ++ci) acc += wrow[ci] * hf[ci];
        out_row[co] = acc;
      }
    }
    layer_norm_528(inter_proj, inter_ln_w, inter_ln_b);
    for (int i = 0; i < kF * kC; ++i) x_fc[i] += inter_proj[i];

    // Transpose [F, C] -> [C, F].
    for (int c = 0; c < kC; ++c) {
      for (int f = 0; f < kF; ++f) x_cf[c * kF + f] = x_fc[f * kC + c];
    }
  }
};

}  // namespace

struct GtcrnDenoiser::Impl {
  bool is_loaded = false;
  std::array<float, kFftSize> sqrt_hann{};
  std::vector<float> erb_fc;   // [64, 192]
  std::vector<float> ierb_fc;  // [192, 64]

  FoldedConv2d en0, en1;
  GtConvBlockRuntime en2, en3, en4;
  DpgrnnRuntime dp1, dp2;
  GtConvBlockRuntime de0, de1, de2;
  FoldedConv2d de3, de4;

  // Streaming STFT / iSTFT overlap buffers (256-sample hop, 512-sample frame).
  std::array<float, kHopSize> in_prev{};
  std::array<float, kHopSize> ola_prev{};
  std::vector<float> stream_in_buf;
  std::vector<float> stream_out_buf;

  Impl() {
    constexpr double kPi = 3.14159265358979323846;
    // Periodic sqrt-Hann matching torch.hann_window(512).pow(0.5).
    for (int n = 0; n < kFftSize; ++n) {
      const double h =
          0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) / kFftSize);
      sqrt_hann[n] = static_cast<float>(std::sqrt(std::max(0.0, h)));
    }
  }

  void load(const std::string& path) {
    SafetensorsF32 st;
    st.load(path);
    erb_fc = st.at("erb.erb_fc.weight").data;
    ierb_fc = st.at("erb.ierb_fc.weight").data;
    if (erb_fc.size() != 64u * 192u || ierb_fc.size() != 192u * 64u) {
      throw std::runtime_error("unexpected GTCRN ERB dimensions");
    }
    en0.load(st, "encoder.en_convs.0.conv", "encoder.en_convs.0.bn",
             "encoder.en_convs.0.act", 1, false, false);
    en1.load(st, "encoder.en_convs.1.conv", "encoder.en_convs.1.bn",
             "encoder.en_convs.1.act", 2, false, false);
    en2.load(st, "encoder.en_convs.2", 1, false);
    en3.load(st, "encoder.en_convs.3", 2, false);
    en4.load(st, "encoder.en_convs.4", 5, false);

    dp1.load(st, "dpgrnn1");
    dp2.load(st, "dpgrnn2");

    de0.load(st, "decoder.de_convs.0", 5, true);
    de1.load(st, "decoder.de_convs.1", 2, true);
    de2.load(st, "decoder.de_convs.2", 1, true);
    de3.load(st, "decoder.de_convs.3.conv", "decoder.de_convs.3.bn",
             "decoder.de_convs.3.act", 2, true, false);
    de4.load(st, "decoder.de_convs.4.conv", "decoder.de_convs.4.bn", "", 1,
             true, true);
    is_loaded = true;
    reset();
  }

  void reset() {
    in_prev.fill(0.0f);
    ola_prev.fill(0.0f);
    stream_in_buf.clear();
    stream_out_buf.clear();
    if (!is_loaded) return;
    en2.reset();
    en3.reset();
    en4.reset();
    dp1.reset();
    dp2.reset();
    de0.reset();
    de1.reset();
    de2.reset();
  }

  // Runs GTCRN on one complex STFT frame (257 bins) and writes enhanced bins.
  void process_spec_frame(const float* re_in, const float* im_in,
                          float* re_out, float* im_out) {
    // 1. Features: [mag, real, imag] -> ERB.bm [3, 129] -> SFE(3) [9, 129].
    float raw3[3 * kNumBins];
    for (int f = 0; f < kNumBins; ++f) {
      const float r = re_in[f];
      const float im = im_in[f];
      raw3[0 * kNumBins + f] = std::sqrt(r * r + im * im + 1e-12f);
      raw3[1 * kNumBins + f] = r;
      raw3[2 * kNumBins + f] = im;
    }

    float erb3[3 * 129];
    for (int c = 0; c < 3; ++c) {
      const float* src = raw3 + c * kNumBins;
      float* dst = erb3 + c * 129;
      std::memcpy(dst, src, 65 * sizeof(float));
      for (int e = 0; e < 64; ++e) {
        const float* w = erb_fc.data() + static_cast<size_t>(e) * 192;
        float acc = 0.0f;
        for (int k = 0; k < 192; ++k) acc += w[k] * src[65 + k];
        dst[65 + e] = acc;
      }
    }

    float sfe9[9 * 129];
    for (int c = 0; c < 3; ++c) {
      const float* src = erb3 + c * 129;
      float* d0 = sfe9 + (c * 3 + 0) * 129;
      float* d1 = sfe9 + (c * 3 + 1) * 129;
      float* d2 = sfe9 + (c * 3 + 2) * 129;
      for (int f = 0; f < 129; ++f) {
        d0[f] = (f > 0) ? src[f - 1] : 0.0f;
        d1[f] = src[f];
        d2[f] = (f + 1 < 129) ? src[f + 1] : 0.0f;
      }
    }

    // 2. Encoder.
    // en0: [9, 129] -> [16, 65], k=(1,5), s=(1,2), p=(0,2), g=1.
    float e0[16 * 65];
    for (int co = 0; co < 16; ++co) {
      const float bias = en0.b[co];
      for (int fo = 0; fo < 65; ++fo) {
        float acc = bias;
        for (int ci = 0; ci < 9; ++ci) {
          const float* w = en0.w.data() + (co * 9 + ci) * 5;
          const float* src = sfe9 + ci * 129;
          for (int kf = 0; kf < 5; ++kf) {
            const int fi = fo * 2 + kf - 2;
            if (fi >= 0 && fi < 129) acc += src[fi] * w[kf];
          }
        }
        e0[co * 65 + fo] = en0.activate(acc);
      }
    }

    // en1: [16, 65] -> [16, 33], k=(1,5), s=(1,2), p=(0,2), g=2.
    float e1[16 * 33];
    for (int g = 0; g < 2; ++g) {
      for (int ol = 0; ol < 8; ++ol) {
        const int co = g * 8 + ol;
        const float bias = en1.b[co];
        for (int fo = 0; fo < 33; ++fo) {
          float acc = bias;
          for (int il = 0; il < 8; ++il) {
            const int ci = g * 8 + il;
            const float* w = en1.w.data() + (co * 8 + il) * 5;
            const float* src = e0 + ci * 65;
            for (int kf = 0; kf < 5; ++kf) {
              const int fi = fo * 2 + kf - 2;
              if (fi >= 0 && fi < 65) acc += src[fi] * w[kf];
            }
          }
          e1[co * 33 + fo] = en1.activate(acc);
        }
      }
    }

    float e2[16 * 33], e3[16 * 33], e4[16 * 33];
    en2.step(e1, e2);
    en3.step(e2, e3);
    en4.step(e3, e4);

    // 3. 2x DPGRNN.
    float cur[16 * 33];
    std::memcpy(cur, e4, sizeof(cur));
    dp1.step(cur);
    dp2.step(cur);

    // 4. Decoder with additive skip connections.
    float tmp[16 * 33], d_in[16 * 33];
    auto add_skip = [](float* dst, const float* a, const float* b, int n) {
      for (int i = 0; i < n; ++i) dst[i] = a[i] + b[i];
    };

    add_skip(d_in, cur, e4, 16 * 33);
    de0.step(d_in, tmp);

    add_skip(d_in, tmp, e3, 16 * 33);
    de1.step(d_in, cur);

    add_skip(d_in, cur, e2, 16 * 33);
    de2.step(d_in, tmp);

    add_skip(d_in, tmp, e1, 16 * 33);
    // de3: ConvTranspose2d [16, 33] -> [16, 65], k=(1,5), s=(1,2), p=(0,2), g=2.
    float d3[16 * 65];
    for (int co = 0; co < 16; ++co) {
      const float bias = de3.b[co];
      for (int fo = 0; fo < 65; ++fo) d3[co * 65 + fo] = bias;
    }
    for (int g = 0; g < 2; ++g) {
      for (int il = 0; il < 8; ++il) {
        const int ci = g * 8 + il;
        const float* src = d_in + ci * 33;
        for (int ol = 0; ol < 8; ++ol) {
          const int co = g * 8 + ol;
          const float* w = de3.w.data() + (ci * 8 + ol) * 5;
          float* dst = d3 + co * 65;
          for (int fi = 0; fi < 33; ++fi) {
            const float xv = src[fi];
            for (int kf = 0; kf < 5; ++kf) {
              const int fo = fi * 2 + kf - 2;
              if (fo >= 0 && fo < 65) dst[fo] += xv * w[kf];
            }
          }
        }
      }
    }
    for (int i = 0; i < 16 * 65; ++i) d3[i] = de3.activate(d3[i]);

    // de4: ConvTranspose2d [16, 65] -> [2, 129], k=(1,5), s=(1,2), p=(0,2), g=1, Tanh.
    float d4_in[16 * 65];
    add_skip(d4_in, d3, e0, 16 * 65);
    float m_erb[2 * 129];
    for (int co = 0; co < 2; ++co) {
      const float bias = de4.b[co];
      for (int fo = 0; fo < 129; ++fo) m_erb[co * 129 + fo] = bias;
    }
    for (int ci = 0; ci < 16; ++ci) {
      const float* src = d4_in + ci * 65;
      for (int co = 0; co < 2; ++co) {
        const float* w = de4.w.data() + (ci * 2 + co) * 5;
        float* dst = m_erb + co * 129;
        for (int fi = 0; fi < 65; ++fi) {
          const float xv = src[fi];
          for (int kf = 0; kf < 5; ++kf) {
            const int fo = fi * 2 + kf - 2;
            if (fo >= 0 && fo < 129) dst[fo] += xv * w[kf];
          }
        }
      }
    }
    for (int i = 0; i < 2 * 129; ++i) m_erb[i] = de4.activate(m_erb[i]);

    // 5. ERB.bs [2, 129] -> [2, 257] & Complex Ratio Mask.
    float mask[2 * kNumBins];
    for (int c = 0; c < 2; ++c) {
      const float* src = m_erb + c * 129;
      float* dst = mask + c * kNumBins;
      std::memcpy(dst, src, 65 * sizeof(float));
      for (int k = 0; k < 192; ++k) {
        const float* w = ierb_fc.data() + static_cast<size_t>(k) * 64;
        float acc = 0.0f;
        for (int e = 0; e < 64; ++e) acc += w[e] * src[65 + e];
        dst[65 + k] = acc;
      }
    }

    for (int f = 0; f < kNumBins; ++f) {
      const float mr = mask[0 * kNumBins + f];
      const float mi = mask[1 * kNumBins + f];
      const float sr = re_in[f];
      const float si = im_in[f];
      re_out[f] = sr * mr - si * mi;
      im_out[f] = si * mr + sr * mi;
    }
  }

  void process_hop(const float* in_256, float* out_256) {
    if (!is_loaded) {
      std::memcpy(out_256, in_256, kHopSize * sizeof(float));
      return;
    }
    std::array<float, kFftSize> re{};
    std::array<float, kFftSize> im{};
    for (int i = 0; i < kHopSize; ++i) {
      re[i] = in_prev[i] * sqrt_hann[i];
      re[kHopSize + i] = in_256[i] * sqrt_hann[kHopSize + i];
    }
    std::memcpy(in_prev.data(), in_256, kHopSize * sizeof(float));

    fft512(re.data(), im.data(), /*inverse=*/false);

    std::array<float, kNumBins> enh_r{};
    std::array<float, kNumBins> enh_i{};
    process_spec_frame(re.data(), im.data(), enh_r.data(), enh_i.data());

    // Conjugate-symmetric 512-pt spectrum for real iFFT.
    re[0] = enh_r[0];
    im[0] = 0.0f;
    re[kHopSize] = enh_r[kHopSize];
    im[kHopSize] = 0.0f;
    for (int k = 1; k < kHopSize; ++k) {
      re[k] = enh_r[k];
      im[k] = enh_i[k];
      re[kFftSize - k] = enh_r[k];
      im[kFftSize - k] = -enh_i[k];
    }
    fft512(re.data(), im.data(), /*inverse=*/true);

    // Overlap-add with periodic sqrt-Hann (w[i]^2 + w[i+256]^2 == 1.0 exact).
    for (int i = 0; i < kHopSize; ++i) {
      out_256[i] =
          std::clamp(ola_prev[i] + re[i] * sqrt_hann[i], -1.0f, 1.0f);
      ola_prev[i] = re[kHopSize + i] * sqrt_hann[kHopSize + i];
    }
  }
};

GtcrnDenoiser::GtcrnDenoiser() : impl_(std::make_unique<Impl>()) {}
GtcrnDenoiser::~GtcrnDenoiser() = default;

void GtcrnDenoiser::load(const std::string& safetensors_path) {
  impl_->load(safetensors_path);
}
bool GtcrnDenoiser::loaded() const { return impl_->is_loaded; }
void GtcrnDenoiser::reset() { impl_->reset(); }

void GtcrnDenoiser::process_hop(const float* in_256, float* out_256) {
  impl_->process_hop(in_256, out_256);
}

void GtcrnDenoiser::process_stream(const float* in, float* out, size_t n) {
  if (n == 0) return;
  if (!impl_->is_loaded) {
    std::memcpy(out, in, n * sizeof(float));
    return;
  }
  impl_->stream_in_buf.insert(impl_->stream_in_buf.end(), in, in + n);
  float hop_out[kHopSize];
  while (impl_->stream_in_buf.size() >= kHopSize) {
    impl_->process_hop(impl_->stream_in_buf.data(), hop_out);
    impl_->stream_in_buf.erase(impl_->stream_in_buf.begin(),
                               impl_->stream_in_buf.begin() + kHopSize);
    impl_->stream_out_buf.insert(impl_->stream_out_buf.end(), hop_out,
                                 hop_out + kHopSize);
  }
  if (impl_->stream_out_buf.size() >= n) {
    std::memcpy(out, impl_->stream_out_buf.data(), n * sizeof(float));
    impl_->stream_out_buf.erase(impl_->stream_out_buf.begin(),
                                impl_->stream_out_buf.begin() +
                                    static_cast<std::ptrdiff_t>(n));
  } else {
    const size_t avail = impl_->stream_out_buf.size();
    const size_t pad = n - avail;
    std::fill(out, out + pad, 0.0f);
    if (avail > 0) {
      std::memcpy(out + pad, impl_->stream_out_buf.data(),
                  avail * sizeof(float));
      impl_->stream_out_buf.clear();
    }
  }
}

std::vector<float> GtcrnDenoiser::denoise_utterance(const float* in, size_t n) {
  if (n == 0) return {};
  if (!impl_->is_loaded) return std::vector<float>(in, in + n);
  reset();
  // Mirror torch.stft(center=True, pad_mode='reflect') with 256-sample reflect
  // padding on both sides so offline parity checks match gtcrn.py tightly.
  const size_t pad = kHopSize;
  const size_t padded_len = n + 2 * pad;
  std::vector<float> padded(padded_len, 0.0f);
  for (size_t i = 0; i < pad; ++i) {
    const size_t src = std::min(n - 1, pad - i);
    padded[i] = in[src];
  }
  std::memcpy(padded.data() + pad, in, n * sizeof(float));
  for (size_t i = 0; i < pad; ++i) {
    const size_t src = (n > 1 + i) ? (n - 2 - i) : 0;
    padded[pad + n + i] = in[src];
  }

  const size_t n_frames = (padded_len - kFftSize) / kHopSize + 1;
  std::vector<float> out_padded(padded_len, 0.0f);
  std::array<float, kFftSize> re{};
  std::array<float, kFftSize> im{};
  std::array<float, kNumBins> enh_r{};
  std::array<float, kNumBins> enh_i{};

  for (size_t t = 0; t < n_frames; ++t) {
    const size_t off = t * kHopSize;
    for (int i = 0; i < kFftSize; ++i) {
      re[i] = padded[off + i] * impl_->sqrt_hann[i];
      im[i] = 0.0f;
    }
    fft512(re.data(), im.data(), /*inverse=*/false);
    impl_->process_spec_frame(re.data(), im.data(), enh_r.data(), enh_i.data());

    re[0] = enh_r[0];
    im[0] = 0.0f;
    re[kHopSize] = enh_r[kHopSize];
    im[kHopSize] = 0.0f;
    for (int k = 1; k < kHopSize; ++k) {
      re[k] = enh_r[k];
      im[k] = enh_i[k];
      re[kFftSize - k] = enh_r[k];
      im[kFftSize - k] = -enh_i[k];
    }
    fft512(re.data(), im.data(), /*inverse=*/true);
    for (int i = 0; i < kFftSize; ++i) {
      out_padded[off + i] += re[i] * impl_->sqrt_hann[i];
    }
  }
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = std::clamp(out_padded[pad + i], -1.0f, 1.0f);
  }
  reset();
  return out;
}

}  // namespace umminfer::audio_front
