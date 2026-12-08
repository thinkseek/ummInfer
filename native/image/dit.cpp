// SPDX-License-Identifier: Apache-2.0
#include "dit.hpp"

#include "cuda_kernels.hpp"
#include "weights.hpp"

#include <cmath>
#include <cstdlib>

namespace umminfer::image {
namespace {
constexpr float kEps = 1e-6f;
constexpr int kTheta = 10000;

bool fp8_env_enabled() {
  const char* env = std::getenv("UMM_IMAGE_FP8");
  return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
}
}  // namespace

DiT::DiT(CudaRuntime& rt, const std::string& dir)
    : rt_(rt),
      st_(std::make_unique<ShardedSafeTensors>(dir)),
      fp8_enabled_(fp8_env_enabled()) {
  auto L = [&](DeviceTensor& dst, const std::string& n) { dst = load_bf16(*st_, n); };
  L(img_in_w, "img_in.weight"); L(img_in_b, "img_in.bias");
  L(txt_in_w, "txt_in.weight"); L(txt_in_b, "txt_in.bias");
  L(txt_norm_w, "txt_norm.weight");
  L(time_l1_w, "time_text_embed.timestep_embedder.linear_1.weight");
  L(time_l1_b, "time_text_embed.timestep_embedder.linear_1.bias");
  L(time_l2_w, "time_text_embed.timestep_embedder.linear_2.weight");
  L(time_l2_b, "time_text_embed.timestep_embedder.linear_2.bias");
  L(norm_out_w, "norm_out.linear.weight"); L(norm_out_b, "norm_out.linear.bias");
  L(proj_out_w, "proj_out.weight"); L(proj_out_b, "proj_out.bias");

  DeviceTensor stage_bf16;
  if (fp8_enabled_) {
    ws_.fp8_amax = DeviceScalarU32(true);
  }
  auto L_fp8 = [&](DeviceTensorFp8& dst, const std::string& n) {
    const StTensor& info = st_->info(n);
    if (info.dtype != "BF16")
      throw std::invalid_argument("expected BF16 tensor: " + n);
    std::vector<int64_t> dims(info.shape.begin(), info.shape.end());
    const size_t numel = product(dims);
    if (numel > stage_bf16.numel) {
      stage_bf16 = DeviceTensor({static_cast<int64_t>(numel)});
    }
    IMG_CUDA_CHECK(cudaMemcpyAsync(stage_bf16.data, st_->host_ptr(info),
                                   numel * sizeof(Bf16), cudaMemcpyHostToDevice,
                                   rt_.stream));
    dst = DeviceTensorFp8(std::move(dims));
    quantize_bf16_to_fp8(stage_bf16.data, dst.data, dst.scale, ws_.fp8_amax.data,
                         numel, rt_.stream);
    IMG_CUDA_CHECK(cudaStreamSynchronize(rt_.stream));
  };

  blocks_.reserve(kBlocks);
  for (int i = 0; i < kBlocks; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    BlockW b;
    L(b.img_mod_w, p + "img_mod.1.weight"); L(b.img_mod_b, p + "img_mod.1.bias");
    L(b.txt_mod_w, p + "txt_mod.1.weight"); L(b.txt_mod_b, p + "txt_mod.1.bias");
    L(b.q_b, p + "attn.to_q.bias");
    L(b.k_b, p + "attn.to_k.bias");
    L(b.v_b, p + "attn.to_v.bias");
    L(b.out_b, p + "attn.to_out.0.bias");
    L(b.aq_b, p + "attn.add_q_proj.bias");
    L(b.ak_b, p + "attn.add_k_proj.bias");
    L(b.av_b, p + "attn.add_v_proj.bias");
    L(b.aout_b, p + "attn.to_add_out.bias");
    L(b.nq, p + "attn.norm_q.weight"); L(b.nk, p + "attn.norm_k.weight");
    L(b.anq, p + "attn.norm_added_q.weight"); L(b.ank, p + "attn.norm_added_k.weight");
    L(b.imlp0_b, p + "img_mlp.net.0.proj.bias");
    L(b.imlp2_b, p + "img_mlp.net.2.bias");
    L(b.tmlp0_b, p + "txt_mlp.net.0.proj.bias");
    L(b.tmlp2_b, p + "txt_mlp.net.2.bias");
    if (fp8_enabled_) {
      L_fp8(b.q_w_fp8, p + "attn.to_q.weight");
      L_fp8(b.k_w_fp8, p + "attn.to_k.weight");
      L_fp8(b.v_w_fp8, p + "attn.to_v.weight");
      L_fp8(b.out_w_fp8, p + "attn.to_out.0.weight");
      L_fp8(b.aq_w_fp8, p + "attn.add_q_proj.weight");
      L_fp8(b.ak_w_fp8, p + "attn.add_k_proj.weight");
      L_fp8(b.av_w_fp8, p + "attn.add_v_proj.weight");
      L_fp8(b.aout_w_fp8, p + "attn.to_add_out.weight");
      L_fp8(b.imlp0_w_fp8, p + "img_mlp.net.0.proj.weight");
      L_fp8(b.imlp2_w_fp8, p + "img_mlp.net.2.weight");
      L_fp8(b.tmlp0_w_fp8, p + "txt_mlp.net.0.proj.weight");
      L_fp8(b.tmlp2_w_fp8, p + "txt_mlp.net.2.weight");
    } else {
      L(b.q_w, p + "attn.to_q.weight");
      L(b.k_w, p + "attn.to_k.weight");
      L(b.v_w, p + "attn.to_v.weight");
      L(b.out_w, p + "attn.to_out.0.weight");
      L(b.aq_w, p + "attn.add_q_proj.weight");
      L(b.ak_w, p + "attn.add_k_proj.weight");
      L(b.av_w, p + "attn.add_v_proj.weight");
      L(b.aout_w, p + "attn.to_add_out.weight");
      L(b.imlp0_w, p + "img_mlp.net.0.proj.weight");
      L(b.imlp2_w, p + "img_mlp.net.2.weight");
      L(b.tmlp0_w, p + "txt_mlp.net.0.proj.weight");
      L(b.tmlp2_w, p + "txt_mlp.net.2.weight");
    }
    blocks_.push_back(std::move(b));
  }
  const char* no_graph = std::getenv("UMM_IMAGE_NO_GRAPH");
  if (no_graph && no_graph[0] != '\0' && !(no_graph[0] == '0' && no_graph[1] == '\0')) {
    ws_.graphs_enabled = false;
  }
}

DiT::~DiT() {
  for (auto& g : ws_.graphs) {
    if (g.exec) cudaGraphExecDestroy(g.exec);
  }
}

namespace {

// Frequency angle for one position and one complex component index.
float rope_angle(int position, int comp, int axis_complex_dim) {
  const float f = 1.0f / std::pow((float)kTheta,
                                  (2.0f * comp) / (2.0f * axis_complex_dim));
  return position * f;
}

// Fill [gh*gw, 64] image RoPE cos/sin tables; groups are frame(8), h(28), w(28).
void build_vid_rope(int gh, int gw, DeviceTensorF& vid_cos, DeviceTensorF& vid_sin,
                    cudaStream_t s) {
  const int s_img = gh * gw;
  std::vector<float> vc((size_t)s_img * 64), vs((size_t)s_img * 64);
  const int h_half = gh / 2, w_half = gw / 2;
  for (int iy = 0; iy < gh; ++iy) {
    const int hp = iy - h_half;
    for (int ix = 0; ix < gw; ++ix) {
      const int wp = ix - w_half;
      const int row = iy * gw + ix;
      for (int cpx = 0; cpx < 64; ++cpx) {
        int pos;
        int axis_dim;
        if (cpx < 8) { pos = 0; axis_dim = 8; }
        else if (cpx < 36) { pos = hp; axis_dim = 28; }
        else { pos = wp; axis_dim = 28; }
        const float a = rope_angle(pos, cpx < 8 ? cpx : cpx < 36 ? cpx - 8 : cpx - 36,
                                   axis_dim);
        vc[(size_t)row * 64 + cpx] = std::cos(a);
        vs[(size_t)row * 64 + cpx] = std::sin(a);
      }
    }
  }
  vid_cos = DeviceTensorF(vc.size());
  vid_sin = DeviceTensorF(vs.size());
  IMG_CUDA_CHECK(cudaMemcpyAsync(vid_cos.data, vc.data(), vc.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, s));
  IMG_CUDA_CHECK(cudaMemcpyAsync(vid_sin.data, vs.data(), vs.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, s));
  IMG_CUDA_CHECK(cudaStreamSynchronize(s));
}

void build_txt_rope(int gh, int gw, int txt_len, DeviceTensorF& txt_cos,
                    DeviceTensorF& txt_sin, cudaStream_t s) {
  std::vector<float> tc((size_t)txt_len * 64), ts((size_t)txt_len * 64);
  const int txt_base = std::max(gh / 2, gw / 2);
  for (int j = 0; j < txt_len; ++j) {
    const int pos = txt_base + j;
    for (int cpx = 0; cpx < 64; ++cpx) {
      const int axis_dim = cpx < 8 ? 8 : 28;
      const float a = rope_angle(pos, cpx < 8 ? cpx : cpx < 36 ? cpx - 8 : cpx - 36,
                                 axis_dim);
      tc[(size_t)j * 64 + cpx] = std::cos(a);
      ts[(size_t)j * 64 + cpx] = std::sin(a);
    }
  }
  txt_cos = DeviceTensorF(tc.size());
  txt_sin = DeviceTensorF(ts.size());
  IMG_CUDA_CHECK(cudaMemcpyAsync(txt_cos.data, tc.data(), tc.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, s));
  IMG_CUDA_CHECK(cudaMemcpyAsync(txt_sin.data, ts.data(), ts.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, s));
  IMG_CUDA_CHECK(cudaStreamSynchronize(s));
}

}  // namespace

DeviceTensor DiT::forward(DeviceTensor& img_packed, const DeviceTensor& txt_embed3584,
                          float timestep_scaled, int gh, int gw, int txt_len) {
  const int s_img = static_cast<int>(img_packed.numel / kPacked);
  DeviceTensor velocity({s_img, kPacked});
  forward_into(img_packed, txt_embed3584, timestep_scaled, gh, gw, txt_len, velocity);
  return velocity;
}

void DiT::forward_into(const DeviceTensor& img_packed, const DeviceTensor& txt_embed3584,
                       float timestep_scaled, int gh, int gw, int txt_len,
                       DeviceTensor& velocity) {
  auto& s = rt_.stream;
  const int s_img = static_cast<int>(img_packed.numel / kPacked);
  const int s_joint = s_img + txt_len;

  // Initialize fixed-size workspace buffers once.
  if (!ws_.sinus.data) {
    ws_.sinus = DeviceTensorF(256);
    ws_.sin_bf = DeviceTensor({256});
    ws_.temb1 = DeviceTensor({1, kInner});
    ws_.temb = DeviceTensor({1, kInner});
    ws_.temb_silu = DeviceTensor({1, kInner});
    ws_.img_mod = DeviceTensor({1, 6 * kInner});
    ws_.txt_mod = DeviceTensor({1, 6 * kInner});
    ws_.norm2 = DeviceTensor({1, 2 * kInner});
  }
  // Grow shape-dependent persistent buffers only if a larger shape arrives.
  if (s_img > ws_.s_img_cap || txt_len > ws_.txt_cap) {
    // Workspace addresses change on realloc: invalidate any captured graphs.
    for (auto& g : ws_.graphs) {
      if (g.exec) {
        cudaGraphExecDestroy(g.exec);
        g.exec = nullptr;
      }
      g.warmup_done = false;
      g.img_ptr = nullptr;
    }
    ws_.s_img_cap = std::max(ws_.s_img_cap, s_img);
    ws_.txt_cap = std::max(ws_.txt_cap, txt_len);
    const int joint_cap = ws_.s_img_cap + ws_.txt_cap;
    const int mlp_rows = std::max(ws_.s_img_cap, ws_.txt_cap);
    ws_.img = DeviceTensor({ws_.s_img_cap, kInner});
    ws_.txt = DeviceTensor({ws_.txt_cap, kInner});
    ws_.txt_normed = DeviceTensor({ws_.txt_cap, kJoint});
    ws_.work_i = DeviceTensor({ws_.s_img_cap, kInner});
    ws_.work_t = DeviceTensor({ws_.txt_cap, kInner});
    ws_.qj = DeviceTensor({joint_cap, kInner});
    ws_.kj = DeviceTensor({joint_cap, kInner});
    ws_.vj = DeviceTensor({joint_cap, kInner});
    ws_.attn_out = DeviceTensor({joint_cap, kInner});
    ws_.mlp0 = DeviceTensor({mlp_rows, kMlp});
    ws_.mlp2 = DeviceTensor({mlp_rows, kInner});
    if (fp8_enabled_) {
      ws_.fp8_act = DeviceTensorFp8({mlp_rows, kMlp});
    }
  }
  // Cache image RoPE and 2-slot text RoPE (cond + neg in CFG).
  if (ws_.vid_gh != gh || ws_.vid_gw != gw) {
    build_vid_rope(gh, gw, ws_.vid_cos, ws_.vid_sin, s);
    ws_.vid_gh = gh;
    ws_.vid_gw = gw;
  }
  const float* txt_cos_ptr = nullptr;
  const float* txt_sin_ptr = nullptr;
  for (int slot = 0; slot < 2; ++slot) {
    auto& tr = ws_.txt_rope[slot];
    if (tr.gh == gh && tr.gw == gw && tr.txt_len == txt_len && tr.cos.data) {
      txt_cos_ptr = tr.cos.data;
      txt_sin_ptr = tr.sin.data;
      break;
    }
  }
  if (!txt_cos_ptr) {
    auto& tr = ws_.txt_rope[ws_.txt_rope_next];
    ws_.txt_rope_next ^= 1;
    build_txt_rope(gh, gw, txt_len, tr.cos, tr.sin, s);
    tr.gh = gh;
    tr.gw = gw;
    tr.txt_len = txt_len;
    txt_cos_ptr = tr.cos.data;
    txt_sin_ptr = tr.sin.data;
  }

  // Upload step-dependent timestep sinusoid before graph replay/execution.
  {
    float h[256];
    const float t = timestep_scaled;
    for (int i = 0; i < 128; ++i) {
      const float freq = std::exp(-std::log(10000.0f) * i / 128.0f);
      const float arg = 1000.0f * t * freq;
      h[128 + i] = std::sin(arg);
      h[i] = std::cos(arg);
    }
    IMG_CUDA_CHECK(cudaMemcpyAsync(ws_.sinus.data, h, 256 * sizeof(float),
                                   cudaMemcpyHostToDevice, s));
  }

  auto& img = ws_.img;
  auto& txt = ws_.txt;
  auto& txt_normed = ws_.txt_normed;
  auto& work_i = ws_.work_i;
  auto& work_t = ws_.work_t;
  auto& qj = ws_.qj;
  auto& kj = ws_.kj;
  auto& vj = ws_.vj;
  auto& attn_out = ws_.attn_out;
  auto& img_mod = ws_.img_mod;
  auto& txt_mod = ws_.txt_mod;
  auto& temb1 = ws_.temb1;
  auto& temb = ws_.temb;
  auto& temb_silu = ws_.temb_silu;
  auto& mlp0 = ws_.mlp0;
  auto& mlp2 = ws_.mlp2;
  auto& norm2 = ws_.norm2;

  auto run_body = [&]() {
    linear_forward(rt_, img_packed.data, img_in_w.data, img_in_b.data, img.data, s_img,
                   kInner, kPacked);
    rms_norm_lastdim(txt_embed3584.data, txt_norm_w.data, txt_normed.data, txt_len, kJoint,
                     kEps, s);
    linear_forward(rt_, txt_normed.data, txt_in_w.data, txt_in_b.data, txt.data, txt_len,
                   kInner, kJoint);

    f32_to_bf16(ws_.sinus.data, ws_.sin_bf.data, 256, s);
    linear_forward(rt_, ws_.sin_bf.data, time_l1_w.data, time_l1_b.data, temb1.data, 1,
                   kInner, 256);
    silu_inplace(temb1.data, kInner, s);
    linear_forward(rt_, temb1.data, time_l2_w.data, time_l2_b.data, temb.data, 1, kInner,
                   kInner);

    IMG_CUDA_CHECK(cudaMemcpyAsync(temb_silu.data, temb.data, (size_t)kInner * sizeof(Bf16),
                                   cudaMemcpyDeviceToDevice, s));
    silu_inplace(temb_silu.data, kInner, s);

    auto quant_act = [&](const Bf16* src, int m, int k) {
      quantize_bf16_to_fp8(src, ws_.fp8_act.data, ws_.fp8_act.scale, ws_.fp8_amax.data,
                           static_cast<size_t>(m) * k, s);
    };
    auto quant_act_from_amax = [&](const Bf16* src, int m, int k) {
      quantize_bf16_to_fp8_from_amax(src, ws_.fp8_act.data, ws_.fp8_act.scale,
                                     ws_.fp8_amax.data, static_cast<size_t>(m) * k, s);
    };

    for (int bi = 0; bi < kBlocks; ++bi) {
      const BlockW& w = blocks_[bi];
      linear_forward(rt_, temb_silu.data, w.img_mod_w.data, w.img_mod_b.data, img_mod.data,
                     1, 6 * kInner, kInner);
      linear_forward(rt_, temb_silu.data, w.txt_mod_w.data, w.txt_mod_b.data, txt_mod.data,
                     1, 6 * kInner, kInner);

      if (fp8_enabled_) {
        layer_norm_adaln_amax(img.data, img_mod.data, img_mod.data + kInner, work_i.data,
                              ws_.fp8_amax.data, s_img, kInner, kEps, s);
        quant_act_from_amax(work_i.data, s_img, kInner);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.q_w_fp8.data,
                           w.q_w_fp8.scale, w.q_b.data,
                           qj.data + (size_t)txt_len * kInner, s_img, kInner, kInner);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.k_w_fp8.data,
                           w.k_w_fp8.scale, w.k_b.data,
                           kj.data + (size_t)txt_len * kInner, s_img, kInner, kInner);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.v_w_fp8.data,
                           w.v_w_fp8.scale, w.v_b.data,
                           vj.data + (size_t)txt_len * kInner, s_img, kInner, kInner);

        layer_norm_adaln_amax(txt.data, txt_mod.data, txt_mod.data + kInner, work_t.data,
                              ws_.fp8_amax.data, txt_len, kInner, kEps, s);
        quant_act_from_amax(work_t.data, txt_len, kInner);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.aq_w_fp8.data,
                           w.aq_w_fp8.scale, w.aq_b.data, qj.data, txt_len, kInner, kInner);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.ak_w_fp8.data,
                           w.ak_w_fp8.scale, w.ak_b.data, kj.data, txt_len, kInner, kInner);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.av_w_fp8.data,
                           w.av_w_fp8.scale, w.av_b.data, vj.data, txt_len, kInner, kInner);
      } else {
        layer_norm_adaln(img.data, img_mod.data, img_mod.data + kInner, work_i.data, s_img,
                         kInner, kEps, s);
        layer_norm_adaln(txt.data, txt_mod.data, txt_mod.data + kInner, work_t.data, txt_len,
                         kInner, kEps, s);
        linear_forward(rt_, work_i.data, w.q_w.data, w.q_b.data,
                       qj.data + (size_t)txt_len * kInner, s_img, kInner, kInner);
        linear_forward(rt_, work_i.data, w.k_w.data, w.k_b.data,
                       kj.data + (size_t)txt_len * kInner, s_img, kInner, kInner);
        linear_forward(rt_, work_i.data, w.v_w.data, w.v_b.data,
                       vj.data + (size_t)txt_len * kInner, s_img, kInner, kInner);
        linear_forward(rt_, work_t.data, w.aq_w.data, w.aq_b.data, qj.data, txt_len, kInner,
                       kInner);
        linear_forward(rt_, work_t.data, w.ak_w.data, w.ak_b.data, kj.data, txt_len, kInner,
                       kInner);
        linear_forward(rt_, work_t.data, w.av_w.data, w.av_b.data, vj.data, txt_len, kInner,
                       kInner);
      }

      per_head_rms_norm_rope_complex(qj.data, w.anq.data, txt_cos_ptr, txt_sin_ptr, txt_len,
                                     kHeads, kHeadDim, kEps, s);
      per_head_rms_norm_rope_complex(kj.data, w.ank.data, txt_cos_ptr, txt_sin_ptr, txt_len,
                                     kHeads, kHeadDim, kEps, s);
      per_head_rms_norm_rope_complex(qj.data + (size_t)txt_len * kInner, w.nq.data,
                                     ws_.vid_cos.data, ws_.vid_sin.data, s_img, kHeads,
                                     kHeadDim, kEps, s);
      per_head_rms_norm_rope_complex(kj.data + (size_t)txt_len * kInner, w.nk.data,
                                     ws_.vid_cos.data, ws_.vid_sin.data, s_img, kHeads,
                                     kHeadDim, kEps, s);

      flash_attn(qj.data, kj.data, vj.data, attn_out.data, 1, kHeads, s_joint, s_joint,
                 kHeadDim, s);
      if (fp8_enabled_) {
        quant_act(attn_out.data, txt_len, kInner);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.aout_w_fp8.data,
                           w.aout_w_fp8.scale, w.aout_b.data, work_t.data, txt_len, kInner,
                           kInner);
        quant_act(attn_out.data + (size_t)txt_len * kInner, s_img, kInner);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.out_w_fp8.data,
                           w.out_w_fp8.scale, w.out_b.data, work_i.data, s_img, kInner,
                           kInner);
      } else {
        linear_forward(rt_, attn_out.data, w.aout_w.data, w.aout_b.data, work_t.data, txt_len,
                       kInner, kInner);
        linear_forward(rt_, attn_out.data + (size_t)txt_len * kInner, w.out_w.data,
                       w.out_b.data, work_i.data, s_img, kInner, kInner);
      }

      gated_residual(img.data, work_i.data, img_mod.data + 2 * kInner, s_img, kInner, s);
      gated_residual(txt.data, work_t.data, txt_mod.data + 2 * kInner, txt_len, kInner, s);

      if (fp8_enabled_) {
        layer_norm_adaln_amax(img.data, img_mod.data + 3 * kInner, img_mod.data + 4 * kInner,
                              work_i.data, ws_.fp8_amax.data, s_img, kInner, kEps, s);
        quant_act_from_amax(work_i.data, s_img, kInner);
        linear_forward_fp8_gelu(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.imlp0_w_fp8.data,
                                w.imlp0_w_fp8.scale, w.imlp0_b.data, mlp0.data, s_img, kMlp,
                                kInner);
        quant_act(mlp0.data, s_img, kMlp);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.imlp2_w_fp8.data,
                           w.imlp2_w_fp8.scale, w.imlp2_b.data, mlp2.data, s_img, kInner,
                           kMlp);
      } else {
        layer_norm_adaln(img.data, img_mod.data + 3 * kInner, img_mod.data + 4 * kInner,
                         work_i.data, s_img, kInner, kEps, s);
        linear_forward_gelu(rt_, work_i.data, w.imlp0_w.data, w.imlp0_b.data, mlp0.data,
                            s_img, kMlp, kInner);
        linear_forward(rt_, mlp0.data, w.imlp2_w.data, w.imlp2_b.data, mlp2.data, s_img,
                       kInner, kMlp);
      }
      gated_residual(img.data, mlp2.data, img_mod.data + 5 * kInner, s_img, kInner, s);

      if (fp8_enabled_) {
        layer_norm_adaln_amax(txt.data, txt_mod.data + 3 * kInner, txt_mod.data + 4 * kInner,
                              work_t.data, ws_.fp8_amax.data, txt_len, kInner, kEps, s);
        quant_act_from_amax(work_t.data, txt_len, kInner);
        linear_forward_fp8_gelu(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.tmlp0_w_fp8.data,
                                w.tmlp0_w_fp8.scale, w.tmlp0_b.data, mlp0.data, txt_len, kMlp,
                                kInner);
        quant_act(mlp0.data, txt_len, kMlp);
        linear_forward_fp8(rt_, ws_.fp8_act.data, ws_.fp8_act.scale, w.tmlp2_w_fp8.data,
                           w.tmlp2_w_fp8.scale, w.tmlp2_b.data, mlp2.data, txt_len, kInner,
                           kMlp);
      } else {
        layer_norm_adaln(txt.data, txt_mod.data + 3 * kInner, txt_mod.data + 4 * kInner,
                         work_t.data, txt_len, kInner, kEps, s);
        linear_forward_gelu(rt_, work_t.data, w.tmlp0_w.data, w.tmlp0_b.data, mlp0.data,
                            txt_len, kMlp, kInner);
        linear_forward(rt_, mlp0.data, w.tmlp2_w.data, w.tmlp2_b.data, mlp2.data, txt_len,
                       kInner, kMlp);
      }
      gated_residual(txt.data, mlp2.data, txt_mod.data + 5 * kInner, txt_len, kInner, s);
    }

    linear_forward(rt_, temb_silu.data, norm_out_w.data, norm_out_b.data, norm2.data, 1,
                   2 * kInner, kInner);
    layer_norm_adaln(img.data, norm2.data + kInner, norm2.data, work_i.data, s_img, kInner,
                     kEps, s);
    linear_forward(rt_, work_i.data, proj_out_w.data, proj_out_b.data, velocity.data, s_img,
                   kPacked, kInner);
  };

  if (!ws_.graphs_enabled) {
    run_body();
    return;
  }

  // 2-slot CUDA Graph lookup (cond + neg).
  ForwardWorkspace::GraphSlot* slot = nullptr;
  for (int i = 0; i < 2; ++i) {
    auto& g = ws_.graphs[i];
    if (g.img_ptr == img_packed.data && g.txt_ptr == txt_embed3584.data &&
        g.out_ptr == velocity.data && g.gh == gh && g.gw == gw && g.txt_len == txt_len) {
      slot = &g;
      break;
    }
  }
  if (!slot) {
    slot = &ws_.graphs[ws_.graph_next];
    ws_.graph_next ^= 1;
    if (slot->exec) {
      cudaGraphExecDestroy(slot->exec);
      slot->exec = nullptr;
    }
    slot->img_ptr = img_packed.data;
    slot->txt_ptr = txt_embed3584.data;
    slot->out_ptr = velocity.data;
    slot->gh = gh;
    slot->gw = gw;
    slot->txt_len = txt_len;
    slot->warmup_done = false;
    slot->capture_failed = false;
  }

  if (slot->exec) {
    IMG_CUDA_CHECK(cudaGraphLaunch(slot->exec, s));
    return;
  }
  if (!slot->warmup_done || slot->capture_failed) {
    run_body();
    slot->warmup_done = true;
    return;
  }

  // Step 1: capture the warmed 60-block DiT forward graph once.
  cudaGraph_t graph = nullptr;
  if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
    try {
      run_body();
    } catch (...) {
      cudaStreamEndCapture(s, &graph);
      if (graph) cudaGraphDestroy(graph);
      slot->capture_failed = true;
      throw;
    }
    if (cudaStreamEndCapture(s, &graph) == cudaSuccess && graph != nullptr) {
      cudaError_t ie = cudaGraphInstantiate(&slot->exec, graph, nullptr, nullptr, 0);
      cudaGraphDestroy(graph);
      if (ie == cudaSuccess && slot->exec != nullptr) {
        IMG_CUDA_CHECK(cudaGraphLaunch(slot->exec, s));
        return;
      }
      slot->exec = nullptr;
    }
  }
  slot->capture_failed = true;
  run_body();
}

}  // namespace umminfer::image
