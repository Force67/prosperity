/*
 * PS4Delta : PS4/PS5 emulation and research project
 */

#include "gpu/render/debug/trace.h"
#include "io/path.h"
#include "gpu/render/image/texture_cache.h"
#include "gpu/render/memory/placement.h"
#include "base/arch.h"
#include "guest/session.h"

#include "gpu/gcn/gcn_detile.h"
#include "gpu/gcn/gcn_resource.h"
#include "gpu/gcn/gcn_translate.h"
#include "gpu/guest_memory.h"
#include "gpu/render/debug/capture.h"
#include "gpu/render/device.h"
#include "gpu/render/frame.h"
#include "gpu/render/image/guest_format.h"
#include "gpu/render/debug/png.h"
#include "gpu/render/image/render_target.h"
#include "gpu/render/renderer.h"
#include "gpu/render/compute/compute.h"

#include <sys/stat.h>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "hash/fnv.h"
#include "options/options.h"

#include "base/algorithm.h"
#include "base/containers/array.h"
#include "base/containers/hash_map.h"
#include "base/containers/map.h"
#include "base/containers/set.h"
#include "base/containers/vector.h"
#include "base/logging.h"
#include "base/math/value_bounds.h"
#include "base/strings/xstring.h"
#include "base/time/time.h"

namespace {
DELTA_OPTION(int, kCaptureFrame, "DELTA_GPU_CAPTURE", 0);
DELTA_OPTION(float, kCaptureAfter, "DELTA_GPU_CAPTURE_AFTER", 0.f);
DELTA_OPTION(int, kCaptureBusy, "DELTA_GPU_CAPTURE_BUSY", 0);
DELTA_OPTION(u64, kCaptureCs, "DELTA_GPU_CAPTURE_CS", 0);
// Capture the frame after the first draw whose vertex shader is at this guest
// address or has this guest code hash (gpu_capture.py prints both): lands on
// a scene whose frame number and time vary run to run.
DELTA_OPTION(u64, kCaptureVs, "DELTA_GPU_CAPTURE_VS", 0);
// The same as a string: u64 options saturate at 0x7fffffffffffffff, and a
// code hash often has the top bit set.
DELTA_OPTION(const char*, kCaptureVsHash, "DELTA_GPU_CAPTURE_VS_HASH", nullptr);

u64 CaptureVsKey() {
  static const u64 kKey = [] {
    const char* s = kCaptureVsHash;
    return s && *s ? std::strtoull(s, nullptr, 0) : u64(kCaptureVs.get());
  }();
  return kKey;
}
DELTA_OPTION(u64, kCaptureCsEnd, "DELTA_GPU_CAPTURE_CS_END", 0);
DELTA_OPTION(u32, kCaptureCsSkip, "DELTA_GPU_CAPTURE_CS_SKIP", 0);
DELTA_OPTION(int, kCaptureCount, "DELTA_GPU_CAPTURE_COUNT", 1);
DELTA_OPTION(const char*, kCaptureDir, "DELTA_GPU_CAPTURE_DIR", nullptr);
DELTA_OPTION(u64, kRtWatch, "DELTA_GPU_RTWATCH", 0);
DELTA_OPTION(bool, kRtWatchOnly, "DELTA_GPU_RTWATCH_ONLY", false);
// With _ONLY: snapshot the watched target only after draws that write it while
// it is this wide (it can be aliased at other sizes by other passes).
DELTA_OPTION(u32, kRtWatchWidth, "DELTA_GPU_RTWATCH_WIDTH", 0);
DELTA_OPTION(const char*, kCaptureDump, "DELTA_GPU_CAPTURE_DUMP", "rt,depth");
// Guest texture dumps ("tex") decode this mip level (clamped to the chain).
DELTA_OPTION(u64, kCaptureTexMip, "DELTA_GPU_CAPTURE_TEX_MIP", 0);
DELTA_OPTION(float, kR32Scale, "DELTA_GPU_CAPTURE_R32_SCALE", 8.f);
DELTA_OPTION(const char*, kCaptureAt, "DELTA_GPU_CAPTURE_AT", nullptr);
DELTA_OPTION(float, kCaptureExposure, "DELTA_GPU_CAPTURE_EXPOSURE", 1.f);
DELTA_OPTION(float, kCaptureGamma, "DELTA_GPU_CAPTURE_GAMMA", 2.2f);
DELTA_OPTION(int, kCaptureCbufBytes, "DELTA_GPU_CAPTURE_CBUF_BYTES", 1024);
DELTA_OPTION(bool, kCaptureRaw, "DELTA_GPU_CAPTURE_RAW", false);
// Writes each captured indexed draw's guest index bytes as
// <prefix>_d<draw>_idx.bin (what guest memory held when the draw resolved).
DELTA_OPTION(bool, kCaptureIndices, "DELTA_GPU_CAPTURE_INDICES", false);
DELTA_OPTION(bool, kValidate, "DELTA_GPU_VALIDATE", false);
DELTA_OPTION(bool, kSyncValidate, "DELTA_GPU_SYNCVALIDATE", false);
DELTA_OPTION(bool, kExitAfter, "DELTA_GPU_CAPTURE_EXIT", false);
}  // namespace

namespace gpu::render::trace {

bool g_recording = false;

namespace {

std::FILE* g_file = nullptr;
base::String g_dir;
base::String g_prefix;
int g_frame_num = 0;
u64 g_seq = 0;
u32 g_draw_seq = 0;
int g_frames_left = 0;
int g_armed_frame = 0;
bool g_finished = false;
bool g_cs_trigger = false;
base::Set<u64> g_cs_captured;
u64 g_start_ns = 0;
u32 g_validation_messages = 0;

struct Snapshot {
  rhi::Buffer* buffer = nullptr;
  u64 bytes = 0;
  u32 w = 0, h = 0;
  rhi::Format fmt = rhi::Format::kUndefined;
  u64 base = 0;
  bool depth = false;
  u32 at_draw = 0;
  rhi::Texture* image = nullptr;
};
base::Vector<Snapshot> g_snapshots;

struct TexKey {
  u64 base = 0;
  u32 w = 0, h = 0, dfmt = 0, nfmt = 0, tiling = 0, pitch = 0;
  u32 layers = 0, mips = 0;
  bool pow2_pad = false;
  bool operator==(const TexKey&) const = default;
};
struct TexKeyHash {
  size_t operator()(const TexKey& k) const {
    u64 h = 1469598103934665603ull;
    auto mix = [&h](u64 v) { h = hash::Fnv1a64Mix(h, v); };
    mix(k.base);
    mix((u64(k.w) << 32) | k.h);
    mix((u64(k.dfmt) << 32) | k.nfmt);
    mix((u64(k.tiling) << 32) | k.pitch);
    mix((u64(k.layers) << 32) | k.mips);
    return size_t(h);
  }
};
base::HashSet<TexKey, TexKeyHash> g_frame_texs;

base::HashMap<u64, base::String>& NameTable() {
  static base::HashMap<u64, base::String> table;
  static const guest::SessionReset reset_table(
      [] { guest::ResetResource(table); });
  return table;
}

u64 NowNs() {
  return (base::TickClock::NowNs());
}

bool Armed() {
  static const bool kArmed = kCaptureFrame.get() > 0 ||
                             kCaptureAfter.get() > 0.f ||
                             kCaptureBusy.get() > 0 || kCaptureCs.get() != 0 ||
                             CaptureVsKey() != 0;
  return kArmed;
}

struct SnapshotPlan {
  bool all = false;
  u32 every = 0;
  base::Vector<u32> at;
};
const SnapshotPlan& Plan() {
  static const SnapshotPlan kPlan = [] {
    SnapshotPlan p;
    const char* spec = kCaptureAt;
    if (!spec || !*spec)
      return p;
    if (!std::strcmp(spec, "all")) {
      p.all = true;
      return p;
    }
    if (!std::strncmp(spec, "every:", 6)) {
      p.every = static_cast<u32>(std::strtoul(spec + 6, nullptr, 0));
      return p;
    }
    // A comma list of draw indices and A-B ranges.
    for (const char* c = spec; *c;) {
      char* end = nullptr;
      const unsigned long v = std::strtoul(c, &end, 0);
      if (end == c)
        break;
      unsigned long last = v;
      if (*end == '-') {
        const char* hi = end + 1;
        last = std::strtoul(hi, &end, 0);
        if (end == hi)
          last = v;
      }
      for (unsigned long i = v; i <= last && p.at.size() < 100000; i++)
        p.at.push_back(static_cast<u32>(i));
      c = *end ? end + 1 : end;
    }
    return p;
  }();
  return kPlan;
}

bool SnapshotWanted(u32 draw_index) {
  const SnapshotPlan& p = Plan();
  if (p.all)
    return true;
  if (p.every)
    return draw_index % p.every == 0;
  return base::Find(p.at.begin(), p.at.end(), draw_index) != p.at.end();
}

bool DumpWanted(const char* what) {
  static const base::String kSpec =
      kCaptureDump.get() ? kCaptureDump.get() : "";
  if (kSpec.find("none") != base::String::npos)
    return false;
  return kSpec.find("all") != base::String::npos ||
         kSpec.find(what) != base::String::npos;
}

class Line {
 public:
  explicit Line(const char* type) {
    s_ = "{\"t\":\"";
    s_ += type;
    s_ += '"';
  }

  Line& Int(const char* key, long long v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%lld", v);
    return Raw(key, buf);
  }
  Line& U(const char* key, unsigned long long v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%llu", v);
    return Raw(key, buf);
  }
  Line& Hex(const char* key, u64 v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "\"0x%llx\"", (unsigned long long)v);
    return Raw(key, buf);
  }
  Line& Num(const char* key, double v) { return Raw(key, NumText(v)); }
  Line& Bool(const char* key, bool v) { return Raw(key, v ? "true" : "false"); }
  Line& Str(const char* key, const char* v) {
    base::String q = "\"";
    for (const char* c = v; c && *c; c++) {
      if (*c == '"' || *c == '\\')
        q += '\\';
      if (static_cast<unsigned char>(*c) < 0x20) {
        q += ' ';
        continue;
      }
      q += *c;
    }
    q += '"';
    return Raw(key, q);
  }
  Line& Raw(const char* key, const base::String& json) {
    s_ += ",\"";
    s_ += key;
    s_ += "\":";
    s_ += json;
    return *this;
  }

  static base::String NumText(double v) {
    if (std::isnan(v))
      return "NaN";
    if (std::isinf(v))
      return v > 0 ? "Infinity" : "-Infinity";
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.9g", v);
    return buf;
  }
  static base::String HexText(u64 v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "\"0x%llx\"", (unsigned long long)v);
    return buf;
  }
  static base::String IntText(long long v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%lld", v);
    return buf;
  }

  void Emit();

 private:
  base::String s_;
};

class Obj {
 public:
  Obj() : s_("{") {}
  Obj& Int(const char* key, long long v) { return Raw(key, Line::IntText(v)); }
  Obj& U(const char* key, unsigned long long v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%llu", v);
    return Raw(key, buf);
  }
  Obj& Hex(const char* key, u64 v) { return Raw(key, Line::HexText(v)); }
  Obj& Num(const char* key, double v) { return Raw(key, Line::NumText(v)); }
  Obj& Bool(const char* key, bool v) { return Raw(key, v ? "true" : "false"); }
  Obj& Str(const char* key, const char* v) {
    base::String q = "\"";
    for (const char* c = v; c && *c; c++) {
      if (*c == '"' || *c == '\\')
        q += '\\';
      q += *c;
    }
    q += '"';
    return Raw(key, q);
  }
  Obj& Raw(const char* key, const base::String& json) {
    if (s_.size() > 1)
      s_ += ',';
    s_ += '"';
    s_ += key;
    s_ += "\":";
    s_ += json;
    return *this;
  }
  base::String Done() const { return s_ + "}"; }

 private:
  base::String s_;
};

class Arr {
 public:
  Arr() : s_("[") {}
  void Add(const base::String& json) {
    if (s_.size() > 1)
      s_ += ',';
    s_ += json;
  }
  void Add(const Obj& o) { Add(o.Done()); }
  base::String Done() const { return s_ + "]"; }
  bool empty() const { return s_.size() == 1; }  // NOLINT: cheap accessor

 private:
  base::String s_;
};

void Line::Emit() {
  if (!g_file)
    return;
  s_ += "}\n";
  std::fwrite(s_.data(), 1, s_.size(), g_file);
}

struct MemStat {
  bool readable = false;
  u64 hash = 0;
  u64 nonzero = 0;
  u64 sampled = 0;
};

MemStat StatGuest(u64 base, u64 bytes) {
  MemStat s;
  if (!base || !bytes)
    return s;
  const u64 probe = base::Min<u64>(bytes, 1u << 20);
  if (!gpu::IsReadableRange(base, probe))
    return s;
  s.readable = true;
  const auto* p = reinterpret_cast<const u8*>(base);
  u64 h = 1469598103934665603ull;
  const u64 step = probe > 65536 ? probe / 65536 : 1;
  for (u64 i = 0; i < probe; i += step) {
    h = hash::Fnv1a64Mix(h, p[i]);
    s.nonzero += p[i] != 0;
    s.sampled++;
  }
  s.hash = h;
  return s;
}

base::String HexBytes(u64 base, u32 bytes);

u32 ProbeBytes(u64 bytes) {
  return static_cast<u32>(base::Min<u64>(bytes, 16u << 20));
}

base::String GuestObj(u64 base, u64 bytes) {
  const MemStat s = StatGuest(base, bytes);
  Obj o;
  o.Bool("readable", s.readable);
  if (s.readable) {
    o.Hex("hash", s.hash);
    o.U("nonzero", s.nonzero);
    o.U("sampled", s.sampled);
    if (bytes <= 64)
      o.Str("data", HexBytes(base, static_cast<u32>(bytes)).c_str());
  }
  return o.Done();
}

base::String HexBytes(u64 base, u32 bytes) {
  if (!base || !bytes || !gpu::IsReadableRange(base, bytes))
    return "\"\"";
  const auto* p = reinterpret_cast<const u8*>(base);
  base::String s = "\"";
  s.reserve(bytes * 2 + 2);
  static const char* kHex = "0123456789abcdef";
  for (u32 i = 0; i < bytes; i++) {
    s += kHex[p[i] >> 4];
    s += kHex[p[i] & 0xF];
  }
  s += '"';
  return s;
}

u64 GuestCodeHash(u64 addr, u32* out_dwords) {
  if (out_dwords)
    *out_dwords = 0;
  if (!addr || !gpu::IsReadableRange(addr, 8))
    return 0;
  const auto* code = reinterpret_cast<const u32*>(addr);
  u64 h = 1469598103934665603ull;
  for (u32 i = 0; i < 8192; i++) {
    if (!gpu::IsReadableRange(addr + i * 4ull, 4))
      break;
    h = hash::Fnv1a64Mix(h, code[i]);
    if (out_dwords)
      *out_dwords = i + 1;
    if (code[i] == 0xBF810000u)
      break;
  }
  return h;
}

u64 SpirvHash(const base::Vector<u32>& spirv) {
  u64 h = 1469598103934665603ull;
  for (u32 w : spirv)
    h = hash::Fnv1a64Mix(h, w);
  return h;
}

const char* LayoutName(rhi::TextureState layout) {
  switch (layout) {
    case rhi::TextureState::kUndefined:
      return "UNDEFINED";
    case rhi::TextureState::kGeneral:
      return "GENERAL";
    case rhi::TextureState::kColorTarget:
      return "COLOR_ATTACHMENT";
    case rhi::TextureState::kDepthTarget:
      return "DS_ATTACHMENT";
    case rhi::TextureState::kDepthRead:
      return "DS_READ_ONLY";
    case rhi::TextureState::kShaderRead:
      return "SHADER_READ_ONLY";
    case rhi::TextureState::kCopySrc:
      return "TRANSFER_SRC";
    case rhi::TextureState::kCopyDst:
      return "TRANSFER_DST";
    default:
      return "OTHER";
  }
}

float HalfToFloat(u16 value) {
  const u32 sign = static_cast<u32>(value & 0x8000) << 16;
  u32 exponent = (value >> 10) & 0x1F;
  u32 mantissa = value & 0x3FF;
  u32 bits;
  if (!exponent) {
    if (!mantissa) {
      bits = sign;
    } else {
      int unbiased = -14;
      while (!(mantissa & 0x400)) {
        mantissa <<= 1;
        unbiased--;
      }
      bits = sign | (static_cast<u32>(unbiased + 127) << 23) |
             ((mantissa & 0x3FF) << 13);
    }
  } else if (exponent == 0x1F) {
    bits = sign | 0x7F800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof out);
  return out;
}

float PackedUfloat(u32 value, u32 mantissa_bits) {
  const u32 mantissa = value & ((1u << mantissa_bits) - 1);
  const u32 exponent = value >> mantissa_bits;
  if (!exponent)
    return std::ldexp(static_cast<float>(mantissa),
                      -14 - static_cast<int>(mantissa_bits));
  if (exponent == 0x1F)
    return mantissa ? NAN : INFINITY;
  return std::ldexp(1.0f + static_cast<float>(mantissa) / (1u << mantissa_bits),
                    static_cast<int>(exponent) - 15);
}

bool DecodeTexel(const u8* src, rhi::Format fmt, float rgba[4], bool* is_hdr) {
  u32 packed;
  *is_hdr = false;
  switch (fmt) {
    case rhi::Format::kRGBA16Float: {
      const auto* h = reinterpret_cast<const u16*>(src);
      for (int i = 0; i < 4; i++)
        rgba[i] = HalfToFloat(h[i]);
      *is_hdr = true;
      return true;
    }
    case rhi::Format::kRGBA32Float:
      std::memcpy(rgba, src, 16);
      *is_hdr = true;
      return true;
    case rhi::Format::kRGB32Float:
      std::memcpy(rgba, src, 12);
      rgba[3] = 1.0f;
      *is_hdr = true;
      return true;
    case rhi::Format::kRG32Float:
      std::memcpy(rgba, src, 8);
      rgba[2] = 0.0f;
      rgba[3] = 1.0f;
      *is_hdr = true;
      return true;
    case rhi::Format::kR32Float:
      std::memcpy(rgba, src, 4);
      rgba[1] = rgba[2] = rgba[0];
      rgba[3] = 1.0f;
      *is_hdr = true;
      return true;
    case rhi::Format::kRG16Float: {
      const auto* h = reinterpret_cast<const u16*>(src);
      rgba[0] = HalfToFloat(h[0]);
      rgba[1] = HalfToFloat(h[1]);
      rgba[2] = 0.0f;
      rgba[3] = 1.0f;
      *is_hdr = true;
      return true;
    }
    case rhi::Format::kR16Float: {
      const auto* h = reinterpret_cast<const u16*>(src);
      rgba[0] = rgba[1] = rgba[2] = HalfToFloat(h[0]);
      rgba[3] = 1.0f;
      *is_hdr = true;
      return true;
    }
    case rhi::Format::kB10G11R11Float:
      std::memcpy(&packed, src, 4);
      rgba[0] = PackedUfloat(packed & 0x7FF, 6);
      rgba[1] = PackedUfloat((packed >> 11) & 0x7FF, 6);
      rgba[2] = PackedUfloat((packed >> 22) & 0x3FF, 5);
      rgba[3] = 1.0f;
      *is_hdr = true;
      return true;
    case rhi::Format::kRGBA16Unorm: {
      const auto* u = reinterpret_cast<const u16*>(src);
      for (int i = 0; i < 4; i++)
        rgba[i] = u[i] / 65535.0f;
      return true;
    }
    case rhi::Format::kBGRA8Unorm:
    case rhi::Format::kBGRA8Srgb:
      rgba[0] = src[2] / 255.0f;
      rgba[1] = src[1] / 255.0f;
      rgba[2] = src[0] / 255.0f;
      rgba[3] = src[3] / 255.0f;
      return true;
    case rhi::Format::kRGBA8Unorm:
    case rhi::Format::kRGBA8Srgb:
    case rhi::Format::kRGBA8Uint:
      for (int i = 0; i < 4; i++)
        rgba[i] = src[i] / 255.0f;
      return true;
    default:
      return false;
  }
}

u8 ToByte(float v, bool hdr) {
  if (!std::isfinite(v))
    return hdr ? 255 : 0;
  if (hdr) {
    v *= kCaptureExposure.get();
    const float gamma = kCaptureGamma.get();
    if (gamma > 0.0f && gamma != 1.0f)
      v = std::pow(base::Clamp(v, 0.0f, 1.0f), 1.0f / gamma);
  }
  return static_cast<u8>(std::lround(base::Clamp(v, 0.0f, 1.0f) * 255.0f));
}

bool ReadImage(rhi::Texture* image,
               u8 aspect,
               u32 w,
               u32 h,
               u32 texel_bytes,
               rhi::TextureState& layout,
               base::Vector<u8>& out) {
  if (!image || !w || !h)
    return false;
  rhi::BufferDesc desc;
  desc.size = u64(w) * h * texel_bytes;
  desc.usage = rhi::kBufferCopyDst;
  desc.memory = rhi::MemoryKind::kReadback;
  rhi::Buffer* buffer = CreateBuffer(Pool::kOther, desc);
  if (!buffer)
    return false;
  rhi::CommandList* list = BeginImmediate();
  bool ok = list != nullptr;
  if (ok) {
    TransitionImage(list, image, layout, rhi::TextureState::kCopySrc, aspect);
    rhi::BufferTextureCopy copy;
    copy.region.aspect = aspect;
    copy.region.width = w;
    copy.region.height = h;
    list->CopyTextureToBuffer(buffer, image, &copy, 1);
    list->Barrier(rhi::kAccessCopyWrite, rhi::kAccessHostRead);
    ok = EndImmediate(list);
  }
  if (ok)
    out.assign(buffer->mapped(), buffer->mapped() + desc.size);
  Device().Destroy(buffer);
  return ok;
}

struct PixelStats {
  double min[4] = {1e30, 1e30, 1e30, 1e30};
  double max[4] = {-1e30, -1e30, -1e30, -1e30};
  double mean[4] = {};
  u64 nonzero = 0;
  u64 nan = 0;
  u64 count = 0;
};

base::String StatsObj(const PixelStats& s) {
  Obj o;
  Arr mn, mx, mean;
  for (int i = 0; i < 4; i++) {
    mn.Add(Line::NumText(s.count ? s.min[i] : 0.0));
    mx.Add(Line::NumText(s.count ? s.max[i] : 0.0));
    mean.Add(Line::NumText(s.count ? s.mean[i] / double(s.count) : 0.0));
  }
  o.Raw("min", mn.Done());
  o.Raw("max", mx.Done());
  o.Raw("mean", mean.Done());
  o.U("nonzero", s.nonzero);
  o.U("nan", s.nan);
  o.U("texels", s.count);
  return o.Done();
}

bool WriteImagePng(const base::String& path,
                   const u8* src,
                   u32 w,
                   u32 h,
                   rhi::Format fmt,
                   PixelStats* stats) {
  const u32 texel = FormatBytes(fmt);
  base::Vector<u8> rgba(size_t(w) * h * 4);
  for (u64 i = 0; i < u64(w) * h; i++) {
    float v[4] = {0, 0, 0, 1};
    bool hdr = false;
    if (!DecodeTexel(src + i * texel, fmt, v, &hdr)) {
      u8 bgra[4];
      ReadbackPixelBgra(src + i * texel, fmt, bgra);
      v[0] = bgra[2] / 255.0f;
      v[1] = bgra[1] / 255.0f;
      v[2] = bgra[0] / 255.0f;
      v[3] = bgra[3] / 255.0f;
    }
    if (stats) {
      stats->count++;
      bool any = false;
      for (int c = 0; c < 4; c++) {
        if (std::isnan(v[c])) {
          stats->nan++;
          continue;
        }
        stats->min[c] = base::Min<double>(stats->min[c], v[c]);
        stats->max[c] = base::Max<double>(stats->max[c], v[c]);
        stats->mean[c] += v[c];
        any |= c < 3 && v[c] != 0.0f;
      }
      stats->nonzero += any;
    }
    u8* dst = rgba.data() + i * 4;
    for (int c = 0; c < 4; c++)
      dst[c] = ToByte(v[c], hdr && c < 3);
    dst[3] = ToByte(v[3], false);
  }
  return WritePngRgba8(path.c_str(), rgba.data(), w, h);
}

bool WriteDepthPng(const base::String& path,
                   const u8* src,
                   u32 w,
                   u32 h,
                   PixelStats* stats) {
  const auto* d = reinterpret_cast<const float*>(src);
  const u64 n = u64(w) * h;
  float lo = 1e30f, hi = -1e30f;
  for (u64 i = 0; i < n; i++) {
    if (!std::isfinite(d[i])) {
      if (stats)
        stats->nan++;
      continue;
    }
    lo = base::Min(lo, d[i]);
    hi = base::Max(hi, d[i]);
  }
  if (stats) {
    stats->count = n;
    for (int c = 0; c < 4; c++) {
      stats->min[c] = lo;
      stats->max[c] = hi;
    }
    for (u64 i = 0; i < n; i++) {
      if (std::isfinite(d[i])) {
        stats->mean[0] += d[i];
        stats->nonzero += d[i] != 0.0f;
      }
    }
  }
  const float span = (hi > lo) ? (hi - lo) : 1.0f;
  base::Vector<u8> rgba(size_t(n) * 4);
  for (u64 i = 0; i < n; i++) {
    const float t = std::isfinite(d[i]) ? (d[i] - lo) / span : 0.0f;
    const u8 g =
        static_cast<u8>(std::lround(base::Clamp(t, 0.0f, 1.0f) * 255.0f));
    rgba[i * 4 + 0] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = g;
    rgba[i * 4 + 3] = 255;
  }
  return WritePngRgba8(path.c_str(), rgba.data(), w, h);
}

void WriteRawSidecar(const base::String& path, const u8* src, u64 bytes) {
  if (!kCaptureRaw)
    return;
  if (std::FILE* f = std::fopen((path + ".raw").c_str(), "wb")) {
    std::fwrite(src, 1, bytes, f);
    std::fclose(f);
  }
}

void Bc1Colors(const u8* block, u8 out[4][4], bool punchthrough) {
  u16 c0 = u16(block[0] | (block[1] << 8));
  u16 c1 = u16(block[2] | (block[3] << 8));
  auto expand = [](u16 c, u8* p) {
    p[0] = u8((((c >> 11) & 0x1F) * 255 + 15) / 31);
    p[1] = u8((((c >> 5) & 0x3F) * 255 + 31) / 63);
    p[2] = u8(((c & 0x1F) * 255 + 15) / 31);
    p[3] = 255;
  };
  expand(c0, out[0]);
  expand(c1, out[1]);
  if (!punchthrough || c0 > c1) {
    for (int i = 0; i < 3; i++) {
      out[2][i] = u8((2 * out[0][i] + out[1][i]) / 3);
      out[3][i] = u8((out[0][i] + 2 * out[1][i]) / 3);
    }
    out[2][3] = out[3][3] = 255;
  } else {
    for (int i = 0; i < 3; i++) {
      out[2][i] = u8((out[0][i] + out[1][i]) / 2);
      out[3][i] = 0;
    }
    out[2][3] = 255;
    out[3][3] = 0;
  }
}

void Bc4Alpha(const u8* block, u8 out[16]) {
  u8 a[8];
  a[0] = block[0];
  a[1] = block[1];
  if (a[0] > a[1]) {
    for (int i = 1; i < 7; i++)
      a[i + 1] = u8(((7 - i) * a[0] + i * a[1]) / 7);
  } else {
    for (int i = 1; i < 5; i++)
      a[i + 1] = u8(((5 - i) * a[0] + i * a[1]) / 5);
    a[6] = 0;
    a[7] = 255;
  }
  u64 bits = 0;
  for (int i = 0; i < 6; i++)
    bits |= u64(block[2 + i]) << (8 * i);
  for (int i = 0; i < 16; i++)
    out[i] = a[(bits >> (3 * i)) & 7];
}

bool DecodeBlock(u32 dfmt, const u8* block, u8 rgba[16][4]) {
  switch (dfmt) {
    case 35: {
      u8 palette[4][4];
      Bc1Colors(block, palette, true);
      u32 idx;
      std::memcpy(&idx, block + 4, 4);
      for (int i = 0; i < 16; i++)
        std::memcpy(rgba[i], palette[(idx >> (2 * i)) & 3], 4);
      return true;
    }
    case 36: {
      u8 palette[4][4];
      Bc1Colors(block + 8, palette, false);
      u32 idx;
      std::memcpy(&idx, block + 12, 4);
      for (int i = 0; i < 16; i++) {
        std::memcpy(rgba[i], palette[(idx >> (2 * i)) & 3], 4);
        const u8 nibble = (block[i / 2] >> ((i & 1) * 4)) & 0xF;
        rgba[i][3] = u8(nibble * 17);
      }
      return true;
    }
    case 37: {
      u8 alpha[16];
      Bc4Alpha(block, alpha);
      u8 palette[4][4];
      Bc1Colors(block + 8, palette, false);
      u32 idx;
      std::memcpy(&idx, block + 12, 4);
      for (int i = 0; i < 16; i++) {
        std::memcpy(rgba[i], palette[(idx >> (2 * i)) & 3], 4);
        rgba[i][3] = alpha[i];
      }
      return true;
    }
    case 38: {
      u8 red[16];
      Bc4Alpha(block, red);
      for (int i = 0; i < 16; i++) {
        rgba[i][0] = rgba[i][1] = rgba[i][2] = red[i];
        rgba[i][3] = 255;
      }
      return true;
    }
    case 39: {
      u8 red[16], green[16];
      Bc4Alpha(block, red);
      Bc4Alpha(block + 8, green);
      for (int i = 0; i < 16; i++) {
        rgba[i][0] = red[i];
        rgba[i][1] = green[i];
        rgba[i][2] = 0;
        rgba[i][3] = 255;
      }
      return true;
    }
    default:
      return false;
  }
}

bool DecodeGuestTexel(u32 dfmt, u32 nfmt, const u8* src, u8 out[4]) {
  u32 packed;
  switch (dfmt) {
    case 1:
      out[0] = out[1] = out[2] = src[0];
      out[3] = 255;
      return true;
    case 2:
      if (nfmt == 7) {
        out[0] = out[1] = out[2] =
            ToByte(HalfToFloat(u16(src[0] | (src[1] << 8))), true);
      } else {
        out[0] = out[1] = out[2] = src[1];
      }
      out[3] = 255;
      return true;
    case 3:
      out[0] = src[0];
      out[1] = src[1];
      out[2] = 0;
      out[3] = 255;
      return true;
    case 10:
      out[0] = src[0];
      out[1] = src[1];
      out[2] = src[2];
      out[3] = src[3];
      return true;
    case 6:
      std::memcpy(&packed, src, 4);
      out[0] = ToByte(PackedUfloat(packed & 0x7FF, 6), true);
      out[1] = ToByte(PackedUfloat((packed >> 11) & 0x7FF, 6), true);
      out[2] = ToByte(PackedUfloat((packed >> 22) & 0x3FF, 5), true);
      out[3] = 255;
      return true;
    case 8:
    case 9:
      std::memcpy(&packed, src, 4);
      out[dfmt == 8 ? 2 : 0] = u8(((packed & 0x3FF) * 255) / 1023);
      out[1] = u8((((packed >> 10) & 0x3FF) * 255) / 1023);
      out[dfmt == 8 ? 0 : 2] = u8((((packed >> 20) & 0x3FF) * 255) / 1023);
      out[3] = u8(((packed >> 30) & 3) * 85);
      return true;
    case 4: {
      if (nfmt == 7) {
        float f;
        std::memcpy(&f, src, 4);
        out[0] = out[1] = out[2] = ToByte(f * kR32Scale, true);
      } else {
        std::memcpy(&packed, src, 4);
        out[0] = out[1] = out[2] = u8(packed >> 24);
      }
      out[3] = 255;
      return true;
    }
    case 5:
      if (nfmt == 7) {
        const auto* h = reinterpret_cast<const u16*>(src);
        out[0] = ToByte(HalfToFloat(h[0]), true);
        out[1] = ToByte(HalfToFloat(h[1]), true);
      } else {
        out[0] = src[1];
        out[1] = src[3];
      }
      out[2] = 0;
      out[3] = 255;
      return true;
    case 12: {
      const auto* h = reinterpret_cast<const u16*>(src);
      for (int i = 0; i < 4; i++)
        out[i] = nfmt == 7 ? ToByte(HalfToFloat(h[i]), i < 3) : u8(h[i] >> 8);
      return true;
    }
    case 14: {
      const auto* f = reinterpret_cast<const float*>(src);
      for (int i = 0; i < 4; i++)
        out[i] = ToByte(f[i], i < 3);
      return true;
    }
    default:
      return false;
  }
}

bool WriteDecodedTexture(const TexKey& t,
                         const base::Vector<u8>& linear,
                         u32 ew,
                         u32 eh,
                         u32 elem,
                         bool compressed,
                         const base::String& path,
                         const char** reason);

bool DumpGuestTexture(const TexKey& t,
                      const base::String& path,
                      const char** reason) {
  *reason = "";
  const bool compressed = GuestFormatBlockCompressed(t.dfmt);
  const u32 elem = GuestFormatElemBytes(t.dfmt);
  const u32 ew = compressed ? (t.w + 3) / 4 : t.w;
  const u32 eh = compressed ? (t.h + 3) / 4 : t.h;
  const u32 epitch = compressed ? ((t.pitch ? t.pitch : t.w) + 3) / 4
                                : (t.pitch ? t.pitch : t.w);
  if (!t.w || !t.h) {
    *reason = "empty";
    return false;
  }
  gcn::TextureLayout32 layout;
  if (!gcn::BuildTextureLayout32(layout, ew, eh, epitch,
                                 base::Max(1u, t.layers), base::Max(1u, t.mips),
                                 t.tiling, t.pow2_pad, elem)) {
    *reason = "layout";
    return false;
  }
  const u32 mip = u32(base::Min<u64>(kCaptureTexMip, layout.mip_levels - 1));
  if (!gpu::IsReadableRange(t.base, layout.mips[mip].offset +
                                        layout.mips[mip].size)) {
    *reason = "unreadable";
    return false;
  }
  TexKey m = t;
  m.w = base::Max(1u, t.w >> mip);
  m.h = base::Max(1u, t.h >> mip);
  // The detiler writes rows of the mip's padded element width.
  const u32 mew = layout.mips[mip].width, meh = layout.mips[mip].height;
  base::Vector<u8> linear(u64(mew) * meh * elem);
  if (!gcn::DetileTextureMip32(reinterpret_cast<const void*>(t.base),
                               linear.data(), layout, mip, 0)) {
    *reason = "detile";
    return false;
  }
  return WriteDecodedTexture(m, linear, mew, meh, elem, compressed, path,
                             reason);
}

bool WriteDecodedTexture(const TexKey& t,
                         const base::Vector<u8>& linear,
                         u32 ew,
                         u32 eh,
                         u32 elem,
                         bool compressed,
                         const base::String& path,
                         const char** reason) {
  base::Vector<u8> rgba(u64(t.w) * t.h * 4, 0);
  if (compressed) {
    for (u32 by = 0; by < eh; by++) {
      for (u32 bx = 0; bx < ew; bx++) {
        u8 block[16][4];
        if (!DecodeBlock(t.dfmt, linear.data() + (u64(by) * ew + bx) * elem,
                         block)) {
          *reason = "format";
          return false;
        }
        for (u32 y = 0; y < 4; y++) {
          for (u32 x = 0; x < 4; x++) {
            const u32 px = bx * 4 + x, py = by * 4 + y;
            if (px >= t.w || py >= t.h)
              continue;
            std::memcpy(&rgba[(u64(py) * t.w + px) * 4], block[y * 4 + x], 4);
          }
        }
      }
    }
  } else {
    for (u64 i = 0; i < u64(t.w) * t.h; i++) {
      const u32 x = u32(i % t.w), y = u32(i / t.w);
      if (!DecodeGuestTexel(t.dfmt, t.nfmt,
                            linear.data() + (u64(y) * ew + x) * elem,
                            &rgba[i * 4])) {
        *reason = "format";
        return false;
      }
    }
  }
  return WritePngRgba8(path.c_str(), rgba.data(), t.w, t.h);
}

base::String IndirectWords(u64 args) {
  base::String out = "[";
  if (args && gpu::IsReadableRange(args, 20)) {
    const auto* w = reinterpret_cast<const u32*>(args);
    for (u32 i = 0; i < 5; i++)
      base::FormatTo(out, "{}{}", i ? "," : "", w[i]);
  }
  out += "]";
  return out;
}

base::Set<u64> g_frame_shaders;
// Indirect argument blocks the captured frame's draws read.
base::Set<u64> g_frame_indirect;

void DumpShaderListing(u64 addr, u32 dwords) {
  if (!dwords || !g_frame_shaders.insert(addr).second)
    return;
  char path[320];
  std::snprintf(path, sizeof path, "%s_sh_%llx.s", g_prefix.c_str(),
                (unsigned long long)addr);
  std::FILE* f = std::fopen(path, "wb");
  if (!f)
    return;
  u32 span = 8192;
  while (span > dwords && !gpu::IsReadableRange(addr, span * 4ull))
    span /= 2;
  const base::String listing = gcn::ListingAt(addr, base::Max(span, dwords));
  std::fwrite(listing.data(), 1, listing.size(), f);
  std::fclose(f);
}

base::String ShaderObj(u64 addr, const base::Vector<u32>* spirv) {
  Obj o;
  o.Hex("addr", addr);
  u32 dwords = 0;
  o.Hex("guest_hash", GuestCodeHash(addr, &dwords));
  o.U("guest_dwords", dwords);
  DumpShaderListing(addr, dwords);
  if (spirv && !spirv->empty()) {
    o.Hex("spirv_hash", SpirvHash(*spirv));
    o.U("spirv_words", spirv->size());
  }
  return o.Done();
}

base::String TexObj(u32 index,
                    const render::DrawInfo::DrawTex& t,
                    const DrawBindings* b) {
  Obj o;
  o.U("i", index);
  o.Hex("base", t.base);
  o.Hex("src", t.src);
  o.U("w", t.w);
  o.U("h", t.h);
  o.U("depth", t.depth);
  o.U("dfmt", t.dfmt);
  o.U("nfmt", t.nfmt);
  o.Str("format", FormatName(GuestTextureFormat(t.dfmt, t.nfmt)));
  o.U("tiling", t.tiling);
  o.U("pitch", t.pitch);
  o.U("layers", t.layers);
  o.U("base_array", t.base_array);
  o.U("view_layers", t.view_layers);
  o.U("mip_levels", t.mip_levels);
  o.U("base_mip", t.base_mip);
  o.U("view_mips", t.view_mips);
  o.U("min_lod", t.min_lod);
  o.Hex("swizzle", t.swizzle);
  o.Bool("pow2_pad", t.pow2_pad);
  o.Bool("arrayed", t.arrayed);
  o.Bool("is_3d", t.is_3d);
  o.Bool("is_1d", t.is_1d);
  o.Bool("storage", t.storage);
  o.Bool("depth_compare", t.depth_compare);
  o.Bool("force_lod_zero", t.force_lod_zero);
  o.Bool("null_descriptor", t.null_descriptor);
  o.Bool("sampler_valid", t.sampler_valid);
  Arr sampler;
  for (u32 i = 0; i < 4; i++)
    sampler.Add(Line::HexText(t.sampler[i]));
  o.Raw("sampler", sampler.Done());
  const char* how = "unknown";
  u64 resolved = 0;
  if (b && index < b->tex_count) {
    if (b->tex_storage && b->tex_storage[index]) {
      how = "storage";
      resolved = b->tex_storage[index];
    } else if (b->tex_feedback && b->tex_feedback[index]) {
      how = "feedback";
      resolved = b->tex_feedback[index];
    } else if (b->tex_color && b->tex_color[index]) {
      how = "rt";
      resolved = b->tex_color[index];
    } else if (b->tex_depth && b->tex_depth[index]) {
      how = "depth";
      resolved = b->tex_depth[index];
    } else if (b->tex_guest && b->tex_guest[index]) {
      how = "guest";
    } else {
      how = "default";
    }
  }
  o.Str("resolved", how);
  o.Hex("resolved_base", resolved);
  const u32 elem = GuestFormatElemBytes(t.dfmt);
  const bool compressed = GuestFormatBlockCompressed(t.dfmt);
  const u64 stride = t.pitch ? t.pitch : t.w;
  const u64 bytes = compressed ? ((stride + 3) / 4) * ((t.h + 3ull) / 4) * elem
                               : stride * t.h * elem;
  o.Raw("guest", GuestObj(t.base, bytes ? bytes : 4));
  o.Raw("descriptor_src", GuestObj(t.src, 32));
  return o.Done();
}

void NoteTexture(const render::DrawInfo::DrawTex& t) {
  if (!t.base || !t.w || !t.h)
    return;
  TexKey k;
  k.base = t.base;
  k.w = t.w;
  k.h = t.h;
  k.dfmt = t.dfmt;
  k.nfmt = t.nfmt;
  k.tiling = t.tiling;
  k.pitch = t.pitch;
  k.layers = t.layers;
  k.mips = t.mip_levels;
  k.pow2_pad = t.pow2_pad;
  g_frame_texs.insert(k);
}

void QueueSnapshot(rhi::Texture* image,
                   u8 aspect,
                   u32 w,
                   u32 h,
                   rhi::Format fmt,
                   u64 base,
                   bool depth,
                   u32 at_draw,
                   rhi::TextureState& layout) {
  const u32 texel = depth ? 4 : FormatBytes(fmt);
  if (!image || !w || !h || !texel)
    return;
  Snapshot s;
  s.bytes = u64(w) * h * texel;
  s.w = w;
  s.h = h;
  s.fmt = fmt;
  s.base = base;
  s.depth = depth;
  s.at_draw = at_draw;
  s.image = image;
  rhi::BufferDesc desc;
  desc.size = s.bytes;
  desc.usage = rhi::kBufferCopyDst;
  desc.memory = rhi::MemoryKind::kReadback;
  s.buffer = CreateBuffer(Pool::kOther, desc);
  if (!s.buffer)
    return;
  TransitionImage(g_frame.list, image, layout, rhi::TextureState::kCopySrc,
                  aspect);
  rhi::BufferTextureCopy copy;
  copy.region.aspect = aspect;
  copy.region.width = w;
  copy.region.height = h;
  g_frame.list->CopyTextureToBuffer(s.buffer, image, &copy, 1);
  g_snapshots.push_back(s);
}

void SnapshotOpenRegion(u32 draw_index) {
  if (!g_region.open)
    return;
  u64 mrt[8];
  const u32 n = base::Min(g_region.cur_mrt_count, 8u);
  for (u32 i = 0; i < n; i++)
    mrt[i] = g_region.cur_mrt[i];
  const u64 depth_base = g_region.cur_depth;
  EndRegion();
  const bool watch_only = kRtWatchOnly && kRtWatch.get();
  for (u32 i = 0; i < n && !watch_only; i++) {
    auto it = g_rts.find(mrt[i]);
    if (it == g_rts.end())
      continue;
    RTarget& rt = it->second;
    QueueSnapshot(rt.texture, rhi::kAspectColor, rt.w, rt.h, rt.fmt, mrt[i],
                  false, draw_index, rt.layout);
  }
  auto dit = g_depths.find(depth_base);
  if (dit != g_depths.end() && !watch_only) {
    DepthTarget& dt = dit->second;
    QueueSnapshot(dt.texture, rhi::kAspectDepth, dt.w, dt.h, kDepthFormat,
                  depth_base, true, draw_index, dt.layout);
  }
  const u64 watch = kRtWatch.get();
  if (watch && (watch_only || base::Find(mrt, mrt + n, watch) == mrt + n)) {
    auto wit = g_rts.find(watch);
    const bool written = base::Find(mrt, mrt + n, watch) != mrt + n;
    if (wit != g_rts.end() && watch_only && kRtWatchWidth.get() &&
        (!written || wit->second.w != kRtWatchWidth.get()))
      return;
    if (wit != g_rts.end())
      QueueSnapshot(wit->second.texture, rhi::kAspectColor, wit->second.w,
                    wit->second.h, wit->second.fmt, watch, false, draw_index,
                    wit->second.layout);
  }
}

void DrainSnapshots() {
  if (g_snapshots.empty())
    return;
  Device().WaitIdle();
  for (Snapshot& s : g_snapshots) {
    char name[256];
    std::snprintf(name, sizeof name, "%s_d%04u_%s_%#llx_%ux%u.png",
                  g_prefix.c_str(), s.at_draw, s.depth ? "depth" : "rt",
                  (unsigned long long)s.base, s.w, s.h);
    PixelStats stats;
    const u8* bytes = s.buffer->mapped();
    const bool ok = s.depth
                        ? WriteDepthPng(name, bytes, s.w, s.h, &stats)
                        : WriteImagePng(name, bytes, s.w, s.h, s.fmt, &stats);
    WriteRawSidecar(name, bytes, s.bytes);
    Line l("dump");
    l.U("seq", g_seq++)
        .Str("kind", s.depth ? "depth" : "rt")
        .Str("when", "mid-frame")
        .Int("after_draw", s.at_draw)
        .Hex("base", s.base)
        .Hex("image", reinterpret_cast<u64>(s.image))
        .U("w", s.w)
        .U("h", s.h)
        .Str("format", FormatName(s.depth ? kDepthFormat : s.fmt))
        .Str("file", ok ? name : "")
        .Raw("stats", StatsObj(stats));
    l.Emit();
    Device().Destroy(s.buffer);
  }
  g_snapshots.clear();
}

void DumpFrameResources() {
  if (DumpWanted("rt")) {
    for (auto& kv : g_rts) {
      RTarget& rt = kv.second;
      if (!rt.used_this_frame && !rt.ever_rendered)
        continue;
      base::Vector<u8> bytes;
      if (!ReadImage(rt.texture, rhi::kAspectColor, rt.w, rt.h,
                     FormatBytes(rt.fmt), rt.layout, bytes))
        continue;
      rt.submitted_layout = rt.layout;
      char name[256];
      std::snprintf(name, sizeof name, "%s_end_rt_%#llx_%ux%u.png",
                    g_prefix.c_str(), (unsigned long long)kv.first, rt.w, rt.h);
      PixelStats stats;
      const bool ok =
          WriteImagePng(name, bytes.data(), rt.w, rt.h, rt.fmt, &stats);
      WriteRawSidecar(name, bytes.data(), bytes.size());
      Line l("dump");
      l.U("seq", g_seq++)
          .Str("kind", "rt")
          .Str("when", "frame-end")
          .Hex("base", kv.first)
          .Hex("image", reinterpret_cast<u64>(rt.texture))
          .U("w", rt.w)
          .U("h", rt.h)
          .Str("format", FormatName(rt.fmt))
          .U("draws", rt.draws)
          .Bool("used_this_frame", rt.used_this_frame)
          .Hex("last_vs", rt.last_vs)
          .Hex("last_ps", rt.last_ps)
          .Hex("last_cbuf_mask", rt.last_cbuf_mask)
          .Hex("last_rawbuf_mask", rt.last_rawbuf_mask)
          .Str("file", ok ? name : "")
          .Raw("stats", StatsObj(stats));
      l.Emit();
    }
  }
  if (DumpWanted("depth")) {
    for (auto& kv : g_depths) {
      DepthTarget& dt = kv.second;
      if (!dt.used_this_frame)
        continue;
      base::Vector<u8> bytes;
      if (!ReadImage(dt.texture, rhi::kAspectDepth, dt.w, dt.h, 4, dt.layout,
                     bytes))
        continue;
      dt.submitted_layout = dt.layout;
      char name[256];
      std::snprintf(name, sizeof name, "%s_end_depth_%#llx_%ux%u.png",
                    g_prefix.c_str(), (unsigned long long)kv.first, dt.w, dt.h);
      PixelStats stats;
      const bool ok = WriteDepthPng(name, bytes.data(), dt.w, dt.h, &stats);
      WriteRawSidecar(name, bytes.data(), bytes.size());
      Line l("dump");
      l.U("seq", g_seq++)
          .Str("kind", "depth")
          .Str("when", "frame-end")
          .Hex("base", kv.first)
          .U("w", dt.w)
          .U("h", dt.h)
          .Str("format", FormatName(kDepthFormat))
          .Str("file", ok ? name : "")
          .Raw("stats", StatsObj(stats));
      l.Emit();
    }
  }
  if (DumpWanted("gputex")) {
    for (const TexKey& t : g_frame_texs) {
      base::Vector<u8> raw;
      u32 w = 0, h = 0;
      rhi::Format fmt = rhi::Format::kUndefined;
      const u32 mip = u32(kCaptureTexMip);
      if (!DebugReadTextureMip(t.base, mip, raw, &w, &h, &fmt))
        continue;
      char name[256];
      std::snprintf(name, sizeof name, "%s_gputex_%#llx_mip%u_%ux%u_f%u.bin",
                    g_prefix.c_str(), (unsigned long long)t.base, mip, w, h,
                    unsigned(fmt));
      if (std::FILE* f = std::fopen(name, "wb")) {
        std::fwrite(raw.data(), 1, raw.size(), f);
        std::fclose(f);
      }
    }
  }
  if (DumpWanted("tex")) {
    for (const TexKey& t : g_frame_texs) {
      char name[256];
      if (t.dfmt == 4 && t.nfmt == 7) {
        std::snprintf(name, sizeof name, "%s_tex_%#llx_%ux%u_d%u_n%u_x%g.png",
                      g_prefix.c_str(), (unsigned long long)t.base, t.w, t.h,
                      t.dfmt, t.nfmt, (double)kR32Scale);
      } else
        std::snprintf(name, sizeof name, "%s_tex_%#llx_%ux%u_d%u_n%u.png",
                      g_prefix.c_str(), (unsigned long long)t.base, t.w, t.h,
                      t.dfmt, t.nfmt);
      const char* reason = "";
      const bool ok = DumpGuestTexture(t, name, &reason);
      Line l("dump");
      l.U("seq", g_seq++)
          .Str("kind", "tex")
          .Str("when", "frame-end")
          .Hex("base", t.base)
          .U("w", t.w)
          .U("h", t.h)
          .U("dfmt", t.dfmt)
          .U("nfmt", t.nfmt)
          .U("tiling", t.tiling)
          .Str("format", FormatName(GuestTextureFormat(t.dfmt, t.nfmt)))
          .Str("file", ok ? name : "")
          .Str("skipped", ok ? "" : reason);
      l.Emit();
    }
  }
}

}  // namespace

bool WantValidation() {
  static const bool kWant = kValidate.get() || kSyncValidate.get();
  return kWant;
}

bool WantSyncValidation() {
  static const bool kWant = kSyncValidate.get();
  return kWant;
}

void OnDeviceMessage(const char* level,
                     const char* id,
                     const char* labels,
                     const char* message) {
  g_validation_messages++;
  BASE_LOGI("vkval", "{} f{} draw#{} [{}] {}: {}", level, g_frame.num,
            g_frame.draws, labels, id, message);
  if (g_recording) {
    Line l("validation");
    l.U("seq", g_seq++)
        .Str("severity", level)
        .Int("draw", int(g_draw_seq))
        .Int("frame_draw", int(g_frame.draws))
        .Str("id", id)
        .Str("labels", labels)
        .Str("message", message);
    l.Emit();
  }
}

const char* ObjectName(u64 handle) {
  auto it = NameTable().find(handle);
  return it == NameTable().end() ? "" : it->second.c_str();
}

namespace {
rhi::Buffer* g_vs_probe_buffer = nullptr;

void ClearVsProbe() {
  if (!g_vs_probe_buffer)
    return;
  // Earlier frames still in flight would write their slots after the clear.
  Device().WaitIdle();
  std::memset(g_vs_probe_buffer->mapped(), 0,
                size_t(gcn::kVsProbeSlots) * gcn::kVsProbeSlotWords * 4);
}

// One line per written slot: instance vertex tag0 tag1 r0 r1 r2 r3 (hex).
void DumpVsProbe() {
  if (!g_vs_probe_buffer)
    return;
  const base::String path = g_prefix + "_vsprobe.txt";
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f)
    return;
  const auto* w = reinterpret_cast<const u32*>(g_vs_probe_buffer->mapped());
  u32 written = 0, torn = 0;
  for (u32 s = 0; s < gcn::kVsProbeSlots; s++) {
    const u32* e = w + size_t(s) * gcn::kVsProbeSlotWords;
    if ((e[2] & 0xFF000000u) != gcn::kVsProbeMark)
      continue;
    const u32 vmask = (1u << gcn::VsProbeVertexBits()) - 1;
    u32 check = s & vmask;
    for (u32 i = 0; i < 7; i++)
      check = check * 0x9E3779B1u + e[i];
    if (check != e[7]) {
      torn++;
      continue;
    }
    std::fprintf(f, "%u %u %08x %08x %08x %08x %08x %08x\n", e[2] & 0xFFFFFF,
                 s & vmask, e[0], e[1], e[3],
                 e[4], e[5], e[6]);
    written++;
  }
  std::fclose(f);
  BASE_LOGI("gpucap", "vs probe: {} invocations, {} torn slots dropped -> {}",
            written, torn, path.c_str());
}

rhi::Buffer* g_mesh_probe_buffer = nullptr;

void ClearMeshProbe() {
  if (!g_mesh_probe_buffer)
    return;
  Device().WaitIdle();
  *reinterpret_cast<u32*>(g_mesh_probe_buffer->mapped()) = 0;
}

// Slot layout: rdna::TranslateMesh. Sorted into draws (by root, argument and
// draw parameters), then workgroups, then lanes.
void DumpMeshProbe() {
  if (!g_mesh_probe_buffer)
    return;
  const base::String path = g_prefix + "_meshprobe.txt";
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f)
    return;
  Device().WaitIdle();
  constexpr u32 kWords = gcn::kMeshProbeSlotWords;
  const auto* w = reinterpret_cast<const u32*>(g_mesh_probe_buffer->mapped());
  const u32 allocated = w[0];
  const u32 slots = base::Min(allocated, gcn::kMeshProbeSlots);
  base::Vector<const u32*> entries;
  u32 torn = 0;
  for (u32 s = 0; s < slots; s++) {
    const u32* e = w + size_t(s + 1) * kWords;
    u32 check = s;
    for (u32 i = 0; i < kWords - 1; i++)
      check = check * 0x9E3779B1u + e[i];
    if (e[0] != gcn::kMeshProbeMark || check != e[kWords - 1]) {
      torn++;
      continue;
    }
    entries.push_back(e);
  }
  static constexpr u32 kOrder[] = {18, 19, 20, 21, 13, 14, 15, 2, 1, 3};
  base::Sort(entries.begin(), entries.end(), [](const u32* a, const u32* b) {
    for (u32 i : kOrder)
      if (a[i] != b[i])
        return a[i] < b[i];
    return false;
  });
  const auto same = [](const u32* a, const u32* b, u32 n) {
    for (u32 i = 0; i < n; i++)
      if (a[kOrder[i]] != b[kOrder[i]])
        return false;
    return true;
  };
  const auto as_float = [](u32 bits) {
    float v;
    std::memcpy(&v, &bits, 4);
    return double(v);
  };
  std::fprintf(f,
               "# %zu invocations, %u torn, %u past the %u-slot capacity\n",
               static_cast<size_t>(entries.size()), torn,
               allocated > slots ? allocated - slots : 0u,
               gcn::kMeshProbeSlots);
  const u32* prev = nullptr;
  for (const u32* e : entries) {
    if (!prev || !same(prev, e, 7))
      std::fprintf(f,
                   "draw root=%08x%08x arg=%u indirect=%u input_count=%u "
                   "first_vertex=%u first_instance=%u max=%uv/%up\n",
                   e[19], e[18], e[20], e[21], e[13], e[14], e[15],
                   e[7] & 0xffff, e[7] >> 16);
    if (!prev || !same(prev, e, 9))
      std::fprintf(f, "  wg %u,%u out=%uv/%up alloc=%uv/%up\n", e[1], e[2],
                   e[4], e[5], e[6] & 0xffff, e[6] >> 16);
    std::fprintf(f, "    lane %u v5=%u s3=%08x prim=%08x", e[3], e[16], e[17],
                 e[8]);
    if (e[8] & 0x80000000u)
      std::fprintf(f, " (null)");
    else
      std::fprintf(f, " (%u %u %u)", e[8] & 0x3ff, (e[8] >> 10) & 0x3ff,
                   (e[8] >> 20) & 0x3ff);
    std::fprintf(f, " pos=%g %g %g %g", as_float(e[9]), as_float(e[10]),
                 as_float(e[11]), as_float(e[12]));
    if (e[26])
      std::fprintf(f, " probe=%08x %08x %08x %08x\n", e[22], e[23], e[24],
                   e[25]);
    else
      std::fprintf(f, " probe=-\n");
    prev = e;
  }
  std::fclose(f);
  BASE_LOGI("gpucap", "mesh probe: {} invocations, {} torn slots -> {}",
            entries.size(), torn, path.c_str());
}
}  // namespace

void InitMeshProbe() {
  if (gcn::g_mesh_probe || !Device().caps().buffer_address)
    return;
  rhi::BufferDesc desc;
  desc.size = u64(gcn::kMeshProbeSlots + 1) * gcn::kMeshProbeSlotWords * 4;
  desc.usage = rhi::kBufferStorage | rhi::kBufferAddress;
  desc.memory = rhi::MemoryKind::kReadback;
  desc.name = "mesh probe";
  g_mesh_probe_buffer = CreateBuffer(Pool::kOther, desc);
  if (!g_mesh_probe_buffer || !g_mesh_probe_buffer->mapped() ||
      !g_mesh_probe_buffer->address())
    return;
  ClearMeshProbe();
  gcn::g_mesh_probe = g_mesh_probe_buffer->address();
  BASE_LOGI("gpucap", "mesh probe armed");
}

void InitVsProbe() {
  if (gcn::g_vs_probe || !gcn::VsProbeShader() ||
      !Device().caps().buffer_address)
    return;
  rhi::BufferDesc desc;
  desc.size = u64(gcn::kVsProbeSlots) * gcn::kVsProbeSlotWords * 4;
  desc.usage = rhi::kBufferStorage | rhi::kBufferAddress;
  desc.memory = rhi::MemoryKind::kReadback;
  desc.name = "vs register probe";
  g_vs_probe_buffer = CreateBuffer(Pool::kOther, desc);
  if (!g_vs_probe_buffer || !g_vs_probe_buffer->mapped() ||
      !g_vs_probe_buffer->address())
    return;
  ClearVsProbe();
  gcn::g_vs_probe = g_vs_probe_buffer->address();
  BASE_LOGI("gpucap", "vs probe armed for vs {:#x}",
            (unsigned long long)gcn::VsProbeShader());
}

void FrameBegin(int frame_num) {
  if (!Armed() || g_finished)
    return;
  if (!g_start_ns)
    g_start_ns = NowNs();
  if (!g_frames_left) {
    bool trigger = g_cs_trigger;
    if (kCaptureFrame.get() > 0 && frame_num == kCaptureFrame.get())
      trigger = true;
    // _AFTER and _BUSY together want a busy frame after that time.
    const bool late =
        kCaptureAfter.get() > 0.f &&
        double(NowNs() - g_start_ns) / 1e9 >= double(kCaptureAfter.get());
    const bool busy =
        kCaptureBusy.get() > 0 && g_frame.draws >= u32(kCaptureBusy.get());
    if (kCaptureAfter.get() > 0.f && kCaptureBusy.get() > 0)
      trigger = trigger || (late && busy);
    else if (CaptureVsKey() != 0)
      ;  // _AFTER only gates the vertex-shader trigger (NoteDrawShader)
    else
      trigger = trigger || late || busy;
    if (!trigger)
      return;
    g_frames_left = base::Max(1, kCaptureCount.get());
    ClearVsProbe();
    g_armed_frame = frame_num;
    const char* dir = kCaptureDir;
    g_dir = (dir && *dir) ? dir : (base::String(DumpDir()) + "/gpucap");
    io::MakeDirectory(g_dir.c_str(), 0755);
  }

  if (g_file) {
    std::fclose(g_file);
    g_file = nullptr;
  }
  char prefix[256];
  std::snprintf(prefix, sizeof prefix, "%s/frame_%d", g_dir.c_str(), frame_num);
  g_prefix = prefix;
  const base::String path = g_prefix + ".jsonl";
  g_file = std::fopen(path.c_str(), "wb");
  if (!g_file) {
    BASE_LOGI("gpucap", "cannot open {}", path.c_str());
    g_frames_left = 0;
    return;
  }
  ClearMeshProbe();
  g_recording = true;
  g_frame_num = frame_num;
  g_seq = 0;
  g_draw_seq = 0;
  g_frame_texs.clear();
  g_frame_shaders.clear();
  g_frame_indirect.clear();
  BASE_LOGI("gpucap", "capturing frame {} -> {}", frame_num, path.c_str());
  Line l("capture");
  l.Int("version", 1)
      .Int("frame", frame_num)
      .Int("armed_frame", g_armed_frame)
      .Str("dir", g_dir.c_str())
      .Num("exposure", double(kCaptureExposure.get()))
      .Num("gamma", double(kCaptureGamma.get()))
      .Bool("validation", WantValidation())
      .Str("dump", kCaptureDump.get() ? kCaptureDump.get() : "");
  l.Emit();
  Line f("frame_begin");
  f.U("seq", g_seq++).Int("frame", frame_num);
  f.Emit();
}

void FrameEnd(Renderer& renderer, u64 scanout_base) {
  if (!g_recording)
    return;
  // What the draws' indirect arguments hold once the frame's GPU work is
  // done; indirect_cpu is what guest memory held when each draw was recorded.
  for (const u64 args : g_frame_indirect) {
    if (!args || !FlushCsWritesRange(renderer, args, 20, "capture-indirect"))
      continue;
    Line l("indirect_end");
    l.U("seq", g_seq++).Hex("args", args).Raw("words", IndirectWords(args));
    l.Emit();
  }
  DrainSnapshots();
  DumpFrameResources();
  DumpVsProbe();
  DumpMeshProbe();
  Line l("frame_end");
  l.U("seq", g_seq++)
      .Int("frame", g_frame_num)
      .U("draws", g_draw_seq)
      .U("backend_draws", g_frame.draws)
      .U("validation_messages", g_validation_messages)
      .Hex("scanout", scanout_base);
  l.Emit();
  std::fclose(g_file);
  g_file = nullptr;
  g_recording = false;
  if (--g_frames_left <= 0) {
    g_finished = true;
    BASE_LOGI("gpucap", "capture complete: {}*.jsonl", g_dir.c_str());
    if (kExitAfter) {
      std::fflush(nullptr);
      std::_Exit(0);
    }
  }
}

void RegionBegin(const RegionInfo& region) {
  if (!g_recording)
    return;
  Arr colors;
  for (u32 i = 0; i < region.mrt_count && i < 8; i++) {
    Obj o;
    o.U("i", i);
    o.Hex("base", region.mrt_base[i]);
    o.Hex("info", region.mrt_info[i]);
    o.Str("format", FormatName(ColorTargetFormat(region.mrt_info[i])));
    o.Str("load_op", (region.color_clear_mask & (1u << i)) ? "CLEAR" : "LOAD");
    auto it = g_rts.find(region.mrt_base[i]);
    if (it != g_rts.end()) {
      o.U("image_w", it->second.w);
      o.U("image_h", it->second.h);
      o.Str("layout", LayoutName(it->second.layout));
      o.U("draws_so_far", it->second.draws);
    }
    colors.Add(o);
  }
  Line l("region_begin");
  l.U("seq", g_seq++)
      .Int("after_draw", int(g_draw_seq))
      .U("w", region.width)
      .U("h", region.height)
      .Raw("color", colors.Done())
      .Hex("depth", region.depth_base)
      .Hex("stencil", region.stencil_base)
      .Str("depth_load_op", region.depth_clear ? "CLEAR" : "LOAD")
      .Num("depth_clear_value", region.depth_clear_value);
  l.Emit();
}

void RegionEnd() {
  if (!g_recording)
    return;
  Line l("region_end");
  l.U("seq", g_seq++).Int("after_draw", int(g_draw_seq));
  l.Emit();
}

void RecordDraw(const render::DrawInfo& d,
                const char* path,
                const DrawBindings* b) {
  if (!g_recording)
    return;
  const u32 index = g_draw_seq++;
  if (kCaptureIndices && d.index_data && d.index_count) {
    const u64 bytes = u64(d.index_count) *
                      (d.index_type == 1 ? 4u : d.index_type == 2 ? 1u : 2u);
    char name[512];
    std::snprintf(name, sizeof name, "%s_d%04u_idx.bin", g_prefix.c_str(),
                  index);
    if (gpu::IsReadableRange(reinterpret_cast<u64>(d.index_data), bytes))
      if (FILE* f = std::fopen(name, "wb")) {
        std::fwrite(d.index_data, 1, bytes, f);
        std::fclose(f);
      }
  }
  // Draws of the DELTA_GPU_GCN_VSVGPR_VS shader carry everything a CPU replay
  // needs: full buffer contents and the fetch shader listing.
  const bool probed = gcn::IsVsProbeShader(d.vs_addr);
  if (probed)
    DumpShaderListing(
        d.vs_user_data[0] | u64(d.vs_user_data[1] & 0xFFFF) << 32, 64);

  Arr rts;
  for (u32 i = 0; i < d.mrt_count && i < 8; i++) {
    Obj o;
    o.U("i", i);
    o.Hex("base", d.mrt_base[i]);
    o.Hex("info", d.mrt_info[i]);
    o.Str("format", FormatName(ColorTargetFormat(d.mrt_info[i])));
    o.Hex("blend_control", d.mrt_blend[i]);
    o.Bool("blend_enable", (d.mrt_blend_mask >> i) & 1);
    Arr clear;
    clear.Add(Line::HexText(d.mrt_clear_word[i][0]));
    clear.Add(Line::HexText(d.mrt_clear_word[i][1]));
    o.Raw("clear_word", clear.Done());
    o.Hex("dcc_base", d.mrt_dcc_base[i]);
    rts.Add(o);
  }

  Arr vbufs;
  for (u32 i = 0; i < d.num_vbufs && i < 8; i++) {
    Obj o;
    o.U("i", i);
    o.Hex("base", reinterpret_cast<u64>(d.vbufs[i].data));
    o.U("stride", d.vbufs[i].stride);
    o.U("records", d.vbufs[i].num_records);
    o.Raw("guest", GuestObj(reinterpret_cast<u64>(d.vbufs[i].data),
                            u64(d.vbufs[i].stride) * d.vbufs[i].num_records));
    if (probed)
      o.Raw("data", HexBytes(reinterpret_cast<u64>(d.vbufs[i].data),
                             ProbeBytes(u64(d.vbufs[i].stride) *
                                        d.vbufs[i].num_records)));
    vbufs.Add(o);
  }
  Arr vattrs;
  for (u32 i = 0; i < d.num_vattrs && i < 8; i++) {
    Obj o;
    o.U("location", d.vattrs[i].location);
    o.U("binding", d.vattrs[i].binding);
    o.U("offset", d.vattrs[i].offset);
    o.U("num_comps", d.vattrs[i].num_comps);
    o.U("dfmt", d.vattrs[i].dfmt);
    o.U("nfmt", d.vattrs[i].nfmt);
    o.Str("format",
          FormatName(VertexFormat(d.vattrs[i].dfmt, d.vattrs[i].nfmt)));
    vattrs.Add(o);
  }

  Arr texs;
  const u32 ntex = base::Min<u32>(d.num_texs, 24);
  for (u32 i = 0; i < ntex; i++) {
    texs.Add(TexObj(i, d.texs[i], b));
    NoteTexture(d.texs[i]);
  }

  Arr cbufs;
  const u32 cbuf_cap =
      probed || kCaptureCbufBytes.get() < 0 ? 0 : u32(kCaptureCbufBytes.get());
  for (u32 i = 0; i < d.num_cbufs && i < base::ArraySize(d.cbufs); i++) {
    if (!d.cbufs[i].base && !d.cbufs[i].size)
      continue;
    Obj o;
    o.U("i", i);
    o.Hex("base", d.cbufs[i].base);
    o.U("size", d.cbufs[i].size);
    o.Bool("staged", b ? ((b->cbuf_mask >> i) & 1) != 0 : false);
    o.Raw("guest", GuestObj(d.cbufs[i].base, d.cbufs[i].size));
    const u32 bytes =
        cbuf_cap ? base::Min(cbuf_cap, d.cbufs[i].size) : d.cbufs[i].size;
    o.Raw("data", HexBytes(d.cbufs[i].base, bytes));
    cbufs.Add(o);
  }
  Arr bufs;
  for (u32 i = 0; i < d.num_bufs && i < render::DrawInfo::kMaxBuffers; i++) {
    if (!d.bufs[i].base && !d.bufs[i].size)
      continue;
    Obj o;
    o.U("i", i);
    o.Hex("base", d.bufs[i].base);
    o.U("size", d.bufs[i].size);
    o.U("stride", d.bufs[i].stride);
    o.Bool("staged", b ? ((b->rawbuf_mask >> i) & 1) != 0 : false);
    o.Raw("guest", GuestObj(d.bufs[i].base, d.bufs[i].size));
    if (probed)
      o.Raw("data", HexBytes(d.bufs[i].base, ProbeBytes(d.bufs[i].size)));
    bufs.Add(o);
  }

  u64 predicate_offset = 0;
  Obj depth;
  depth.Hex("base", d.depth_base);
  depth.Hex("htile", d.depth_htile_base);
  depth.Bool("valid", d.depth_valid);
  depth.Bool("test", d.depth_test_enable);
  depth.Bool("write", d.depth_write_enable);
  depth.U("func", d.depth_func);
  depth.Num("clear", d.depth_clear);
  depth.Hex("control", d.depth_control);
  Obj stencil;
  stencil.Hex("base", d.stencil_base);
  stencil.Bool("enable", d.stencil_enable);
  stencil.Bool("backface", d.stencil_backface_enable);
  stencil.Hex("control", d.stencil_control);
  stencil.Hex("refmask", d.stencil_refmask);
  stencil.Hex("refmask_bf", d.stencil_refmask_bf);
  stencil.U("clear", d.stencil_clear);

  Obj viewport;
  viewport.Num("x_scale", d.viewport_x_scale);
  viewport.Num("x_offset", d.viewport_x_offset);
  viewport.Num("y_scale", d.viewport_y_scale);
  viewport.Num("y_offset", d.viewport_y_offset);
  viewport.Num("vk_x", d.viewport_x_offset - d.viewport_x_scale);
  viewport.Num("vk_y", d.viewport_y_offset - d.viewport_y_scale);
  viewport.Num("vk_w", d.viewport_x_scale * 2.0f);
  viewport.Num("vk_h", d.viewport_y_scale * 2.0f);
  viewport.Num("z_scale", d.viewport_z_scale);
  viewport.Num("z_offset", d.viewport_z_offset);

  Arr vs_ud, ps_ud;
  for (u32 i = 0; i < base::ArraySize(d.vs_user_data); i++) {
    vs_ud.Add(Line::HexText(d.vs_user_data[i]));
    ps_ud.Add(Line::HexText(d.ps_user_data[i]));
  }

  Line l("draw");
  l.U("seq", g_seq++)
      .U("queue", render::g_submit_queue)
      .Int("frame", g_frame_num)
      .U("draw", index)
      .U("frame_draw", g_frame.draws)
      .Str("path", path)
      .Hex("rt", d.rt_base)
      .U("rt_w", d.rt_w)
      .U("rt_h", d.rt_h)
      .Raw("color_targets", rts.Done())
      .Hex("target_mask", d.target_mask)
      .Hex("shader_mask", d.shader_mask)
      .Hex("col_format", d.col_format)
      .Hex("color_control", d.color_control)
      .Bool("blend_enable", d.blend_enable)
      .Hex("blend_control", d.blend_control)
      .Raw("depth", depth.Done())
      .Raw("stencil", stencil.Done())
      .Raw("viewport", viewport.Done())
      .U("cull_mode", d.cull_mode)
      .Bool("front_ccw", d.front_ccw)
      .U("prim_type", d.prim_type)
      .Bool("clear_rect", d.is_clear_rect)
      .Bool("indexed", d.index_data != nullptr)
      .Hex("packet_op", d.packet_op)
      .Hex("indirect_args", d.indirect_args)
      .Hex("index_base", reinterpret_cast<u64>(d.index_data))
      .U("index_count", d.index_count)
      .U("index_type", d.index_type)
      .U("vertex_count", d.vertex_count)
      .U("instance_count", d.instance_count)
      .Hex("indirect", d.indirect_args)
      .Raw("indirect_cpu", (g_frame_indirect.insert(d.indirect_args),
                            IndirectWords(d.indirect_args)))
      .Bool("predicated", GuestPredicate(&predicate_offset) != nullptr)
      .Raw("vbufs", vbufs.Done())
      .Raw("vattrs", vattrs.Done())
      .Raw("textures", texs.Done())
      .Raw("cbufs", cbufs.Done())
      .Raw("bufs", bufs.Done())
      .Raw("vs", ShaderObj(d.vs_addr, d.recomp ? &d.recomp->vs_spirv : nullptr))
      .Raw("ps", ShaderObj(d.ps_addr, d.recomp ? &d.recomp->fs_spirv : nullptr))
      .Hex("es_addr", d.es_addr)
      .Hex("gs_addr", d.gs_addr)
      .Hex("gs_user_data_addr", d.gs_user_data_addr)
      .Bool("neo", d.ps4_neo)
      .Raw("vs_user_data", vs_ud.Done())
      .Raw("ps_user_data", ps_ud.Done());
  l.Emit();

  if (SnapshotWanted(index))
    SnapshotOpenRegion(index);
}

void RecordDecline(const char* reason) {
  if (!g_recording)
    return;
  Line l("decline");
  l.U("seq", g_seq++).Int("after_draw", int(g_draw_seq)).Str("reason", reason);
  l.Emit();
}

static void RecordDispatchInfo(const render::ComputeInfo& ci,
                               const char* type) {
  if (!g_recording)
    return;
  Arr textures;
  for (u32 i = 0; i < ci.num_tex && i < render::ComputeInfo::kMaxTextures;
       i++) {
    textures.Add(TexObj(ci.tex[i].binding, ci.tex[i].tex, nullptr));
    NoteTexture(ci.tex[i].tex);
  }
  Arr res;
  for (u32 i = 0; i < ci.num_res && i < render::ComputeInfo::kMaxResources;
       i++) {
    const auto& r = ci.res[i];
    Obj o;
    o.U("binding", r.binding);
    o.Hex("base", r.base);
    o.U("size", r.size);
    o.U("guest_size", r.guest_size);
    o.Bool("shader_writes", r.shader_writes);
    o.Bool("written", r.written);
    o.Bool("zero_fill", r.zero_fill);
    o.Bool("image_staging", r.image_staging);
    o.U("width", r.width);
    o.U("height", r.height);
    o.U("pitch", r.pitch);
    o.U("layers", r.layers);
    o.U("mip_levels", r.mip_levels);
    o.U("tiling_idx", r.tiling_idx);
    o.U("elem_bytes", r.elem_bytes);
    o.U("dfmt", r.dfmt);
    o.Raw("guest", GuestObj(r.base, r.guest_size ? r.guest_size : r.size));
    res.Add(o);
  }
  Arr ud;
  for (u32 i = 0; i < 16; i++)
    ud.Add(Line::HexText(ci.user_data[i]));
  Arr groups, group_base;
  for (u32 i = 0; i < 3; i++) {
    groups.Add(Line::IntText(ci.groups[i]));
    group_base.Add(Line::IntText(ci.group_base[i]));
  }
  Line l(type);
  l.U("seq", g_seq++)
      .Int("frame", g_frame_num)
      .Int("after_draw", int(g_draw_seq))
      .U("queue", render::g_submit_queue)
      .Raw("cs", ShaderObj(ci.cs_addr, ci.recomp ? &ci.recomp->spirv : nullptr))
      .Raw("groups", groups.Done())
      .Raw("group_base", group_base.Done())
      .Raw("textures", textures.Done())
      .Raw("resources", res.Done())
      .Raw("user_data", ud.Done());
  l.Emit();
}

void RecordDispatch(const render::ComputeInfo& ci) {
  RecordDispatchInfo(ci, "dispatch");
}

namespace {
void DumpDispatchBytes(const char* phase,
                       const char* kind,
                       u64 cs,
                       u32 binding,
                       u64 base,
                       u64 bytes,
                       const void* data = nullptr,
                       u64 offset = 0) {
  if (!kCaptureRaw || !bytes || (!data && !gpu::IsReadableRange(base, bytes)))
    return;
  char path[512];
  std::snprintf(path, sizeof path, "%s_cs_%llx_%s_%s_%u_%llx.bin",
                g_prefix.c_str(), (unsigned long long)cs, phase, kind, binding,
                (unsigned long long)base);
  // Guest pages the GPU owns are PROT_NONE: write(2) would fail on them with
  // EFAULT, while a copy in user space faults them back in.
  base::Vector<u8> copy;
  if (!data) {
    copy.resize(bytes);
    std::memcpy(copy.data(), reinterpret_cast<const void*>(base), bytes);
    data = copy.data();
  }
  std::FILE* f = std::fopen(path, "wb");
  if (!f)
    return;
  const bool ok = std::fwrite(data, 1, bytes, f) == bytes;
  std::fclose(f);
  Line l("dispatch_dump");
  l.U("seq", g_seq++)
      .Str("phase", phase)
      .Str("kind", kind)
      .Hex("cs", cs)
      .U("binding", binding)
      .Hex("base", base)
      .U("offset", offset)
      .U("bytes", bytes)
      .Str("file", ok ? path : "");
  l.Emit();
}
}  // namespace

void NoteDrawShader(u64 vs_addr) {
  const u64 want = CaptureVsKey();
  if (!want || !vs_addr || g_recording || g_finished)
    return;
  // An address, or the guest code hash (stable across runs where streamed
  // shaders load at different addresses); hashes are memoised per address.
  static base::HashMap<u64, u64> hashes;
  u64& hash = hashes[vs_addr];
  if (!hash)
    hash = GuestCodeHash(vs_addr, nullptr) | 1;
  // With _AFTER as well, only a draw after that time arms it.
  const bool late = kCaptureAfter.get() <= 0.f ||
                    (g_start_ns && double(NowNs() - g_start_ns) / 1e9 >=
                                       double(kCaptureAfter.get()));
  if (late && (vs_addr == want || hash == (want | 1)))
    g_cs_trigger = true;
}

bool CaptureDispatchInputs(Renderer& renderer, const render::ComputeInfo& ci) {
  const u64 end = kCaptureCsEnd ? kCaptureCsEnd.get() : kCaptureCs.get();
  if (!kCaptureCs || ci.cs_addr < kCaptureCs || ci.cs_addr > end ||
      g_finished || g_cs_captured.count(ci.cs_addr))
    return false;
  // With _AFTER as well, only a dispatch after that time arms it.
  if (kCaptureAfter.get() > 0.f &&
      (!g_start_ns ||
       double(NowNs() - g_start_ns) / 1e9 < double(kCaptureAfter.get())))
    return false;
  static u32 skipped = 0;
  if (skipped < kCaptureCsSkip) {
    skipped++;
    return false;
  }
  g_cs_trigger = true;
  if (!g_recording)
    FrameBegin(g_frame.num);
  if (!g_recording)
    return false;
  if (!kCaptureRaw || !FlushCsWrites(renderer, "capture-inputs"))
    return false;
  g_cs_captured.insert(ci.cs_addr);
  RecordDispatchInfo(ci, "dispatch_inputs");
  u32 dwords = 0;
  GuestCodeHash(ci.cs_addr, &dwords);
  DumpDispatchBytes("input", "shader", ci.cs_addr, 0, ci.cs_addr,
                    u64(dwords) * 4);
  for (u32 i = 0; i < ci.num_res; i++) {
    const auto& r = ci.res[i];
    DumpDispatchBytes("input", "buffer", ci.cs_addr, r.binding, r.base,
                      r.guest_size ? r.guest_size : r.size);
  }
  for (u32 i = 0; i < ci.num_tex; i++) {
    const auto& t = ci.tex[i].tex;
    const bool compressed = GuestFormatBlockCompressed(t.dfmt);
    const u32 w = compressed ? (t.w + 3) / 4 : t.w;
    const u32 h = compressed ? (t.h + 3) / 4 : t.h;
    const u32 pitch = t.pitch ? t.pitch : t.w;
    gcn::TextureLayout32 layout;
    if (gcn::BuildTextureLayout32(
            layout, w, h, compressed ? (pitch + 3) / 4 : pitch,
            base::Max(1u, t.layers), base::Max(1u, t.mip_levels), t.tiling,
            t.pow2_pad, GuestFormatElemBytes(t.dfmt)))
      DumpDispatchBytes("input", "texture", ci.cs_addr, ci.tex[i].binding,
                        t.base, layout.size);
  }
  return true;
}

void CaptureDispatchOutputs(const render::ComputeInfo& ci) {
  if (!g_recording)
    return;
  for (u32 i = 0; i < ci.num_res; i++) {
    const auto& r = ci.res[i];
    if (r.written)
      DumpDispatchBytes("output", "buffer", ci.cs_addr, r.binding, r.base,
                        r.guest_size ? r.guest_size : r.size);
  }
}

void CaptureDispatchBindings(const render::ComputeInfo& ci,
                             const u32* push_constants,
                             u32 push_dwords,
                             const rhi::BindingWrite* bindings,
                             rhi::Buffer* const* snapshots) {
  if (!g_recording)
    return;
  DumpDispatchBytes("bound", "spirv", ci.cs_addr, 0, ci.cs_addr,
                    ci.recomp->spirv.size() * sizeof(u32),
                    ci.recomp->spirv.data());
  DumpDispatchBytes("bound", "push", ci.cs_addr, 0, ci.cs_addr,
                    push_dwords * sizeof(u32), push_constants);
  for (u32 i = 0; i < ci.num_res; i++)
    if (snapshots[i])
      DumpDispatchBytes("bound", "buffer", ci.cs_addr, bindings[i].binding,
                        ci.res[i].base, bindings[i].range,
                        snapshots[i]->mapped(), bindings[i].offset);
}

void RecordBarrier(const char* aspect,
                   u64 image,
                   rhi::TextureState from,
                   rhi::TextureState to) {
  if (!g_recording)
    return;
  base::String name = ObjectName(image);
  if (name.empty())
    for (const auto& kv : g_rts)
      if (reinterpret_cast<u64>(kv.second.texture) == image) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "rt %#llx",
                      (unsigned long long)kv.first);
        name = buf;
        break;
      }
  Line l("barrier");
  l.U("seq", g_seq++)
      .Int("after_draw", int(g_draw_seq))
      .Str("aspect", aspect)
      .Hex("image", image)
      .Str("name", name.c_str())
      .Str("from", LayoutName(from))
      .Str("to", LayoutName(to));
  l.Emit();
}

void RecordVariantSwap(u64 base,
                       u64 from,
                       u32 from_w,
                       u32 from_h,
                       u64 to,
                       u32 to_w,
                       u32 to_h) {
  if (!g_recording)
    return;
  Line l("variant_swap");
  l.U("seq", g_seq++)
      .Int("after_draw", int(g_draw_seq))
      .Hex("base", base)
      .Hex("from_image", from)
      .U("from_w", from_w)
      .U("from_h", from_h)
      .Hex("to_image", to)
      .U("to_w", to_w)
      .U("to_h", to_h);
  l.Emit();
}

void RecordMemoryFill(u64 base, u64 bytes, u64 value, u32 pattern_bytes) {
  if (!g_recording)
    return;
  Line l("memory_fill");
  l.U("seq", g_seq++)
      .Int("after_draw", int(g_draw_seq))
      .Hex("base", base)
      .U("bytes", bytes)
      .Hex("value", value)
      .U("pattern_bytes", pattern_bytes);
  l.Emit();
}

namespace {
const guest::SessionReset g_session_reset([] {
  if (g_file)
    std::fclose(g_file);
  guest::ResetResource(g_file);
  guest::ResetResource(g_recording);
  guest::ResetResource(g_dir);
  guest::ResetResource(g_prefix);
  guest::ResetResource(g_frame_num);
  guest::ResetResource(g_seq);
  guest::ResetResource(g_draw_seq);
  guest::ResetResource(g_frames_left);
  guest::ResetResource(g_armed_frame);
  guest::ResetResource(g_finished);
  guest::ResetResource(g_cs_trigger);
  guest::ResetResource(g_cs_captured);
  guest::ResetResource(g_start_ns);
  guest::ResetResource(g_validation_messages);
  guest::ResetResource(g_snapshots);
  guest::ResetResource(g_frame_texs);
  guest::ResetResource(g_frame_shaders);
});
}  // namespace

}  // namespace gpu::render::trace
