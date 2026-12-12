// Times the recompiler's SPIR-V check + optimize over raw modules dumped
// with DELTA_GPU_SPV_RAW_DUMP, through the same single pass Finalize uses.
// For profiling the optimizer under perf without booting a title.
// Usage: spv_bench <dump_dir> [rounds] [out_dir]
// out_dir receives each optimized module under its input name.
// spv_bench --compute <optimized.spv> ... times driver compilation only.
// For cold NVIDIA runs use DELTA_GPU_SHADER_CACHE=0 __GL_SHADER_DISK_CACHE=0
// and a fresh process for each variant.
#include <dirent.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <spirv/unified1/spirv.hpp11>

#include "base/containers/map.h"
#include "base/containers/vector.h"
#include "base/strings/xstring.h"
#include "gpu/gcn/spirv/spv_opt.h"
#include "gpu/render/compute/internal.h"
#include "gpu/render/frame.h"
#include "gpu/render/image/bindless.h"
#include "gpu/render/image/texture_cache.h"
#include "hash/fnv.h"
#include "options/options.h"

extern "C" void prosperity_gpu_end_of_pipe() {}

namespace {
double Now() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

bool ReadWords(const base::String& path, base::Vector<u32>* out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f)
    return false;
  std::fseek(f, 0, SEEK_END);
  const long bytes = std::ftell(f);
  if (bytes <= 0 || bytes % 4) {
    std::fclose(f);
    return false;
  }
  std::fseek(f, 0, SEEK_SET);
  out->resize(static_cast<size_t>(bytes) / 4);
  const bool ok = std::fread(out->data(), 4, out->size(), f) == out->size();
  std::fclose(f);
  return ok;
}

// The recompiler puts buffers and combined image samplers in set 0.
// Set 1, when present, always uses the renderer's shared bindless layout.
bool Compile(const char* path) {
  using namespace gpu::render;
  base::Vector<u32> words;
  if (!ReadWords(path, &words) || words.size() < 5 ||
      words[0] != spv::MagicNumber)
    return false;
  struct Resource {
    u32 set = ~0u, binding = ~0u;
  };
  base::Map<u32, Resource> resources;
  base::Vector<int> buffers, textures;
  bool compute = false, tables = false;
  u32 blocks = 0, calls = 0, phis = 0;
  for (size_t i = 5; i < words.size();) {
    const u32* w = words.data() + i;
    const u32 n = w[0] >> 16;
    if (!n || n > words.size() - i)
      return false;
    const auto op = spv::Op(w[0] & 0xffff);
    if (op == spv::Op::OpEntryPoint && n >= 4)
      compute = spv::ExecutionModel(w[1]) == spv::ExecutionModel::GLCompute;
    if (op == spv::Op::OpDecorate && n == 4) {
      if (spv::Decoration(w[2]) == spv::Decoration::Binding)
        resources[w[1]].binding = w[3];
      if (spv::Decoration(w[2]) == spv::Decoration::DescriptorSet)
        resources[w[1]].set = w[3];
    }
    if (op == spv::Op::OpVariable && n >= 4 && resources.count(w[2])) {
      const auto [set, binding] = resources[w[2]];
      if (set > 1 || binding == ~0u)
        return false;
      if (set == 1)
        tables = true;
      else if (spv::StorageClass(w[3]) == spv::StorageClass::StorageBuffer)
        buffers.push_back(binding);
      else if (spv::StorageClass(w[3]) == spv::StorageClass::UniformConstant)
        textures.push_back(binding);
      else
        return false;
    }
    blocks += op == spv::Op::OpLabel;
    calls += op == spv::Op::OpFunctionCall;
    phis += op == spv::Op::OpPhi;
    i += n;
  }
  if (!compute || (tables && !bindless::RequestCompute(nullptr, nullptr)))
    return false;
  auto* set = cs::CsSetLayout(0, -1, -1, textures, buffers);
  if (!set)
    return false;
  auto* layout = cs::CsPipelineLayout(set, tables);
  const double start = Now();
  auto* pipe = layout ? cs::CreateCsPipeline(layout, words) : nullptr;
  const double elapsed = Now() - start;
  if (pipe) {
    // Same word hash as the capture's cs.spirv_hash.
    u64 h = 1469598103934665603ull;
    for (u32 word : words)
      h = hash::Fnv1a64Mix(h, word);
    std::printf("%s 0x%016llx %zu words %u blocks %u calls %u phis %.3f ms\n",
                path, static_cast<unsigned long long>(h), words.size(), blocks,
                calls, phis, elapsed * 1000);
    std::fflush(stdout);
    Device().Destroy(pipe);
  }
  if (layout)
    Device().Destroy(layout);
  Device().Destroy(set);
  return pipe != nullptr;
}
}  // namespace

int main(int argc, char** argv) {
  const bool compute = argc >= 2 && std::strcmp(argv[1], "--compute") == 0;
  if (argc < 2 || (compute && argc < 3)) {
    std::printf("usage: spv_bench <dump_dir> [rounds] [out_dir]\n"
                "       spv_bench --compute <optimized.spv> ...\n");
    return 1;
  }
  if (compute) {
    options::Init();
    auto& renderer = gpu::render::DefaultRenderer();
    if (!gpu::render::Init(renderer) ||
        !gpu::render::CreateTextureDescriptors())
      return 1;
    bool ok = true;
    for (int i = 2; i < argc; ++i) {
      if (!Compile(argv[i])) {
        std::fprintf(stderr, "cannot compile compute module %s\n", argv[i]);
        ok = false;
      }
    }
    gpu::render::ResetSession(renderer);
    return ok ? 0 : 1;
  }
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 1;
  const char* out_dir = argc > 3 ? argv[3] : nullptr;
  base::Vector<base::String> names;
  base::Vector<base::Vector<u32>> modules;
  DIR* dir = opendir(argv[1]);
  if (!dir) {
    std::printf("cannot open %s\n", argv[1]);
    return 1;
  }
  while (dirent* e = readdir(dir)) {
    const size_t n = std::strlen(e->d_name);
    if (n < 4 || std::strcmp(e->d_name + n - 4, ".spv") != 0)
      continue;
    base::Vector<u32> words;
    if (ReadWords(base::String(argv[1]) + "/" + e->d_name, &words)) {
      modules.push_back(words);
      names.push_back(e->d_name);
    }
  }
  closedir(dir);

  double finalize = 0;
  size_t in_words = 0, out_words = 0;
  u64 hash = 1469598103934665603ull;  // FNV-1a of every output, in order
  for (int r = 0; r < rounds; r++) {
    for (size_t mi = 0; mi < modules.size(); mi++) {
      const auto& m = modules[mi];
      const double t0 = Now();
      base::String err;
      base::Vector<u32> out;
      if (!gpu::gcn::spirv::OptimizeModule(m, &out, 2, &err)) {
        std::printf("invalid module %s: %s\n", names[mi].c_str(), err.c_str());
        continue;
      }
      finalize += Now() - t0;
      if (out_dir && r == 0) {
        const base::String path = base::String(out_dir) + "/" + names[mi];
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
          std::fwrite(out.data(), 4, out.size(), f);
          std::fclose(f);
        }
      }
      in_words += m.size();
      out_words += out.size();
      for (u32 w : out)
        hash = hash::Fnv1a64Mix(hash, w);
    }
  }
  std::printf("%zu modules x%d: finalize %.3f s, %zu -> %zu "
              "words, output %016llx\n",
              static_cast<size_t>(modules.size()), rounds, finalize,
              static_cast<size_t>(in_words), static_cast<size_t>(out_words),
              static_cast<unsigned long long>(hash));
  return 0;
}
