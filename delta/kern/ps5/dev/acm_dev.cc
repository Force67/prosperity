#include "kern/ps5/dev/acm_dev.h"

#include <cstring>

#include "base/atomic.h"
#include "host_memory/host_memory.h"

namespace kern {
namespace {
// Each request is a 0x30-byte struct; the kernel writes its status at +0, and
// a context create also returns the context id at +0x20.
constexpr u32 kContextCreate = 0xc030ab00;
constexpr u32 kRequestSize = 0x30;

base::Atomic<u32> g_next_context{1};
}  // namespace

i32 AcmDevice::Ioctl(u32 command, void* args) {
  if (((command >> 8) & 0xff) != 0xab ||
      ((command >> 16) & 0x1fff) != kRequestSize)
    return Device::Ioctl(command, args);
  if (!args || !host_memory::IsMemoryRangeMapped(args, kRequestSize))
    return -static_cast<i32>(SysError::eFAULT);
  auto* request = static_cast<u8*>(args);
  const u32 status = 0;
  std::memcpy(request, &status, sizeof(status));
  if (command == kContextCreate) {
    const u32 id = g_next_context.fetch_add(1);
    std::memcpy(request + 0x20, &id, sizeof(id));
  }
  return 0;
}

}  // namespace kern
