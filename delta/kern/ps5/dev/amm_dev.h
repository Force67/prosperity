#pragma once

/*
 * PS4Delta : PS4/PS5 emulation and research project
 *
 * PS5 /dev/a53mm, the AMM: a virtual-address window the title maps, unmaps,
 * moves and aliases with command buffers (built by libkernel's
 * sceKernelWrite*Command encoders) that the AMPR coprocessor runs.
 */

#include "base/arch.h"
#include "kern/ps4/dev/device.h"

namespace kern {

// The 0x38-byte struct ioctl 0xc038ac06 and sysctl kern.amm.param return:
// {size, vaStart, vaEnd, multimapVaStart, multimapVaEnd, 0, 0}.
void FillAmmParam(u64* param);

// For crash reports: the extent behind an AMM address and every other address
// its physical page is mapped at. False outside the window or while busy.
bool DescribeAmmAddress(u64 va, char* out, size_t out_size);

class AmmDevice : public Device {
 public:
  AmmDevice(ObjectTable& objects) : Device(objects) {}

  i32 Ioctl(u32 command, void* args) override;
};

}  // namespace kern
