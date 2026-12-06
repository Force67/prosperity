#pragma once

/*
 * PS4Delta : PS4/PS5 emulation and research project
 *
 * PS5 /dev/acm, the audio compute (3D audio) engine libSceAcm drives. Every
 * request completes at once and renders nothing: 3D audio comes out silent.
 */

#include "base/arch.h"
#include "kern/ps4/dev/device.h"

namespace kern {

class AcmDevice : public Device {
 public:
  AcmDevice(ObjectTable& objects) : Device(objects) {}

  i32 Ioctl(u32 command, void* args) override;
};

}  // namespace kern
