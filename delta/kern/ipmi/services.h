#pragma once

/*
 * PS4Delta : PS4 emulation and research project
 *
 * The service instances the IPMI manager can route to. Accessors rather than
 * self-registration: these live in a static library, so a service nobody names
 * here would be dropped by the linker.
 */

#include "base/arch.h"
#include "kern/ipmi/ipmi.h"

namespace kern::ipmi {

// The one running title's appId, as ShellCore would have assigned it. It leaks
// into guest-visible state in two places that must agree: the SceLncService
// GetAppStatus reply, and the SceShellCoreUtilAppFocus/CtrlFocus event-flag
// patterns (system service client's GetStatus reports the app backgrounded or
// overlaid unless the flag pattern equals its own appId).
constexpr u32 kForegroundAppId = 0x60000001;

Service& PlayGoService();
Service& AppContentService();
Service& ImeService();
Service& SaveDataService();
Service& NetCtlService();
Service& NpManagerService();
Service& NpWebService();
Service& NpGameIntentService();
Service& UserService();
Service& AudioSystemService();
Service& MbusService();
Service& LncService();
Service& ArbitratorIpcService();

}  // namespace kern::ipmi
