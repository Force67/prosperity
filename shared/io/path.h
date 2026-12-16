#pragma once

/*
 * UTL : The universal utility library
 *
 * Copyright 2019-2020 Force67.
 * For information regarding licensing see LICENSE
 * in the root of the source tree.
 */

#include "base/strings/xstring.h"

namespace io {
base::String MakeAbsPath(const base::String& relative);

// mkdir(2): 0, or -1 with errno set (EEXIST when it is already there). `mode`
// is ignored on Windows.
int MakeDirectory(const char* path, int mode = 0755);
}  // namespace io
