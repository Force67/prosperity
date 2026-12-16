/*
 * UTL : The universal utility library
 *
 * Copyright 2019-2020 Force67.
 * For information regarding licensing see LICENSE
 * in the root of the source tree.
 */

#include "io/path.h"

#ifdef _WIN32
#include <Windows.h>
#include <direct.h>
#include <cstring>
#include <cwchar>
#else
#include <sys/stat.h>
#include <unistd.h>
#include <climits>
#include <cstdlib>
#include <cstring>
#include "options/options.h"

namespace {
DELTA_OPTION(const char*, kDataDir, "DELTA_DATA_DIR", nullptr);
}  // namespace
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#endif

namespace io {

#ifdef _WIN32

base::String MakeAbsPath(const base::String& rel) {
  static base::String filePath;
  if (filePath.empty()) {
    char buf[MAX_PATH]{};
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    char* dirPtr = std::strrchr(buf, '\\');
    if (dirPtr)
      dirPtr[1] = '\0';
    filePath = base::String(buf);
  }

  base::String out = filePath;
  out += rel;

  for (auto& c : out)
    if (c == '/')
      c = '\\';
  return out;
}

#else  // POSIX

static const base::String& ExeDir() {
  static base::String file_path;
  if (file_path.empty()) {
    // DELTA_DATA_DIR overrides where modules/ and host assets live. The Android
    // app sets it to the activity's external files dir; the binary itself sits
    // in a read-only lib/ dir, so /proc/self/exe is no use there.
    if (const char* dd = kDataDir; dd && *dd) {
      file_path = base::String(dd);
      if (file_path.back() != '/')
        file_path += "/";
      return file_path;
    }
    char buf[PATH_MAX]{};
    ssize_t n = ::readlink("/proc/self/exe", buf, PATH_MAX - 1);
    if (n > 0) {
      buf[n] = '\0';
      char* slash = std::strrchr(buf, '/');
      if (slash)
        slash[1] = '\0';
      file_path = base::String(buf);
    } else {
      file_path = base::String("./");
    }
  }
  return file_path;
}

base::String MakeAbsPath(const base::String& rel) {
  base::String out = ExeDir();
  out += rel;
  return out;
}

#endif

int MakeDirectory(const char* path, int mode) {
#ifdef _WIN32
  (void)mode;
  return ::_mkdir(path);
#else
  return ::mkdir(path, static_cast<mode_t>(mode));
#endif
}

}  // namespace io
