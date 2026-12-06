// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Redirect glibc 2.38+ C23 __isoc23_strtol / __isoc23_strtoll references back
// to classic GLIBC_2.2.5 strtol / strtoll so Linux x86_64 wheels built on newer
// hosts (e.g. Ubuntu 24.04, glibc 2.39) load cleanly on Ubuntu 22.04 (glibc 2.35).
#ifdef __linux__
#include <features.h>
#endif

#if defined(__linux__) && defined(__GLIBC__) && defined(__x86_64__)

extern "C" {

extern long __vllm_glibc225_strtol(const char* nptr, char** endptr, int base);
extern long long __vllm_glibc225_strtoll(const char* nptr, char** endptr,
                                         int base);

__asm__(".symver __vllm_glibc225_strtol,strtol@GLIBC_2.2.5");
__asm__(".symver __vllm_glibc225_strtoll,strtoll@GLIBC_2.2.5");

__attribute__((visibility("hidden"))) long __wrap___isoc23_strtol(
    const char* nptr, char** endptr, int base) {
  return __vllm_glibc225_strtol(nptr, endptr, base);
}

__attribute__((visibility("hidden"))) long long __wrap___isoc23_strtoll(
    const char* nptr, char** endptr, int base) {
  return __vllm_glibc225_strtoll(nptr, endptr, base);
}

}  // extern "C"

#endif
