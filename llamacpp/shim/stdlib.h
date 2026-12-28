#pragma once
#include <stddef.h>
extern "C" { __declspec(dllimport) void* __cdecl malloc(size_t); __declspec(dllimport) void __cdecl free(void*); __declspec(dllimport) char* __cdecl getenv(const char*); __declspec(dllimport) int __cdecl atoi(const char*); }
