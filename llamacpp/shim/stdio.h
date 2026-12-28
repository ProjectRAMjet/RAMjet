#pragma once
#include <stddef.h>
typedef struct _iobuf FILE;
extern "C" { __declspec(dllimport) size_t __cdecl fread(void*,size_t,size_t,FILE*); __declspec(dllimport) int __cdecl fclose(FILE*); __declspec(dllimport) int __cdecl _fseeki64(FILE*,long long,int); }
