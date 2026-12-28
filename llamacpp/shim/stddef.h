#pragma once
#include <vcruntime.h>
#ifndef NULL
#define NULL 0
#endif
#define offsetof(s,m) ((size_t)&reinterpret_cast<char const volatile&>((((s*)0)->m)))
