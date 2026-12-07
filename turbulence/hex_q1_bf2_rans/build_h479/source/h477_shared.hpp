#pragma once
#include <dlfcn.h>
inline bool h477_enabled(){return std::getenv("H477_FIELDS")!=nullptr;}
inline void* h477_symbol(const char*env,const char*name){auto path=std::getenv(env);if(!path)throw std::runtime_error("H477 missing library path");void*lib=dlopen(path,RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());void*sym=dlsym(lib,name);if(!sym)throw std::runtime_error(std::string("H477 missing symbol ")+name);return sym;}
inline const double* h477_flow_values(){if(!h477_enabled())return nullptr;using Fn=const double*(*)();static auto f=(Fn)h477_symbol("H472_LIB","h477_flow");return f();}
inline void* h477_wall_field(int which){if(!h477_enabled())return nullptr;using Fn=void*(*)(int);static auto f=(Fn)h477_symbol("H471A_LIB","h477_field");return f(which);}
