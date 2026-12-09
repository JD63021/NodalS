#pragma once
#include "tet_assembly.hpp"
// H492 View has fields n,r,c,v. This adapts existing CSR buffers without copying.
// Only for FULL component-major indexing; do not pass a compressed free-DOF View.
namespace tet {
template<class View> inline CSR from_h492_view(View v,int columns){return {v.n,columns,v.r,v.c,v.v};}
}
