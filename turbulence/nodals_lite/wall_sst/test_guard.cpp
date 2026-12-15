#include "centroid_guard.hpp"
#include <cassert>
int main(){assert(nodals_below_centroid(true,0.3,0.4));assert(nodals_below_centroid(true,0.3,0.3));assert(!nodals_below_centroid(true,0.3,0.2));assert(!nodals_below_centroid(false,0.3,0.4));}
