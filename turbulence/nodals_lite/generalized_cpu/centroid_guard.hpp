#pragma once
// Compare actual cached physical sample distance against the owner centroid.
inline bool nodals_below_centroid(bool enabled, double y, double h) {
    return enabled && y <= h;
}
