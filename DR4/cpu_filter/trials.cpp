// Float64 evaluation of the same seven-dimensional, 30-bit scrambled
// Sobol net as SciPy. SciPy supplies the seed-dependent digital shift
// and direction numbers. Emit columns contiguously for the NumPy ufuncs.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
extern "C" void draw14(const uint32_t* shift, const uint32_t* sv, double* out) {
    constexpr int n = 1 << 14;
    for (int j = 0; j < 7; ++j) {
        uint32_t state = shift[j];
        out[j*n] = state * 0x1p-30;
        for (int i = 1; i < n; ++i) {
            state ^= sv[30*j + __builtin_ctz(i)];
            out[j*n+i] = state * 0x1p-30;
        }
    }
}

static int band(const double* v) {
    const double t = v[1];
    return 4*(v[2]>0) + (t >= 10.) + (t >= 60.) + (t >= 300.);
}
static bool separated(const double* x, const double* v) {
    return std::abs(x[0]-v[0]) > .4*std::min(x[1],v[1]) ||
           std::abs(std::log(x[1]/v[1])) > .65 || std::cos(x[4]-v[4]) < .3;
}
// Find the two best separated starts in each group in two linear scans.
// Exact ties at either winning cost defer to the original NumPy sorting rule.
extern "C" int choose16(const double* points, const double* scores, int* picks) {
    constexpr int n = 1<<14;
    for (int pass = 0; pass < 2; ++pass) {
        bool tied[8] = {};
        double best[8];
        std::fill_n(best,8,std::numeric_limits<double>::infinity());
        for (int i=0; i<n; ++i) {
            const double* v = points + 5*i;
            const int j = band(v);
            const double score = scores[i];
            if (score > best[j]) continue;
            if (pass && !separated(v,points+5*picks[2*j])) continue;
            tied[j] = score == best[j];
            best[j] = score;
            picks[2*j+pass] = i;
        }
        for (int j=0; j<8; ++j)
            if (tied[j] || !std::isfinite(best[j])) return 0;
    }
    return 1;
}
