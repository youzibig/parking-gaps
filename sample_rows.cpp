// Monte Carlo for one open row, counting both end gaps.
// g++ -O3 -std=c++17 sample_rows.cpp -o sample_rows
// No input files. Fixed generator and rejection sampling for reproducibility.
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

static std::mt19937_64 rng(20261213);

// Uniform integer in [0, m). Reject the incomplete cycle of residues.
static uint64_t draw(uint64_t m) {
    const auto lower = (uint64_t(0) - m) % m;
    uint64_t u;
    do { u = rng(); } while (u < lower);
    return u % m;
}

int main() {
    constexpr int k = 10;
    std::vector<int> stack;
    std::cout << "k,n,trials,ordered,last_nonpositive,mean_last,variance_last_per_site\n";
    for (auto n: {33, 125, 1000, 10000, 100000, 400000, 1000000, 4000000}) {
        const int trials = n <= 10000 ? 20000 : (n <= 400000 ? 4096 : 1024);
        int ordered = 0, last_nonpositive = 0;
        double sum = 0.0, sum2 = 0.0;
        for (int run = 0; run < trials; ++run) {
            std::array<int, k> count{};
            stack.push_back(n);
            int rods = 0;
            while (!stack.empty()) {
                int m = stack.back();
                stack.pop_back();
                // After the first rod, the two subrows use independent orders.
                while (m >= k) {
                    ++rods;
                    int a = int(draw(m - k + 1));
                    int b = m - k - a;
                    if (a > b) std::swap(a, b);
                    if (b >= k) stack.push_back(b);
                    else ++count[b];
                    m = a;
                }
                ++count[m];
            }
            int vacancies = 0, gaps = 0, previous = 0, d = 0;
            bool ok = true;
            for (int j = 0; j < k; ++j) {
                int w = j * count[j];
                d = w - previous;
                if (j && d <= 0) ok = false;
                previous = w;
                vacancies += w;
                gaps += count[j];
            }
            assert(vacancies + rods * k == n && gaps == rods + 1);
            ordered += ok;
            last_nonpositive += (d <= 0);
            sum += d;
            sum2 += double(d) * d;
        }
        std::cout << k << ',' << n << ',' << trials << ',' << ordered << ','
                  << last_nonpositive << ',' << sum / trials << ','
                  << (sum2 - sum * sum / trials) / ((trials - 1.0) * n) << '\n'
                  << std::flush;
    }
}
