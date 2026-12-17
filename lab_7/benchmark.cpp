#include "multiply.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

int parsePositive(std::string_view value) {
    int number = 0;
    const char* end = value.data() + value.size();
    auto result = std::from_chars(value.data(), end, number);
    return result.ec == std::errc{} && result.ptr == end && number > 0 ? number : 0;
}

int checkResult() {
    constexpr std::array<double, 6> a{1, 2, 3, 4, 5, 6};
    constexpr std::array<double, 9> b{2, -1, 0, 0, 3, 2, 4, 1, -2};
    constexpr std::array<double, 6> expected{14, 8, -2, 32, 17, -2};
    std::array<double, 6> c;
    c.fill(99.0);
    multiplyRows(a.data(), b.data(), c.data(), 2, 3);
    if (c != expected) {
        std::cerr << "Matrix result does not match\n";
        return 1;
    }

    std::cout << "Matrix result matches\n";
    return 0;
}

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string_view(argv[1]) == "--check") {
        return checkResult();
    }

    const int size = argc == 3 ? parsePositive(argv[1]) : 0;
    const int repeats = argc == 3 ? parsePositive(argv[2]) : 0;
    if (size == 0 || size > std::numeric_limits<int>::max() / size || repeats == 0) {
        std::cerr << "Usage: matrix-bench <matrix-size> <repeats> or matrix-bench --check\n";
        return 1;
    }

    std::mt19937 generator(7);
    auto nextValue = [&generator] { return static_cast<int>(generator() % 19) - 9; };
    std::vector<double> a(size * size), b(size * size), c(size * size);
    std::generate(a.begin(), a.end(), nextValue);
    std::generate(b.begin(), b.end(), nextValue);

    std::vector<double> times;
    times.reserve(repeats);
    multiplyRows(a.data(), b.data(), c.data(), size, size);

    std::cout << "size=" << size << " repeats=" << repeats << '\n'
              << std::fixed << std::setprecision(6);
    for (int run = 0; run < repeats; ++run) {
        auto start = std::chrono::steady_clock::now();
        multiplyRows(a.data(), b.data(), c.data(), size, size);
        auto elapsed = std::chrono::steady_clock::now() - start;
        double seconds = std::chrono::duration<double>(elapsed).count();
        times.push_back(seconds);
        std::cout << "run_" << run + 1 << "_seconds=" << seconds << '\n';
    }

    std::sort(times.begin(), times.end());
    double median = (times[(repeats - 1) / 2] + times[repeats / 2]) / 2;
    std::cout << "median_seconds=" << median << '\n'
              << "checksum=" << std::setprecision(0) << std::accumulate(c.begin(), c.end(), 0.0) << '\n';
}
