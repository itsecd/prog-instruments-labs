#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <unordered_map>
#include <vector>

#include <cxxabi.h>
#include <dlfcn.h>
#include <sys/resource.h>

struct FunctionStats {
    std::clock_t ticks = 0;
    unsigned calls = 0;
};

struct CpuProfile {
    std::unordered_map<void*, FunctionStats> functions;
    std::vector<FunctionStats*> stack;
    std::clock_t last = std::clock();

    void recordTime() {
        auto now = std::clock();
        if (!stack.empty()) {
            stack.back()->ticks += now - last;
        }
        last = now;
    }

    ~CpuProfile() {
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) != 0) {
            std::perror("getrusage");
            return;
        }

        double total = usage.ru_utime.tv_sec + usage.ru_stime.tv_sec
                       + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
#ifdef __APPLE__
        long peakBytes = usage.ru_maxrss;
#else
        long peakBytes = usage.ru_maxrss * 1024L;
#endif

        using Entry = std::pair<void*, FunctionStats>;
        std::vector<Entry> ranked(functions.begin(), functions.end());
        std::sort(ranked.begin(), ranked.end(), [](const Entry& a, const Entry& b) {
            return a.second.ticks > b.second.ticks;
        });

        std::fprintf(stderr, "process_cpu_seconds=%.6f\npeak_rss_bytes=%ld\n", total, peakBytes);
        std::fprintf(stderr, "self_cpu_s  cpu_share  calls  function\n");
        for (const auto& [address, stats] : ranked) {
            if (stats.ticks == 0) {
                continue;
            }

            Dl_info info{};
            const char* symbol = dladdr(address, &info) && info.dli_sname ? info.dli_sname : "(unknown)";
            char* name = abi::__cxa_demangle(symbol, nullptr, nullptr, nullptr);
            double seconds = static_cast<double>(stats.ticks) / CLOCKS_PER_SEC;
            std::fprintf(stderr, "%10.6f  %8.2f%%  %5u  %s\n",
                         seconds, total > 0.0 ? 100 * seconds / total : 0.0,
                         stats.calls, name ? name : symbol);
            std::free(name);
        }
    }
};

CpuProfile& profile() {
    static CpuProfile data;
    return data;
}

extern "C" void __cyg_profile_func_enter(void* function, void*) {
    auto& data = profile();
    data.recordTime();
    auto& stats = data.functions[function];
    ++stats.calls;
    data.stack.push_back(&stats);
}

extern "C" void __cyg_profile_func_exit(void*, void*) {
    auto& data = profile();
    data.recordTime();
    data.stack.pop_back();
}
