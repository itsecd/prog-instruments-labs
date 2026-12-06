#include "multiply.hpp"

#include <algorithm>

void multiplyRows(const double* a, const double* b, double* c, int rows, int size) {
    for (int i = 0; i < rows; ++i) {
        const double* aRow = a + i * size;
        double* cRow = c + i * size;
        std::fill_n(cRow, size, 0.0);

        for (int k = 0; k < size; ++k) {
            double value = aRow[k];
            const double* bRow = b + k * size;
            for (int j = 0; j < size; ++j) {
                cRow[j] += value * bRow[j];
            }
        }
    }
}
