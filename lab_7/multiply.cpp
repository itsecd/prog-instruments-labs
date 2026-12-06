#include "multiply.hpp"

void multiplyRows(const double* a, const double* b, double* c, int rows, int size) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < size; ++j) {
            double sum = 0.0;
            for (int k = 0; k < size; ++k) {
                sum += a[i * size + k] * b[k * size + j];
            }
            c[i * size + j] = sum;
        }
    }
}
