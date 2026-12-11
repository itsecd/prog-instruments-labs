#include "multiply.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

#include <mpi.h>

bool readMatrix(const char* path, int& size, std::vector<double>& matrix) {
    std::ifstream file(path);
    if (!(file >> size) || size < 1 || size > std::numeric_limits<int>::max() / size) {
        std::cerr << "Cannot read matrix size from " << path << '\n';
        return false;
    }

    matrix.resize(size * size);
    for (double& value : matrix) {
        if (!(file >> value)) {
            std::cerr << "Not enough valid values in " << path << '\n';
            return false;
        }
    }
    return true;
}

bool writeMatrix(const char* path, int size, const std::vector<double>& matrix) {
    std::ofstream file(path);
    file << size << '\n' << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            file << matrix[i * size + j] << (j + 1 == size ? '\n' : ' ');
        }
    }
    file.close();
    return static_cast<bool>(file);
}

int readProcessCount(int argc, char* argv[], int worldSize) {
    int requested = 0;
    if (argc == 1) {
        std::cout << "Started MPI processes: " << worldSize << '\n';
        std::cout << "Enter number of processes to use: ";
        if (!(std::cin >> requested)) {
            return 0;
        }
    } else if (argc == 2) {
        std::string_view argument(argv[1]);
        const char* end = argument.data() + argument.size();
        auto result = std::from_chars(argument.data(), end, requested);
        if (result.ec != std::errc{} || result.ptr != end) {
            return 0;
        }
    }
    return std::clamp(requested, 0, worldSize);
}

int multiplyFileMatrices(MPI_Comm comm, int rank, int processes) {
    int size = 0;
    std::vector<double> a, b, c;
    if (rank == 0) {
        int sizeA = 0;
        int sizeB = 0;
        if (readMatrix("matrixA.txt", sizeA, a) && readMatrix("matrixB.txt", sizeB, b)) {
            if (sizeA != sizeB) {
                std::cerr << "Matrix sizes do not match\n";
            } else if (sizeA % processes != 0) {
                std::cerr << "Matrix size must be divisible by the number of active processes\n";
            } else {
                size = sizeA;
                c.resize(size * size);
            }
        }
    }

    MPI_Bcast(&size, 1, MPI_INT, 0, comm);
    if (size == 0) {
        return 1;
    }

    if (rank != 0) {
        b.resize(size * size);
    }
    int rows = size / processes;
    int elements = rows * size;
    std::vector<double> localA(elements), localC(elements);

    MPI_Barrier(comm);
    double start = MPI_Wtime();

    MPI_Scatter(a.data(), elements, MPI_DOUBLE, localA.data(), elements, MPI_DOUBLE, 0, comm);
    MPI_Bcast(b.data(), size * size, MPI_DOUBLE, 0, comm);
    multiplyRows(localA.data(), b.data(), localC.data(), rows, size);
    MPI_Gather(localC.data(), elements, MPI_DOUBLE, c.data(), elements, MPI_DOUBLE, 0, comm);

    double elapsed = MPI_Wtime() - start;
    double longest = 0.0;
    MPI_Reduce(&elapsed, &longest, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    int status = 0;
    if (rank == 0) {
        if (writeMatrix("matrixC.txt", size, c)) {
            std::cout << "Matrix size: " << size << 'x' << size << '\n'
                      << "MPI processes used: " << processes << '\n'
                      << "Execution time: " << longest << " seconds\n";
        } else {
            std::cerr << "Cannot write matrixC.txt\n";
            status = 1;
        }
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, comm);
    return status;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int worldSize = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    int processes = rank == 0 ? readProcessCount(argc, argv, worldSize) : 0;
    MPI_Bcast(&processes, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (processes == 0) {
        if (rank == 0) {
            std::cerr << "Specify a positive number of processes\n";
        }
        MPI_Finalize();
        return 1;
    }

    MPI_Comm active = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, rank < processes ? 0 : MPI_UNDEFINED, rank, &active);

    int status = 0;
    if (active != MPI_COMM_NULL) {
        status = multiplyFileMatrices(active, rank, processes);
        MPI_Comm_free(&active);
    }

    MPI_Finalize();
    return status;
}
