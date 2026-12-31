#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

// Stop with a clear message if a CUDA call fails
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                      << ": " << cudaGetErrorString(err) << std::endl; \
            std::exit(EXIT_FAILURE); \
        } \
    } while (0)

// runs on the GPU
__global__ void matrixMultiply(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum; // Perform matrix multiplication
    }
}

// Check C against a double-precision CPU result
// The error is measured relative to sum(|A| * |B|) rather than to the result itself
bool verify(const std::vector<float>& A, const std::vector<float>& B,
            const std::vector<float>& C, int N, double tolerance) {
    std::vector<double> expected(N), scale(N);
    double maxError = 0.0;

    for (int i = 0; i < N; ++i) {
        std::fill(expected.begin(), expected.end(), 0.0);
        std::fill(scale.begin(), scale.end(), 0.0);

        // Compute one row of C. The k, j loop order reads B row by row,
        // which is much faster on the CPU than walking down its columns
        for (int k = 0; k < N; ++k) {
            double a = A[i * N + k];
            for (int j = 0; j < N; ++j) {
                double product = a * B[k * N + j];
                expected[j] += product;
                scale[j] += std::abs(product);
            }
        }

        for (int j = 0; j < N; ++j) {
            double difference = std::abs(C[i * N + j] - expected[j]);
            // Written as !(x <= y) so that NaN also counts as a failure
            if (!(difference <= tolerance * scale[j])) {
                std::cerr << "Error at (" << i << ", " << j << "): got " << C[i * N + j]
                          << ", expected " << expected[j] << std::endl;
                return false;
            }
            if (scale[j] > 0.0) maxError = std::max(maxError, difference / scale[j]);
        }
    }

    std::cout << "Max relative error: " << maxError << std::endl;
    return true;
}

int main() {
    const int N = 1 << 10; // Size of matrices (1024 x 1024)
    const size_t count = static_cast<size_t>(N) * N;
    const size_t size = count * sizeof(float);
    const double tolerance = 1e-5;

    // Host memory - CPU (vectors free themselves)
    std::vector<float> h_A(count), h_B(count), h_C(count);

    // Random inputs with a fixed seed, so every run uses the same matrices
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : h_A) x = dist(rng);
    for (float& x : h_B) x = dist(rng);

    // Allocate device memory - GPU
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, size));
    CUDA_CHECK(cudaMalloc(&d_B, size));
    CUDA_CHECK(cudaMalloc(&d_C, size));

    // Copy input matrices from host to device
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size, cudaMemcpyHostToDevice));

    // Launch kernel with enough blocks and threads
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (N + threadsPerBlock.y - 1) / threadsPerBlock.y);
    matrixMultiply<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError()); // the launch itself failed
    CUDA_CHECK(cudaDeviceSynchronize()); // the kernel failed while running

    // Copy result matrix from device back to host
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, size, cudaMemcpyDeviceToHost));

    // Free device memory
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    // Verify the result
    if (!verify(h_A, h_B, h_C, N, tolerance)) {
        std::cerr << "Matrix multiplication failed!" << std::endl;
        return EXIT_FAILURE;
    }

    std::cout << "Matrix multiplication successful!" << std::endl;
    return EXIT_SUCCESS;
}
