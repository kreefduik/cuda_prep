#include <iostream>
#include <cuda_runtime.h>

__global__ void bandwidthKernel(float* d_out, float* d_in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        d_out[idx] = d_in[idx]; // Pure memory movement
    }
}

int main() {
    // 1. Setup (64 Million floats = 256MB per array)
    int N = 1 << 28; 
    size_t size = N * sizeof(float);
    float *d_in, *d_out;

    cudaMalloc(&d_in, size);
    cudaMalloc(&d_out, size);

    // 2. Timing Setup
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 3. Warm-up (Ensures the GPU clocks are boosted)
    bandwidthKernel<<<(N + 255) / 256, 256>>>(d_out, d_in, N);
    cudaDeviceSynchronize();

    // 4. Actual Benchmark
    cudaEventRecord(start);
    bandwidthKernel<<<(N + 255) / 256, 256>>>(d_out, d_in, N);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);

    // 5. Calculation
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    // Total bytes moved = Read + Write
    double total_bytes = 2.0 * size; 
    double seconds = ms / 1000.0;
    double bandwidth_gb_s = (total_bytes / seconds) / 1e9;

    printf("Array Size: %zu MB\n", size / (1024 * 1024));
    printf("Kernel Time: %f ms\n", ms);
    printf("Achieved Bandwidth: %f GB/s\n", bandwidth_gb_s);

    // Cleanup
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}