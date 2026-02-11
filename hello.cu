#include <iostream>
#include <stdio.h>

__global__ void helloFromGPU() {
    printf("Hello World from GPU thread %d!\n", threadIdx.x);
}

int main() {
    // Launch the kernel
    helloFromGPU<<<1, 10>>>();

    // Check for launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    // Force the CPU to wait and flush the GPU's printf buffer
    cudaDeviceSynchronize();

    return 0;
}