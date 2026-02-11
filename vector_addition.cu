#include <iostream>
#include <stdio.h>

__global__ void vectorAdditionKernel(float* a, float* b, float* c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    c[idx] = a[idx] + b[idx];
}

void referenceVectorAddition(float* a, float* b, float* c, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        printf("Usage: %s <n>\n", argv[0]);
        return 1;
    }

    size_t exponent = atoi(argv[1]);

    float* h_data_a;
    float* h_data_b;
    float* h_data_c;
    float* h_result;
    float* d_data_a;
    float* d_data_b;
    float* d_data_c;

    size_t n = 1<<exponent;
    size_t size = n * sizeof(float);
    size_t total_flops = n;

    // Allocate memory on the host
    h_data_a = (float*)malloc(size);
    h_data_b = (float*)malloc(size);
    h_data_c = (float*)malloc(size);
    h_result = (float*)malloc(size);

    // Initialize the data
    for (int i = 0; i < n; i++) {
        h_data_a[i] = i;
        h_data_b[i] = i;
    }

    // Allocate memory on the device
    cudaMalloc((void**)&d_data_a, size);
    cudaMalloc((void**)&d_data_b, size);
    cudaMalloc((void**)&d_data_c, size);

    // Copy the data from the host to the device
    cudaMemcpy(d_data_a, h_data_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_data_b, h_data_b, size, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    referenceVectorAddition(h_data_a, h_data_b, h_data_c, n);
    vectorAdditionKernel<<<n/1024, 1024>>>(d_data_a, d_data_b, d_data_c);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    float milliseconds;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Time taken: %f milliseconds\n", milliseconds);
    printf("Performance: %f GFLOPS\n", total_flops / (milliseconds * 1000));

    cudaDeviceSynchronize();
    cudaMemcpy(h_result, d_data_c, size, cudaMemcpyDeviceToHost);

    // Check if the results are correct
    for (int i = 0; i < n; i++) {
        if (h_result[i] != h_data_c[i]) {
            printf("Error at index %d: %f != %f\n", i, h_result[i], h_data_c[i]);
            return 1;
        }
    }

    printf("Results are correct\n");


    // Check for launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    return 0;
}