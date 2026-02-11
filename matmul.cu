#include <iostream>
#include <stdio.h>

__global__ void vectorMatmulKernel(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx / n;
    int j = idx % n;
    float sum = 0;
    for (int k = 0; k < n; k++) {
        sum += a[i*n + k] * b[k*n + j];
    }
    c[i*n + j] = sum;
}

void referenceMatmul(float* a, float* b, float* c, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++) {
                c[i*n + j] += a[i*n + k] * b[k*n + j];
            }
        }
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
    size_t size = n * n *sizeof(float);
    size_t total_flops = 2 * n * n * n;

    // Allocate memory on the host
    h_data_a = (float*)malloc(size);
    h_data_b = (float*)malloc(size);
    h_data_c = (float*)malloc(size);
    h_result = (float*)malloc(size);

    // Initialize the data
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            h_data_a[i*n + j] = i;
            h_data_b[i*n + j] = j;
        }
    }

    referenceMatmul(h_data_a, h_data_b, h_data_c, n);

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
    vectorMatmulKernel<<<(n*n)/1024, 1024>>>(d_data_a, d_data_b, d_data_c, n);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    float milliseconds;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Time taken: %f milliseconds\n", milliseconds);
    printf("Performance: %f GFLOPS\n", total_flops / (milliseconds * 1e6));

    cudaDeviceSynchronize();
    cudaMemcpy(h_result, d_data_c, size, cudaMemcpyDeviceToHost);

    // Check if the results are correct
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (h_result[i*n + j] != h_data_c[i*n + j]) {
                printf("Error at index %lu: %f != %f\n", i*n + j, h_result[i*n + j], h_data_c[i*n + j]);
                return 1;
            }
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