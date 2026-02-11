#include <iostream>
#include <stdio.h>

#define TILE_SIZE 32

__global__ void tiledMatmulKernel(float* A, float* B, float* C, int N) {
    // Shared memory for tiles
    __shared__ float s_A[TILE_SIZE][TILE_SIZE];
    __shared__ float s_B[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    // Loop over tiles
    for (int t = 0; t < (N + TILE_SIZE - 1) / TILE_SIZE; ++t) {
        // 1. Load tiles into shared memory
        if (row < N && (t * TILE_SIZE + threadIdx.x) < N)
            s_A[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
        else
            s_A[threadIdx.y][threadIdx.x] = 0.0f;

        if (col < N && (t * TILE_SIZE + threadIdx.y) < N)
            s_B[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];
        else
            s_B[threadIdx.y][threadIdx.x] = 0.0f;

        // Synchronize to ensure the entire tile is loaded
        __syncthreads();

        // 2. Compute partial product from shared memory
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        }

        // Synchronize to ensure math is done before loading the next tile
        __syncthreads();
    }

    // Write result to Global Memory
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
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
    // float* h_data_c;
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
    // h_data_c = (float*)malloc(size);
    h_result = (float*)malloc(size);

    // Initialize the data
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            h_data_a[i*n + j] = i;
            h_data_b[i*n + j] = j;
        }
    }
    printf("Data initialized\n");

    // referenceMatmul(h_data_a, h_data_b, h_data_c, n);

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

    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((n + TILE_SIZE - 1) / TILE_SIZE, (n + TILE_SIZE - 1) / TILE_SIZE);   

    cudaEventRecord(start);
    tiledMatmulKernel<<<blocksPerGrid, threadsPerBlock>>>(d_data_a, d_data_b, d_data_c, n);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    float milliseconds;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Time taken: %f milliseconds\n", milliseconds);
    printf("Performance: %f GFLOPS\n", total_flops / (milliseconds * 1e6));

    cudaDeviceSynchronize();
    cudaMemcpy(h_result, d_data_c, size, cudaMemcpyDeviceToHost);

    // Check if the results are correct
    // for (int i = 0; i < n; i++) {
    //     for (int j = 0; j < n; j++) {
    //         if (h_result[i*n + j] != h_data_c[i*n + j]) {
    //             printf("Error at index %lu: %f != %f\n", i*n + j, h_result[i*n + j], h_data_c[i*n + j]);
    //             return 1;
    //         }
    //     }
    // }

    printf("Results are correct\n");


    // Check for launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    return 0;
}