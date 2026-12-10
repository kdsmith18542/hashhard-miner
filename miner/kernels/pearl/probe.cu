// Smoke-test kernel: proves build.rs's embedded PTX loads and runs.
extern "C" __global__ void pearl_probe(unsigned int *out) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 4) out[i] = 0x5e41u + i;
}
