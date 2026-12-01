// Decode one-row HDF5 bitshuffle+LZ4 chunks of 5x64x64 float32.
// One CUDA block decodes one independent 8192-byte bitshuffle block.
__device__ unsigned be32(const unsigned char* p) {
    return (unsigned(p[0]) << 24) | (unsigned(p[1]) << 16) |
           (unsigned(p[2]) << 8) | unsigned(p[3]);
}

__device__ bool unpack_lz4(const unsigned char* p, const unsigned char* end,
                           unsigned char* dst) {
    int out = 0;
    while (p < end) {
        unsigned token = *p++;
        int lit = token >> 4;
        if (lit == 15) {
            unsigned v;
            do {
                if (p == end || lit > 8192) return false;
                v = *p++;
                lit += v;
            } while (v == 255);
        }
        if (lit > end - p || lit > 8192 - out) return false;
        for (int i = 0; i < lit; ++i) dst[out++] = *p++;
        if (p == end) return out == 8192;
        if (end - p < 2) return false;
        int distance = p[0] | (p[1] << 8);
        p += 2;
        if (distance == 0 || distance > out) return false;
        int len = (token & 15) + 4;
        if ((token & 15) == 15) {
            unsigned v;
            do {
                if (p == end || len > 8192) return false;
                v = *p++;
                len += v;
            } while (v == 255);
        }
        if (len > 8192 - out) return false;
        for (int i = 0; i < len; ++i, ++out) dst[out] = dst[out - distance];
    }
    return false; // LZ4's final sequence must end with literals.
}

extern "C" __global__ void decode_images(const unsigned char* data, const int* offsets,
                                         unsigned* pixels, int* invalid_row) {
    __shared__ unsigned char decoded[8192];
    __shared__ int ok;
    unsigned row = blockIdx.y, block = blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned char* p = data + offsets[row];
        const unsigned char* end = data + offsets[row + 1];
        ok = 0;
        if (end - p >= 12 && be32(p) == 0 && be32(p + 4) == 81920 && be32(p + 8) == 8192) {
            p += 12;
            for (unsigned j = 0; j <= block && end - p >= 4; ++j) {
                unsigned size = be32(p);
                p += 4;
                if (size > end - p) break;
                if (j == block) {
                    ok = (block != 9 || p + size == end) && unpack_lz4(p, p + size, decoded);
                    break;
                }
                p += size;
            }
        }
        if (!ok) atomicMax(invalid_row, int(row + 1));
    }
    __syncthreads();
    if (!ok) return;
    for (unsigned i = threadIdx.x; i < 2048; i += blockDim.x) {
        unsigned value = 0;
        for (unsigned bit = 0; bit < 32; ++bit)
            value |= ((unsigned(decoded[bit * 256 + i / 8]) >> (i % 8)) & 1u) << bit;
        pixels[row * 20480 + block * 2048 + i] = value;
    }
}
