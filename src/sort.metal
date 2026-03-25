//
//  sort.metal
//  quantumsort
//
//  created by Harri Smatt on 2026-03-31
//

#include <metal_stdlib>
using namespace metal;

void quantumsort_iter(const device uint32_t* keys_sorted_in,
                      device uint32_t* keys_sorted_out,
                      threadgroup int shared_tail[16],
                      threadgroup int shared_prefix[16 * 32 + 1],
                      const uint32_t thread_id,
                      const uint32_t thread_sz,
                      const int radix,
                      const int start_idx,
                      const int end_idx)
{
    // local prefixsum
    int prefixsum[16] = { 0 };

    // count prefixes per thread
    for (int index = start_idx; index < end_idx; ++index)
        ++prefixsum[((keys_sorted_in[index] >> radix) & 0x0F)];

    // calculate prefix sums
    for (int index = 0; index < 16; ++index) {
        prefixsum[index] = simd_prefix_inclusive_sum(prefixsum[index]);
    }

    // store last simd lane values to shared memory
    if ((thread_id & 0x1F) == 31)
        for (int index = 0; index < 16; ++index)
            shared_prefix[(thread_id >> 5) + 32 * index + 1] = prefixsum[index];

    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // calculate shared memory cumulative sums
    if (thread_id < (16 * 32))
        shared_prefix[thread_id + 1] = simd_prefix_inclusive_sum(shared_prefix[thread_id + 1]);
    
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // calculate consecutive simd blocks together
    if (thread_id < 16) {
        shared_tail[thread_id] = simd_prefix_inclusive_sum(shared_prefix[thread_id * 32]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (thread_id < 512)
        shared_prefix[thread_id + 1] += shared_tail[thread_id >> 5];

    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // calculate local prefixsums
    for (int index = 0; index < 16; ++index)
        prefixsum[index] = shared_prefix[(thread_id >> 5) + index * 32] +
                            simd_shuffle_and_fill_up(prefixsum[index], 0, 1);

    // shuffle
    for (int index = start_idx; index < end_idx; ++index) {
        const uint32_t key_value = keys_sorted_in[index];
        const uint32_t key_masked = (key_value >> radix) & 0x0F;
        keys_sorted_out[prefixsum[key_masked]++] = key_value;
    }

    threadgroup_barrier(mem_flags::mem_device);
}

kernel void quantumsort(const device uint32_t* keys_to_sort [[ buffer(0) ]],
                        device uint32_t* keys_sorted [[ buffer(1) ]],
                        device uint32_t* keys_sorted_swap [[ buffer(2) ]],
                        const device int& keys_sz [[ buffer(3) ]],
                        const uint32_t thread_id [[ thread_index_in_threadgroup ]],
                        const uint32_t thread_sz [[ threads_per_threadgroup ]])
{
    // constants
    const int size = (keys_sz + thread_sz - 1) / thread_sz;
    const int start = thread_id * size;
    const int end = min(start + size, keys_sz);
    // shared memory
    threadgroup int shared_tail[16];
    threadgroup int shared_prefix[16 * 32 + 1] = { 0 };
    // init
    for (int index = thread_id; index < keys_sz; index += thread_sz)
        keys_sorted[index] = keys_to_sort[index];
    // main loop
    for (int radix = 0; radix < 32; radix += 8) {
        quantumsort_iter(keys_sorted, keys_sorted_swap, shared_tail, shared_prefix,
                         thread_id, thread_sz, radix + 0, start, end);
        quantumsort_iter(keys_sorted_swap, keys_sorted, shared_tail, shared_prefix,
                         thread_id, thread_sz, radix + 4, start, end);
    }
}
