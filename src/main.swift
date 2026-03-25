//
//  main.swift
//  quantumsort
//
//  created by Harri Smatt on 2026-03-31
//

import Foundation
import Metal

print("Hello, World!")

var array_size: Int = (1000000)
var to_sort: Array<UInt32> = Array(repeating: 0, count: array_size)

for index in 0..<array_size {
    to_sort[index] = UInt32.random(in: 0...0xFFFFFFFF)
}

let mtl_device: MTLDevice = MTLCreateSystemDefaultDevice()!
let mtl_command_queue = mtl_device.makeCommandQueue()!
let mtl_buffer_to_sort: MTLBuffer = mtl_device.makeBuffer(bytes: to_sort, length: MemoryLayout<UInt32>.size * array_size, options: .storageModeShared)!
let mtl_buffer_sorted: MTLBuffer = mtl_device.makeBuffer(length: MemoryLayout<UInt32>.size * array_size, options: .storageModeShared)!
let mtl_buffer_sorted_temp: MTLBuffer = mtl_device.makeBuffer(length: MemoryLayout<UInt32>.size * array_size, options: .storageModeShared)!

if mtl_device.supportsFamily(MTLGPUFamily.metal4) {
    let mtl_command_buffer = mtl_command_queue.makeCommandBuffer()!
    let mtl_library = mtl_device.makeDefaultLibrary()!
    let mtl_function_sort = mtl_library.makeFunction(name: "quantumsort")!
    
    do {
        let mtl_pipeline_state = try mtl_device.makeComputePipelineState(function: mtl_function_sort)
        let mtl_command_encoder = mtl_command_buffer.makeComputeCommandEncoder()!
        mtl_command_encoder.setComputePipelineState(mtl_pipeline_state)
        mtl_command_encoder.setBuffer(mtl_buffer_to_sort, offset: 0, index: 0)
        mtl_command_encoder.setBuffer(mtl_buffer_sorted, offset: 0, index: 1)
        mtl_command_encoder.setBuffer(mtl_buffer_sorted_temp, offset: 0, index: 2)
        mtl_command_encoder.setBytes(&array_size, length: MemoryLayout<UInt32>.size, index: 3)
        mtl_command_encoder.dispatchThreadgroups(MTLSizeMake(1, 1, 1), threadsPerThreadgroup: MTLSizeMake(1024, 1, 1))
        mtl_command_encoder.endEncoding()
        mtl_command_buffer.commit()
        mtl_command_buffer.waitUntilCompleted()

        let sorted_pointer = mtl_buffer_sorted.contents()
        let sorted = sorted_pointer.bindMemory(to: UInt32.self, capacity: array_size)
        for index in 1..<array_size {
            if sorted[index - 1] > sorted[index] {
                let to_sort_pointer = mtl_buffer_to_sort.contents()
                let to_sort = to_sort_pointer.bindMemory(to: UInt32.self, capacity: array_size)
                for idx in 0..<array_size {
                    print("\(idx): \(sorted[idx])  \(to_sort[idx])")
                }
                fatalError("Sorting failed")
            }
        }
    } catch let error {
        print(error.localizedDescription)
    }
    
    print("Quantum Time: \(String(format: "%.7f", mtl_command_buffer.kernelEndTime - mtl_command_buffer.kernelStartTime))s")
}
else {
    print("Metal 4 not available")
}

if mtl_device.supportsFamily(MTLGPUFamily.metal4) {
    let mtl_command_buffer = mtl_command_queue.makeCommandBuffer()!
    let mtl_library = mtl_device.makeDefaultLibrary()!
    let mtl_function_sort = mtl_library.makeFunction(name: "quantumsort")!
    
    do {
        let mtl_pipeline_state = try mtl_device.makeComputePipelineState(function: mtl_function_sort)
        let mtl_command_encoder = mtl_command_buffer.makeComputeCommandEncoder()!
        mtl_command_encoder.setComputePipelineState(mtl_pipeline_state)
        mtl_command_encoder.setBuffer(mtl_buffer_to_sort, offset: 0, index: 0)
        mtl_command_encoder.setBuffer(mtl_buffer_sorted, offset: 0, index: 1)
        mtl_command_encoder.setBuffer(mtl_buffer_sorted_temp, offset: 0, index: 2)
        mtl_command_encoder.setBytes(&array_size, length: MemoryLayout<UInt32>.size, index: 3)
        mtl_command_encoder.dispatchThreadgroups(MTLSizeMake(1, 1, 1), threadsPerThreadgroup: MTLSizeMake(1024, 1, 1))
        mtl_command_encoder.endEncoding()
        mtl_command_buffer.commit()
        mtl_command_buffer.waitUntilCompleted()

        let sorted_pointer = mtl_buffer_sorted.contents()
        let sorted = sorted_pointer.bindMemory(to: UInt32.self, capacity: array_size)
        for index in 1..<array_size {
            if sorted[index - 1] > sorted[index] {
                fatalError("Sorting failed")
            }
        }
    } catch let error {
        print(error.localizedDescription)
    }
    
    print("Quantum Time: \(String(format: "%.7f", mtl_command_buffer.kernelEndTime - mtl_command_buffer.kernelStartTime))s")
}
else {
    print("Metal 4 not available")
}

print("End.")
exit(42)
