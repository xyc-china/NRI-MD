#!/usr/bin/env python3
"""
Quick performance test for PDB reading optimization.
"""

import time
import os
import numpy as np
from nri_md.fast_pdb_reader import FastPDBReader


def test_reading_performance():
    """Test different reading methods."""
    pdb_file = "data/pdb/ca_1.pdb"
    
    if not os.path.exists(pdb_file):
        print(f"Test file not found: {pdb_file}")
        return
    
    file_size = os.path.getsize(pdb_file)
    print(f"🧪 Testing PDB Reading Performance")
    print(f"📁 File: {pdb_file} ({file_size / 1024**2:.1f} MB)")
    print("=" * 60)
    
    # Test 1: Fast chunked reading
    print("🔄 Test 1: Fast Chunked Reading")
    reader = FastPDBReader(chunk_size=500)
    
    start_time = time.time()
    total_frames = 0
    total_samples = 0
    
    for coordinates, metadata in reader.read_trajectory_fast(pdb_file):
        total_frames += metadata['num_frames']
        total_samples += 1
    
    chunked_time = time.time() - start_time
    
    print(f"   ⏱️  Time: {chunked_time:.2f}s")
    print(f"   📊 Frames: {total_frames}")
    print(f"   📈 Rate: {total_frames / chunked_time:.1f} frames/second")
    print(f"   🔢 Chunks: {total_samples}")
    
    # Test 2: Vectorized reading
    print("\n🔄 Test 2: Vectorized Reading")
    
    start_time = time.time()
    total_frames_vec = 0
    total_samples_vec = 0
    
    try:
        for coordinates, metadata in reader.read_trajectory_vectorized(pdb_file):
            total_frames_vec += metadata['num_frames']
            total_samples_vec += 1
        
        vectorized_time = time.time() - start_time
        
        print(f"   ⏱️  Time: {vectorized_time:.2f}s")
        print(f"   📊 Frames: {total_frames_vec}")
        print(f"   📈 Rate: {total_frames_vec / vectorized_time:.1f} frames/second")
        print(f"   🔢 Chunks: {total_samples_vec}")
        
        # Compare performance
        if chunked_time > 0 and vectorized_time > 0:
            speedup = chunked_time / vectorized_time
            print(f"\n🚀 Performance Comparison:")
            print(f"   Vectorized is {speedup:.2f}x {'faster' if speedup > 1 else 'slower'} than chunked")
            
    except Exception as e:
        print(f"   ❌ Vectorized reading failed: {e}")
    
    # Test 3: Memory usage comparison
    print(f"\n💾 Memory Usage Test")
    
    import psutil
    process = psutil.Process()
    
    # Small chunks (memory efficient)
    reader_small = FastPDBReader(chunk_size=100)
    start_memory = process.memory_info().rss / 1024**2
    
    for i, (coords, meta) in enumerate(reader_small.read_trajectory_fast(pdb_file)):
        current_memory = process.memory_info().rss / 1024**2
        if i == 0:
            print(f"   📊 Small chunks (100): {current_memory - start_memory:.1f} MB increase")
        if i >= 2:  # Test a few chunks
            break
    
    # Large chunks
    reader_large = FastPDBReader(chunk_size=1000)
    start_memory = process.memory_info().rss / 1024**2
    
    for i, (coords, meta) in enumerate(reader_large.read_trajectory_fast(pdb_file)):
        current_memory = process.memory_info().rss / 1024**2
        if i == 0:
            print(f"   📊 Large chunks (1000): {current_memory - start_memory:.1f} MB increase")
        if i >= 2:
            break
    
    print(f"\n✅ Performance test complete!")


def test_conversion_speed():
    """Test full conversion pipeline speed."""
    print(f"\n🔄 Testing Full Conversion Pipeline")
    print("=" * 60)
    
    from nri_md.optimized_convert import process_pdb_file_fast
    import argparse
    
    # Create mock args
    args = argparse.Namespace(
        selection="protein and name CA",
        chunk_size=500,
        buffer_size=8192 * 32,
        timesteps=20,
        stride=1,
        use_vectorized=True,
        quiet=False
    )
    
    pdb_file = "data/pdb/ca_1.pdb"
    
    start_time = time.time()
    features, edges = process_pdb_file_fast(pdb_file, args)
    processing_time = time.time() - start_time
    
    if features.shape[0] > 0:
        print(f"✅ Conversion successful!")
        print(f"   ⏱️  Time: {processing_time:.2f}s")
        print(f"   📊 Samples: {features.shape[0]}")
        print(f"   📈 Rate: {features.shape[0] / processing_time:.1f} samples/second")
        print(f"   💾 Memory: {features.nbytes / 1024**2:.1f} MB (features)")
        
        # Calculate throughput
        file_size = os.path.getsize(pdb_file)
        throughput = file_size / processing_time / 1024**2
        print(f"   🚀 Throughput: {throughput:.1f} MB/second")
    else:
        print(f"❌ Conversion failed")


if __name__ == "__main__":
    test_reading_performance()
    test_conversion_speed()