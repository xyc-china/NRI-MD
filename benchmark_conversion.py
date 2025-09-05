#!/usr/bin/env python3
"""
Benchmark script to compare conversion performance.

Compares original vs optimized conversion methods.
"""

import time
import os
import subprocess
import shutil
from pathlib import Path
import numpy as np


def run_command(cmd: str, description: str) -> tuple[float, bool]:
    """Run a command and measure execution time."""
    print(f"\n🔄 {description}")
    print(f"Command: {cmd}")
    print("-" * 60)
    
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
        end_time = time.time()
        
        if result.returncode == 0:
            print("✅ Success")
            return end_time - start_time, True
        else:
            print("❌ Failed")
            print(f"Error: {result.stderr}")
            return end_time - start_time, False
            
    except subprocess.TimeoutExpired:
        print("⏰ Timeout (5 minutes)")
        return 300.0, False
    except Exception as e:
        print(f"💥 Exception: {e}")
        return 0.0, False


def get_directory_size(directory: str) -> int:
    """Get total size of directory in bytes."""
    total_size = 0
    try:
        for dirpath, dirnames, filenames in os.walk(directory):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
    except Exception:
        pass
    return total_size


def analyze_output(output_dir: str) -> dict:
    """Analyze output directory and return statistics."""
    if not os.path.exists(output_dir):
        return {}
    
    stats = {
        'total_size_mb': get_directory_size(output_dir) / 1024**2,
        'files': []
    }
    
    for file in os.listdir(output_dir):
        if file.endswith(('.npy', '.npz')):
            filepath = os.path.join(output_dir, file)
            size_mb = os.path.getsize(filepath) / 1024**2
            stats['files'].append({'name': file, 'size_mb': size_mb})
    
    # Try to load and analyze features
    try:
        features_file = os.path.join(output_dir, 'features.npy')
        if os.path.exists(features_file):
            features = np.load(features_file)
            stats['num_samples'] = features.shape[0]
            stats['feature_shape'] = features.shape
    except Exception:
        pass
    
    return stats


def main():
    """Run benchmark comparison."""
    print("🏁 NRI-MD Conversion Performance Benchmark")
    print("=" * 60)
    
    # Test parameters
    data_dir = "data/pdb"
    timesteps = 20
    
    # Check if test data exists
    if not os.path.exists(data_dir):
        print(f"❌ Test data directory not found: {data_dir}")
        return
    
    pdb_files = [f for f in os.listdir(data_dir) if f.endswith('.pdb')]
    if not pdb_files:
        print(f"❌ No PDB files found in {data_dir}")
        return
    
    print(f"📁 Test data: {len(pdb_files)} PDB files in {data_dir}")
    
    # Calculate total input size
    input_size = sum(os.path.getsize(os.path.join(data_dir, f)) for f in pdb_files)
    print(f"📊 Total input size: {input_size / 1024**2:.1f} MB")
    
    results = {}
    
    # Test 1: Original conversion method
    print(f"\n{'='*60}")
    print("TEST 1: Original Conversion Method")
    print(f"{'='*60}")
    
    output_dir_original = "benchmark_original"
    if os.path.exists(output_dir_original):
        shutil.rmtree(output_dir_original)
    
    cmd_original = f"python -m nri_md.convert_dataset --data-dir {data_dir} --output-dir {output_dir_original} --timesteps {timesteps}"
    
    time_original, success_original = run_command(cmd_original, "Running original conversion")
    
    if success_original:
        stats_original = analyze_output(output_dir_original)
        results['original'] = {
            'time': time_original,
            'success': True,
            'stats': stats_original
        }
        
        print(f"⏱️  Time: {time_original:.2f}s")
        print(f"📊 Output size: {stats_original.get('total_size_mb', 0):.1f} MB")
        print(f"📈 Samples: {stats_original.get('num_samples', 'Unknown')}")
    else:
        results['original'] = {'time': time_original, 'success': False}
    
    # Test 2: Optimized conversion method (chunked)
    print(f"\n{'='*60}")
    print("TEST 2: Optimized Conversion Method (Chunked)")
    print(f"{'='*60}")
    
    output_dir_optimized = "benchmark_optimized"
    if os.path.exists(output_dir_optimized):
        shutil.rmtree(output_dir_optimized)
    
    cmd_optimized = f"python -m nri_md.optimized_convert --data-dir {data_dir} --output-dir {output_dir_optimized} --timesteps {timesteps} --chunk-size 500"
    
    time_optimized, success_optimized = run_command(cmd_optimized, "Running optimized conversion (chunked)")
    
    if success_optimized:
        stats_optimized = analyze_output(output_dir_optimized)
        results['optimized'] = {
            'time': time_optimized,
            'success': True,
            'stats': stats_optimized
        }
        
        print(f"⏱️  Time: {time_optimized:.2f}s")
        print(f"📊 Output size: {stats_optimized.get('total_size_mb', 0):.1f} MB")
        print(f"📈 Samples: {stats_optimized.get('num_samples', 'Unknown')}")
    else:
        results['optimized'] = {'time': time_optimized, 'success': False}
    
    # Test 3: Optimized conversion method (vectorized)
    print(f"\n{'='*60}")
    print("TEST 3: Optimized Conversion Method (Vectorized)")
    print(f"{'='*60}")
    
    output_dir_vectorized = "benchmark_vectorized"
    if os.path.exists(output_dir_vectorized):
        shutil.rmtree(output_dir_vectorized)
    
    cmd_vectorized = f"python -m nri_md.optimized_convert --data-dir {data_dir} --output-dir {output_dir_vectorized} --timesteps {timesteps} --use-vectorized --quiet"
    
    time_vectorized, success_vectorized = run_command(cmd_vectorized, "Running optimized conversion (vectorized)")
    
    if success_vectorized:
        stats_vectorized = analyze_output(output_dir_vectorized)
        results['vectorized'] = {
            'time': time_vectorized,
            'success': True,
            'stats': stats_vectorized
        }
        
        print(f"⏱️  Time: {time_vectorized:.2f}s")
        print(f"📊 Output size: {stats_vectorized.get('total_size_mb', 0):.1f} MB")
        print(f"📈 Samples: {stats_vectorized.get('num_samples', 'Unknown')}")
    else:
        results['vectorized'] = {'time': time_vectorized, 'success': False}
    
    # Performance Summary
    print(f"\n{'='*60}")
    print("📊 PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    
    print(f"{'Method':<20} {'Time (s)':<10} {'Speedup':<10} {'Status':<10}")
    print("-" * 60)
    
    baseline_time = None
    
    for method, result in results.items():
        if result['success']:
            time_str = f"{result['time']:.2f}"
            
            if baseline_time is None:
                baseline_time = result['time']
                speedup_str = "1.00x"
            else:
                speedup = baseline_time / result['time']
                speedup_str = f"{speedup:.2f}x"
            
            status = "✅ Success"
        else:
            time_str = f"{result['time']:.2f}"
            speedup_str = "N/A"
            status = "❌ Failed"
        
        print(f"{method.capitalize():<20} {time_str:<10} {speedup_str:<10} {status:<10}")
    
    # Detailed comparison
    if results.get('original', {}).get('success') and results.get('vectorized', {}).get('success'):
        original_time = results['original']['time']
        vectorized_time = results['vectorized']['time']
        speedup = original_time / vectorized_time
        
        print(f"\n🚀 Best Performance:")
        print(f"   Vectorized method is {speedup:.2f}x faster than original")
        print(f"   Time saved: {original_time - vectorized_time:.2f} seconds")
        
        # Memory efficiency
        original_size = results['original']['stats'].get('total_size_mb', 0)
        vectorized_size = results['vectorized']['stats'].get('total_size_mb', 0)
        
        if original_size > 0 and vectorized_size > 0:
            size_ratio = original_size / vectorized_size
            print(f"   Output size ratio: {size_ratio:.2f}x")
    
    # Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    print("-" * 30)
    
    if input_size < 100 * 1024**2:  # < 100MB
        print("📁 Small files (< 100MB): Use vectorized method for best performance")
    elif input_size < 1024**3:  # < 1GB
        print("📁 Medium files (100MB - 1GB): Use vectorized method")
    else:
        print("📁 Large files (> 1GB): Use chunked method to avoid memory issues")
    
    print("\n🧹 Cleaning up benchmark directories...")
    for dir_name in [output_dir_original, output_dir_optimized, output_dir_vectorized]:
        if os.path.exists(dir_name):
            shutil.rmtree(dir_name)
            print(f"   Removed {dir_name}")
    
    print("\n✅ Benchmark complete!")


if __name__ == "__main__":
    main()