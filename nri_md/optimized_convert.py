"""
Optimized conversion script with fast PDB reading.

This is a drop-in replacement for convert_dataset.py with significant performance improvements.
"""

import argparse
import numpy as np
import os
import time
from typing import List, Tuple, Optional
from pathlib import Path
import warnings
from tqdm import tqdm

from .fast_pdb_reader import FastPDBReader


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Fast trajectory data conversion (optimized for large PDB files)'
    )
    parser.add_argument('--data-dir', type=str, default='data/pdb',
                        help='Directory containing trajectory files')
    parser.add_argument('--output-dir', type=str, default='data',
                        help='Output directory for processed data')
    parser.add_argument('--train-ratio', type=float, default=0.7,
                        help='Ratio of data for training')
    parser.add_argument('--valid-ratio', type=float, default=0.15,
                        help='Ratio of data for validation')
    parser.add_argument('--test-ratio', type=float, default=0.15,
                        help='Ratio of data for testing')
    parser.add_argument('--timesteps', type=int, default=50,
                        help='Number of timesteps per sample')
    parser.add_argument('--selection', type=str, default='protein and name CA',
                        help='Atom selection string')
    parser.add_argument('--chunk-size', type=int, default=1000,
                        help='Number of frames to process at once')
    parser.add_argument('--stride', type=int, default=1,
                        help='Frame stride for sampling')
    parser.add_argument('--buffer-size', type=int, default=8192 * 32,
                        help='File reading buffer size')
    parser.add_argument('--use-vectorized', action='store_true',
                        help='Use vectorized reader for medium-sized files')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress progress bars and warnings')
    
    return parser.parse_args()


def calculate_velocities_fast(coordinates: np.ndarray, stride: int = 1) -> np.ndarray:
    """
    Fast velocity calculation with stride support.
    
    Args:
        coordinates: Array of shape (timesteps, atoms, 3)
        stride: Frame stride
        
    Returns:
        Velocities array
    """
    if stride > 1:
        # Subsample coordinates first
        coordinates = coordinates[::stride]
    
    velocities = np.diff(coordinates, axis=0)
    return velocities


def create_features_and_edges_fast(coordinates: np.ndarray, velocities: np.ndarray, 
                                  timesteps: int, stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast feature and edge creation with optimized memory usage.
    
    Args:
        coordinates: Coordinate array
        velocities: Velocity array
        timesteps: Number of timesteps per sample
        stride: Frame stride
        
    Returns:
        Tuple of (features, edges)
    """
    num_frames = min(len(coordinates), len(velocities) + 1)
    num_atoms = coordinates.shape[1]
    
    # Ensure we have enough frames
    if num_frames < timesteps:
        return np.array([]), np.array([])
    
    # Create samples with sliding window and stride
    num_samples = max(1, (num_frames - timesteps) // stride + 1)
    
    # Pre-allocate arrays for better performance
    features = np.zeros((num_samples, timesteps, 6, num_atoms), dtype=np.float32)
    
    for i in range(num_samples):
        start_idx = i * stride
        end_idx = start_idx + timesteps
        
        # Position features (vectorized)
        features[i, :, :3, :] = coordinates[start_idx:end_idx].transpose(0, 2, 1)
        
        # Velocity features (vectorized)
        vel_indices = np.minimum(np.arange(start_idx, end_idx), len(velocities) - 1)
        features[i, :, 3:6, :] = velocities[vel_indices].transpose(0, 2, 1)
    
    # Create edges efficiently (fully connected graph minus self-connections)
    edges = np.ones((num_samples, num_atoms, num_atoms), dtype=np.float32) - np.eye(num_atoms, dtype=np.float32)
    
    return features, edges


def split_data_fast(features: np.ndarray, edges: np.ndarray, 
                   train_ratio: float, valid_ratio: float, test_ratio: float) -> Tuple[
                       Tuple[np.ndarray, np.ndarray],
                       Tuple[np.ndarray, np.ndarray], 
                       Tuple[np.ndarray, np.ndarray]]:
    """Fast data splitting with memory optimization."""
    num_samples = features.shape[0]
    
    # Calculate split indices
    train_end = int(num_samples * train_ratio)
    valid_end = train_end + int(num_samples * valid_ratio)
    
    # Split data (views, not copies)
    train_features = features[:train_end]
    train_edges = edges[:train_end]
    
    valid_features = features[train_end:valid_end]
    valid_edges = edges[train_end:valid_end]
    
    test_features = features[valid_end:]
    test_edges = edges[valid_end:]
    
    return ((train_features, train_edges), 
            (valid_features, valid_edges), 
            (test_features, test_edges))


def process_pdb_file_fast(pdb_file: str, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray]:
    """
    Process a single PDB file with optimized reading.
    
    Args:
        pdb_file: Path to PDB file
        args: Command line arguments
        
    Returns:
        Tuple of (features, edges) or (empty arrays) if processing fails
    """
    if not args.quiet:
        print(f"Processing {pdb_file}...")
    
    # Initialize fast reader
    reader = FastPDBReader(
        selection=args.selection,
        chunk_size=args.chunk_size,
        buffer_size=args.buffer_size
    )
    
    try:
        # Get file info
        file_info = reader.get_file_info(pdb_file)
        
        if not args.quiet:
            print(f"  Format: {file_info['format']}")
            print(f"  Frames: {file_info['num_frames']}")
            print(f"  Atoms: {file_info['num_atoms']}")
            print(f"  File size: {file_info['file_size'] / 1024**2:.1f} MB")
        
        if file_info['num_frames'] < args.timesteps:
            if not args.quiet:
                print(f"  Skipping: insufficient frames ({file_info['num_frames']} < {args.timesteps})")
            return np.array([]), np.array([])
        
        # Choose reading method based on file size and user preference
        file_size = file_info['file_size']
        
        if args.use_vectorized and file_size < 500 * 1024**2:  # < 500MB
            read_method = reader.read_trajectory_vectorized
            if not args.quiet:
                print(f"  Using vectorized reader...")
        else:
            read_method = reader.read_trajectory_fast
            if not args.quiet:
                print(f"  Using chunked reader...")
        
        # Process trajectory
        all_coordinates = []
        total_frames = 0
        
        start_time = time.time()
        
        for coordinates, metadata in read_method(pdb_file):
            all_coordinates.append(coordinates)
            total_frames += metadata['num_frames']
            
            if not args.quiet and 'progress' in metadata:
                print(f"  Progress: {metadata['progress']*100:.1f}%", end='\r')
        
        if not args.quiet:
            print()  # New line after progress
        
        if not all_coordinates:
            if not args.quiet:
                print(f"  No valid data extracted")
            return np.array([]), np.array([])
        
        # Combine all coordinates
        coordinates = np.concatenate(all_coordinates, axis=0)
        
        if not args.quiet:
            print(f"  Combined {len(coordinates)} frames")
        
        # Calculate velocities
        velocities = calculate_velocities_fast(coordinates, args.stride)
        
        # Create features and edges
        features, edges = create_features_and_edges_fast(
            coordinates, velocities, args.timesteps, args.stride
        )
        
        processing_time = time.time() - start_time
        
        if not args.quiet:
            print(f"  Generated {features.shape[0]} samples in {processing_time:.2f}s")
            print(f"  Processing rate: {total_frames / processing_time:.1f} frames/second")
        
        return features, edges
        
    except Exception as e:
        if not args.quiet:
            print(f"  Error processing {pdb_file}: {e}")
        return np.array([]), np.array([])


def main():
    """Main conversion function with optimized processing."""
    args = parse_args()
    
    # Suppress warnings if quiet mode
    if args.quiet:
        warnings.filterwarnings('ignore')
    
    print("🚀 Fast PDB Trajectory Converter")
    print("=" * 50)
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Find PDB files
    pdb_files = []
    if os.path.isdir(args.data_dir):
        for file in os.listdir(args.data_dir):
            if file.endswith('.pdb'):
                pdb_files.append(os.path.join(args.data_dir, file))
    else:
        print(f"Error: {args.data_dir} is not a directory")
        return
    
    if not pdb_files:
        print(f"No PDB files found in {args.data_dir}")
        return
    
    print(f"Found {len(pdb_files)} PDB files")
    
    # Process files
    all_features = []
    all_edges = []
    total_samples = 0
    total_processing_time = 0
    
    start_time = time.time()
    
    for pdb_file in pdb_files:
        file_start_time = time.time()
        
        features, edges = process_pdb_file_fast(pdb_file, args)
        
        if features.shape[0] > 0:
            all_features.append(features)
            all_edges.append(edges)
            total_samples += features.shape[0]
        
        file_time = time.time() - file_start_time
        total_processing_time += file_time
    
    if not all_features:
        print("No valid data generated")
        return
    
    print(f"\n📊 Processing Summary")
    print("=" * 50)
    
    # Combine all data
    print("Combining data from all files...")
    features = np.concatenate(all_features, axis=0)
    edges = np.concatenate(all_edges, axis=0)
    
    print(f"Total samples: {features.shape[0]}")
    print(f"Feature shape: {features.shape}")
    print(f"Edge shape: {edges.shape}")
    print(f"Memory usage: {features.nbytes / 1024**2:.1f} MB (features) + {edges.nbytes / 1024**2:.1f} MB (edges)")
    
    # Split data
    print("Splitting data...")
    (train_features, train_edges), (valid_features, valid_edges), (test_features, test_edges) = split_data_fast(
        features, edges, args.train_ratio, args.valid_ratio, args.test_ratio
    )
    
    # Save data with compression
    print("Saving data...")
    
    # Save compressed versions
    np.savez_compressed(os.path.join(args.output_dir, 'train_data.npz'), 
                       features=train_features, edges=train_edges)
    np.savez_compressed(os.path.join(args.output_dir, 'valid_data.npz'), 
                       features=valid_features, edges=valid_edges)
    np.savez_compressed(os.path.join(args.output_dir, 'test_data.npz'), 
                       features=test_features, edges=test_edges)
    
    # Save uncompressed versions for backward compatibility
    np.save(os.path.join(args.output_dir, 'features.npy'), train_features)
    np.save(os.path.join(args.output_dir, 'edges.npy'), train_edges)
    np.save(os.path.join(args.output_dir, 'features_valid.npy'), valid_features)
    np.save(os.path.join(args.output_dir, 'edges_valid.npy'), valid_edges)
    np.save(os.path.join(args.output_dir, 'features_test.npy'), test_features)
    np.save(os.path.join(args.output_dir, 'edges_test.npy'), test_edges)
    
    # Save metadata
    import json
    metadata = {
        'num_files': len(pdb_files),
        'total_samples': features.shape[0],
        'num_atoms': features.shape[3],
        'timesteps': args.timesteps,
        'selection': args.selection,
        'stride': args.stride,
        'processing_time': total_processing_time,
        'samples_per_second': total_samples / total_processing_time if total_processing_time > 0 else 0
    }
    
    with open(os.path.join(args.output_dir, 'processing_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    total_time = time.time() - start_time
    
    print(f"\n✅ Processing Complete!")
    print("=" * 50)
    print(f"Output directory: {args.output_dir}")
    print(f"Training samples: {train_features.shape[0]}")
    print(f"Validation samples: {valid_features.shape[0]}")
    print(f"Test samples: {test_features.shape[0]}")
    print(f"Total processing time: {total_time:.2f}s")
    print(f"Average processing rate: {total_samples / total_processing_time:.1f} samples/second")
    
    # Calculate file sizes
    total_file_size = sum(os.path.getsize(os.path.join(args.output_dir, f)) 
                         for f in os.listdir(args.output_dir) 
                         if f.endswith(('.npy', '.npz')))
    print(f"Total output size: {total_file_size / 1024**2:.1f} MB")
    
    # Performance summary
    input_size = sum(os.path.getsize(f) for f in pdb_files)
    compression_ratio = input_size / total_file_size if total_file_size > 0 else 1
    print(f"Compression ratio: {compression_ratio:.2f}x")


if __name__ == '__main__':
    main()