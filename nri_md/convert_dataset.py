"""
Convert trajectory data to training format with memory optimization.

Supports PDB, XTC, DCD, NC, TRR formats with efficient memory usage.
Updated for Python 3.10+ compatibility.
"""

import argparse
import numpy as np
import os
from typing import List, Tuple, Optional
from pathlib import Path
import warnings

from .trajectory_reader import TrajectoryReader, MemoryEfficientProcessor


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Convert trajectory data to training format (supports PDB, XTC, DCD, NC, TRR)'
    )
    parser.add_argument('--data-dir', type=str, default='data/pdb',
                        help='Directory containing trajectory files')
    parser.add_argument('--topology', type=str, default=None,
                        help='Topology file (PDB, PSF, etc.) for non-PDB trajectories')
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
    parser.add_argument('--dims', type=int, default=6,
                        help='Number of dimensions (position + velocity)')
    parser.add_argument('--chunk-size', type=int, default=1000,
                        help='Number of frames to process at once (memory optimization)')
    parser.add_argument('--selection', type=str, default='protein and name CA',
                        help='Atom selection string (MDAnalysis syntax)')
    parser.add_argument('--stride', type=int, default=1,
                        help='Frame stride for sampling')
    parser.add_argument('--align', action='store_true',
                        help='Align trajectory to remove rotation')
    parser.add_argument('--center', action='store_true', default=True,
                        help='Center coordinates')
    parser.add_argument('--format', type=str, default='auto',
                        choices=['auto', 'pdb', 'xtc', 'dcd', 'nc', 'trr', 'hdf5'],
                        help='Force specific trajectory format')
    parser.add_argument('--save-hdf5', action='store_true',
                        help='Also save trajectory in HDF5 format for future use')
    
    return parser.parse_args()


def read_pdb_trajectory(pdb_file: str) -> Tuple[np.ndarray, int]:
    """
    Read PDB trajectory file and extract coordinates.
    
    Args:
        pdb_file: Path to PDB file
        
    Returns:
        Tuple of (coordinates array, number of atoms)
    """
    coordinates = []
    current_frame = []
    num_atoms = 0
    
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                current_frame.append([x, y, z])
            elif line.startswith('ENDMDL') or line.startswith('END'):
                if current_frame:
                    coordinates.append(current_frame)
                    if num_atoms == 0:
                        num_atoms = len(current_frame)
                    current_frame = []
    
    # Handle case where file doesn't end with ENDMDL
    if current_frame:
        coordinates.append(current_frame)
        if num_atoms == 0:
            num_atoms = len(current_frame)
    
    return np.array(coordinates), num_atoms


def calculate_velocities(coordinates: np.ndarray) -> np.ndarray:
    """
    Calculate velocities from coordinates.
    
    Args:
        coordinates: Array of shape (timesteps, atoms, 3)
        
    Returns:
        Velocities array of shape (timesteps-1, atoms, 3)
    """
    velocities = np.diff(coordinates, axis=0)
    return velocities


def create_features_and_edges(coordinates: np.ndarray, velocities: np.ndarray, 
                            timesteps: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create feature and edge arrays from coordinates and velocities.
    
    Args:
        coordinates: Coordinate array
        velocities: Velocity array
        timesteps: Number of timesteps per sample
        
    Returns:
        Tuple of (features, edges)
    """
    num_frames = min(len(coordinates), len(velocities) + 1)
    num_atoms = coordinates.shape[1]
    
    # Ensure we have enough frames
    if num_frames < timesteps:
        print(f"Warning: Only {num_frames} frames available, but {timesteps} requested")
        timesteps = num_frames
    
    # Create samples with sliding window
    num_samples = max(1, num_frames - timesteps + 1)
    features = np.zeros((num_samples, timesteps, 6, num_atoms))
    
    for i in range(num_samples):
        # Position features
        features[i, :, :3, :] = coordinates[i:i+timesteps].transpose(0, 2, 1)
        # Velocity features (use last available velocity for final timestep)
        vel_end = min(i+timesteps-1, len(velocities)-1)
        for t in range(timesteps):
            vel_idx = min(i+t, vel_end)
            features[i, t, 3:6, :] = velocities[vel_idx].T
    
    # Create dummy edges (all connected for now)
    edges = np.ones((num_samples, num_atoms, num_atoms)) - np.eye(num_atoms)
    
    return features, edges


def split_data(features: np.ndarray, edges: np.ndarray, 
               train_ratio: float, valid_ratio: float, test_ratio: float) -> Tuple[
                   Tuple[np.ndarray, np.ndarray],
                   Tuple[np.ndarray, np.ndarray], 
                   Tuple[np.ndarray, np.ndarray]]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        features: Feature array
        edges: Edge array
        train_ratio: Training data ratio
        valid_ratio: Validation data ratio
        test_ratio: Test data ratio
        
    Returns:
        Tuple of (train, valid, test) data tuples
    """
    num_samples = features.shape[0]
    
    # Calculate split indices
    train_end = int(num_samples * train_ratio)
    valid_end = train_end + int(num_samples * valid_ratio)
    
    # Split data
    train_features = features[:train_end]
    train_edges = edges[:train_end]
    
    valid_features = features[train_end:valid_end]
    valid_edges = edges[train_end:valid_end]
    
    test_features = features[valid_end:]
    test_edges = edges[valid_end:]
    
    return ((train_features, train_edges), 
            (valid_features, valid_edges), 
            (test_features, test_edges))


def find_trajectory_files(data_dir: str, format_filter: str = 'auto') -> List[str]:
    """Find trajectory files in directory."""
    supported_extensions = {
        'auto': ['.pdb', '.xtc', '.dcd', '.nc', '.trr', '.h5', '.hdf5'],
        'pdb': ['.pdb'],
        'xtc': ['.xtc'],
        'dcd': ['.dcd'],
        'nc': ['.nc'],
        'trr': ['.trr'],
        'hdf5': ['.h5', '.hdf5']
    }
    
    extensions = supported_extensions.get(format_filter, supported_extensions['auto'])
    
    trajectory_files = []
    if os.path.isdir(data_dir):
        for file in os.listdir(data_dir):
            if any(file.lower().endswith(ext) for ext in extensions):
                trajectory_files.append(os.path.join(data_dir, file))
    
    return sorted(trajectory_files)


def main():
    """Main conversion function with memory optimization."""
    args = parse_args()
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Find trajectory files
    trajectory_files = find_trajectory_files(args.data_dir, args.format)
    
    if not trajectory_files:
        print(f"No trajectory files found in {args.data_dir}")
        print(f"Supported formats: PDB, XTC, DCD, NC, TRR, HDF5")
        return
    
    print(f"Found {len(trajectory_files)} trajectory files:")
    for f in trajectory_files:
        print(f"  {f}")
    
    # Setup trajectory reader and processor
    reader = TrajectoryReader(
        topology_file=args.topology,
        chunk_size=args.chunk_size,
        selection=args.selection,
        align_trajectory=args.align
    )
    
    processor = MemoryEfficientProcessor(
        reader=reader,
        timesteps=args.timesteps,
        stride=args.stride,
        center_trajectory=args.center,
        remove_rotation=args.align
    )
    
    all_features = []
    all_edges = []
    total_samples = 0
    
    # Process each trajectory file
    for traj_file in trajectory_files:
        print(f"\nProcessing {traj_file}...")
        
        try:
            # Get trajectory info first
            traj_info = reader.get_trajectory_info(traj_file)
            print(f"  Format: {traj_info['format']}")
            print(f"  Frames: {traj_info['num_frames']}")
            print(f"  Atoms: {traj_info['num_atoms']}")
            print(f"  File size: {traj_info['file_size'] / 1024**2:.2f} MB")
            
            if traj_info['num_frames'] < args.timesteps:
                print(f"  Skipping: insufficient frames ({traj_info['num_frames']} < {args.timesteps})")
                continue
            
            # Process trajectory in memory-efficient way
            temp_dir = os.path.join(args.output_dir, 'temp')
            stats = processor.process_trajectory(traj_file, temp_dir)
            
            if stats['total_samples'] > 0:
                # Load processed data
                features = np.load(os.path.join(temp_dir, 'features.npy'))
                edges = np.load(os.path.join(temp_dir, 'edges.npy'))
                
                all_features.append(features)
                all_edges.append(edges)
                total_samples += stats['total_samples']
                
                print(f"  Generated {stats['total_samples']} samples")
                
                # Clean up temp directory
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
                
                # Optional: save trajectory in HDF5 format
                if args.save_hdf5:
                    from .trajectory_reader import convert_trajectory_to_hdf5
                    hdf5_file = os.path.join(args.output_dir, 
                                           f"{Path(traj_file).stem}.h5")
                    convert_trajectory_to_hdf5(traj_file, hdf5_file, 
                                             args.topology, args.selection)
            
        except Exception as e:
            print(f"  Error processing {traj_file}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not all_features:
        print("No valid data generated")
        return
    
    print(f"\nCombining data from {len(all_features)} trajectories...")
    
    # Combine all data efficiently
    features = np.concatenate(all_features, axis=0)
    edges = np.concatenate(all_edges, axis=0)
    
    print(f"Total samples: {features.shape[0]}")
    print(f"Feature shape: {features.shape}")
    print(f"Edge shape: {edges.shape}")
    print(f"Memory usage: {features.nbytes / 1024**2:.2f} MB (features) + {edges.nbytes / 1024**2:.2f} MB (edges)")
    
    # Split data
    print("Splitting data...")
    (train_features, train_edges), (valid_features, valid_edges), (test_features, test_edges) = split_data(
        features, edges, args.train_ratio, args.valid_ratio, args.test_ratio
    )
    
    # Save data with compression
    print("Saving data...")
    np.savez_compressed(os.path.join(args.output_dir, 'train_data.npz'), 
                       features=train_features, edges=train_edges)
    np.savez_compressed(os.path.join(args.output_dir, 'valid_data.npz'), 
                       features=valid_features, edges=valid_edges)
    np.savez_compressed(os.path.join(args.output_dir, 'test_data.npz'), 
                       features=test_features, edges=test_edges)
    
    # Also save in original format for backward compatibility
    np.save(os.path.join(args.output_dir, 'features.npy'), train_features)
    np.save(os.path.join(args.output_dir, 'edges.npy'), train_edges)
    np.save(os.path.join(args.output_dir, 'features_valid.npy'), valid_features)
    np.save(os.path.join(args.output_dir, 'edges_valid.npy'), valid_edges)
    np.save(os.path.join(args.output_dir, 'features_test.npy'), test_features)
    np.save(os.path.join(args.output_dir, 'edges_test.npy'), test_edges)
    
    # Save metadata
    metadata = {
        'num_trajectories': len(trajectory_files),
        'total_samples': features.shape[0],
        'num_atoms': features.shape[3],
        'timesteps': args.timesteps,
        'selection': args.selection,
        'stride': args.stride,
        'aligned': args.align,
        'centered': args.center
    }
    
    import json
    with open(os.path.join(args.output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nData processing complete!")
    print(f"Output directory: {args.output_dir}")
    print(f"Training samples: {train_features.shape[0]}")
    print(f"Validation samples: {valid_features.shape[0]}")
    print(f"Test samples: {test_features.shape[0]}")
    print(f"Total file size: {sum(os.path.getsize(os.path.join(args.output_dir, f)) for f in os.listdir(args.output_dir)) / 1024**2:.2f} MB")


if __name__ == '__main__':
    main()