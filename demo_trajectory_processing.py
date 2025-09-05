#!/usr/bin/env python3
"""
Demo script for memory-efficient trajectory processing.

Shows how to use the new trajectory reader for different formats
with optimized memory usage.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
import psutil

from nri_md.trajectory_reader import TrajectoryReader, MemoryEfficientProcessor, save_trajectory_hdf5


def get_memory_usage():
    """Get current memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def demo_basic_trajectory_reading():
    """Demonstrate basic trajectory reading capabilities."""
    print("=" * 60)
    print("DEMO 1: Basic Trajectory Reading")
    print("=" * 60)
    
    # Check if we have a demo PDB file
    demo_pdb = "data/pdb/ca_1.pdb"
    if not os.path.exists(demo_pdb):
        print(f"Demo PDB file not found: {demo_pdb}")
        print("Creating a synthetic trajectory for demonstration...")
        create_synthetic_trajectory(demo_pdb)
    
    # Initialize reader
    reader = TrajectoryReader(
        chunk_size=100,
        selection="protein and name CA",
        align_trajectory=False
    )
    
    print(f"Reading trajectory: {demo_pdb}")
    
    # Get trajectory info
    try:
        info = reader.get_trajectory_info(demo_pdb)
        print(f"Trajectory info: {info}")
        
        # Read trajectory in chunks
        total_frames = 0
        memory_start = get_memory_usage()
        
        for chunk_idx, (coordinates, metadata) in enumerate(reader.read_trajectory_chunked(demo_pdb)):
            total_frames += metadata['num_frames']
            memory_current = get_memory_usage()
            
            print(f"Chunk {chunk_idx + 1}: {metadata['num_frames']} frames, "
                  f"Memory: {memory_current:.1f} MB (+{memory_current - memory_start:.1f})")
            
            if chunk_idx == 0:
                print(f"  Coordinate shape: {coordinates.shape}")
                print(f"  First frame center of mass: {np.mean(coordinates[0], axis=0)}")
        
        print(f"Total frames processed: {total_frames}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("This is expected if MDAnalysis is not installed")


def demo_memory_efficient_processing():
    """Demonstrate memory-efficient processing."""
    print("\n" + "=" * 60)
    print("DEMO 2: Memory-Efficient Processing")
    print("=" * 60)
    
    demo_pdb = "data/pdb/ca_1.pdb"
    if not os.path.exists(demo_pdb):
        create_synthetic_trajectory(demo_pdb)
    
    # Setup reader and processor
    reader = TrajectoryReader(
        chunk_size=50,  # Small chunks for demo
        selection="protein and name CA",
        align_trajectory=True
    )
    
    processor = MemoryEfficientProcessor(
        reader=reader,
        timesteps=10,
        stride=1,
        center_trajectory=True,
        remove_rotation=False
    )
    
    output_dir = "demo_output"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Processing trajectory with memory optimization...")
    memory_start = get_memory_usage()
    start_time = time.time()
    
    try:
        stats = processor.process_trajectory(demo_pdb, output_dir)
        
        end_time = time.time()
        memory_end = get_memory_usage()
        
        print(f"Processing complete!")
        print(f"Statistics: {stats}")
        print(f"Processing time: {end_time - start_time:.2f} seconds")
        print(f"Memory usage: {memory_end:.1f} MB (peak: +{memory_end - memory_start:.1f})")
        
        # Load and examine results
        if os.path.exists(os.path.join(output_dir, 'features.npy')):
            features = np.load(os.path.join(output_dir, 'features.npy'))
            edges = np.load(os.path.join(output_dir, 'edges.npy'))
            
            print(f"Generated features shape: {features.shape}")
            print(f"Generated edges shape: {edges.shape}")
            
            # Create a simple visualization
            create_trajectory_visualization(features, output_dir)
        
    except Exception as e:
        print(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()


def demo_hdf5_conversion():
    """Demonstrate HDF5 trajectory conversion."""
    print("\n" + "=" * 60)
    print("DEMO 3: HDF5 Trajectory Conversion")
    print("=" * 60)
    
    demo_pdb = "data/pdb/ca_1.pdb"
    if not os.path.exists(demo_pdb):
        create_synthetic_trajectory(demo_pdb)
    
    # Create synthetic trajectory data
    num_frames = 100
    num_atoms = 20
    coordinates = np.random.randn(num_frames, num_atoms, 3) * 10
    time_array = np.arange(num_frames) * 0.1  # 0.1 ps timestep
    
    # Add some realistic motion (random walk)
    for i in range(1, num_frames):
        coordinates[i] = coordinates[i-1] + np.random.randn(num_atoms, 3) * 0.5
    
    hdf5_file = "demo_output/trajectory.h5"
    os.makedirs("demo_output", exist_ok=True)
    
    print(f"Saving trajectory to HDF5 format: {hdf5_file}")
    
    metadata = {
        'system': 'demo_protein',
        'num_atoms': num_atoms,
        'num_frames': num_frames,
        'dt': 0.1,
        'selection': 'protein and name CA'
    }
    
    save_trajectory_hdf5(coordinates, hdf5_file, time_array, metadata)
    
    # Read back and verify
    try:
        import h5py
        with h5py.File(hdf5_file, 'r') as f:
            print(f"HDF5 file contents:")
            print(f"  Coordinates shape: {f['coordinates'].shape}")
            print(f"  Time shape: {f['time'].shape}")
            print(f"  Metadata: {dict(f.attrs)}")
            
            # Compare file sizes
            original_size = coordinates.nbytes + time_array.nbytes
            compressed_size = os.path.getsize(hdf5_file)
            compression_ratio = original_size / compressed_size
            
            print(f"  Original size: {original_size / 1024**2:.2f} MB")
            print(f"  Compressed size: {compressed_size / 1024**2:.2f} MB")
            print(f"  Compression ratio: {compression_ratio:.2f}x")
            
    except ImportError:
        print("h5py not available, cannot verify HDF5 file")


def create_synthetic_trajectory(output_file: str, num_frames: int = 50, num_atoms: int = 77):
    """Create a synthetic PDB trajectory for demonstration."""
    print(f"Creating synthetic trajectory: {output_file}")
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Generate random protein-like coordinates
    base_coords = np.random.randn(num_atoms, 3) * 20
    
    with open(output_file, 'w') as f:
        for frame in range(num_frames):
            f.write(f"MODEL     {frame + 1:4d}\n")
            
            # Add some motion to coordinates
            coords = base_coords + np.random.randn(num_atoms, 3) * 2
            
            for i, (x, y, z) in enumerate(coords):
                f.write(f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    "
                       f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n")
            
            f.write("ENDMDL\n")
    
    print(f"Created {num_frames} frames with {num_atoms} atoms")


def create_trajectory_visualization(features: np.ndarray, output_dir: str):
    """Create visualization of processed trajectory."""
    print("Creating trajectory visualization...")
    
    # Extract position data (first 3 dimensions)
    positions = features[0, :, :3, :]  # First sample, all timesteps, xyz, all atoms
    
    # Calculate center of mass trajectory
    com_trajectory = np.mean(positions, axis=2)  # Average over atoms
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Center of mass trajectory
    axes[0, 0].plot(com_trajectory[:, 0], com_trajectory[:, 1], 'b-', alpha=0.7)
    axes[0, 0].scatter(com_trajectory[0, 0], com_trajectory[0, 1], c='green', s=50, label='Start')
    axes[0, 0].scatter(com_trajectory[-1, 0], com_trajectory[-1, 1], c='red', s=50, label='End')
    axes[0, 0].set_xlabel('X (Å)')
    axes[0, 0].set_ylabel('Y (Å)')
    axes[0, 0].set_title('Center of Mass Trajectory')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: RMSD from first frame
    first_frame = positions[0]
    rmsd = []
    for i in range(positions.shape[0]):
        diff = positions[i] - first_frame
        rmsd.append(np.sqrt(np.mean(diff**2)))
    
    axes[0, 1].plot(rmsd, 'r-', linewidth=2)
    axes[0, 1].set_xlabel('Time Step')
    axes[0, 1].set_ylabel('RMSD (Å)')
    axes[0, 1].set_title('RMSD from First Frame')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Distance matrix evolution
    num_atoms = positions.shape[2]
    if num_atoms <= 20:  # Only for small systems
        # Distance matrix for first frame
        first_distances = np.zeros((num_atoms, num_atoms))
        for i in range(num_atoms):
            for j in range(num_atoms):
                first_distances[i, j] = np.linalg.norm(first_frame[:, i] - first_frame[:, j])
        
        im1 = axes[1, 0].imshow(first_distances, cmap='viridis')
        axes[1, 0].set_title('Distance Matrix (First Frame)')
        axes[1, 0].set_xlabel('Atom Index')
        axes[1, 0].set_ylabel('Atom Index')
        plt.colorbar(im1, ax=axes[1, 0])
        
        # Distance matrix for last frame
        last_frame = positions[-1]
        last_distances = np.zeros((num_atoms, num_atoms))
        for i in range(num_atoms):
            for j in range(num_atoms):
                last_distances[i, j] = np.linalg.norm(last_frame[:, i] - last_frame[:, j])
        
        im2 = axes[1, 1].imshow(last_distances, cmap='viridis')
        axes[1, 1].set_title('Distance Matrix (Last Frame)')
        axes[1, 1].set_xlabel('Atom Index')
        axes[1, 1].set_ylabel('Atom Index')
        plt.colorbar(im2, ax=axes[1, 1])
    else:
        # For large systems, show atom position distribution
        all_positions = positions.reshape(-1, 3)
        axes[1, 0].hist(all_positions[:, 0], bins=30, alpha=0.7, label='X')
        axes[1, 0].hist(all_positions[:, 1], bins=30, alpha=0.7, label='Y')
        axes[1, 0].hist(all_positions[:, 2], bins=30, alpha=0.7, label='Z')
        axes[1, 0].set_xlabel('Position (Å)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Position Distribution')
        axes[1, 0].legend()
        
        # Velocity analysis
        velocities = features[0, :, 3:6, :]  # Velocity components
        velocity_magnitudes = np.sqrt(np.sum(velocities**2, axis=1))  # |v| for each timestep
        avg_velocity = np.mean(velocity_magnitudes, axis=1)  # Average over atoms
        
        axes[1, 1].plot(avg_velocity, 'g-', linewidth=2)
        axes[1, 1].set_xlabel('Time Step')
        axes[1, 1].set_ylabel('Average Velocity Magnitude')
        axes[1, 1].set_title('Velocity Evolution')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(output_dir, 'trajectory_analysis.png')
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {plot_file}")
    
    plt.close()


def main():
    """Run all demonstrations."""
    print("NRI-MD Trajectory Processing Demonstration")
    print("==========================================")
    print(f"Current memory usage: {get_memory_usage():.1f} MB")
    
    # Run demonstrations
    demo_basic_trajectory_reading()
    demo_memory_efficient_processing()
    demo_hdf5_conversion()
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)
    print(f"Final memory usage: {get_memory_usage():.1f} MB")
    print("\nKey features demonstrated:")
    print("✅ Memory-efficient trajectory reading")
    print("✅ Support for multiple trajectory formats")
    print("✅ Chunked processing for large files")
    print("✅ HDF5 compression and storage")
    print("✅ Trajectory alignment and centering")
    print("✅ Automatic feature extraction")
    print("\nCheck the 'demo_output' directory for generated files!")


if __name__ == "__main__":
    main()