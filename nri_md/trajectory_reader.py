"""
Memory-efficient trajectory reader supporting multiple formats.

Supports PDB, XTC, DCD, NC (NetCDF), TRR formats with optimized memory usage.
"""

import os
import numpy as np
from typing import Iterator, Tuple, Optional, List, Union, Dict, Any
from pathlib import Path
import warnings

try:
    import MDAnalysis as mda
    from MDAnalysis.analysis import align
    HAS_MDANALYSIS = True
except ImportError:
    HAS_MDANALYSIS = False
    warnings.warn("MDAnalysis not found. Only basic PDB support available.")

try:
    import h5py
    HAS_HDF5 = True
except ImportError:
    HAS_HDF5 = False


class TrajectoryReader:
    """
    Memory-efficient trajectory reader supporting multiple formats.
    
    Supports streaming reading to minimize memory usage for large trajectories.
    """
    
    SUPPORTED_FORMATS = {
        '.pdb': 'PDB',
        '.xtc': 'XTC', 
        '.dcd': 'DCD',
        '.nc': 'NetCDF',
        '.trr': 'TRR',
        '.h5': 'HDF5',
        '.hdf5': 'HDF5'
    }
    
    def __init__(self, topology_file: Optional[str] = None, 
                 chunk_size: int = 1000, 
                 selection: str = "protein and name CA",
                 align_trajectory: bool = True):
        """
        Initialize trajectory reader.
        
        Args:
            topology_file: Topology file (PDB, PSF, etc.)
            chunk_size: Number of frames to process at once
            selection: Atom selection string
            align_trajectory: Whether to align trajectory
        """
        self.topology_file = topology_file
        self.chunk_size = chunk_size
        self.selection = selection
        self.align_trajectory = align_trajectory
        self.universe = None
        self._atom_group = None
        
    def _get_format(self, filename: str) -> str:
        """Get file format from extension."""
        ext = Path(filename).suffix.lower()
        if ext not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {ext}")
        return self.SUPPORTED_FORMATS[ext]
    
    def _setup_mdanalysis(self, trajectory_file: str) -> None:
        """Setup MDAnalysis universe."""
        if not HAS_MDANALYSIS:
            raise ImportError("MDAnalysis required for non-PDB formats")
        
        if self.topology_file:
            self.universe = mda.Universe(self.topology_file, trajectory_file)
        else:
            # Try to use trajectory file as both topology and trajectory
            self.universe = mda.Universe(trajectory_file)
        
        self._atom_group = self.universe.select_atoms(self.selection)
        
        if len(self._atom_group) == 0:
            raise ValueError(f"No atoms selected with '{self.selection}'")
        
        print(f"Selected {len(self._atom_group)} atoms")
    
    def read_trajectory_chunked(self, trajectory_file: str) -> Iterator[Tuple[np.ndarray, Dict[str, Any]]]:
        """
        Read trajectory in chunks to minimize memory usage.
        
        Args:
            trajectory_file: Path to trajectory file
            
        Yields:
            Tuple of (coordinates, metadata) for each chunk
        """
        file_format = self._get_format(trajectory_file)
        
        if file_format == 'PDB':
            yield from self._read_pdb_chunked(trajectory_file)
        elif file_format == 'HDF5':
            yield from self._read_hdf5_chunked(trajectory_file)
        else:
            yield from self._read_mdanalysis_chunked(trajectory_file)
    
    def _read_pdb_chunked(self, pdb_file: str) -> Iterator[Tuple[np.ndarray, Dict[str, Any]]]:
        """Read PDB file in chunks."""
        coordinates = []
        frame_count = 0
        
        with open(pdb_file, 'r') as f:
            current_frame = []
            
            for line in f:
                if line.startswith('ATOM'):
                    # Parse atom line
                    if self.selection == "protein and name CA" and line[12:16].strip() != 'CA':
                        continue
                    
                    x = float(line[30:38])
                    y = float(line[38:46]) 
                    z = float(line[46:54])
                    current_frame.append([x, y, z])
                    
                elif line.startswith('ENDMDL') or line.startswith('END'):
                    if current_frame:
                        coordinates.append(current_frame)
                        frame_count += 1
                        current_frame = []
                        
                        # Yield chunk when it reaches chunk_size
                        if len(coordinates) >= self.chunk_size:
                            chunk_coords = np.array(coordinates)
                            metadata = {
                                'num_frames': len(coordinates),
                                'num_atoms': chunk_coords.shape[1],
                                'frame_start': frame_count - len(coordinates),
                                'frame_end': frame_count - 1
                            }
                            yield chunk_coords, metadata
                            coordinates = []
            
            # Handle remaining frames
            if current_frame:
                coordinates.append(current_frame)
                frame_count += 1
            
            if coordinates:
                chunk_coords = np.array(coordinates)
                metadata = {
                    'num_frames': len(coordinates),
                    'num_atoms': chunk_coords.shape[1],
                    'frame_start': frame_count - len(coordinates),
                    'frame_end': frame_count - 1
                }
                yield chunk_coords, metadata
    
    def _read_mdanalysis_chunked(self, trajectory_file: str) -> Iterator[Tuple[np.ndarray, Dict[str, Any]]]:
        """Read trajectory using MDAnalysis in chunks."""
        self._setup_mdanalysis(trajectory_file)
        
        total_frames = len(self.universe.trajectory)
        coordinates = []
        
        # Optional alignment setup
        if self.align_trajectory and total_frames > 1:
            # Align to first frame
            self.universe.trajectory[0]
            reference = self._atom_group.positions.copy()
        
        for i, ts in enumerate(self.universe.trajectory):
            # Align if requested
            if self.align_trajectory and i > 0:
                align.alignto(self._atom_group, reference, select=self.selection)
            
            coordinates.append(self._atom_group.positions.copy())
            
            # Yield chunk when it reaches chunk_size
            if len(coordinates) >= self.chunk_size:
                chunk_coords = np.array(coordinates)
                metadata = {
                    'num_frames': len(coordinates),
                    'num_atoms': chunk_coords.shape[1],
                    'frame_start': i - len(coordinates) + 1,
                    'frame_end': i,
                    'time_start': self.universe.trajectory[i - len(coordinates) + 1].time,
                    'time_end': ts.time,
                    'dt': ts.dt
                }
                yield chunk_coords, metadata
                coordinates = []
        
        # Handle remaining frames
        if coordinates:
            chunk_coords = np.array(coordinates)
            metadata = {
                'num_frames': len(coordinates),
                'num_atoms': chunk_coords.shape[1],
                'frame_start': total_frames - len(coordinates),
                'frame_end': total_frames - 1,
                'time_start': self.universe.trajectory[total_frames - len(coordinates)].time,
                'time_end': self.universe.trajectory[-1].time,
                'dt': self.universe.trajectory[-1].dt
            }
            yield chunk_coords, metadata
    
    def _read_hdf5_chunked(self, h5_file: str) -> Iterator[Tuple[np.ndarray, Dict[str, Any]]]:
        """Read HDF5 trajectory file in chunks."""
        if not HAS_HDF5:
            raise ImportError("h5py required for HDF5 support")
        
        with h5py.File(h5_file, 'r') as f:
            coordinates_dataset = f['coordinates']
            total_frames = coordinates_dataset.shape[0]
            
            for start_idx in range(0, total_frames, self.chunk_size):
                end_idx = min(start_idx + self.chunk_size, total_frames)
                chunk_coords = coordinates_dataset[start_idx:end_idx]
                
                metadata = {
                    'num_frames': end_idx - start_idx,
                    'num_atoms': chunk_coords.shape[1],
                    'frame_start': start_idx,
                    'frame_end': end_idx - 1
                }
                
                # Add time information if available
                if 'time' in f:
                    metadata['time_start'] = f['time'][start_idx]
                    metadata['time_end'] = f['time'][end_idx - 1]
                
                yield chunk_coords, metadata
    
    def get_trajectory_info(self, trajectory_file: str) -> Dict[str, Any]:
        """Get basic information about trajectory without loading all data."""
        file_format = self._get_format(trajectory_file)
        
        if file_format == 'PDB':
            return self._get_pdb_info(trajectory_file)
        elif file_format == 'HDF5':
            return self._get_hdf5_info(trajectory_file)
        else:
            return self._get_mdanalysis_info(trajectory_file)
    
    def _get_pdb_info(self, pdb_file: str) -> Dict[str, Any]:
        """Get PDB trajectory information."""
        num_frames = 0
        num_atoms = 0
        
        with open(pdb_file, 'r') as f:
            current_frame_atoms = 0
            
            for line in f:
                if line.startswith('ATOM'):
                    if self.selection == "protein and name CA" and line[12:16].strip() != 'CA':
                        continue
                    current_frame_atoms += 1
                elif line.startswith('ENDMDL') or line.startswith('END'):
                    if current_frame_atoms > 0:
                        num_frames += 1
                        if num_atoms == 0:
                            num_atoms = current_frame_atoms
                        current_frame_atoms = 0
        
        return {
            'format': 'PDB',
            'num_frames': num_frames,
            'num_atoms': num_atoms,
            'file_size': os.path.getsize(pdb_file)
        }
    
    def _get_mdanalysis_info(self, trajectory_file: str) -> Dict[str, Any]:
        """Get trajectory information using MDAnalysis."""
        self._setup_mdanalysis(trajectory_file)
        
        return {
            'format': self._get_format(trajectory_file),
            'num_frames': len(self.universe.trajectory),
            'num_atoms': len(self._atom_group),
            'dt': self.universe.trajectory.dt,
            'total_time': self.universe.trajectory.totaltime,
            'file_size': os.path.getsize(trajectory_file)
        }
    
    def _get_hdf5_info(self, h5_file: str) -> Dict[str, Any]:
        """Get HDF5 trajectory information."""
        if not HAS_HDF5:
            raise ImportError("h5py required for HDF5 support")
        
        with h5py.File(h5_file, 'r') as f:
            coords_shape = f['coordinates'].shape
            
            info = {
                'format': 'HDF5',
                'num_frames': coords_shape[0],
                'num_atoms': coords_shape[1],
                'file_size': os.path.getsize(h5_file)
            }
            
            if 'time' in f:
                info['dt'] = f['time'][1] - f['time'][0] if len(f['time']) > 1 else 0
                info['total_time'] = f['time'][-1] - f['time'][0]
            
            return info


class MemoryEfficientProcessor:
    """
    Process trajectories with minimal memory footprint.
    """
    
    def __init__(self, reader: TrajectoryReader, 
                 timesteps: int = 50,
                 stride: int = 1,
                 center_trajectory: bool = True,
                 remove_rotation: bool = True):
        """
        Initialize processor.
        
        Args:
            reader: TrajectoryReader instance
            timesteps: Number of timesteps per sample
            stride: Frame stride for sampling
            center_trajectory: Whether to center coordinates
            remove_rotation: Whether to remove rotational motion
        """
        self.reader = reader
        self.timesteps = timesteps
        self.stride = stride
        self.center_trajectory = center_trajectory
        self.remove_rotation = remove_rotation
    
    def process_trajectory(self, trajectory_file: str, output_dir: str) -> Dict[str, Any]:
        """
        Process trajectory and save in chunks.
        
        Args:
            trajectory_file: Input trajectory file
            output_dir: Output directory for processed data
            
        Returns:
            Processing statistics
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Get trajectory info
        traj_info = self.reader.get_trajectory_info(trajectory_file)
        print(f"Processing trajectory: {traj_info}")
        
        all_features = []
        all_edges = []
        total_samples = 0
        
        # Process in chunks
        for chunk_idx, (coordinates, metadata) in enumerate(self.reader.read_trajectory_chunked(trajectory_file)):
            print(f"Processing chunk {chunk_idx + 1}: {metadata['num_frames']} frames")
            
            # Preprocess coordinates
            if self.center_trajectory:
                coordinates = self._center_coordinates(coordinates)
            
            if self.remove_rotation and chunk_idx == 0:
                # Remove rotation relative to first frame
                coordinates = self._remove_rotation(coordinates)
            
            # Calculate velocities
            velocities = self._calculate_velocities(coordinates)
            
            # Create features and edges
            features, edges = self._create_features_and_edges(coordinates, velocities)
            
            if features.shape[0] > 0:
                all_features.append(features)
                all_edges.append(edges)
                total_samples += features.shape[0]
                
                # Save chunk to avoid memory buildup
                chunk_file = os.path.join(output_dir, f'chunk_{chunk_idx:04d}.npz')
                np.savez_compressed(chunk_file, 
                                  features=features, 
                                  edges=edges,
                                  metadata=metadata)
        
        # Combine all chunks
        if all_features:
            final_features = np.concatenate(all_features, axis=0)
            final_edges = np.concatenate(all_edges, axis=0)
            
            # Save final data
            np.save(os.path.join(output_dir, 'features.npy'), final_features)
            np.save(os.path.join(output_dir, 'edges.npy'), final_edges)
            
            # Clean up chunk files
            for chunk_file in Path(output_dir).glob('chunk_*.npz'):
                chunk_file.unlink()
        
        stats = {
            'total_samples': total_samples,
            'num_atoms': traj_info['num_atoms'],
            'num_frames_processed': traj_info['num_frames'],
            'feature_shape': final_features.shape if all_features else None,
            'edge_shape': final_edges.shape if all_edges else None
        }
        
        return stats
    
    def _center_coordinates(self, coordinates: np.ndarray) -> np.ndarray:
        """Center coordinates by removing center of mass."""
        centered = coordinates.copy()
        for i in range(len(coordinates)):
            com = np.mean(coordinates[i], axis=0)
            centered[i] -= com
        return centered
    
    def _remove_rotation(self, coordinates: np.ndarray) -> np.ndarray:
        """Remove rotational motion by aligning to first frame."""
        if not HAS_MDANALYSIS:
            warnings.warn("MDAnalysis not available, skipping rotation removal")
            return coordinates
        
        aligned = coordinates.copy()
        reference = coordinates[0]
        
        for i in range(1, len(coordinates)):
            # Simple Kabsch alignment
            try:
                from scipy.spatial.distance import cdist
                from scipy.optimize import minimize
                
                def rotation_matrix(angles):
                    """Create rotation matrix from Euler angles."""
                    rx, ry, rz = angles
                    Rx = np.array([[1, 0, 0],
                                  [0, np.cos(rx), -np.sin(rx)],
                                  [0, np.sin(rx), np.cos(rx)]])
                    Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                                  [0, 1, 0],
                                  [-np.sin(ry), 0, np.cos(ry)]])
                    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                                  [np.sin(rz), np.cos(rz), 0],
                                  [0, 0, 1]])
                    return Rz @ Ry @ Rx
                
                def objective(angles):
                    R = rotation_matrix(angles)
                    rotated = coordinates[i] @ R.T
                    return np.sum((rotated - reference) ** 2)
                
                result = minimize(objective, [0, 0, 0], method='BFGS')
                if result.success:
                    R = rotation_matrix(result.x)
                    aligned[i] = coordinates[i] @ R.T
                
            except ImportError:
                # Fallback: just center
                pass
        
        return aligned
    
    def _calculate_velocities(self, coordinates: np.ndarray) -> np.ndarray:
        """Calculate velocities from coordinates."""
        return np.diff(coordinates, axis=0)
    
    def _create_features_and_edges(self, coordinates: np.ndarray, 
                                 velocities: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create feature and edge arrays."""
        num_frames = min(len(coordinates), len(velocities) + 1)
        num_atoms = coordinates.shape[1]
        
        if num_frames < self.timesteps:
            return np.array([]), np.array([])
        
        # Create samples with sliding window and stride
        num_samples = max(1, (num_frames - self.timesteps) // self.stride + 1)
        features = np.zeros((num_samples, self.timesteps, 6, num_atoms))
        
        for i in range(num_samples):
            start_idx = i * self.stride
            end_idx = start_idx + self.timesteps
            
            # Position features
            features[i, :, :3, :] = coordinates[start_idx:end_idx].transpose(0, 2, 1)
            
            # Velocity features
            for t in range(self.timesteps):
                vel_idx = min(start_idx + t, len(velocities) - 1)
                features[i, t, 3:6, :] = velocities[vel_idx].T
        
        # Create edges (fully connected graph minus self-connections)
        edges = np.ones((num_samples, num_atoms, num_atoms)) - np.eye(num_atoms)
        
        return features, edges


def save_trajectory_hdf5(coordinates: np.ndarray, output_file: str, 
                        time: Optional[np.ndarray] = None,
                        metadata: Optional[Dict[str, Any]] = None) -> None:
    """
    Save trajectory in HDF5 format for efficient storage and access.
    
    Args:
        coordinates: Coordinate array [frames, atoms, 3]
        output_file: Output HDF5 file path
        time: Time array [frames]
        metadata: Additional metadata
    """
    if not HAS_HDF5:
        raise ImportError("h5py required for HDF5 support")
    
    with h5py.File(output_file, 'w') as f:
        # Save coordinates with compression
        f.create_dataset('coordinates', data=coordinates, 
                        compression='gzip', compression_opts=9)
        
        if time is not None:
            f.create_dataset('time', data=time)
        
        if metadata:
            for key, value in metadata.items():
                f.attrs[key] = value
        
        print(f"Saved trajectory to {output_file}")
        print(f"Shape: {coordinates.shape}")
        print(f"File size: {os.path.getsize(output_file) / 1024**2:.2f} MB")


# Example usage functions
def convert_trajectory_to_hdf5(input_file: str, output_file: str, 
                              topology_file: Optional[str] = None,
                              selection: str = "protein and name CA") -> None:
    """Convert trajectory to HDF5 format."""
    reader = TrajectoryReader(topology_file=topology_file, 
                             chunk_size=1000, 
                             selection=selection)
    
    all_coordinates = []
    all_times = []
    
    for coordinates, metadata in reader.read_trajectory_chunked(input_file):
        all_coordinates.append(coordinates)
        if 'time_start' in metadata:
            times = np.linspace(metadata['time_start'], metadata['time_end'], 
                              metadata['num_frames'])
            all_times.append(times)
    
    final_coordinates = np.concatenate(all_coordinates, axis=0)
    final_times = np.concatenate(all_times, axis=0) if all_times else None
    
    save_trajectory_hdf5(final_coordinates, output_file, final_times)


if __name__ == "__main__":
    # Example usage
    reader = TrajectoryReader(chunk_size=500, selection="protein and name CA")
    processor = MemoryEfficientProcessor(reader, timesteps=50)
    
    # Process a trajectory
    stats = processor.process_trajectory("example.xtc", "output/")
    print(f"Processing complete: {stats}")