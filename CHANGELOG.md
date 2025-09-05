# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2025-01-XX

### Added
- **Python 3.10+ Support**: Complete migration from Python 3.7 to Python 3.10+
- **PyTorch 2.0+ Compatibility**: Updated from PyTorch 1.2 to PyTorch 2.0+
- **Modern Package Structure**: Added `pyproject.toml`, proper package organization
- **Command-line Tools**: 
  - `nri-md-train`: Model training
  - `nri-md-convert`: Data conversion
  - `nri-md-visualize`: Result visualization
  - `nri-md-path`: Path analysis
- **Type Hints**: Comprehensive type annotations throughout codebase
- **Enhanced Modules**: 
  - Multi-head graph attention mechanism
  - Physics-constrained decoder
  - RBF distance encoding
- **Testing Suite**: Comprehensive unit tests and integration tests
- **Development Tools**: 
  - Makefile for common tasks
  - Pre-commit hooks
  - Code quality checks (Black, Flake8, MyPy)
- **Documentation**: 
  - Detailed README with examples
  - API documentation
  - Migration guide
  - Contributing guidelines
- **Installation Options**:
  - CPU-only installation
  - CUDA 11.8 support
  - Conda environment
  - Development setup

### Changed
- **Deprecated API Updates**: Replaced `torch.autograd.Variable` with modern tensors
- **Data Access**: Updated `.data` access to use `.detach()` method
- **Error Handling**: Improved error messages and validation
- **Code Organization**: Restructured into proper Python package
- **Dependencies**: Updated all dependencies to modern versions

### Fixed
- **Compatibility Issues**: Resolved PyTorch version conflicts
- **Import Errors**: Fixed module import paths
- **Memory Leaks**: Improved memory management
- **Gradient Issues**: Fixed gradient computation problems

### Removed
- **Python 3.7 Support**: Minimum Python version is now 3.10
- **PyTorch 1.x Support**: Minimum PyTorch version is now 2.0
- **Deprecated Functions**: Removed old utility functions

## [0.1.0] - 2019-XX-XX (Original Version)

### Added
- Initial implementation of Neural Relational Inference for Molecular Dynamics
- Basic encoder-decoder architecture
- Gumbel-Softmax for discrete edge types
- Visualization tools
- Example datasets (Alanine dipeptide, Trp-cage, etc.)

### Dependencies (Original)
- Python 3.7
- PyTorch 1.2
- NumPy
- Matplotlib

---

## Migration Notes

### From v0.1.0 to v1.0.0

**Breaking Changes:**
- Python 3.10+ required
- PyTorch 2.0+ required
- Import paths changed (now use `nri_md` package)
- Command-line interface changed

**Migration Steps:**
1. Update Python to 3.10+
2. Install new dependencies: `pip install -r requirements.txt`
3. Update import statements: `from nri_md import ...`
4. Use new command-line tools: `nri-md-train` instead of `python train.py`

**Compatibility:**
- All original functionality preserved
- API remains backward compatible where possible
- Data formats unchanged