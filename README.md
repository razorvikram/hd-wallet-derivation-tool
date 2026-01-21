# Mnemonic Validation & Address Derivation Tool (GPU-Accelerated)

A Python-based desktop utility for validating **BIP39 mnemonic phrases** and deriving deterministic blockchain addresses using standard HD wallet derivation paths.

This project supports both:
- Bulk phrase validation via uploaded text files
- Rule-based candidate generation using partial known inputs (optional)

The application includes a Tkinter UI, logging, progress tracking, and batch processing support for large-scale datasets.

---

## Key Features
- Validates BIP39 mnemonics using checksum rules
- Derives addresses using HD wallet standards (BIP44 path)
- File-based processing for large phrase datasets
- GPU-assisted candidate batch validation (Numba CUDA)
- Detailed logs + output reports (valid / invalid results)
- Pause / Resume / Stop controls with progress monitoring

---

## Tech Stack
- Python
- Tkinter (UI)
- Numba CUDA (GPU compute)
- NumPy (batch computation)
- `mnemonic`, `eth-account`, `hdwallet` (HD wallet derivation)

---

## Setup

### 1) Install dependencies
```bash
pip install -r requirements.txt