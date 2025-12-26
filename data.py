import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict

class DataStorage:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.subjects = self._find_subjects()
        self.structural_matrix = None
        self.current_subject = None

    def _find_subjects(self) -> List[str]:
        subjects = []
        # look for subject files under the data root's DTI subfolder (data/DTI/*.xlsx)
        dti_dir = self.data_dir / "DTI"
        if not dti_dir.exists():
            print(f"DTI directory not found: {dti_dir}")
            return subjects
        for file in sorted((dti_dir).glob("*.xlsx")):
            subject_id = file.stem
            subjects.append(subject_id)
        print(f"Found {len(subjects)} subjects")
        return subjects

    def load_subject(self, subject_id: str = None, index: int = 0) -> Tuple[np.ndarray, Dict, np.ndarray]:
        """Select a subject and load its structural connectivity matrix.

        This combines selection and loading into a single call.
        Returns the normalized connectivity matrix.
        """
        if subject_id is None:
            if not self.subjects:
                raise ValueError("No subjects found in data directory")
            subject_id = self.subjects[index]

        if subject_id not in self.subjects:
            raise ValueError(f"Subject {subject_id} not found")

        self.current_subject = subject_id

        # Load DTI matrix (raw)
        raw_matrix = self._load_dti(subject_id)

        # Normalize and store structural connectivity
        structural_matrix = self._normalize_connectivity(raw_matrix)
        self.structural_matrix = structural_matrix

        # Load atlas and fMRI using helper methods
        self.atlas = self._load_bna()
        self.fmri = self._load_fmri(subject_id)

        print(f"Loaded structural connectivity for subject {subject_id}: {structural_matrix.shape}")
        print(f"  Min: {structural_matrix.min():.4f}, Max: {structural_matrix.max():.4f}, Mean: {structural_matrix.mean():.4f}")
        return structural_matrix, self.atlas, self.fmri

    def _normalize_connectivity(self, matrix: np.ndarray) -> np.ndarray:
        matrix = (matrix + matrix.T) / 2
        if matrix.max() > 0:
            matrix = matrix / matrix.max()
        return matrix

    def _load_dti(self, subject_id: str) -> np.ndarray:
        """Private: read raw DTI connectivity matrix for a subject."""
        file_path = self.data_dir / "DTI" / f"{subject_id}.xlsx"
        if not file_path.exists():
            raise FileNotFoundError(f"DTI file not found: {file_path}")
        df = pd.read_excel(file_path, header=None)
        matrix = df.values.astype(float)
        if matrix.shape != (246, 246):
            print(f"Warning: Expected (246, 246), got {matrix.shape}")
        return matrix

    def _load_bna(self) -> Dict:
        """Private: load BNA atlas if available, otherwise return synthetic atlas."""
        atlas_path = self.data_dir / "bna_atlas.xlsx"
        if not atlas_path.exists():
            atlas_path = Path("bna_atlas.xlsx")

        if atlas_path.exists():
            try:
                df_atlas = pd.read_excel(atlas_path)
                # Data starts at row 3 (0-indexed) based on inspection
                # Columns: 0=Label, 1=Name, 2=X, 3=Y, 4=Z
                df_data = df_atlas.iloc[3:].reset_index(drop=True)
                
                labels = df_data.iloc[:, 0].astype(str).tolist()
                n_regions = self.structural_matrix.shape[0] if self.structural_matrix is not None else len(labels)
                
                coords = None
                if df_data.shape[1] >= 5:
                    try:
                        coords = df_data.iloc[:, 2:5].values.astype(float)
                        if coords.shape[0] != n_regions:
                            print(f"Warning: Atlas has {coords.shape[0]} regions, expected {n_regions}")
                            # Truncate or pad if necessary, or just use what matches
                            if coords.shape[0] > n_regions:
                                coords = coords[:n_regions]
                                labels = labels[:n_regions]
                            else:
                                coords = None # Mismatch
                    except Exception as e:
                        print(f"Error parsing coordinates: {e}")
                        coords = None
                        
                atlas = {
                    'n_regions': len(labels),
                    'labels': labels,
                    'coordinates': coords,
                    'label_to_index': {lbl: i for i, lbl in enumerate(labels)},
                }
                print(f"Loaded BNA atlas from {atlas_path} ({len(labels)} labels)")
                return atlas
            except Exception as e:
                print(f"Failed to read atlas from {atlas_path}: {e}")
        print("BNA atlas not found; falling back to synthetic atlas")
        return self.create_bna_atlas(n_regions=(self.structural_matrix.shape[0] if self.structural_matrix is not None else 246))

    def create_bna_atlas(self, n_regions: int) -> Dict:
        """Create a synthetic atlas if the file is missing."""
        return {
            'n_regions': n_regions,
            'labels': [f"Region_{i}" for i in range(n_regions)],
            'coordinates': None,
            'label_to_index': {f"Region_{i}": i for i in range(n_regions)},
        }

    def _load_fmri(self, subject_id: str):
        """Private: load fMRI timeseries for a subject if available."""
        # Look for fMRI under the data root's fMRI folder
        fmri_path = self.data_dir / "fMRI" / f"{subject_id}.xlsx"
        if not fmri_path.exists():
            print(f"No fMRI file found for subject {subject_id} at {fmri_path}")
            return None
        try:
            df_fmri = pd.read_excel(fmri_path, header=None)
            arr = df_fmri.values.astype(float)
            # Align to (timepoints, regions)
            if self.structural_matrix is not None:
                n_regions = self.structural_matrix.shape[0]
                if arr.shape[1] == n_regions:
                    return arr
                if arr.shape[0] == n_regions:
                    return arr.T
                print(f"Warning: fMRI data shape {arr.shape} does not match regions={n_regions}")
            return arr
        except Exception as e:
            print(f"Failed to read fMRI for subject {subject_id} at {fmri_path}: {e}")
            return None

    def get_distances(self) -> np.ndarray:
        """Compute Euclidean distances between regions based on atlas coordinates.
        Returns a (N, N) matrix of distances in mm.
        """
        if self.atlas is None or self.atlas['coordinates'] is None:
            print("Warning: No atlas coordinates available. Using default distances (100mm).")
            n_regions = self.structural_matrix.shape[0]
            return np.ones((n_regions, n_regions)) * 100.0
        
        coords = self.atlas['coordinates'] # Shape (N, 3)
        # Compute pairwise Euclidean distances
        # dist_ij = sqrt(sum((x_i - x_j)^2))
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        distances = np.sqrt(np.sum(diff**2, axis=-1))
        return distances
